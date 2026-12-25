"""The checked-in spec is the release bundle shape.

Windows is an onedir folder zipped for GitHub Releases. macOS stays
windowed onefile arm64. PyInstaller is not installed here: the spec is
exec'd with the same kind of namespace PyInstaller uses, and
Analysis/EXE/BUNDLE/COLLECT only record their arguments.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "mr_thermometry.spec"
WORKFLOW = ROOT / ".github" / "workflows" / "windows-build.yml"

# Keyword names PyInstaller 6.22.3 reads in EXE.__init__ and COLLECT.__init__
# (PyInstaller/building/api.py). Any other key is silently ignored, so a typo
# in the spec would not fail a real build. The stubs below record whatever
# they are given; these sets are what reject a misspelled key.
_EXE_KWARGS_622 = frozenset({
    "append_pkg",
    "argv_emulation",
    "bootloader_ignore_signals",
    "codesign_identity",
    "console",
    "contents_directory",
    "debug",
    "disable_windowed_traceback",
    "embed_manifest",
    "entitlements_file",
    "exclude_binaries",
    "hide_console",
    "icon",
    "manifest",
    "name",
    "resources",
    "runtime_tmpdir",
    "strip",
    "target_arch",
    "uac_admin",
    "uac_uiaccess",
    "upx",
    "upx_exclude",
    "version",
})
_COLLECT_KWARGS_622 = frozenset({
    "name",
    "strip",
    "upx",
    "upx_exclude",
})
# BUNDLE.__init__ in PyInstaller/building/osx.py for 6.22.3. Same *args/**kwargs
# pattern: a misspelled bundle_identifier is ignored and the .app still builds.
_BUNDLE_KWARGS_622 = frozenset({
    "bundle_identifier",
    "icon",
    "info_plist",
    "name",
    "version",
})


def _record(kind, recorded):
    def call(*args, **kwargs):
        recorded.append((kind, args, kwargs))
        if kind == "Analysis":
            return SimpleNamespace(
                pure="pure",
                scripts="scripts",
                binaries="binaries",
                datas="datas",
            )
        return kind

    return call


def _exec_spec(platform):
    recorded = []
    namespace = {
        "SPECPATH": str(SPEC.parent),
        "Analysis": _record("Analysis", recorded),
        "PYZ": _record("PYZ", recorded),
        "EXE": _record("EXE", recorded),
        "BUNDLE": _record("BUNDLE", recorded),
        "COLLECT": _record("COLLECT", recorded),
    }
    original = sys.platform
    sys.platform = platform
    try:
        code = compile(SPEC.read_text(encoding="utf-8"), str(SPEC), "exec")
        exec(code, namespace)
    finally:
        sys.platform = original
    return recorded


def _by_kind(recorded, kind):
    return [item for item in recorded if item[0] == kind]


def _assert_known_build_kwargs(recorded):
    allowed = {
        "EXE": _EXE_KWARGS_622,
        "COLLECT": _COLLECT_KWARGS_622,
        "BUNDLE": _BUNDLE_KWARGS_622,
    }
    for kind, _args, kwargs in recorded:
        if kind not in allowed:
            continue
        unknown = set(kwargs) - allowed[kind]
        assert unknown == set(), f"{kind} has keys PyInstaller 6.22.3 ignores: {sorted(unknown)}"


def test_checked_in_spec_is_not_ignored():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "packaging/mr_thermometry.spec"],
        cwd=ROOT,
        check=False,
    )
    assert ignored.returncode == 1
    generated = subprocess.run(
        ["git", "check-ignore", "-q", "MR_Thermometry.spec"],
        cwd=ROOT,
        check=False,
    )
    assert generated.returncode == 0


def _pyinstaller_commands():
    commands = []
    for line in WORKFLOW.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "pyinstaller" in stripped or "mr_thermometry.spec" in stripped:
            commands.append(stripped)
    return "\n".join(commands)


def test_windows_and_macos_jobs_call_the_shared_spec():
    text = _pyinstaller_commands()
    assert text.count("packaging/mr_thermometry.spec") == 2
    assert "--onefile" not in text
    assert "--windowed" not in text
    assert "--name" not in text
    assert "--target-arch" not in text
    assert "--osx-bundle-identifier" not in text
    assert "--add-data" not in text


def _assert_shared_analysis(recorded):
    analysis = _by_kind(recorded, "Analysis")
    exe = _by_kind(recorded, "EXE")
    assert len(analysis) == 1
    assert len(exe) == 1
    scripts, kwargs = analysis[0][1], analysis[0][2]
    assert scripts == ([str(ROOT / "run.py")],)
    assert kwargs["datas"] == [
        (str(ROOT / "icon.png"), "."),
        (str(ROOT / "mvc" / "views" / "thermometry.qss"), "."),
    ]
    assert kwargs["binaries"] == []
    assert kwargs["excludes"] == []
    exe_kwargs = exe[0][2]
    assert exe_kwargs["name"] == "MR_Thermometry"
    assert exe_kwargs["console"] is False
    assert exe_kwargs["codesign_identity"] is None
    assert exe_kwargs["entitlements_file"] is None
    return exe[0]


def test_windows_is_an_onedir_folder_with_internal_dir():
    recorded = _exec_spec("win32")
    _assert_known_build_kwargs(recorded)
    exe_args, exe_kwargs = _assert_shared_analysis(recorded)[1:]
    assert exe_args[2] == []
    assert exe_kwargs["exclude_binaries"] is True
    assert exe_kwargs["contents_directory"] == "_internal"
    assert exe_kwargs["target_arch"] is None
    assert _by_kind(recorded, "BUNDLE") == []
    collect = _by_kind(recorded, "COLLECT")
    assert len(collect) == 1
    assert collect[0][1][:3] == ("EXE", "binaries", "datas")
    assert collect[0][2]["name"] == "MR_Thermometry"


def test_macos_stays_windowed_onefile_arm64():
    recorded = _exec_spec("darwin")
    _assert_known_build_kwargs(recorded)
    exe_args, exe_kwargs = _assert_shared_analysis(recorded)[1:]
    assert exe_args[2] == "binaries"
    assert exe_args[3] == "datas"
    assert "exclude_binaries" not in exe_kwargs
    assert exe_kwargs["target_arch"] == "arm64"
    assert _by_kind(recorded, "COLLECT") == []
    bundle = _by_kind(recorded, "BUNDLE")
    assert len(bundle) == 1
    assert bundle[0][1] == ("EXE",)
    assert bundle[0][2] == {
        "name": "MR_Thermometry.app",
        "icon": None,
        "bundle_identifier": "com.picspin.mrthermometry",
    }


def test_windows_zip_keeps_the_exe_next_to_internal():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "dist/MR_Thermometry/MR_Thermometry.exe" in text
    assert "dist/MR_Thermometry.exe" not in text
    assert "Compress-Archive -Path dist/MR_Thermometry " in text
    assert "_internal" in text


def test_release_body_states_the_shipping_limits():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "SignPath Foundation" in text
    assert "不能在 Intel Mac 上运行" in text
    assert "MR_Thermometry-windows.zip" in text
    # docs/release.md points here for the user-facing wording. These
    # sentences are that wording; deleting them would leave the pointer dangling.
    assert "Windows 已保护你的电脑" in text
    assert "解压整个 `MR_Thermometry` 目录，运行里面的 `MR_Thermometry.exe`" in text
    assert "不要把 exe 单独拷走。它依赖同一目录下的 `_internal`" in text


def _job_fields(text, name):
    """Top-level scalar fields of one workflow job, not the whole file."""
    lines = text.splitlines()
    try:
        start = lines.index(f"  {name}:")
    except ValueError as exc:
        raise AssertionError(f"workflow has no job {name}") from exc
    fields = {}
    for line in lines[start + 1:]:
        if line.startswith("  ") and not line.startswith("   ") and line.strip():
            break
        if line.startswith("    ") and not line.startswith("     ") and ":" in line:
            key, value = line.strip().split(":", 1)
            fields[key] = value.strip()
    return fields


def test_signpath_runs_only_on_a_version_tag():
    text = WORKFLOW.read_text(encoding="utf-8")
    sign = _job_fields(text, "package-windows")
    assert sign["if"] == "startsWith(github.ref, 'refs/tags/v')"
    assert sign["timeout-minutes"] == "390"
    assert "secrets.SIGNPATH_API_TOKEN" in text
    assert "vars.SIGNPATH_ORGANIZATION_ID" in text
    assert "vars.SIGNPATH_PROJECT_SLUG" in text
    assert "signpath/github-action-submit-signing-request@a2c5b60d9c75f073142b653c354b632eedce097b" in text
    assert "signtool" in text and "verify /pa /tw" in text
    assert "needs: [package-windows, build-macos]" in text
    assert "name: MR_Thermometry-windows-release" in text
    config = (ROOT / ".signpath" / "artifact-configuration.xml").read_text(encoding="utf-8")
    assert 'path="MR_Thermometry.exe"' in config
    assert "<authenticode-sign/>" in config
    assert "api-token: ${{ secrets.SIGNPATH_API_TOKEN }}" in text


def test_unsigned_release_is_allowed_only_when_signpath_is_wholly_unset():
    text = WORKFLOW.read_text(encoding="utf-8")
    # Signing steps run only when all three settings are present, so a
    # configured SignPath that fails still fails the job (no fallback).
    assert text.count("if: steps.detect.outputs.configured == 'true'") == 3
    assert "signed: ${{ steps.detect.outputs.configured }}" in text
    # None set -> unsigned with a visible warning; some set -> hard failure.
    assert "$missing.Count -eq 3" in text
    assert "::warning title=Unsigned Windows package" in text
    assert "SignPath is only partly configured" in text
    # The release body must say which kind of Windows package it ships.
    assert "needs.package-windows.outputs.signed == 'true'" in text
    assert "未签名" in text and "仍要运行" in text


def test_release_doc_does_not_copy_the_user_facing_notes():
    doc = (ROOT / "docs" / "release.md").read_text(encoding="utf-8")
    assert "windows-build.yml" in doc
    assert "release body" in doc
    assert "Windows 已保护你的电脑" not in doc
