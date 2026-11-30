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
    assert kwargs["datas"] == [(str(ROOT / "icon.png"), ".")]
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
    assert "SignPath Foundation" in text
    assert "不能在 Intel Mac 上运行" in text
