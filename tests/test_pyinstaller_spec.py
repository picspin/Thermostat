"""The checked-in spec is the v1.1 packager command, not a new bundle shape.

PyInstaller is not installed in the test environment. The spec is exec'd
with the same kind of namespace PyInstaller uses, and Analysis/EXE/BUNDLE
only record their arguments.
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


def test_both_platforms_stay_windowed_onefile_with_the_icon():
    for platform in ("win32", "darwin"):
        recorded = _exec_spec(platform)
        analysis = _by_kind(recorded, "Analysis")
        exe = _by_kind(recorded, "EXE")
        assert len(analysis) == 1
        assert len(exe) == 1
        assert _by_kind(recorded, "COLLECT") == []

        scripts, kwargs = analysis[0][1], analysis[0][2]
        assert scripts == ( [str(ROOT / "run.py")], )
        assert kwargs["datas"] == [(str(ROOT / "icon.png"), ".")]
        assert kwargs["binaries"] == []
        assert kwargs["excludes"] == []

        exe_args, exe_kwargs = exe[0][1], exe[0][2]
        # onefile passes binaries and datas into EXE. onedir would COLLECT them.
        assert exe_args[2] == "binaries"
        assert exe_args[3] == "datas"
        assert exe_kwargs["name"] == "MR_Thermometry"
        assert exe_kwargs["console"] is False
        assert exe_kwargs["codesign_identity"] is None
        assert exe_kwargs["entitlements_file"] is None
        assert "exclude_binaries" not in exe_kwargs


def test_only_macos_sets_arm64_and_the_bundle_identifier():
    windows = _exec_spec("win32")
    macos = _exec_spec("darwin")

    assert _by_kind(windows, "BUNDLE") == []
    assert _by_kind(windows, "EXE")[0][2]["target_arch"] is None

    bundle = _by_kind(macos, "BUNDLE")
    assert len(bundle) == 1
    assert bundle[0][1] == ("EXE",)
    assert bundle[0][2] == {
        "name": "MR_Thermometry.app",
        "icon": None,
        "bundle_identifier": "com.picspin.mrthermometry",
    }
    assert _by_kind(macos, "EXE")[0][2]["target_arch"] == "arm64"
