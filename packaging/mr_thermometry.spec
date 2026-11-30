# -*- mode: python ; coding: utf-8 -*-
"""Shared PyInstaller spec for the Windows and macOS release jobs.

This file records the v1.1 packager command. It is still a windowed
onefile build: Windows zip and the arm64 DMG both ship that shape.
Do not switch this to onedir here. macOS windowed onefile is what the
current DMG smoke test expects, and an onedir .app has previously
split cv2 between Frameworks and Resources.

Paths are absolute and anchored on SPECPATH, which PyInstaller sets to
this file's directory. Relative paths would also be spec-relative, but
an absolute path does not depend on the process cwd.

``target_arch`` and the .app bundle are macOS-only. Windows keeps
``target_arch=None`` and does not build a BUNDLE. No codesign identity
is set; ad-hoc signing on macOS stays PyInstaller's default.
"""
import sys
from pathlib import Path

_root = Path(SPECPATH).resolve().parent
_darwin = sys.platform == "darwin"

a = Analysis(
    [str(_root / "run.py")],
    pathex=[],
    binaries=[],
    datas=[(str(_root / "icon.png"), ".")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="MR_Thermometry",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64" if _darwin else None,
    codesign_identity=None,
    entitlements_file=None,
)

if _darwin:
    app = BUNDLE(
        exe,
        name="MR_Thermometry.app",
        icon=None,
        bundle_identifier="com.picspin.mrthermometry",
    )
