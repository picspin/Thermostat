# ruff: noqa: F821, UP009
# -*- mode: python ; coding: utf-8 -*-
"""Shared PyInstaller spec for the Windows and macOS release jobs.

Windows ships an onedir folder inside the zip (exe next to ``_internal``).
That avoids unpacking a onefile bundle on every launch. There is no
installer. macOS stays windowed onefile arm64: an onedir ``.app`` has
split cv2 between Frameworks and Resources, and that loader then recurses
on import. Intel and universal2 are out of scope.

Paths are absolute and anchored on SPECPATH, which PyInstaller sets to
this file's directory. No codesign identity is set. Windows signing, when
it is added, goes through SignPath Foundation; the key does not live here.
"""
import sys
from pathlib import Path

_root = Path(SPECPATH).resolve().parent
_darwin = sys.platform == "darwin"

a = Analysis(
    [str(_root / "run.py")],
    pathex=[],
    binaries=[],
    datas=[
        (str(_root / "icon.png"), "."),
        (str(_root / "mvc" / "views" / "thermometry.qss"), "."),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

if _darwin:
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
        target_arch="arm64",
        codesign_identity=None,
        entitlements_file=None,
    )
    app = BUNDLE(
        exe,
        name="MR_Thermometry.app",
        icon=None,
        bundle_identifier="com.picspin.mrthermometry",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="MR_Thermometry",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        contents_directory="_internal",
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=True,
        upx_exclude=[],
        name="MR_Thermometry",
    )
