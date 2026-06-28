# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for MedVisual
# Build with:  pyinstaller medvisual.spec --clean
#
# MedVisual is an alternative branded build of the same platform.
# Run build/create_icons.py first to generate icons in build/icons/.

import sys
import os
from pathlib import Path

block_cipher = None

is_win = sys.platform == 'win32'
is_mac = sys.platform == 'darwin'

# ── Icon: logo2 (shared with DeepProstate) ───────────────────────────────────
if is_win:
    _icon = 'build/icons/deepprostate.ico'
elif is_mac:
    _icon = 'build/icons/deepprostate.icns'
else:
    _icon = 'deepprostate/resources/image/logo2.png'

app_icon = _icon if os.path.exists(_icon) else None

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# ── Static data files ─────────────────────────────────────────────────────────
datas = [
    ('deepprostate/resources', 'deepprostate/resources'),
    ('deepprostate/shared/config', 'deepprostate/shared/config'),
    ('deepprostate/core/domain/resources', 'deepprostate/core/domain/resources'),
]

_pkg_data = [
    'nnunetv2',
    'dynamic_network_architectures',
    'batchgenerators',
    'batchgeneratorsv2',
    'acvl_utils',
    'qdarktheme',
    'SimpleITK',
]
for _pkg in _pkg_data:
    try:
        datas += collect_data_files(_pkg)
    except Exception as _e:
        print(f'[spec] WARNING: collect_data_files({_pkg!r}) skipped: {_e}')

try:
    datas += collect_data_files('vtkmodules')
except Exception as _e:
    print(f'[spec] WARNING: collect_data_files(vtkmodules) skipped: {_e}')

# ── Hidden imports (same as DeepProstate) ────────────────────────────────────
hiddenimports = [
    'PyQt6.sip', 'PyQt6.QtSvg', 'PyQt6.QtXml', 'PyQt6.QtOpenGL',
    'PyQt6.QtOpenGLWidgets', 'PyQt6.QtNetwork',
    'qdarktheme', 'qdarktheme._style_loader',
    'vtkmodules.all', 'vtkmodules.util.numpy_support', 'vtkmodules.util.misc',
    'vtkmodules.qt', 'vtkmodules.qt.QVTKRenderWindowInteractor',
    'SimpleITK', 'pydicom', 'pydicom.encoders', 'pydicom.encoders.gdcm',
    'pydicom.encoders.pylibjpeg', 'nibabel', 'nibabel.nifti1', 'nibabel.nifti2',
    'nibabel.freesurfer',
    'scipy.spatial.transform._rotation_groups', 'scipy.special._ufuncs_cxx',
    'scipy._lib.messagestream', 'scipy.io.matlab.mio5_utils',
    'skimage', 'skimage.feature', 'skimage.filters', 'skimage.measure',
    'skimage.morphology', 'skimage.segmentation',
    'torch', 'torchvision', 'torchvision.transforms',
    'torchvision.transforms.functional',
    'nnunetv2', 'nnunetv2.inference', 'nnunetv2.inference.predict_from_raw_data',
    'nnunetv2.inference.export_prediction', 'nnunetv2.preprocessing',
    'nnunetv2.utilities', 'nnunetv2.utilities.file_path_utilities',
    'nnunetv2.utilities.get_network_from_plans',
    'dynamic_network_architectures', 'dynamic_network_architectures.architectures',
    'dynamic_network_architectures.building_blocks',
    'acvl_utils', 'batchgenerators', 'batchgeneratorsv2',
    'matplotlib', 'matplotlib.pyplot', 'matplotlib.backends.backend_qt5agg',
    'matplotlib.backends.backend_qtagg', 'matplotlib.backends.backend_pdf',
    'matplotlib.figure', 'matplotlib.patches',
    'yaml', 'dotenv', 'h5py', 'psutil', 'dateutil', 'dateutil.parser',
    'pkg_resources',
]

try:
    hiddenimports += collect_submodules('nnunetv2')
    hiddenimports += collect_submodules('dynamic_network_architectures')
    hiddenimports += collect_submodules('batchgenerators')
    hiddenimports += collect_submodules('acvl_utils')
except Exception as _e:
    print(f'[spec] WARNING: collect_submodules failed: {_e}')

hiddenimports = list(set(hiddenimports))

# ── Analysis ──────────────────────────────────────────────────────────────────
a = Analysis(
    ['main_medvisual.py'],          # ← MedVisual entry point
    pathex=['.'],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=['build/hooks'],
    hooksconfig={},
    runtime_hooks=['build/runtime_hooks/pyi_rth_setup.py'],
    excludes=[
        'tkinter', '_tkinter', 'tcl', 'tk',
        'IPython', 'jupyter', 'notebook',
        'pytest', 'sphinx', 'docutils', 'black', 'flake8', 'mypy',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MedVisual',               # ← executable name
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=app_icon,
    argv_emulation=is_mac,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=['vcruntime140.dll', 'python*.dll', 'Qt6*.dll'],
    name='MedVisual',               # ← output directory name
)

if is_mac:
    app = BUNDLE(
        coll,
        name='MedVisual.app',
        icon='build/icons/deepprostate.icns' if os.path.exists('build/icons/deepprostate.icns') else None,
        bundle_identifier='cl.uv.medvisual',
        info_plist={
            'CFBundleDisplayName': 'MedVisual',
            'CFBundleVersion': '1.5.0',
            'CFBundleShortVersionString': '1.5.0',
            'NSHighResolutionCapable': True,
            'NSRequiresAquaSystemAppearance': False,
            'NSPrincipalClass': 'NSApplication',
            'LSMinimumSystemVersion': '11.0',
        },
    )
