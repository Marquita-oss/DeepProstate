# PyInstaller hook for nnunetv2
# Ensures all submodules and data files (JSON configs, etc.) are included.
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules("nnunetv2")
datas = collect_data_files("nnunetv2")
