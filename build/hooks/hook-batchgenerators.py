# PyInstaller hook for batchgenerators (nnUNet dependency)
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules("batchgenerators")
datas = collect_data_files("batchgenerators")
