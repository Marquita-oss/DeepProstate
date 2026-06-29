# PyInstaller hook for dynamic_network_architectures (nnUNet dependency)
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules("dynamic_network_architectures")
datas = collect_data_files("dynamic_network_architectures")
