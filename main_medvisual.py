"""
PyInstaller entry point for MedVisual.

MedVisual is an alternative branded build of the same medical imaging platform.
Only the splash screen, application name and executable name differ from DeepProstate.
"""

import multiprocessing

multiprocessing.freeze_support()

import sys
import os

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from deepprostate.frameworks.infrastructure.utils.resources_path import (
    get_resource_path_manager,
)
from deepprostate.application import DeepProstateApplication


def main():
    rpm = get_resource_path_manager()
    splash_path = str(rpm.images_dir / "medvisual.png")

    app = DeepProstateApplication(
        app_name="MedVisual",
        splash_image_path=splash_path,
    )
    return app.run()


sys.exit(main())
