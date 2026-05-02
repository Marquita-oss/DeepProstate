"""
PyInstaller entry point for DeepProstate.

This file is used ONLY for packaging with PyInstaller.
Do not import this module directly in development.

freeze_support() must be called before any other import so that
nnUNet worker processes (multiprocessing) restart correctly inside
the frozen bundle without re-launching the GUI.
"""

import multiprocessing

multiprocessing.freeze_support()

import sys
import os

# Windows windowed mode: ensure stdout/stderr exist so logging doesn't crash
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from deepprostate.application import main

sys.exit(main())
