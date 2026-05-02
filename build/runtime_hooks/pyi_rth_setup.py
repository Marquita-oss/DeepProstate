"""
PyInstaller runtime hook – runs before any user code.

Sets environment variables required by Qt so the packaged app works
without the user having to manually export/set QT_* variables.
"""

import sys
import os

# Windows windowed mode: make sure logging/print don't crash
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# Qt: high-DPI support (works on all platforms)
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")

# macOS: Metal / layer-backed views for Qt6
if sys.platform == "darwin":
    os.environ.setdefault("QT_MAC_WANTS_LAYER", "1")

# Linux: prefer XCB if no platform plugin is set
# Uncomment the line below only if you get "could not load the Qt platform plugin"
# on a headless or Wayland system without XWayland.
# if sys.platform.startswith('linux'):
#     os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')
