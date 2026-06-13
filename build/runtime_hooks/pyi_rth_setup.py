"""
PyInstaller runtime hook – runs before any user code.

1. Isolates the frozen bundle from active Conda / virtualenv environments
   so their site-packages cannot override the bundled modules.
2. Sets Qt environment variables automatically.
"""

import sys
import os

# ── Conda / virtualenv isolation ─────────────────────────────────────────────
# When the user has a Conda base env or a virtualenv active, Python may add
# their site-packages to sys.path BEFORE the bundle's _internal directory,
# causing "module not found" or wrong-version errors inside the frozen app.
if getattr(sys, 'frozen', False):
    _bundle = sys._MEIPASS  # noqa: SLF001
    # Keep only paths that are inside the bundle or are stdlib paths
    sys.path = [p for p in sys.path if p.startswith(_bundle) or 'python3' in p.lower() or 'python312' in p.lower()]
    # Prevent Conda from injecting its site-packages via PYTHONPATH
    os.environ.pop('PYTHONPATH', None)
    os.environ.pop('CONDA_PREFIX', None)
    os.environ.pop('CONDA_DEFAULT_ENV', None)
    os.environ.pop('VIRTUAL_ENV', None)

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

# Linux: force XCB as default platform plugin.
# On fresh systems (Arch, Ubuntu, etc.) without a full desktop session
# the Qt auto-detection often picks nothing and the app silently exits.
# XCB works on any X11 or XWayland session. On pure Wayland without
# XWayland, the user can override this by setting QT_QPA_PLATFORM=wayland.
if sys.platform.startswith('linux'):
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')
