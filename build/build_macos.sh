#!/usr/bin/env bash
# Build DeepProstate for macOS (.app bundle)
# Usage:  bash build/build_macos.sh
# Note:   Must run on macOS (not cross-compiled).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "========================================"
echo "  DeepProstate – macOS Build"
echo "========================================"

# 1. Check / install PyInstaller
echo ""
echo "[1/4] Checking PyInstaller..."
if ! python3 -c "import PyInstaller" 2>/dev/null; then
    echo "  Installing PyInstaller + hooks..."
    pip install pyinstaller pyinstaller-hooks-contrib
else
    python3 -c "import PyInstaller; print(f'  PyInstaller {PyInstaller.__version__} OK')"
fi

# 2. Create icons (inkscape must be installed, e.g. via brew install inkscape)
echo ""
echo "[2/4] Creating icons..."
python3 build/create_icons.py || {
    echo "  WARNING: icon creation failed – building without custom icon"
    echo "  Install inkscape:  brew install inkscape"
}

# 3. Clean previous artefacts
echo ""
echo "[3/4] Cleaning dist/DeepProstate* ..."
rm -rf dist/DeepProstate dist/DeepProstate.app build/work_macos

# 4. Build
echo ""
echo "[4/4] Running PyInstaller..."
pyinstaller deepprostate.spec --clean --workpath build/work_macos

echo ""
echo "========================================"
echo "  BUILD COMPLETE"
echo "  Output : dist/DeepProstate.app"
echo "  Run    : open dist/DeepProstate.app"
echo "========================================"

# Optional: create a DMG for distribution
# hdiutil create -volname DeepProstate \
#   -srcfolder dist/DeepProstate.app \
#   -ov -format UDZO \
#   dist/DeepProstate-macOS.dmg
# echo "  Archive: dist/DeepProstate-macOS.dmg"
