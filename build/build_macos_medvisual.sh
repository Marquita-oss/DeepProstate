#!/usr/bin/env bash
# Build MedVisual for macOS (.app bundle)
# Usage:  bash build/build_macos_medvisual.sh
# Note:   Must run on macOS (not cross-compiled).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "========================================"
echo "  MedVisual – macOS Build"
echo "========================================"

echo ""
echo "[1/4] Checking PyInstaller..."
if ! python3 -c "import PyInstaller" 2>/dev/null; then
    echo "  Installing PyInstaller + hooks..."
    pip install pyinstaller pyinstaller-hooks-contrib
else
    python3 -c "import PyInstaller; print(f'  PyInstaller {PyInstaller.__version__} OK')"
fi

echo ""
echo "[2/4] Creating icons..."
python3 build/create_icons.py || {
    echo "  WARNING: icon creation failed – building without custom icon"
    echo "  Install inkscape:  brew install inkscape"
}

echo ""
echo "[3/4] Cleaning dist/MedVisual* ..."
rm -rf dist/MedVisual dist/MedVisual.app build/work_macos_medvisual

echo ""
echo "[4/4] Running PyInstaller..."
pyinstaller medvisual.spec --clean --workpath build/work_macos_medvisual

echo ""
echo "========================================"
echo "  BUILD COMPLETE"
echo "  Output : dist/MedVisual.app"
echo "  Run    : open dist/MedVisual.app"
echo "========================================"
