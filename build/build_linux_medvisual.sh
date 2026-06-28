#!/usr/bin/env bash
# Build MedVisual for Linux
# Usage:  bash build/build_linux_medvisual.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "========================================"
echo "  MedVisual – Linux Build"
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
    echo "  Install inkscape:  sudo apt install inkscape"
}

echo ""
echo "[3/4] Cleaning dist/MedVisual/ ..."
rm -rf dist/MedVisual build/work_linux_medvisual

echo ""
echo "[4/4] Running PyInstaller..."
pyinstaller medvisual.spec --clean --workpath build/work_linux_medvisual

echo ""
echo "========================================"
echo "  BUILD COMPLETE"
echo "  Output : dist/MedVisual/"
echo "  Run    : ./dist/MedVisual/MedVisual"
echo "========================================"
