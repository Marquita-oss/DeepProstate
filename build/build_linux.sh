#!/usr/bin/env bash
# Build DeepProstate for Linux
# Usage:  bash build/build_linux.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "========================================"
echo "  DeepProstate – Linux Build"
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

# 2. Create icons (requires inkscape or imagemagick)
echo ""
echo "[2/4] Creating icons..."
python3 build/create_icons.py || {
    echo "  WARNING: icon creation failed – building without custom icon"
    echo "  Install inkscape:  sudo apt install inkscape"
}

# 3. Clean previous artefacts
echo ""
echo "[3/4] Cleaning dist/DeepProstate/ ..."
rm -rf dist/DeepProstate build/work_linux

# 4. Build
echo ""
echo "[4/4] Running PyInstaller..."
pyinstaller deepprostate.spec --clean --workpath build/work_linux

echo ""
echo "========================================"
echo "  BUILD COMPLETE"
echo "  Output : dist/DeepProstate/"
echo "  Run    : ./dist/DeepProstate/DeepProstate"
echo "========================================"

# Optional: create a tar.gz for distribution
# tar -czf dist/DeepProstate-linux-x86_64.tar.gz -C dist DeepProstate
# echo "  Archive: dist/DeepProstate-linux-x86_64.tar.gz"
