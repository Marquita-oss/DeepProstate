#!/usr/bin/env bash
# Compile Qt translation sources (.ts) → binary (.qm) for all languages.
#
# Run from the project root:
#   bash build/compile_translations.sh
#
# Requirements:
#   lrelease  — from Qt (usually available as: apt install qttools5-dev-tools
#                        or: brew install qt)
#   pylupdate6 (optional) — to extract new tr() calls from Python source:
#                        pip install pyqt6-tools
#
# Workflow for adding/updating translations:
#   1. Wrap new UI strings in the code with  self.tr("English text")
#   2. Run: pylupdate6 deepprostate/**/*.py -ts deepprostate/resources/translations/deepprostate_es.ts
#      (or edit the .ts XML manually for small changes)
#   3. Run this script to compile the .ts → .qm
#   4. Restart the app to pick up the new translations
# Compile Qt translation sources (.ts) → binary (.qm) for all languages.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
TRANSLATIONS_DIR="$PROJECT_ROOT/deepprostate/resources/translations"

echo "Compiling translations in: $TRANSLATIONS_DIR"

# 1. Buscar lrelease en el sistema
LRELEASE=$(command -v lrelease6 2>/dev/null || command -v lrelease 2>/dev/null || echo "")

# 2. Si no está en el sistema, buscar lrelease.exe local en la carpeta build/
if [ -z "$LRELEASE" ] && [ -f "$SCRIPT_DIR/lrelease.exe" ]; then
    LRELEASE="$SCRIPT_DIR/lrelease.exe"
fi

if [ -z "$LRELEASE" ]; then
    echo "ERROR: lrelease not found."
    echo "  Ubuntu/Debian: sudo apt install qttools5-dev-tools"
    echo "  macOS:         brew install qt"
    exit 1
fi

echo "Using: $LRELEASE"

count=0
for ts_file in "$TRANSLATIONS_DIR"/*.ts; do
    [ -f "$ts_file" ] || continue
    qm_file="${ts_file%.ts}.qm"
    "$LRELEASE" "$ts_file" -qm "$qm_file"
    echo "  OK: $(basename "$qm_file")"
    count=$((count + 1))
done

echo ""
echo "Compiled $count translation file(s)."
echo ""
echo "To add a new language (e.g. Portuguese):"
echo "  cp $TRANSLATIONS_DIR/deepprostate_es.ts $TRANSLATIONS_DIR/deepprostate_pt.ts"
echo "  # Edit the .ts file: change language='pt_PT' and translate each <translation>"
echo "  bash build/compile_translations.sh"
echo "  # Then add 'pt' to LanguageManager.LANGUAGES in language_manager.py"
