@echo off
REM Build DeepProstate for Windows
REM Usage: build\build_windows.bat
REM Run from the project root or from a Developer PowerShell / Anaconda Prompt.
setlocal EnableExtensions

set "PROJECT_ROOT=%~dp0.."
pushd "%PROJECT_ROOT%"

echo ========================================
echo   DeepProstate - Windows Build
echo ========================================

REM 1. Check / install PyInstaller
echo.
echo [1/4] Checking PyInstaller...
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo   Installing PyInstaller + hooks...
    pip install pyinstaller pyinstaller-hooks-contrib
) else (
    python -c "import PyInstaller; print('  PyInstaller', PyInstaller.__version__, 'OK')"
)

REM 2. Create icons
echo.
echo [2/4] Creating icons...
if not exist "build\icons" mkdir "build\icons"
python build\create_icons.py
if errorlevel 1 (
    echo   WARNING: icon creation failed - building without custom icon.
    echo   Install Inkscape from https://inkscape.org and add to PATH.
)

REM 3. Clean previous artefacts
echo.
echo [3/4] Cleaning dist\DeepProstate\ ...
if exist "dist\DeepProstate" rd /s /q "dist\DeepProstate"
if exist "build\work_windows" rd /s /q "build\work_windows"

REM 4. Build
echo.
echo [4/4] Running PyInstaller...
pyinstaller deepprostate.spec --clean --workpath build\work_windows
if errorlevel 1 (
    echo.
    echo BUILD FAILED - check the output above for errors.
    popd
    exit /b 1
)

echo.
echo ========================================
echo   BUILD COMPLETE
echo   Output : dist\DeepProstate\
echo   Run    : dist\DeepProstate\DeepProstate.exe
echo ========================================

REM Optional: create a ZIP for distribution
REM powershell -Command "Compress-Archive -Path dist\DeepProstate -DestinationPath dist\DeepProstate-windows-x64.zip"
REM echo   Archive: dist\DeepProstate-windows-x64.zip

popd
endlocal
