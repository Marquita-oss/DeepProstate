@echo off
REM Build MedVisual for Windows
REM Usage: build\build_windows_medvisual.bat
setlocal EnableExtensions

set "PROJECT_ROOT=%~dp0.."
pushd "%PROJECT_ROOT%"

echo ========================================
echo   MedVisual - Windows Build
echo ========================================

echo.
echo [1/4] Checking PyInstaller...
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo   Installing PyInstaller + hooks...
    pip install pyinstaller pyinstaller-hooks-contrib
) else (
    python -c "import PyInstaller; print('  PyInstaller', PyInstaller.__version__, 'OK')"
)

echo.
echo [2/4] Creating icons...
if not exist "build\icons" mkdir "build\icons"
python build\create_icons.py
if errorlevel 1 (
    echo   WARNING: icon creation failed - building without custom icon.
)

echo.
echo [3/4] Cleaning dist\MedVisual\ ...
if exist "dist\MedVisual" rd /s /q "dist\MedVisual"
if exist "build\work_windows_medvisual" rd /s /q "build\work_windows_medvisual"

echo.
echo [4/4] Running PyInstaller...
pyinstaller medvisual.spec --clean --workpath build\work_windows_medvisual
if errorlevel 1 (
    echo.
    echo BUILD FAILED - check the output above for errors.
    popd
    exit /b 1
)

echo.
echo ========================================
echo   BUILD COMPLETE
echo   Output : dist\MedVisual\
echo   Run    : dist\MedVisual\MedVisual.exe
echo ========================================

popd
endlocal
