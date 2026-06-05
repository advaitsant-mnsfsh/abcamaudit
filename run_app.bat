@echo off
echo Starting Audit Scorer backend...

setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

set "PY_EXE=C:\Users\advai\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PY_EXE%" (
  echo ERROR: Bundled Python not found at: %PY_EXE%
  echo Update PY_EXE in run_app.bat or install the Codex runtime.
  pause
  exit /b 1
)

set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"

if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" (
  set "TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe"
) else if exist "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe" (
  set "TESSERACT_CMD=C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
)

cd /d "%ROOT%backend"

set "VENDOR_DIR=%ROOT%vendor"
set "PYTHONPATH=%VENDOR_DIR%;%PYTHONPATH%"

echo Using PY_EXE=%PY_EXE%
echo Using PYTHONPATH=%VENDOR_DIR%
if defined TESSERACT_CMD echo Using TESSERACT_CMD=%TESSERACT_CMD%
echo Vision fallback enabled via .env (VISION_FALLBACK_ENABLED)

:: Only install deps if imports fail
"%PY_EXE%" -c "import fastapi, uvicorn, pytesseract, PIL, cv2, numpy" >nul 2>nul
if errorlevel 1 (
  echo.
  echo Installing backend dependencies into %VENDOR_DIR%...
  "%PY_EXE%" -m pip install -r "%ROOT%backend\requirements.txt" -t "%VENDOR_DIR%"
  if errorlevel 1 (
    echo ERROR: Dependency install failed.
    pause
    exit /b 1
  )
)

echo.
echo Backend/UI: http://localhost:%PORT%
echo Press Ctrl+C to stop.
echo.

"%PY_EXE%" -m uvicorn api:app --host 0.0.0.0 --port %PORT%
echo.
echo Backend exited with code %ERRORLEVEL%.
pause
