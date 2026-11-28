@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project environment...
    py -m venv .venv
    if errorlevel 1 goto setup_error
)

".venv\Scripts\python.exe" -c "import streamlit, sklearn, pandas, pypdf, joblib" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages. This may take a few minutes...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto setup_error
)

echo Training the model for this Python environment...
".venv\Scripts\python.exe" -m src.train
if errorlevel 1 goto setup_error

".venv\Scripts\python.exe" -m src.analyze
if errorlevel 1 goto setup_error

echo.
echo Starting the app. Keep this window open while using it.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto setup_error
goto :eof

:setup_error
echo.
echo The app could not start. Check the error above, then try again.
pause
