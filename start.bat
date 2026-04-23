@echo off
title RespiraSense AI - Startup
color 0A
echo ===================================================
echo        Starting RespiraSense AI System
echo ===================================================
echo.

set PYTHONPATH=%cd%

IF NOT EXIST "venv\Scripts\python.exe" (
    echo [*] Creating virtual environment with Python 3.12...
    py -3.12 -m venv venv
    echo [*] Installing requirements...
    venv\Scripts\pip.exe install fastapi uvicorn numpy pydantic python-dotenv python-multipart "pydantic[email]"
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install requirements.
        pause
        exit /b
    )
)

echo [*] Activating venv...
call venv\Scripts\activate.bat

echo [*] Verifying installations...
python -c "import uvicorn; print('uvicorn: OK')"
python -c "import fastapi; print('fastapi: OK')"
python -c "import numpy; print('numpy: OK')"

echo [*] Starting the server...
echo UI will be available at http://localhost:8000
start http://localhost:8000

python main.py || (
    echo [ERROR] Failed to start the server.
    pause
    exit /b
)

pause
