@echo off
cd /d "%~dp0backend"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo Installing backend dependencies...
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
pause
