@echo off
REM ==============================================================
REM  Iran Prosperity Project — Document Q&A Setup (Windows)
REM ==============================================================

echo ==============================================
echo   Iran Prosperity Project — Document Q^&A
echo   Setup Script
echo ==============================================

REM --- Check Python ---
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3 is required. Install from https://python.org
    pause
    exit /b 1
)

REM --- Create virtual environment ---
if not exist "venv" (
    echo.
    echo Creating virtual environment...
    python -m venv venv
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

REM --- Install dependencies ---
echo.
echo Installing Python dependencies...
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo Dependencies installed.

REM --- Check Ollama ---
echo.
ollama --version >nul 2>&1
if errorlevel 1 (
    echo WARNING: Ollama is not installed.
    echo   Install it from: https://ollama.com
    echo   Then run: ollama pull qwen2.5:7b-instruct
) else (
    echo Found Ollama. Pulling model if needed...
    ollama pull qwen2.5:7b-instruct
)

REM --- Check for PDFs ---
echo.
if exist "data\documents\*.pdf" (
    echo PDF documents found in data\documents\
) else (
    echo NOTE: No PDFs found in data\documents\
    echo   Place your PDF files there and update config.yaml if needed.
    if not exist "data\documents" mkdir data\documents
)

echo.
echo ==============================================
echo   Setup complete!
echo ==============================================
echo.
echo   To start the system:
echo     venv\Scripts\activate.bat
echo     ollama serve          (in a separate terminal)
echo     python -m src.main
echo.
echo   Then open: http://localhost:7860
echo.
pause
