@echo off
title SVM Cats vs Dogs Classifier
color 0A

echo ========================================
echo   SVM Cats vs Dogs Classifier
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH!
    echo Please install Python 3.7 or higher from python.org
    pause
    exit /b 1
)

REM Check if virtual environment exists, if not create one
if not exist "venv" (
    echo [INFO] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

REM Install/update requirements
echo.
echo [INFO] Installing/updating dependencies...
pip install -q --upgrade pip >nul 2>&1
pip install -q -r requirements.txt
if errorlevel 1 (
    echo [WARNING] Some dependencies may not have installed correctly
)

REM Run the SVM classifier
echo.
echo ========================================
echo   Starting SVM Classifier...
echo ========================================
echo.
python svm_cats_dogs.py

echo.
echo ========================================
echo   Execution completed!
echo ========================================
pause
