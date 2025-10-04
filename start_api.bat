@echo off
REM Start script for Financial Data Webscraper API (Windows)

echo 🚀 Starting Financial Data Webscraper API...

REM Check if virtual environment exists
if not exist "venv" (
    echo ❌ Virtual environment not found. Please run setup.py first.
    pause
    exit /b 1
)

REM Activate virtual environment
echo 📦 Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if .env file exists
if not exist ".env" (
    echo ⚠️  .env file not found. Creating from template...
    copy .env.template .env
    echo 🔧 Please edit .env file with your API keys before running the scraper.
    echo 📝 Opening .env file for editing...
    notepad .env
    echo 💾 Save the file and run this script again.
    pause
    exit /b 1
)

REM Create required directories
echo 📁 Creating required directories...
if not exist "logs" mkdir logs
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "data\output" mkdir data\output
if not exist "saved_models" mkdir saved_models

REM Check if models are trained (optional)
if not exist "saved_models\*" (
    echo 🤖 No trained models found.
    echo 🔧 You can train models now (recommended) or skip for basic functionality.
    set /p train_choice="Train models now? (y/N): "
    
    if /i "%train_choice%"=="y" (
        echo 🎯 Training models... This may take several minutes.
        python training\train_models.py
        if errorlevel 1 (
            echo ⚠️  Model training failed, but API will still work with basic functionality.
        ) else (
            echo ✅ Models trained successfully!
        )
    ) else (
        echo ⏭️  Skipping model training. You can train later with: python training\train_models.py
    )
)

REM Start the API server
echo 🌐 Starting FastAPI server...
echo 📍 API will be available at: http://localhost:8000
echo 📚 Interactive docs at: http://localhost:8000/docs
echo 🛑 Press Ctrl+C to stop the server
echo.

REM Start the server
python api\main.py

echo 👋 API server stopped.
pause