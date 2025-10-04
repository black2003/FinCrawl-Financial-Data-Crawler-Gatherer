#!/bin/bash
# Start script for Financial Data Webscraper API (Linux/Mac)

echo "🚀 Starting Financial Data Webscraper API..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run setup.py first."
    exit 1
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "⚠️  .env file not found. Creating from template..."
    cp .env.template .env
    echo "🔧 Please edit .env file with your API keys before running the scraper."
    echo "📝 Opening .env file for editing..."
    ${EDITOR:-nano} .env
    echo "💾 Save the file and run this script again."
    exit 1
fi

# Create required directories
echo "📁 Creating required directories..."
mkdir -p logs data/raw data/processed data/output saved_models

# Check if models are trained (optional)
if [ ! -d "saved_models" ] || [ -z "$(ls -A saved_models)" ]; then
    echo "🤖 No trained models found."
    echo "🔧 You can train models now (recommended) or skip for basic functionality."
    read -p "Train models now? (y/N): " train_choice
    
    if [ "$train_choice" = "y" ] || [ "$train_choice" = "Y" ]; then
        echo "🎯 Training models... This may take several minutes."
        python training/train_models.py
        if [ $? -eq 0 ]; then
            echo "✅ Models trained successfully!"
        else
            echo "⚠️  Model training failed, but API will still work with basic functionality."
        fi
    else
        echo "⏭️  Skipping model training. You can train later with: python training/train_models.py"
    fi
fi

# Start the API server
echo "🌐 Starting FastAPI server..."
echo "📍 API will be available at: http://localhost:8000"
echo "📚 Interactive docs at: http://localhost:8000/docs"
echo "🛑 Press Ctrl+C to stop the server"
echo ""

# Start the server
python api/main.py

echo "👋 API server stopped."