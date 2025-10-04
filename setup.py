#!/usr/bin/env python3
"""
Setup script for Financial Webscraper
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        'logs',
        'data/raw',
        'data/processed', 
        'data/output',
        'saved_models'
    ]
    
    print("\nCreating directories...")
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def setup_environment():
    """Set up Python environment and install dependencies"""
    print("\n" + "="*50)
    print("Financial Webscraper Setup")
    print("="*50)
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("✗ Python 3.8+ is required")
        return False
    
    print(f"✓ Python {python_version.major}.{python_version.minor}.{python_version.micro} detected")
    
    # Create directories
    create_directories()
    
    # Create virtual environment
    if not run_command("python -m venv venv", "Creating virtual environment"):
        return False
    
    # Activate virtual environment and install dependencies
    if sys.platform == "win32":
        activate_script = "venv\\Scripts\\activate"
        pip_command = "venv\\Scripts\\pip"
    else:
        activate_script = "source venv/bin/activate"
        pip_command = "venv/bin/pip"
    
    # Upgrade pip
    if not run_command(f"{pip_command} install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{pip_command} install -r requirements.txt", "Installing Python dependencies"):
        return False
    
    return True

def setup_environment_file():
    """Create .env file from template"""
    print("\nSetting up environment file...")
    
    if not os.path.exists('.env'):
        if os.path.exists('.env.template'):
            shutil.copy('.env.template', '.env')
            print("✓ Created .env file from template")
            print("⚠ Please edit .env file and add your API keys")
        else:
            print("✗ .env.template not found")
            return False
    else:
        print("✓ .env file already exists")
    
    return True

def download_nltk_data():
    """Download required NLTK data"""
    print("\nDownloading NLTK data...")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✓ NLTK data downloaded")
        return True
    except Exception as e:
        print(f"✗ Failed to download NLTK data: {e}")
        return False

def test_imports():
    """Test if all major dependencies can be imported"""
    print("\nTesting imports...")
    
    test_imports = [
        'fastapi',
        'pandas',
        'numpy',
        'sklearn',
        'torch',
        'transformers',
        'yfinance',
        'praw',
        'tweepy',
        'textblob'
    ]
    
    failed_imports = []
    
    for module in test_imports:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n⚠ Failed to import: {', '.join(failed_imports)}")
        return False
    
    print("✓ All imports successful")
    return True

def create_launch_scripts():
    """Create launch scripts for different platforms"""
    print("\nCreating launch scripts...")
    
    # Windows batch file
    windows_script = """@echo off
echo Starting Financial Webscraper API...
cd /d "%~dp0"
call venv\\Scripts\\activate
python api/main.py
pause
"""
    
    with open('start_api.bat', 'w') as f:
        f.write(windows_script)
    
    # Unix shell script
    unix_script = """#!/bin/bash
echo "Starting Financial Webscraper API..."
cd "$(dirname "$0")"
source venv/bin/activate
python api/main.py
"""
    
    with open('start_api.sh', 'w') as f:
        f.write(unix_script)
    
    # Make shell script executable on Unix systems
    if sys.platform != "win32":
        os.chmod('start_api.sh', 0o755)
    
    print("✓ Launch scripts created")
    return True

def print_final_instructions():
    """Print final setup instructions"""
    print("\n" + "="*50)
    print("Setup Complete!")
    print("="*50)
    
    print("\nNext steps:")
    print("1. Edit the .env file and add your API keys:")
    print("   - Reddit API credentials")
    print("   - Twitter API credentials") 
    print("   - Alpha Vantage API key")
    print("   - Finnhub API key")
    print("   - News API key")
    
    print("\n2. Train the ML models (optional):")
    if sys.platform == "win32":
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    print("   python training/train_models.py")
    
    print("\n3. Start the API server:")
    if sys.platform == "win32":
        print("   start_api.bat")
    else:
        print("   ./start_api.sh")
    print("   OR")
    if sys.platform == "win32":
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    print("   python api/main.py")
    
    print("\n4. Access the API:")
    print("   - API endpoint: http://localhost:8000")
    print("   - Documentation: http://localhost:8000/docs")
    print("   - Health check: http://localhost:8000/health")
    
    print("\nFor more information, see the README.md file.")
    print("\n" + "="*50)

def main():
    """Main setup function"""
    try:
        success = (
            setup_environment() and
            setup_environment_file() and
            download_nltk_data() and
            test_imports() and
            create_launch_scripts()
        )
        
        if success:
            print_final_instructions()
        else:
            print("\n✗ Setup failed. Please check the error messages above.")
            return 1
            
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error during setup: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())