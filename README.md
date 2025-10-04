# Financial Data Webscraper

A comprehensive financial data webscraper that collects data from multiple sources including financial APIs, social media, and news websites. The system includes machine learning models for sentiment analysis, price prediction, and trend analysis, all compiled into structured JSON outputs.

## Features

### Data Sources
- **Financial Data**: Yahoo Finance, Alpha Vantage, Finnhub
- **Social Media**: Reddit, Twitter/X, StockTwits
- **News**: Financial news websites, RSS feeds, NewsAPI
- **Company Announcements**: SEC filings (basic implementation)

### Machine Learning Models
- **Sentiment Analysis**: FinBERT-based financial sentiment analysis
- **Price Prediction**: LSTM neural networks for stock price forecasting
- **Trend Analysis**: Ensemble models (Random Forest + XGBoost) for trend direction

### Key Features
- FastAPI-based REST API
- Real-time data scraping and processing
- Automated data cleaning and validation
- Technical indicator calculations
- Scheduled scraping capabilities
- Comprehensive JSON report generation
- Risk assessment and recommendations

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Internet connection for API access

### Quick Setup

1. **Clone or download the project**
   ```bash
   cd financial_webscraper
   ```

2. **Run the setup script**
   ```bash
   python setup.py
   ```

3. **Configure API keys**
   - Edit the `.env` file created during setup
   - Add your API credentials (see Configuration section)

4. **(Optional) Train ML models**
   ```bash
   # Activate virtual environment
   source venv/bin/activate  # Linux/Mac
   # OR
   venv\Scripts\activate     # Windows
   
   # Train models
   python training/train_models.py
   ```

5. **Start the API**
   ```bash
   ./start_api.sh           # Linux/Mac
   # OR
   start_api.bat            # Windows
   ```

### Manual Installation

If the setup script doesn't work, you can install manually:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir -p logs data/raw data/processed data/output saved_models

# Copy environment template
cp .env.template .env

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('vader_lexicon'); nltk.download('stopwords')"
```

## Configuration

### API Keys Required

Edit the `.env` file and add your API keys:

```env
# Reddit API (https://www.reddit.com/prefs/apps)
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=FinancialScraper/1.0

# Twitter API (https://developer.twitter.com)
TWITTER_BEARER_TOKEN=your_twitter_bearer_token

# Alpha Vantage API (https://www.alphavantage.co/support/#api-key)
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key

# Finnhub API (https://finnhub.io)
FINNHUB_API_KEY=your_finnhub_key

# News API (https://newsapi.org)
NEWS_API_KEY=your_news_api_key
```

### Configuration Options

The main configuration is in `config/config.py`. You can modify:

- Default stock symbols to track
- Data source settings and rate limits
- Model parameters
- Output formats
- Scraping intervals

## Usage

### Starting the API

```bash
# Method 1: Use launch scripts
./start_api.sh           # Linux/Mac
start_api.bat            # Windows

# Method 2: Direct Python execution
source venv/bin/activate  # Activate environment
python api/main.py
```

The API will be available at:
- **Main endpoint**: http://localhost:8000
- **Interactive docs**: http://localhost:8000/docs
- **Health check**: http://localhost:8000/health

### API Endpoints

#### Scrape Data
```bash
POST /scrape
```

Request body:
```json
{
    "symbols": ["AAPL", "GOOGL", "MSFT"],
    "include_social": true,
    "include_news": true,
    "include_predictions": true,
    "period": "1y"
}
```

#### Schedule Periodic Scraping
```bash
POST /schedule
```

Request body:
```json
{
    "symbols": ["AAPL", "GOOGL"],
    "interval_minutes": 60,
    "include_social": true,
    "include_news": true,
    "include_predictions": true
}
```

#### Get Data Files
```bash
GET /data/files              # List all generated files
GET /data/file/{filename}    # Get specific file content
```

#### Get Status
```bash
GET /status                  # Current scraping status
GET /health                  # Health check
GET /config                  # Current configuration
```

### Command Line Tools

#### Train Models
```bash
# Train all models
python training/train_models.py

# Train specific models
python training/train_models.py --models price trend

# Train for specific symbols
python training/train_models.py --symbols AAPL GOOGL MSFT

# Use different time period
python training/train_models.py --period 5y
```

#### Evaluate Models
```bash
# Evaluate all models
python training/evaluate_models.py

# Evaluate specific models
python training/evaluate_models.py --models sentiment price
```

## Output Structure

The system generates comprehensive JSON reports with the following structure:

### Full Financial Report
```json
{
    "report_metadata": {
        "generated_at": "2024-01-01T12:00:00",
        "report_type": "comprehensive_financial_analysis",
        "data_sources": ["yahoo_finance", "reddit", "newsapi"]
    },
    "market_overview": {
        "total_stocks_analyzed": 10,
        "average_change_percent": 2.5,
        "market_sentiment": "positive"
    },
    "individual_stocks": {
        "AAPL": {
            "current_price": 150.00,
            "change": 2.5,
            "predictions": {...}
        }
    },
    "sentiment_analysis": {
        "overall_sentiment_distribution": {
            "positive": 45.2,
            "negative": 23.1,
            "neutral": 31.7
        }
    },
    "ml_predictions": {...},
    "risk_assessment": {...},
    "summary": {...}
}
```

### Stock-Specific Reports
Individual reports for each stock symbol containing:
- Current market data
- Historical performance
- Technical indicators
- Sentiment analysis
- News analysis
- ML predictions
- Risk metrics

### Sentiment Reports
Focused sentiment analysis reports with:
- Overall market sentiment
- Sentiment by symbol
- Sentiment trends over time
- Platform-specific sentiment
- Sentiment drivers

## Project Structure

```
financial_webscraper/
├── api/                    # FastAPI application
│   └── main.py            # Main API server
├── config/                # Configuration files
│   └── config.py          # Main configuration
├── scrapers/              # Data scrapers
│   ├── financial_scrapers.py
│   ├── social_scrapers.py
│   └── news_scrapers.py
├── models/                # ML models
│   └── ml_models.py       # Model implementations
├── training/              # Model training scripts
│   ├── train_models.py    # Training script
│   └── evaluate_models.py # Evaluation script
├── utils/                 # Utility modules
│   ├── helpers.py         # Helper functions
│   ├── data_processing.py # Data processing
│   └── json_compiler.py   # JSON compilation
├── data/                  # Data storage
│   ├── raw/              # Raw scraped data
│   ├── processed/        # Processed data
│   └── output/           # Final JSON reports
├── saved_models/          # Trained ML models
├── logs/                  # Log files
├── requirements.txt       # Python dependencies
├── setup.py              # Setup script
├── .env.template         # Environment template
└── README.md             # This file
```

## Machine Learning Models

### Sentiment Analysis
- **Model**: FinBERT (Financial BERT)
- **Purpose**: Analyze sentiment of social media posts and news articles
- **Output**: Positive/Negative/Neutral classification with confidence scores

### Price Prediction
- **Model**: LSTM Neural Networks
- **Features**: OHLCV data, technical indicators
- **Purpose**: Predict next-day stock prices
- **Training**: Uses historical price data

### Trend Analysis
- **Model**: Ensemble (Random Forest + XGBoost)
- **Features**: Technical indicators, price ratios, volatility metrics
- **Purpose**: Predict trend direction (up/down)
- **Output**: Trend direction with confidence scores

## Rate Limiting and Compliance

The system implements rate limiting for all API calls to ensure compliance with service terms:

- **Yahoo Finance**: 1 request/second
- **Alpha Vantage**: 5 requests/minute (free tier)
- **Reddit API**: Follows PRAW rate limiting
- **Twitter API**: Follows tweepy rate limiting
- **News sources**: 1-2 second delays between requests

## Error Handling

- Comprehensive error logging to `logs/` directory
- Graceful handling of API failures
- Data validation and cleaning
- Retry mechanisms for network failures
- Detailed error reporting in API responses

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure virtual environment is activated
   - Run `pip install -r requirements.txt` again

2. **API Key Errors**
   - Check `.env` file configuration
   - Verify API keys are valid and have proper permissions

3. **Rate Limiting Issues**
   - API calls are automatically rate-limited
   - Some services may require paid plans for higher limits

4. **Model Training Failures**
   - Ensure sufficient historical data is available
   - Check available memory and disk space
   - Some models require GPU for optimal performance

### Getting Help

1. Check the logs in the `logs/` directory
2. Verify your `.env` configuration
3. Test individual components:
   ```bash
   python -c "from scrapers.financial_scrapers import YahooFinanceScraper; print('OK')"
   ```

## License

This project is for educational and research purposes. Please ensure compliance with the terms of service of all data providers and APIs used.

## Disclaimer

This software is for informational purposes only and should not be used as the sole basis for investment decisions. Always consult with financial professionals before making investment decisions.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Changelog

### Version 0.1.0a
- Initial release
- Complete financial data scraping system
- ML model integration
- FastAPI REST API
- Comprehensive JSON reporting
- Automated setup and deployment
