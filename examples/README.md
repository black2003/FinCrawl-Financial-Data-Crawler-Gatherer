# Financial Data Webscraper - Configuration Examples

This directory contains example configuration files and usage patterns for the Financial Data Webscraper.

## Configuration Examples

### Basic Configuration (.env)

```env
# Reddit API (Required for social media scraping)
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=FinancialScraper/1.0

# Twitter API (Optional - for Twitter sentiment)
TWITTER_BEARER_TOKEN=your_twitter_bearer_token

# Financial APIs
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key  # Free tier: 5 calls/minute
FINNHUB_API_KEY=your_finnhub_key              # Free tier: 60 calls/minute

# News API (Optional - for news scraping)
NEWS_API_KEY=your_news_api_key                # Free tier: 1000 requests/day

# Application Settings
DEBUG=false
LOG_LEVEL=INFO
HOST=localhost
PORT=8000
```

### Advanced Configuration (config/config.py)

You can modify the main configuration file to customize:

```python
# Default stocks to track
DEFAULT_SYMBOLS = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]

# Custom financial data sources
FINANCIAL_SOURCES = {
    "yahoo_finance": {
        "enabled": True,
        "rate_limit": 1.0,  # seconds between requests
        "timeout": 30
    },
    "alpha_vantage": {
        "enabled": True,
        "rate_limit": 12.0,  # 5 requests per minute
        "timeout": 30
    }
}

# Social media configuration
SOCIAL_MEDIA_SOURCES = {
    "reddit": {
        "enabled": True,
        "subreddits": ["stocks", "investing", "SecurityAnalysis", "ValueInvesting"],
        "post_limit": 100,
        "rate_limit": 2.0
    }
}

# Model configuration
MODEL_CONFIG = {
    "sentiment_model": "ProsusAI/finbert",
    "price_prediction": {
        "lstm_units": 50,
        "sequence_length": 60,
        "epochs": 50
    }
}
```

## Usage Examples

### 1. Quick Start

```python
from examples.usage_examples import FinancialScraperClient

# Create client
client = FinancialScraperClient()

# Basic scraping
result = client.scrape_data(["AAPL", "GOOGL"])
print(f"Task ID: {result['task_id']}")
```

### 2. Custom Scraping Parameters

```python
# Advanced scraping with custom settings
result = client.scrape_data(
    symbols=["TSLA", "NVDA", "AMD"],
    include_social=True,      # Include Reddit/Twitter sentiment
    include_news=True,        # Include financial news
    include_predictions=True, # Include ML predictions
    period="2y"              # 2 years of historical data
)
```

### 3. Scheduled Scraping

```python
# Set up automatic scraping every 30 minutes
schedule_result = client.schedule_scraping(
    symbols=["SPY", "QQQ", "DIA"],
    interval_minutes=30
)

print(f"Schedule ID: {schedule_result['schedule_id']}")
```

### 4. Data Analysis

```python
# Get latest data and analyze
data_files = client.get_data_files()
latest_file = sorted(data_files)[-1]
data = client.get_file_content(latest_file)

# Extract insights
market_overview = data['market_overview']
sentiment = data['sentiment_analysis']
predictions = data['ml_predictions']
```

## API Endpoint Examples

### Scrape Data
```bash
curl -X POST "http://localhost:8000/scrape" \
     -H "Content-Type: application/json" \
     -d '{
       "symbols": ["AAPL", "GOOGL", "MSFT"],
       "include_social": true,
       "include_news": true,
       "include_predictions": true,
       "period": "1y"
     }'
```

### Schedule Scraping
```bash
curl -X POST "http://localhost:8000/schedule" \
     -H "Content-Type: application/json" \
     -d '{
       "symbols": ["AAPL", "GOOGL"],
       "interval_minutes": 60,
       "include_social": true,
       "include_news": true
     }'
```

### Get Status
```bash
curl -X GET "http://localhost:8000/status"
```

### List Data Files
```bash
curl -X GET "http://localhost:8000/data/files"
```

### Get Specific File
```bash
curl -X GET "http://localhost:8000/data/file/comprehensive_report_20240101_120000.json"
```

## Common Configuration Patterns

### 1. Development Setup
- Enable debug mode
- Use smaller datasets
- Shorter training periods
- More frequent logging

```python
DEBUG = True
LOG_LEVEL = "DEBUG"
MODEL_CONFIG = {
    "price_prediction": {
        "epochs": 10  # Faster training for development
    }
}
```

### 2. Production Setup
- Disable debug mode
- Optimize for performance
- Enable all data sources
- Longer training periods

```python
DEBUG = False
LOG_LEVEL = "INFO"
ENABLE_ALL_SOURCES = True
MODEL_CONFIG = {
    "price_prediction": {
        "epochs": 100  # Better accuracy for production
    }
}
```

### 3. High-Frequency Trading Setup
- Minimize delays
- Focus on real-time data
- Shorter prediction windows

```python
SCRAPING_INTERVAL = 60  # 1 minute
PREDICTION_HORIZON = 1  # 1 day ahead
ENABLE_REAL_TIME = True
```

### 4. Research Setup
- Maximum data collection
- All available sources
- Detailed analysis

```python
INCLUDE_ALL_SOURCES = True
HISTORICAL_PERIOD = "10y"  # Maximum historical data
DETAILED_ANALYSIS = True
SAVE_RAW_DATA = True
```

## Troubleshooting Configuration

### Common Issues

1. **API Rate Limiting**
   ```python
   # Increase delays between requests
   FINANCIAL_SOURCES["yahoo_finance"]["rate_limit"] = 2.0
   ```

2. **Memory Issues**
   ```python
   # Reduce batch sizes
   BATCH_SIZE = 10
   MAX_SYMBOLS_PER_REQUEST = 5
   ```

3. **Training Time Too Long**
   ```python
   # Reduce model complexity
   MODEL_CONFIG["price_prediction"]["epochs"] = 20
   MODEL_CONFIG["price_prediction"]["lstm_units"] = 25
   ```

4. **Missing API Keys**
   - Check .env file exists and is properly formatted
   - Verify API keys are valid and active
   - Some features will be disabled without optional API keys

### Performance Optimization

1. **Enable GPU for Model Training**
   ```python
   ENABLE_GPU = True
   DEVICE = "cuda"  # or "mps" for Apple Silicon
   ```

2. **Optimize Data Sources**
   ```python
   # Disable slow or unreliable sources
   SOCIAL_MEDIA_SOURCES["twitter"]["enabled"] = False
   
   # Adjust rate limits based on your API tier
   FINANCIAL_SOURCES["alpha_vantage"]["rate_limit"] = 6.0  # Premium tier
   ```

3. **Memory Management**
   ```python
   # Clear cache regularly
   CLEAR_CACHE_INTERVAL = 3600  # 1 hour
   MAX_CACHE_SIZE = 1000  # MB
   ```

## Getting API Keys

### Reddit API
1. Go to https://www.reddit.com/prefs/apps
2. Click "Create App"
3. Choose "script"
4. Use the client ID and secret in your .env file

### Twitter API
1. Go to https://developer.twitter.com
2. Apply for a developer account
3. Create a new app
4. Generate bearer token

### Alpha Vantage
1. Go to https://www.alphavantage.co/support/#api-key
2. Enter your email
3. Get free API key (5 requests/minute)

### Finnhub
1. Go to https://finnhub.io
2. Sign up for free account
3. Get API key (60 requests/minute)

### News API
1. Go to https://newsapi.org
2. Register for free account
3. Get API key (1000 requests/day)

Note: All APIs have free tiers with rate limits. Consider upgrading for production use.