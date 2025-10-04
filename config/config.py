"""
Configuration file for Financial Data Webscraper
Contains all settings, API keys, and parameters for the scraping system
"""

import os
from typing import Dict, List, Any

class Config:
    """Main configuration class for the financial webscraper"""
    
    # API Keys (set these as environment variables)
    REDDIT_CLIENT_ID = os.getenv('REDDIT_CLIENT_ID', 'your_reddit_client_id')
    REDDIT_CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET', 'your_reddit_client_secret')
    REDDIT_USER_AGENT = os.getenv('REDDIT_USER_AGENT', 'FinancialScraper/1.0')
    
    TWITTER_BEARER_TOKEN = os.getenv('TWITTER_BEARER_TOKEN', 'your_twitter_bearer_token')
    
    ALPHA_VANTAGE_API_KEY = os.getenv('ALPHA_VANTAGE_API_KEY', 'your_alpha_vantage_key')
    FINNHUB_API_KEY = os.getenv('FINNHUB_API_KEY', 'your_finnhub_key')
    
    # News API Keys
    NEWS_API_KEY = os.getenv('NEWS_API_KEY', 'your_news_api_key')
    
    # Scraping Settings
    USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    REQUEST_DELAY = 1  # Delay between requests in seconds
    MAX_RETRIES = 3
    TIMEOUT = 30
    
    # Data Sources Configuration
    FINANCIAL_SOURCES = {
        'yahoo_finance': {
            'enabled': True,
            'base_url': 'https://finance.yahoo.com',
            'rate_limit': 1  # requests per second
        },
        'google_finance': {
            'enabled': True,
            'base_url': 'https://www.google.com/finance',
            'rate_limit': 1
        },
        'alpha_vantage': {
            'enabled': True,
            'base_url': 'https://www.alphavantage.co/query',
            'rate_limit': 0.2  # 5 requests per minute for free tier
        },
        'finnhub': {
            'enabled': True,
            'base_url': 'https://finnhub.io/api/v1',
            'rate_limit': 1
        }
    }
    
    SOCIAL_MEDIA_SOURCES = {
        'reddit': {
            'enabled': True,
            'subreddits': ['stocks', 'investing', 'wallstreetbets', 'SecurityAnalysis', 'financialindependence'],
            'post_limit': 100
        },
        'twitter': {
            'enabled': True,
            'keywords': ['$', 'stock', 'trading', 'market', 'finance'],
            'tweet_limit': 200
        }
    }
    
    NEWS_SOURCES = {
        'financial_news_sites': [
            'https://www.marketwatch.com',
            'https://www.bloomberg.com',
            'https://www.reuters.com/business/finance',
            'https://www.cnbc.com/finance/',
            'https://finance.yahoo.com/news/'
        ],
        'rss_feeds': [
            'https://feeds.reuters.com/reuters/businessNews',
            'https://feeds.bloomberg.com/markets/news.rss'
        ]
    }
    
    # Stock symbols to track
    DEFAULT_SYMBOLS = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA', 'SPY', 'QQQ']
    
    # Model Configuration
    MODEL_CONFIG = {
        'sentiment_analysis': {
            'model_type': 'transformers',
            'model_name': 'ProsusAI/finbert',
            'max_length': 512
        },
        'price_prediction': {
            'model_type': 'lstm',
            'sequence_length': 60,
            'features': ['open', 'high', 'low', 'close', 'volume'],
            'prediction_days': 1
        },
        'trend_analysis': {
            'model_type': 'ensemble',
            'models': ['random_forest', 'xgboost', 'svm']
        }
    }
    
    # Data Processing Settings
    DATA_PROCESSING = {
        'max_age_days': 30,  # Maximum age of data to keep
        'batch_size': 1000,
        'parallel_workers': 4
    }
    
    # Output Configuration
    OUTPUT_CONFIG = {
        'json_format': 'pretty',
        'include_metadata': True,
        'compress_output': False,
        'max_file_size_mb': 100
    }
    
    # Database Configuration (if needed)
    DATABASE_CONFIG = {
        'type': 'sqlite',  # Can be changed to postgresql, mysql, etc.
        'path': 'data/financial_data.db'
    }
    
    # Logging Configuration
    LOGGING_CONFIG = {
        'level': 'INFO',
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'file': 'logs/webscraper.log'
    }

# Create environment file template
ENV_TEMPLATE = """
# Financial Webscraper Environment Variables
# Copy this to .env and fill in your actual API keys

# Reddit API
REDDIT_CLIENT_ID=your_reddit_client_id_here
REDDIT_CLIENT_SECRET=your_reddit_client_secret_here
REDDIT_USER_AGENT=FinancialScraper/1.0

# Twitter API
TWITTER_BEARER_TOKEN=your_twitter_bearer_token_here

# Financial Data APIs
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key_here
FINNHUB_API_KEY=your_finnhub_api_key_here

# News APIs
NEWS_API_KEY=your_news_api_key_here
"""