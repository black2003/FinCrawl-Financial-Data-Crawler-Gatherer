"""
Utility functions for the financial webscraper
"""

import logging
import time
import random
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd

def setup_logging(config):
    """Set up logging configuration"""
    os.makedirs('logs', exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, config.LOGGING_CONFIG['level']),
        format=config.LOGGING_CONFIG['format'],
        handlers=[
            logging.FileHandler(config.LOGGING_CONFIG['file']),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def create_session(config) -> requests.Session:
    """Create a robust requests session with retry strategy"""
    session = requests.Session()
    
    # Set up retry strategy
    retry_strategy = Retry(
        total=config.MAX_RETRIES,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Set headers
    session.headers.update({
        'User-Agent': config.USER_AGENT
    })
    
    return session

def rate_limit(rate_per_second: float):
    """Rate limiting decorator"""
    def decorator(func):
        last_called = [0.0]
        
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_called[0]
            left_to_wait = 1.0 / rate_per_second - elapsed
            if left_to_wait > 0:
                time.sleep(left_to_wait)
            ret = func(*args, **kwargs)
            last_called[0] = time.time()
            return ret
        return wrapper
    return decorator

def safe_request(session: requests.Session, url: str, **kwargs) -> Optional[requests.Response]:
    """Make a safe HTTP request with error handling"""
    try:
        response = session.get(url, **kwargs)
        response.raise_for_status()
        return response
    except requests.exceptions.RequestException as e:
        logging.error(f"Request failed for {url}: {e}")
        return None

def clean_text(text: str) -> str:
    """Clean and normalize text data"""
    if not text:
        return ""
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep basic punctuation
    import re
    text = re.sub(r'[^\w\s\.\,\!\?\-\$\%]', '', text)
    
    return text.strip()

def standardize_symbol(symbol: str) -> str:
    """Standardize stock symbol format"""
    return symbol.upper().strip()

def validate_data(data: Dict, required_fields: List[str]) -> bool:
    """Validate that data contains required fields"""
    return all(field in data and data[field] is not None for field in required_fields)

def save_json(data: Any, filepath: str, pretty: bool = True) -> bool:
    """Save data to JSON file"""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if pretty:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            else:
                json.dump(data, f, ensure_ascii=False, default=str)
        
        return True
    except Exception as e:
        logging.error(f"Failed to save JSON to {filepath}: {e}")
        return False

def load_json(filepath: str) -> Optional[Any]:
    """Load data from JSON file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Failed to load JSON from {filepath}: {e}")
        return None

def get_date_range(days_back: int) -> tuple:
    """Get date range for data collection"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    return start_date, end_date

def format_currency(amount: float, currency: str = 'USD') -> str:
    """Format currency values"""
    if currency == 'USD':
        return f"${amount:,.2f}"
    return f"{amount:,.2f} {currency}"

def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """Calculate percentage change between two values"""
    if old_value == 0:
        return 0
    return ((new_value - old_value) / old_value) * 100

def chunks(lst: List, n: int):
    """Yield successive n-sized chunks from lst"""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def merge_data_sources(sources: List[Dict], key_field: str = 'symbol') -> Dict:
    """Merge data from multiple sources based on a key field"""
    merged = {}
    
    for source in sources:
        for item in source.get('data', []):
            key = item.get(key_field)
            if key:
                if key not in merged:
                    merged[key] = {}
                merged[key].update(item)
    
    return merged

def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate basic technical indicators"""
    if 'close' not in df.columns:
        return df
    
    # Simple Moving Averages
    df['sma_20'] = df['close'].rolling(window=20).mean()
    df['sma_50'] = df['close'].rolling(window=50).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    rolling_mean = df['close'].rolling(window=20).mean()
    rolling_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = rolling_mean + (rolling_std * 2)
    df['bb_lower'] = rolling_mean - (rolling_std * 2)
    
    return df

class DataValidator:
    """Class for validating scraped data"""
    
    @staticmethod
    def validate_stock_data(data: Dict) -> bool:
        """Validate stock price data"""
        required_fields = ['symbol', 'price', 'timestamp']
        return validate_data(data, required_fields)
    
    @staticmethod
    def validate_news_data(data: Dict) -> bool:
        """Validate news article data"""
        required_fields = ['title', 'content', 'timestamp', 'source']
        return validate_data(data, required_fields)
    
    @staticmethod
    def validate_social_data(data: Dict) -> bool:
        """Validate social media data"""
        required_fields = ['content', 'timestamp', 'platform']
        return validate_data(data, required_fields)

class FileManager:
    """Class for managing file operations"""
    
    def __init__(self, base_path: str):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
    
    def get_file_path(self, category: str, filename: str) -> str:
        """Get full file path for a category and filename"""
        category_path = os.path.join(self.base_path, category)
        os.makedirs(category_path, exist_ok=True)
        return os.path.join(category_path, filename)
    
    def cleanup_old_files(self, max_age_days: int):
        """Clean up files older than max_age_days"""
        cutoff_date = datetime.now() - timedelta(days=max_age_days)
        
        for root, dirs, files in os.walk(self.base_path):
            for file in files:
                file_path = os.path.join(root, file)
                if os.path.getmtime(file_path) < cutoff_date.timestamp():
                    try:
                        os.remove(file_path)
                        logging.info(f"Removed old file: {file_path}")
                    except Exception as e:
                        logging.error(f"Failed to remove file {file_path}: {e}")