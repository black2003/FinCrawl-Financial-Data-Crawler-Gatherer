"""
Base scraper class for financial data sources
"""

import abc
import logging
import time
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import yfinance as yf
import pandas as pd

from ..utils.helpers import create_session, rate_limit, safe_request, standardize_symbol
from ..config.config import Config

class BaseScraper(abc.ABC):
    """Abstract base class for all scrapers"""
    
    def __init__(self, config: Config):
        self.config = config
        self.session = create_session(config)
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abc.abstractmethod
    def scrape(self, symbols: List[str], **kwargs) -> Dict[str, Any]:
        """Scrape data for given symbols"""
        pass
    
    def _add_metadata(self, data: Dict) -> Dict:
        """Add metadata to scraped data"""
        data['metadata'] = {
            'scraper': self.__class__.__name__,
            'timestamp': datetime.now().isoformat(),
            'source': getattr(self, 'source_name', 'unknown')
        }
        return data

class YahooFinanceScraper(BaseScraper):
    """Scraper for Yahoo Finance data"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'yahoo_finance'
    
    @rate_limit(1.0)  # 1 request per second
    def scrape(self, symbols: List[str], period: str = "1y") -> Dict[str, Any]:
        """
        Scrape stock data from Yahoo Finance
        
        Args:
            symbols: List of stock symbols
            period: Time period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
        """
        results = {
            'data': [],
            'errors': []
        }
        
        for symbol in symbols:
            try:
                symbol = standardize_symbol(symbol)
                self.logger.info(f"Scraping Yahoo Finance data for {symbol}")
                
                # Get stock data using yfinance
                ticker = yf.Ticker(symbol)
                
                # Get historical data
                hist = ticker.history(period=period)
                
                # Get info
                info = ticker.info
                
                # Get current quote
                current_data = ticker.history(period="1d")
                
                if not hist.empty:
                    stock_data = {
                        'symbol': symbol,
                        'current_price': float(current_data['Close'].iloc[-1]) if not current_data.empty else None,
                        'previous_close': info.get('previousClose'),
                        'open': float(current_data['Open'].iloc[-1]) if not current_data.empty else None,
                        'high': float(current_data['High'].iloc[-1]) if not current_data.empty else None,
                        'low': float(current_data['Low'].iloc[-1]) if not current_data.empty else None,
                        'volume': int(current_data['Volume'].iloc[-1]) if not current_data.empty else None,
                        'market_cap': info.get('marketCap'),
                        'pe_ratio': info.get('trailingPE'),
                        'eps': info.get('trailingEps'),
                        'dividend_yield': info.get('dividendYield'),
                        'beta': info.get('beta'),
                        '52_week_high': info.get('fiftyTwoWeekHigh'),
                        '52_week_low': info.get('fiftyTwoWeekLow'),
                        'avg_volume': info.get('averageVolume'),
                        'company_name': info.get('longName'),
                        'sector': info.get('sector'),
                        'industry': info.get('industry'),
                        'historical_data': [],
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    # Add historical data
                    for date, row in hist.iterrows():
                        historical_point = {
                            'date': date.strftime('%Y-%m-%d'),
                            'open': float(row['Open']),
                            'high': float(row['High']),
                            'low': float(row['Low']),
                            'close': float(row['Close']),
                            'volume': int(row['Volume'])
                        }
                        stock_data['historical_data'].append(historical_point)
                    
                    results['data'].append(stock_data)
                    
                else:
                    self.logger.warning(f"No data found for symbol {symbol}")
                    results['errors'].append(f"No data found for {symbol}")
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping {symbol}: {e}")
                results['errors'].append(f"Error scraping {symbol}: {str(e)}")
        
        return self._add_metadata(results)

class AlphaVantageScraper(BaseScraper):
    """Scraper for Alpha Vantage API"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'alpha_vantage'
        self.api_key = config.ALPHA_VANTAGE_API_KEY
        self.base_url = config.FINANCIAL_SOURCES['alpha_vantage']['base_url']
    
    @rate_limit(0.2)  # 5 requests per minute for free tier
    def scrape(self, symbols: List[str], function: str = "TIME_SERIES_DAILY") -> Dict[str, Any]:
        """
        Scrape data from Alpha Vantage API
        
        Args:
            symbols: List of stock symbols
            function: API function (TIME_SERIES_DAILY, GLOBAL_QUOTE, etc.)
        """
        results = {
            'data': [],
            'errors': []
        }
        
        for symbol in symbols:
            try:
                symbol = standardize_symbol(symbol)
                self.logger.info(f"Scraping Alpha Vantage data for {symbol}")
                
                params = {
                    'function': function,
                    'symbol': symbol,
                    'apikey': self.api_key
                }
                
                response = safe_request(self.session, self.base_url, params=params)
                
                if response:
                    data = response.json()
                    
                    if 'Error Message' in data:
                        self.logger.error(f"API error for {symbol}: {data['Error Message']}")
                        results['errors'].append(f"API error for {symbol}: {data['Error Message']}")
                        continue
                    
                    if 'Note' in data:
                        self.logger.warning(f"API limit reached: {data['Note']}")
                        results['errors'].append(f"API limit reached for {symbol}")
                        continue
                    
                    # Process the data based on function type
                    processed_data = self._process_alpha_vantage_data(symbol, data, function)
                    if processed_data:
                        results['data'].append(processed_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping {symbol} from Alpha Vantage: {e}")
                results['errors'].append(f"Error scraping {symbol}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_alpha_vantage_data(self, symbol: str, data: Dict, function: str) -> Optional[Dict]:
        """Process Alpha Vantage API response data"""
        try:
            if function == "GLOBAL_QUOTE":
                quote = data.get("Global Quote", {})
                return {
                    'symbol': symbol,
                    'current_price': float(quote.get("05. price", 0)),
                    'change': float(quote.get("09. change", 0)),
                    'change_percent': quote.get("10. change percent", "0%").replace("%", ""),
                    'previous_close': float(quote.get("08. previous close", 0)),
                    'open': float(quote.get("02. open", 0)),
                    'high': float(quote.get("03. high", 0)),
                    'low': float(quote.get("04. low", 0)),
                    'volume': int(quote.get("06. volume", 0)),
                    'timestamp': datetime.now().isoformat()
                }
            
            elif function == "TIME_SERIES_DAILY":
                time_series = data.get("Time Series (Daily)", {})
                historical_data = []
                
                for date, values in time_series.items():
                    historical_data.append({
                        'date': date,
                        'open': float(values.get("1. open", 0)),
                        'high': float(values.get("2. high", 0)),
                        'low': float(values.get("3. low", 0)),
                        'close': float(values.get("4. close", 0)),
                        'volume': int(values.get("5. volume", 0))
                    })
                
                return {
                    'symbol': symbol,
                    'historical_data': historical_data,
                    'timestamp': datetime.now().isoformat()
                }
            
        except Exception as e:
            self.logger.error(f"Error processing Alpha Vantage data for {symbol}: {e}")
            return None

class FinnhubScraper(BaseScraper):
    """Scraper for Finnhub API"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'finnhub'
        self.api_key = config.FINNHUB_API_KEY
        self.base_url = config.FINANCIAL_SOURCES['finnhub']['base_url']
    
    @rate_limit(1.0)  # 1 request per second
    def scrape(self, symbols: List[str]) -> Dict[str, Any]:
        """Scrape data from Finnhub API"""
        results = {
            'data': [],
            'errors': []
        }
        
        for symbol in symbols:
            try:
                symbol = standardize_symbol(symbol)
                self.logger.info(f"Scraping Finnhub data for {symbol}")
                
                # Get quote data
                quote_data = self._get_quote(symbol)
                
                # Get company profile
                profile_data = self._get_company_profile(symbol)
                
                # Get basic financials
                financials_data = self._get_basic_financials(symbol)
                
                # Combine all data
                combined_data = {
                    'symbol': symbol,
                    'timestamp': datetime.now().isoformat()
                }
                
                if quote_data:
                    combined_data.update(quote_data)
                
                if profile_data:
                    combined_data.update(profile_data)
                
                if financials_data:
                    combined_data.update(financials_data)
                
                results['data'].append(combined_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping {symbol} from Finnhub: {e}")
                results['errors'].append(f"Error scraping {symbol}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _get_quote(self, symbol: str) -> Optional[Dict]:
        """Get quote data from Finnhub"""
        try:
            url = f"{self.base_url}/quote"
            params = {'symbol': symbol, 'token': self.api_key}
            
            response = safe_request(self.session, url, params=params)
            if response:
                data = response.json()
                return {
                    'current_price': data.get('c'),
                    'change': data.get('d'),
                    'change_percent': data.get('dp'),
                    'high': data.get('h'),
                    'low': data.get('l'),
                    'open': data.get('o'),
                    'previous_close': data.get('pc')
                }
        except Exception as e:
            self.logger.error(f"Error getting quote for {symbol}: {e}")
            return None
    
    def _get_company_profile(self, symbol: str) -> Optional[Dict]:
        """Get company profile from Finnhub"""
        try:
            url = f"{self.base_url}/stock/profile2"
            params = {'symbol': symbol, 'token': self.api_key}
            
            response = safe_request(self.session, url, params=params)
            if response:
                data = response.json()
                return {
                    'company_name': data.get('name'),
                    'industry': data.get('finnhubIndustry'),
                    'market_cap': data.get('marketCapitalization'),
                    'country': data.get('country'),
                    'currency': data.get('currency'),
                    'exchange': data.get('exchange'),
                    'website': data.get('weburl')
                }
        except Exception as e:
            self.logger.error(f"Error getting company profile for {symbol}: {e}")
            return None
    
    def _get_basic_financials(self, symbol: str) -> Optional[Dict]:
        """Get basic financials from Finnhub"""
        try:
            url = f"{self.base_url}/stock/metric"
            params = {'symbol': symbol, 'metric': 'all', 'token': self.api_key}
            
            response = safe_request(self.session, url, params=params)
            if response:
                data = response.json()
                metric = data.get('metric', {})
                return {
                    'pe_ratio': metric.get('peBasicExclExtraTTM'),
                    'eps': metric.get('epsBasicExclExtraTTM'),
                    'beta': metric.get('beta'),
                    'dividend_yield': metric.get('dividendYieldIndicatedAnnual'),
                    '52_week_high': metric.get('52WeekHigh'),
                    '52_week_low': metric.get('52WeekLow')
                }
        except Exception as e:
            self.logger.error(f"Error getting financials for {symbol}: {e}")
            return None