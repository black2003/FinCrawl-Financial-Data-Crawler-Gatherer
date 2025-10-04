"""
Data processing pipeline for cleaning, validating, and standardizing scraped financial data
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import re
import json
from textblob import TextBlob
import yfinance as yf

from ..utils.helpers import clean_text, validate_data, DataValidator, calculate_technical_indicators
from ..config.config import Config

class DataProcessor:
    """Main data processing class"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.validator = DataValidator()
    
    def process_financial_data(self, raw_data: Dict) -> Dict:
        """Process and clean financial data"""
        try:
            processed_data = {
                'data': [],
                'errors': [],
                'metadata': raw_data.get('metadata', {}),
                'processing_timestamp': datetime.now().isoformat()
            }
            
            for item in raw_data.get('data', []):
                try:
                    if self.validator.validate_stock_data(item):
                        cleaned_item = self._clean_financial_item(item)
                        if cleaned_item:
                            processed_data['data'].append(cleaned_item)
                    else:
                        processed_data['errors'].append(f"Invalid financial data: {item.get('symbol', 'unknown')}")
                        
                except Exception as e:
                    self.logger.error(f"Error processing financial item: {e}")
                    processed_data['errors'].append(f"Processing error: {str(e)}")
            
            # Add technical indicators and analysis
            processed_data = self._add_technical_analysis(processed_data)
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error in process_financial_data: {e}")
            return {'data': [], 'errors': [str(e)], 'processing_timestamp': datetime.now().isoformat()}
    
    def process_social_data(self, raw_data: Dict) -> Dict:
        """Process and clean social media data"""
        try:
            processed_data = {
                'data': [],
                'errors': [],
                'metadata': raw_data.get('metadata', {}),
                'processing_timestamp': datetime.now().isoformat()
            }
            
            for item in raw_data.get('data', []):
                try:
                    if self.validator.validate_social_data(item):
                        cleaned_item = self._clean_social_item(item)
                        if cleaned_item:
                            processed_data['data'].append(cleaned_item)
                    else:
                        processed_data['errors'].append(f"Invalid social data from {item.get('platform', 'unknown')}")
                        
                except Exception as e:
                    self.logger.error(f"Error processing social item: {e}")
                    processed_data['errors'].append(f"Processing error: {str(e)}")
            
            # Add sentiment analysis
            processed_data = self._add_sentiment_analysis(processed_data)
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error in process_social_data: {e}")
            return {'data': [], 'errors': [str(e)], 'processing_timestamp': datetime.now().isoformat()}
    
    def process_news_data(self, raw_data: Dict) -> Dict:
        """Process and clean news data"""
        try:
            processed_data = {
                'data': [],
                'errors': [],
                'metadata': raw_data.get('metadata', {}),
                'processing_timestamp': datetime.now().isoformat()
            }
            
            for item in raw_data.get('data', []):
                try:
                    if self.validator.validate_news_data(item):
                        cleaned_item = self._clean_news_item(item)
                        if cleaned_item:
                            processed_data['data'].append(cleaned_item)
                    else:
                        processed_data['errors'].append(f"Invalid news data from {item.get('source', 'unknown')}")
                        
                except Exception as e:
                    self.logger.error(f"Error processing news item: {e}")
                    processed_data['errors'].append(f"Processing error: {str(e)}")
            
            # Add sentiment analysis and keyword extraction
            processed_data = self._add_news_analysis(processed_data)
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Error in process_news_data: {e}")
            return {'data': [], 'errors': [str(e)], 'processing_timestamp': datetime.now().isoformat()}
    
    def _clean_financial_item(self, item: Dict) -> Optional[Dict]:
        """Clean and standardize a financial data item"""
        try:
            cleaned = {
                'symbol': item.get('symbol', '').upper().strip(),
                'timestamp': item.get('timestamp'),
                'source': item.get('source', 'unknown')
            }
            
            # Clean numerical values
            for key in ['current_price', 'open', 'high', 'low', 'previous_close']:
                value = item.get(key)
                if value is not None:
                    cleaned[key] = float(value) if value != '' else None
            
            # Clean integer values
            for key in ['volume', 'market_cap']:
                value = item.get(key)
                if value is not None:
                    cleaned[key] = int(float(value)) if value != '' else None
            
            # Clean percentage values
            for key in ['change_percent', 'dividend_yield']:
                value = item.get(key)
                if value is not None:
                    if isinstance(value, str):
                        value = value.replace('%', '').strip()
                    cleaned[key] = float(value) if value != '' else None
            
            # Clean string values
            for key in ['company_name', 'sector', 'industry']:
                value = item.get(key)
                if value:
                    cleaned[key] = clean_text(str(value))
            
            # Process historical data if present
            if 'historical_data' in item and item['historical_data']:
                cleaned['historical_data'] = self._clean_historical_data(item['historical_data'])
            
            # Calculate additional metrics
            if cleaned.get('current_price') and cleaned.get('previous_close'):
                try:
                    change = cleaned['current_price'] - cleaned['previous_close']
                    change_percent = (change / cleaned['previous_close']) * 100
                    cleaned['change'] = round(change, 2)
                    cleaned['calculated_change_percent'] = round(change_percent, 2)
                except:
                    pass
            
            return cleaned
            
        except Exception as e:
            self.logger.error(f"Error cleaning financial item: {e}")
            return None
    
    def _clean_social_item(self, item: Dict) -> Optional[Dict]:
        """Clean and standardize a social media data item"""
        try:
            cleaned = {
                'platform': item.get('platform', 'unknown'),
                'timestamp': item.get('timestamp'),
                'source': item.get('source', 'unknown')
            }
            
            # Clean text content
            content_fields = ['title', 'content', 'text', 'body']
            for field in content_fields:
                if field in item and item[field]:
                    cleaned[field] = clean_text(str(item[field]))
            
            # Extract and clean mentioned symbols
            mentioned_symbols = item.get('mentioned_symbols', [])
            if mentioned_symbols:
                cleaned['mentioned_symbols'] = [symbol.upper().strip() for symbol in mentioned_symbols]
            else:
                # Try to extract symbols from text
                text_content = ' '.join([cleaned.get(field, '') for field in content_fields])
                cleaned['mentioned_symbols'] = self._extract_symbols_from_text(text_content)
            
            # Clean numerical metrics
            for key in ['score', 'upvote_ratio', 'like_count', 'retweet_count', 'reply_count']:
                value = item.get(key)
                if value is not None:
                    cleaned[key] = int(value) if value != '' else 0
            
            # Clean other fields
            for key in ['id', 'author', 'username', 'subreddit', 'url']:
                if key in item and item[key]:
                    cleaned[key] = str(item[key]).strip()
            
            # Process comments if present
            if 'comments' in item and item['comments']:
                cleaned['comments'] = self._clean_comments(item['comments'])
            
            return cleaned
            
        except Exception as e:
            self.logger.error(f"Error cleaning social item: {e}")
            return None
    
    def _clean_news_item(self, item: Dict) -> Optional[Dict]:
        """Clean and standardize a news data item"""
        try:
            cleaned = {
                'platform': item.get('platform', 'news'),
                'timestamp': item.get('timestamp'),
                'source': item.get('source', 'unknown')
            }
            
            # Clean text fields
            for key in ['title', 'content', 'description', 'summary', 'text']:
                if key in item and item[key]:
                    cleaned[key] = clean_text(str(item[key]))
            
            # Clean other fields
            for key in ['url', 'author', 'published_at', 'publish_date']:
                if key in item and item[key]:
                    cleaned[key] = str(item[key]).strip()
            
            # Extract and clean mentioned symbols
            mentioned_symbols = item.get('mentioned_symbols', [])
            if mentioned_symbols:
                cleaned['mentioned_symbols'] = [symbol.upper().strip() for symbol in mentioned_symbols]
            else:
                # Try to extract symbols from text
                all_text = ' '.join([cleaned.get(key, '') for key in ['title', 'content', 'description', 'summary', 'text']])
                cleaned['mentioned_symbols'] = self._extract_symbols_from_text(all_text)
            
            # Extract keywords
            cleaned['keywords'] = self._extract_keywords(cleaned.get('title', '') + ' ' + cleaned.get('content', ''))
            
            return cleaned
            
        except Exception as e:
            self.logger.error(f"Error cleaning news item: {e}")
            return None
    
    def _clean_historical_data(self, historical_data: List[Dict]) -> List[Dict]:
        """Clean historical price data"""
        cleaned_data = []
        
        for point in historical_data:
            try:
                cleaned_point = {}
                
                # Clean date
                if 'date' in point:
                    cleaned_point['date'] = str(point['date'])
                
                # Clean numerical values
                for key in ['open', 'high', 'low', 'close']:
                    value = point.get(key)
                    if value is not None:
                        cleaned_point[key] = float(value)
                
                # Clean volume
                value = point.get('volume')
                if value is not None:
                    cleaned_point['volume'] = int(float(value))
                
                cleaned_data.append(cleaned_point)
                
            except Exception as e:
                self.logger.error(f"Error cleaning historical data point: {e}")
                continue
        
        return cleaned_data
    
    def _clean_comments(self, comments: List[Dict]) -> List[Dict]:
        """Clean social media comments"""
        cleaned_comments = []
        
        for comment in comments:
            try:
                cleaned_comment = {}
                
                if 'text' in comment:
                    cleaned_comment['text'] = clean_text(str(comment['text']))
                
                for key in ['score', 'timestamp']:
                    if key in comment:
                        cleaned_comment[key] = comment[key]
                
                cleaned_comments.append(cleaned_comment)
                
            except Exception as e:
                self.logger.error(f"Error cleaning comment: {e}")
                continue
        
        return cleaned_comments
    
    def _extract_symbols_from_text(self, text: str) -> List[str]:
        """Extract stock symbols from text"""
        if not text:
            return []
        
        # Look for patterns like $AAPL or AAPL
        symbol_pattern = r'\$?([A-Z]{1,5})\b'
        matches = re.findall(symbol_pattern, text.upper())
        
        # Filter out common words that might match the pattern
        common_words = {'THE', 'AND', 'FOR', 'ARE', 'BUT', 'NOT', 'YOU', 'ALL', 'CAN', 'HER', 'WAS', 'ONE', 'OUR', 'HAD', 'BY'}
        symbols = [match for match in matches if match not in common_words and len(match) >= 2]
        
        return list(set(symbols))  # Remove duplicates
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from text"""
        if not text:
            return []
        
        # Financial keywords to look for
        financial_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'growth', 'dividend',
            'merger', 'acquisition', 'ipo', 'buyback', 'split', 'guidance',
            'outlook', 'forecast', 'beat', 'miss', 'upgrade', 'downgrade',
            'bullish', 'bearish', 'rally', 'crash', 'volatility', 'correction'
        ]
        
        text_lower = text.lower()
        found_keywords = [keyword for keyword in financial_keywords if keyword in text_lower]
        
        return found_keywords
    
    def _add_technical_analysis(self, processed_data: Dict) -> Dict:
        """Add technical analysis to financial data"""
        try:
            for item in processed_data['data']:
                if 'historical_data' in item and item['historical_data']:
                    try:
                        # Convert to DataFrame for analysis
                        df = pd.DataFrame(item['historical_data'])
                        
                        if len(df) > 0 and 'close' in df.columns:
                            df = calculate_technical_indicators(df)
                            
                            # Add latest indicator values to the item
                            latest = df.iloc[-1]
                            item['technical_indicators'] = {
                                'sma_20': float(latest.get('sma_20', 0)) if pd.notna(latest.get('sma_20')) else None,
                                'sma_50': float(latest.get('sma_50', 0)) if pd.notna(latest.get('sma_50')) else None,
                                'rsi': float(latest.get('rsi', 0)) if pd.notna(latest.get('rsi')) else None,
                                'bb_upper': float(latest.get('bb_upper', 0)) if pd.notna(latest.get('bb_upper')) else None,
                                'bb_lower': float(latest.get('bb_lower', 0)) if pd.notna(latest.get('bb_lower')) else None,
                            }
                            
                    except Exception as e:
                        self.logger.error(f"Error adding technical analysis for {item.get('symbol')}: {e}")
                        
        except Exception as e:
            self.logger.error(f"Error in _add_technical_analysis: {e}")
        
        return processed_data
    
    def _add_sentiment_analysis(self, processed_data: Dict) -> Dict:
        """Add sentiment analysis to social media data"""
        try:
            for item in processed_data['data']:
                # Get text content for sentiment analysis
                content_fields = ['title', 'content', 'text', 'body']
                text_content = ' '.join([item.get(field, '') for field in content_fields if item.get(field)])
                
                if text_content:
                    sentiment = self._analyze_sentiment(text_content)
                    item['sentiment'] = sentiment
                    
        except Exception as e:
            self.logger.error(f"Error in _add_sentiment_analysis: {e}")
        
        return processed_data
    
    def _add_news_analysis(self, processed_data: Dict) -> Dict:
        """Add sentiment analysis and other metrics to news data"""
        try:
            for item in processed_data['data']:
                # Get text content
                text_content = ' '.join([item.get(key, '') for key in ['title', 'content', 'description', 'summary', 'text'] if item.get(key)])
                
                if text_content:
                    # Add sentiment analysis
                    sentiment = self._analyze_sentiment(text_content)
                    item['sentiment'] = sentiment
                    
                    # Add readability and other metrics
                    item['word_count'] = len(text_content.split())
                    item['character_count'] = len(text_content)
                    
        except Exception as e:
            self.logger.error(f"Error in _add_news_analysis: {e}")
        
        return processed_data
    
    def _analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment of text using TextBlob"""
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Classify sentiment
            if polarity > 0.1:
                sentiment_label = 'positive'
            elif polarity < -0.1:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            return {
                'polarity': round(polarity, 3),
                'subjectivity': round(subjectivity, 3),
                'label': sentiment_label,
                'confidence': abs(polarity)
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing sentiment: {e}")
            return {
                'polarity': 0.0,
                'subjectivity': 0.0,
                'label': 'neutral',
                'confidence': 0.0
            }

class DataAggregator:
    """Aggregates and merges data from different sources"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.processor = DataProcessor(config)
    
    def aggregate_all_data(self, financial_data: Dict, social_data: Dict, news_data: Dict) -> Dict:
        """Aggregate data from all sources into a unified format"""
        try:
            # Process each data type
            processed_financial = self.processor.process_financial_data(financial_data)
            processed_social = self.processor.process_social_data(social_data)
            processed_news = self.processor.process_news_data(news_data)
            
            # Create unified structure
            aggregated = {
                'financial_data': processed_financial,
                'social_data': processed_social,
                'news_data': processed_news,
                'summary': self._create_summary(processed_financial, processed_social, processed_news),
                'aggregation_timestamp': datetime.now().isoformat()
            }
            
            return aggregated
            
        except Exception as e:
            self.logger.error(f"Error aggregating data: {e}")
            return {
                'financial_data': {'data': [], 'errors': [str(e)]},
                'social_data': {'data': [], 'errors': [str(e)]},
                'news_data': {'data': [], 'errors': [str(e)]},
                'aggregation_timestamp': datetime.now().isoformat()
            }
    
    def _create_summary(self, financial_data: Dict, social_data: Dict, news_data: Dict) -> Dict:
        """Create a summary of all aggregated data"""
        try:
            summary = {
                'total_financial_records': len(financial_data.get('data', [])),
                'total_social_records': len(social_data.get('data', [])),
                'total_news_records': len(news_data.get('data', [])),
                'total_errors': len(financial_data.get('errors', [])) + len(social_data.get('errors', [])) + len(news_data.get('errors', [])),
                'symbols_covered': set(),
                'sentiment_overview': {
                    'positive': 0,
                    'negative': 0,
                    'neutral': 0
                },
                'data_sources': set()
            }
            
            # Collect symbols and sentiment data
            for data_source in [financial_data, social_data, news_data]:
                for item in data_source.get('data', []):
                    # Collect symbols
                    if 'symbol' in item:
                        summary['symbols_covered'].add(item['symbol'])
                    if 'mentioned_symbols' in item:
                        summary['symbols_covered'].update(item['mentioned_symbols'])
                    
                    # Collect sentiment
                    if 'sentiment' in item and 'label' in item['sentiment']:
                        label = item['sentiment']['label']
                        summary['sentiment_overview'][label] += 1
                    
                    # Collect sources
                    if 'source' in item:
                        summary['data_sources'].add(item['source'])
            
            # Convert sets to lists for JSON serialization
            summary['symbols_covered'] = list(summary['symbols_covered'])
            summary['data_sources'] = list(summary['data_sources'])
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Error creating summary: {e}")
            return {'error': str(e)}