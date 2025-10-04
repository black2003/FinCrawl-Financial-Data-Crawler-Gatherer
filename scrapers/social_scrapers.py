"""
Social media scrapers for financial sentiment analysis
"""

import logging
import time
import re
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import praw
import tweepy
import requests
from bs4 import BeautifulSoup

from .financial_scrapers import BaseScraper
from ..utils.helpers import rate_limit, safe_request, clean_text
from ..config.config import Config

class RedditScraper(BaseScraper):
    """Scraper for Reddit financial discussions"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'reddit'
        
        # Initialize Reddit API client
        try:
            self.reddit = praw.Reddit(
                client_id=config.REDDIT_CLIENT_ID,
                client_secret=config.REDDIT_CLIENT_SECRET,
                user_agent=config.REDDIT_USER_AGENT
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize Reddit client: {e}")
            self.reddit = None
    
    def scrape(self, symbols: List[str] = None, subreddits: List[str] = None, limit: int = 100) -> Dict[str, Any]:
        """
        Scrape Reddit posts and comments for financial discussions
        
        Args:
            symbols: List of stock symbols to search for
            subreddits: List of subreddits to scrape
            limit: Number of posts to fetch per subreddit
        """
        if not self.reddit:
            return self._add_metadata({'data': [], 'errors': ['Reddit client not initialized']})
        
        if not subreddits:
            subreddits = self.config.SOCIAL_MEDIA_SOURCES['reddit']['subreddits']
        
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        results = {
            'data': [],
            'errors': []
        }
        
        for subreddit_name in subreddits:
            try:
                self.logger.info(f"Scraping subreddit: r/{subreddit_name}")
                subreddit = self.reddit.subreddit(subreddit_name)
                
                # Get hot posts
                for post in subreddit.hot(limit=limit):
                    post_data = self._process_reddit_post(post, symbols)
                    if post_data:
                        results['data'].append(post_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping r/{subreddit_name}: {e}")
                results['errors'].append(f"Error scraping r/{subreddit_name}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_reddit_post(self, post, symbols: List[str]) -> Optional[Dict]:
        """Process a Reddit post and extract relevant financial information"""
        try:
            # Check if post mentions any of our symbols
            text = f"{post.title} {post.selftext}".upper()
            mentioned_symbols = [symbol for symbol in symbols if f"${symbol}" in text or f" {symbol} " in text]
            
            if not mentioned_symbols and not any(keyword in text.lower() for keyword in ['stock', 'market', 'trading', 'invest']):
                return None
            
            # Get top comments
            post.comments.replace_more(limit=0)  # Remove "more comments" objects
            top_comments = []
            
            for comment in post.comments[:10]:  # Get top 10 comments
                if hasattr(comment, 'body') and comment.body != '[deleted]':
                    top_comments.append({
                        'text': clean_text(comment.body),
                        'score': comment.score,
                        'timestamp': datetime.fromtimestamp(comment.created_utc).isoformat()
                    })
            
            return {
                'id': post.id,
                'title': clean_text(post.title),
                'content': clean_text(post.selftext),
                'url': post.url,
                'score': post.score,
                'upvote_ratio': post.upvote_ratio,
                'num_comments': post.num_comments,
                'created_utc': datetime.fromtimestamp(post.created_utc).isoformat(),
                'subreddit': post.subreddit.display_name,
                'author': str(post.author) if post.author else '[deleted]',
                'mentioned_symbols': mentioned_symbols,
                'comments': top_comments,
                'platform': 'reddit',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error processing Reddit post {post.id}: {e}")
            return None

class TwitterScraper(BaseScraper):
    """Scraper for Twitter financial discussions"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'twitter'
        
        # Initialize Twitter API client
        try:
            self.client = tweepy.Client(bearer_token=config.TWITTER_BEARER_TOKEN)
        except Exception as e:
            self.logger.error(f"Failed to initialize Twitter client: {e}")
            self.client = None
    
    def scrape(self, symbols: List[str] = None, keywords: List[str] = None, limit: int = 200) -> Dict[str, Any]:
        """
        Scrape Twitter for financial discussions
        
        Args:
            symbols: List of stock symbols to search for
            keywords: Additional keywords to search for
            limit: Number of tweets to fetch
        """
        if not self.client:
            return self._add_metadata({'data': [], 'errors': ['Twitter client not initialized']})
        
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        if not keywords:
            keywords = self.config.SOCIAL_MEDIA_SOURCES['twitter']['keywords']
        
        results = {
            'data': [],
            'errors': []
        }
        
        # Create search queries
        search_queries = []
        
        # Add symbol-based queries
        for symbol in symbols:
            search_queries.append(f"${symbol}")
        
        # Add keyword-based queries
        for keyword in keywords:
            search_queries.append(keyword)
        
        for query in search_queries:
            try:
                self.logger.info(f"Searching Twitter for: {query}")
                
                # Search for tweets
                tweets = tweepy.Paginator(
                    self.client.search_recent_tweets,
                    query=f"{query} -is:retweet lang:en",
                    tweet_fields=['created_at', 'author_id', 'public_metrics', 'context_annotations'],
                    max_results=100
                ).flatten(limit=limit)
                
                for tweet in tweets:
                    tweet_data = self._process_tweet(tweet, symbols)
                    if tweet_data:
                        results['data'].append(tweet_data)
                
                time.sleep(self.config.REQUEST_DELAY * 2)  # Twitter rate limits are strict
                
            except Exception as e:
                self.logger.error(f"Error searching Twitter for '{query}': {e}")
                results['errors'].append(f"Error searching for '{query}': {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_tweet(self, tweet, symbols: List[str]) -> Optional[Dict]:
        """Process a tweet and extract relevant financial information"""
        try:
            text = tweet.text.upper()
            mentioned_symbols = [symbol for symbol in symbols if f"${symbol}" in text]
            
            return {
                'id': tweet.id,
                'text': clean_text(tweet.text),
                'created_at': tweet.created_at.isoformat(),
                'author_id': tweet.author_id,
                'retweet_count': tweet.public_metrics.get('retweet_count', 0),
                'like_count': tweet.public_metrics.get('like_count', 0),
                'reply_count': tweet.public_metrics.get('reply_count', 0),
                'quote_count': tweet.public_metrics.get('quote_count', 0),
                'mentioned_symbols': mentioned_symbols,
                'platform': 'twitter',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error processing tweet {tweet.id}: {e}")
            return None

class StockTwitsScraper(BaseScraper):
    """Scraper for StockTwits social sentiment"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'stocktwits'
        self.base_url = 'https://api.stocktwits.com/api/2'
    
    @rate_limit(1.0)
    def scrape(self, symbols: List[str] = None, limit: int = 30) -> Dict[str, Any]:
        """
        Scrape StockTwits for financial sentiment
        
        Args:
            symbols: List of stock symbols
            limit: Number of messages per symbol
        """
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        results = {
            'data': [],
            'errors': []
        }
        
        for symbol in symbols:
            try:
                self.logger.info(f"Scraping StockTwits for {symbol}")
                
                url = f"{self.base_url}/streams/symbol/{symbol}.json"
                response = safe_request(self.session, url)
                
                if response:
                    data = response.json()
                    messages = data.get('messages', [])
                    
                    for message in messages[:limit]:
                        message_data = self._process_stocktwits_message(message, symbol)
                        if message_data:
                            results['data'].append(message_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping StockTwits for {symbol}: {e}")
                results['errors'].append(f"Error scraping {symbol}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_stocktwits_message(self, message: Dict, symbol: str) -> Optional[Dict]:
        """Process a StockTwits message"""
        try:
            return {
                'id': message.get('id'),
                'text': clean_text(message.get('body', '')),
                'created_at': message.get('created_at'),
                'user_id': message.get('user', {}).get('id'),
                'username': message.get('user', {}).get('username'),
                'sentiment': message.get('entities', {}).get('sentiment', {}).get('basic'),
                'symbol': symbol,
                'platform': 'stocktwits',
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Error processing StockTwits message: {e}")
            return None

class DiscordScraper(BaseScraper):
    """Scraper for Discord financial communities (requires Discord bot)"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'discord'
        # Note: Discord scraping would require a bot token and proper setup
        # This is a basic structure for future implementation
    
    def scrape(self, symbols: List[str] = None) -> Dict[str, Any]:
        """
        Scrape Discord for financial discussions
        Note: This would require Discord bot implementation
        """
        results = {
            'data': [],
            'errors': ['Discord scraping requires bot implementation']
        }
        
        # TODO: Implement Discord bot scraping
        # This would involve:
        # 1. Setting up a Discord bot
        # 2. Joining relevant financial Discord servers
        # 3. Monitoring specific channels for financial discussions
        # 4. Processing messages for sentiment and symbol mentions
        
        return self._add_metadata(results)

class SocialMediaAggregator:
    """Aggregates data from all social media sources"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize scrapers
        self.scrapers = {}
        
        if config.SOCIAL_MEDIA_SOURCES['reddit']['enabled']:
            self.scrapers['reddit'] = RedditScraper(config)
        
        if config.SOCIAL_MEDIA_SOURCES['twitter']['enabled']:
            self.scrapers['twitter'] = TwitterScraper(config)
        
        self.scrapers['stocktwits'] = StockTwitsScraper(config)
    
    def scrape_all(self, symbols: List[str] = None) -> Dict[str, Any]:
        """Scrape all enabled social media sources"""
        aggregated_results = {
            'data': [],
            'errors': [],
            'sources': []
        }
        
        for source_name, scraper in self.scrapers.items():
            try:
                self.logger.info(f"Scraping {source_name}")
                results = scraper.scrape(symbols)
                
                # Add source identifier to each data point
                for data_point in results.get('data', []):
                    data_point['source'] = source_name
                
                aggregated_results['data'].extend(results.get('data', []))
                aggregated_results['errors'].extend(results.get('errors', []))
                aggregated_results['sources'].append(source_name)
                
            except Exception as e:
                self.logger.error(f"Error scraping {source_name}: {e}")
                aggregated_results['errors'].append(f"Error scraping {source_name}: {str(e)}")
        
        aggregated_results['metadata'] = {
            'scraper': 'SocialMediaAggregator',
            'timestamp': datetime.now().isoformat(),
            'total_sources': len(aggregated_results['sources']),
            'total_data_points': len(aggregated_results['data'])
        }
        
        return aggregated_results