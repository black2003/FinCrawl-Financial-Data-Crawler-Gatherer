"""
News scrapers for financial news and company announcements
"""

import logging
import time
import re
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import feedparser
import requests
from bs4 import BeautifulSoup
from newspaper import Article
from newsapi import NewsApiClient

from .financial_scrapers import BaseScraper
from ..utils.helpers import rate_limit, safe_request, clean_text
from ..config.config import Config

class NewsAPIScraper(BaseScraper):
    """Scraper using NewsAPI for financial news"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'newsapi'
        self.api_key = config.NEWS_API_KEY
        
        try:
            self.newsapi = NewsApiClient(api_key=self.api_key)
        except Exception as e:
            self.logger.error(f"Failed to initialize NewsAPI client: {e}")
            self.newsapi = None
    
    def scrape(self, symbols: List[str] = None, keywords: List[str] = None, days_back: int = 7) -> Dict[str, Any]:
        """
        Scrape financial news using NewsAPI
        
        Args:
            symbols: List of stock symbols to search for
            keywords: Additional keywords to search for
            days_back: Number of days to look back for news
        """
        if not self.newsapi:
            return self._add_metadata({'data': [], 'errors': ['NewsAPI client not initialized']})
        
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        if not keywords:
            keywords = ['stock market', 'financial', 'earnings', 'investment', 'trading']
        
        results = {
            'data': [],
            'errors': []
        }
        
        # Calculate date range
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days_back)
        
        # Search for each symbol
        for symbol in symbols:
            try:
                self.logger.info(f"Searching news for {symbol}")
                
                # Search for symbol-specific news
                articles = self.newsapi.get_everything(
                    q=f"{symbol} OR ${symbol}",
                    from_param=from_date.strftime('%Y-%m-%d'),
                    to=to_date.strftime('%Y-%m-%d'),
                    language='en',
                    sort_by='popularity',
                    page_size=20
                )
                
                for article in articles.get('articles', []):
                    article_data = self._process_newsapi_article(article, symbol)
                    if article_data:
                        results['data'].append(article_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error searching news for {symbol}: {e}")
                results['errors'].append(f"Error searching news for {symbol}: {str(e)}")
        
        # Search for general financial news
        for keyword in keywords:
            try:
                self.logger.info(f"Searching news for keyword: {keyword}")
                
                articles = self.newsapi.get_everything(
                    q=keyword,
                    from_param=from_date.strftime('%Y-%m-%d'),
                    to=to_date.strftime('%Y-%m-%d'),
                    language='en',
                    sort_by='popularity',
                    page_size=15
                )
                
                for article in articles.get('articles', []):
                    article_data = self._process_newsapi_article(article, keyword=keyword)
                    if article_data:
                        results['data'].append(article_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error searching news for keyword '{keyword}': {e}")
                results['errors'].append(f"Error searching news for keyword '{keyword}': {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_newsapi_article(self, article: Dict, symbol: str = None, keyword: str = None) -> Optional[Dict]:
        """Process a NewsAPI article"""
        try:
            return {
                'title': clean_text(article.get('title', '')),
                'description': clean_text(article.get('description', '')),
                'content': clean_text(article.get('content', '')),
                'url': article.get('url'),
                'source': article.get('source', {}).get('name'),
                'author': article.get('author'),
                'published_at': article.get('publishedAt'),
                'url_to_image': article.get('urlToImage'),
                'related_symbol': symbol,
                'search_keyword': keyword,
                'platform': 'newsapi',
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Error processing NewsAPI article: {e}")
            return None

class RSSNewsScraper(BaseScraper):
    """Scraper for RSS news feeds"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'rss'
        self.rss_feeds = config.NEWS_SOURCES['rss_feeds']
    
    def scrape(self, symbols: List[str] = None) -> Dict[str, Any]:
        """Scrape RSS feeds for financial news"""
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        results = {
            'data': [],
            'errors': []
        }
        
        for feed_url in self.rss_feeds:
            try:
                self.logger.info(f"Scraping RSS feed: {feed_url}")
                
                feed = feedparser.parse(feed_url)
                
                for entry in feed.entries:
                    article_data = self._process_rss_entry(entry, symbols)
                    if article_data:
                        results['data'].append(article_data)
                
                time.sleep(self.config.REQUEST_DELAY)
                
            except Exception as e:
                self.logger.error(f"Error scraping RSS feed {feed_url}: {e}")
                results['errors'].append(f"Error scraping RSS feed {feed_url}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _process_rss_entry(self, entry, symbols: List[str]) -> Optional[Dict]:
        """Process an RSS feed entry"""
        try:
            title_content = f"{entry.title} {entry.get('summary', '')}".upper()
            
            # Check if any symbols are mentioned
            mentioned_symbols = [symbol for symbol in symbols if symbol in title_content]
            
            # Check for financial keywords
            financial_keywords = ['earnings', 'revenue', 'profit', 'stock', 'market', 'financial', 'investment']
            has_financial_content = any(keyword.upper() in title_content for keyword in financial_keywords)
            
            if not mentioned_symbols and not has_financial_content:
                return None
            
            return {
                'title': clean_text(entry.title),
                'summary': clean_text(entry.get('summary', '')),
                'link': entry.get('link'),
                'published': entry.get('published'),
                'author': entry.get('author'),
                'source': entry.get('source', {}).get('title', 'RSS Feed'),
                'mentioned_symbols': mentioned_symbols,
                'platform': 'rss',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error processing RSS entry: {e}")
            return None

class WebNewsScraper(BaseScraper):
    """Scraper for financial news websites"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'web_news'
        self.news_sites = config.NEWS_SOURCES['financial_news_sites']
    
    def scrape(self, symbols: List[str] = None, max_articles_per_site: int = 10) -> Dict[str, Any]:
        """Scrape financial news websites"""
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        results = {
            'data': [],
            'errors': []
        }
        
        for site_url in self.news_sites:
            try:
                self.logger.info(f"Scraping news site: {site_url}")
                articles = self._scrape_site(site_url, symbols, max_articles_per_site)
                results['data'].extend(articles)
                
                time.sleep(self.config.REQUEST_DELAY * 2)  # Be respectful to news sites
                
            except Exception as e:
                self.logger.error(f"Error scraping news site {site_url}: {e}")
                results['errors'].append(f"Error scraping {site_url}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _scrape_site(self, site_url: str, symbols: List[str], max_articles: int) -> List[Dict]:
        """Scrape a specific news site"""
        articles = []
        
        try:
            # Get the main page
            response = safe_request(self.session, site_url)
            if not response:
                return articles
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find article links (this is site-specific and may need customization)
            article_links = self._extract_article_links(soup, site_url)
            
            # Process each article
            for link in article_links[:max_articles]:
                try:
                    article_data = self._scrape_article(link, symbols)
                    if article_data:
                        articles.append(article_data)
                    
                    time.sleep(self.config.REQUEST_DELAY)
                    
                except Exception as e:
                    self.logger.error(f"Error scraping article {link}: {e}")
                    continue
        
        except Exception as e:
            self.logger.error(f"Error scraping site {site_url}: {e}")
        
        return articles
    
    def _extract_article_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract article links from a news site"""
        links = []
        
        # Common selectors for news articles
        selectors = [
            'a[href*="/article"]',
            'a[href*="/news"]',
            'a[href*="/story"]',
            '.article a',
            '.news-item a',
            'article a'
        ]
        
        for selector in selectors:
            elements = soup.select(selector)
            for element in elements:
                href = element.get('href')
                if href:
                    if href.startswith('/'):
                        href = base_url.rstrip('/') + href
                    elif not href.startswith('http'):
                        continue
                    
                    if href not in links:
                        links.append(href)
        
        return links[:50]  # Limit to prevent excessive scraping
    
    def _scrape_article(self, url: str, symbols: List[str]) -> Optional[Dict]:
        """Scrape a specific article using newspaper3k"""
        try:
            article = Article(url)
            article.download()
            article.parse()
            
            if not article.text:
                return None
            
            # Check if article mentions any symbols or financial keywords
            text_upper = article.text.upper()
            mentioned_symbols = [symbol for symbol in symbols if symbol in text_upper]
            
            financial_keywords = ['earnings', 'revenue', 'profit', 'stock', 'market', 'financial', 'investment', 'trading']
            has_financial_content = any(keyword.upper() in text_upper for keyword in financial_keywords)
            
            if not mentioned_symbols and not has_financial_content:
                return None
            
            return {
                'title': clean_text(article.title),
                'text': clean_text(article.text),
                'summary': clean_text(article.summary) if hasattr(article, 'summary') else '',
                'url': url,
                'authors': article.authors,
                'publish_date': article.publish_date.isoformat() if article.publish_date else None,
                'top_image': article.top_image,
                'mentioned_symbols': mentioned_symbols,
                'platform': 'web_news',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error scraping article {url}: {e}")
            return None

class SECFilingsScraper(BaseScraper):
    """Scraper for SEC filings and company announcements"""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.source_name = 'sec_filings'
        self.base_url = 'https://www.sec.gov'
    
    def scrape(self, symbols: List[str] = None, filing_types: List[str] = None) -> Dict[str, Any]:
        """
        Scrape SEC filings for companies
        
        Args:
            symbols: List of stock symbols
            filing_types: Types of filings to search for (10-K, 10-Q, 8-K, etc.)
        """
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        if not filing_types:
            filing_types = ['10-K', '10-Q', '8-K', 'DEF 14A']
        
        results = {
            'data': [],
            'errors': []
        }
        
        for symbol in symbols:
            try:
                self.logger.info(f"Scraping SEC filings for {symbol}")
                
                # Get company CIK (Central Index Key)
                cik = self._get_company_cik(symbol)
                if not cik:
                    continue
                
                # Get recent filings
                filings = self._get_recent_filings(cik, filing_types)
                
                for filing in filings:
                    filing_data = self._process_filing(filing, symbol)
                    if filing_data:
                        results['data'].append(filing_data)
                
                time.sleep(self.config.REQUEST_DELAY * 2)  # SEC requests need more delay
                
            except Exception as e:
                self.logger.error(f"Error scraping SEC filings for {symbol}: {e}")
                results['errors'].append(f"Error scraping SEC filings for {symbol}: {str(e)}")
        
        return self._add_metadata(results)
    
    def _get_company_cik(self, symbol: str) -> Optional[str]:
        """Get company CIK from symbol"""
        try:
            # This is a simplified approach - in practice, you'd need a mapping
            # or use the SEC's company tickers JSON file
            url = f"https://www.sec.gov/cgi-bin/browse-edgar"
            params = {
                'action': 'getcompany',
                'CIK': symbol,
                'type': '10-k',
                'dateb': '',
                'owner': 'exclude',
                'output': 'xml'
            }
            
            response = safe_request(self.session, url, params=params)
            if response:
                # Parse XML response to get CIK
                # This is simplified - actual implementation would be more robust
                pass
            
            return None  # Placeholder - implement actual CIK lookup
            
        except Exception as e:
            self.logger.error(f"Error getting CIK for {symbol}: {e}")
            return None
    
    def _get_recent_filings(self, cik: str, filing_types: List[str]) -> List[Dict]:
        """Get recent filings for a company"""
        # Placeholder implementation
        return []
    
    def _process_filing(self, filing: Dict, symbol: str) -> Optional[Dict]:
        """Process a SEC filing"""
        # Placeholder implementation
        return None

class NewsAggregator:
    """Aggregates news from all news sources"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize scrapers
        self.scrapers = {
            'newsapi': NewsAPIScraper(config),
            'rss': RSSNewsScraper(config),
            'web_news': WebNewsScraper(config),
            'sec_filings': SECFilingsScraper(config)
        }
    
    def scrape_all(self, symbols: List[str] = None) -> Dict[str, Any]:
        """Scrape all news sources"""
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
                    data_point['news_source'] = source_name
                
                aggregated_results['data'].extend(results.get('data', []))
                aggregated_results['errors'].extend(results.get('errors', []))
                aggregated_results['sources'].append(source_name)
                
            except Exception as e:
                self.logger.error(f"Error scraping {source_name}: {e}")
                aggregated_results['errors'].append(f"Error scraping {source_name}: {str(e)}")
        
        aggregated_results['metadata'] = {
            'scraper': 'NewsAggregator',
            'timestamp': datetime.now().isoformat(),
            'total_sources': len(aggregated_results['sources']),
            'total_articles': len(aggregated_results['data'])
        }
        
        return aggregated_results