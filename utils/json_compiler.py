"""
JSON compilation and export system
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path

from ..config.config import Config
from ..utils.helpers import save_json, load_json

class JSONCompiler:
    """Compiles and formats financial data into structured JSON outputs"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.output_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'output')
        os.makedirs(self.output_dir, exist_ok=True)
    
    def compile_full_report(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Compile a comprehensive financial report"""
        try:
            timestamp = datetime.now()
            
            # Create the main report structure
            report = {
                'report_metadata': {
                    'generated_at': timestamp.isoformat(),
                    'report_type': 'comprehensive_financial_analysis',
                    'version': '1.0',
                    'data_sources': self._get_data_sources(aggregated_data),
                    'coverage_period': self._get_coverage_period(aggregated_data)
                },
                'market_overview': self._create_market_overview(aggregated_data),
                'individual_stocks': self._create_stock_analysis(aggregated_data, ml_predictions),
                'sentiment_analysis': self._compile_sentiment_data(aggregated_data, ml_predictions),
                'news_highlights': self._create_news_highlights(aggregated_data),
                'social_media_insights': self._create_social_insights(aggregated_data),
                'ml_predictions': self._format_ml_predictions(ml_predictions),
                'risk_assessment': self._create_risk_assessment(aggregated_data, ml_predictions),
                'summary': self._create_executive_summary(aggregated_data, ml_predictions)
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error compiling full report: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def compile_stock_specific_report(self, symbol: str, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Compile a report for a specific stock"""
        try:
            # Filter data for specific symbol
            stock_financial_data = self._filter_financial_data_by_symbol(aggregated_data, symbol)
            stock_social_data = self._filter_social_data_by_symbol(aggregated_data, symbol)
            stock_news_data = self._filter_news_data_by_symbol(aggregated_data, symbol)
            
            report = {
                'stock_metadata': {
                    'symbol': symbol,
                    'generated_at': datetime.now().isoformat(),
                    'report_type': 'stock_specific_analysis'
                },
                'current_market_data': self._get_current_stock_data(stock_financial_data),
                'historical_performance': self._get_historical_performance(stock_financial_data),
                'technical_indicators': self._get_technical_indicators(stock_financial_data),
                'sentiment_analysis': self._get_stock_sentiment(stock_social_data, stock_news_data),
                'news_analysis': self._get_stock_news_analysis(stock_news_data),
                'social_mentions': self._get_social_mentions(stock_social_data),
                'ml_predictions': self._get_stock_predictions(symbol, ml_predictions),
                'risk_metrics': self._calculate_stock_risk_metrics(stock_financial_data)
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error compiling stock report for {symbol}: {e}")
            return {'error': str(e), 'symbol': symbol, 'timestamp': datetime.now().isoformat()}
    
    def compile_sentiment_report(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Compile a sentiment-focused report"""
        try:
            report = {
                'sentiment_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'report_type': 'sentiment_analysis',
                    'data_sources': ['social_media', 'news', 'ml_predictions']
                },
                'overall_market_sentiment': self._calculate_overall_sentiment(aggregated_data, ml_predictions),
                'sentiment_by_symbol': self._calculate_sentiment_by_symbol(aggregated_data, ml_predictions),
                'sentiment_trends': self._analyze_sentiment_trends(aggregated_data),
                'sentiment_sources': self._analyze_sentiment_sources(aggregated_data),
                'sentiment_drivers': self._identify_sentiment_drivers(aggregated_data),
                'sentiment_predictions': self._format_sentiment_predictions(ml_predictions)
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error compiling sentiment report: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def save_compiled_reports(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict[str, str]:
        """Save all compiled reports to files"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_files = {}
            
            # Compile and save full report
            full_report = self.compile_full_report(aggregated_data, ml_predictions)
            full_report_path = os.path.join(self.output_dir, f'full_financial_report_{timestamp}.json')
            if save_json(full_report, full_report_path, pretty=True):
                saved_files['full_report'] = full_report_path
            
            # Compile and save sentiment report
            sentiment_report = self.compile_sentiment_report(aggregated_data, ml_predictions)
            sentiment_report_path = os.path.join(self.output_dir, f'sentiment_report_{timestamp}.json')
            if save_json(sentiment_report, sentiment_report_path, pretty=True):
                saved_files['sentiment_report'] = sentiment_report_path
            
            # Compile and save individual stock reports
            symbols = self._get_all_symbols(aggregated_data)
            stock_reports_dir = os.path.join(self.output_dir, f'stock_reports_{timestamp}')
            os.makedirs(stock_reports_dir, exist_ok=True)
            
            for symbol in symbols:
                stock_report = self.compile_stock_specific_report(symbol, aggregated_data, ml_predictions)
                stock_report_path = os.path.join(stock_reports_dir, f'{symbol}_report.json')
                if save_json(stock_report, stock_report_path, pretty=True):
                    saved_files[f'stock_report_{symbol}'] = stock_report_path
            
            # Create summary of saved files
            summary_path = os.path.join(self.output_dir, f'reports_summary_{timestamp}.json')
            summary = {
                'generated_at': datetime.now().isoformat(),
                'total_reports': len(saved_files),
                'files': saved_files,
                'symbols_covered': symbols,
                'data_summary': self._create_data_summary(aggregated_data)
            }
            
            if save_json(summary, summary_path, pretty=True):
                saved_files['summary'] = summary_path
            
            self.logger.info(f"Saved {len(saved_files)} report files")
            return saved_files
            
        except Exception as e:
            self.logger.error(f"Error saving compiled reports: {e}")
            return {'error': str(e)}
    
    def _get_data_sources(self, aggregated_data: Dict) -> List[str]:
        """Get list of data sources used"""
        sources = set()
        
        for source_type in ['financial_data', 'social_data', 'news_data']:
            if source_type in aggregated_data:
                for item in aggregated_data[source_type].get('data', []):
                    if 'source' in item:
                        sources.add(item['source'])
        
        return list(sources)
    
    def _get_coverage_period(self, aggregated_data: Dict) -> Dict:
        """Get the time period covered by the data"""
        try:
            dates = []
            
            # Collect all timestamps
            for source_type in ['financial_data', 'social_data', 'news_data']:
                if source_type in aggregated_data:
                    for item in aggregated_data[source_type].get('data', []):
                        if 'timestamp' in item:
                            dates.append(item['timestamp'])
                        if 'created_at' in item:
                            dates.append(item['created_at'])
                        if 'published_at' in item:
                            dates.append(item['published_at'])
            
            if dates:
                return {
                    'start_date': min(dates),
                    'end_date': max(dates),
                    'total_data_points': len(dates)
                }
            
            return {'message': 'No date information available'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def _create_market_overview(self, aggregated_data: Dict) -> Dict:
        """Create market overview section"""
        try:
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            
            if not financial_data:
                return {'message': 'No financial data available'}
            
            # Calculate market metrics
            total_market_cap = 0
            avg_pe_ratio = 0
            avg_change_percent = 0
            valid_items = 0
            
            for item in financial_data:
                if item.get('market_cap'):
                    total_market_cap += item['market_cap']
                
                if item.get('pe_ratio'):
                    avg_pe_ratio += item['pe_ratio']
                
                if item.get('change_percent') or item.get('calculated_change_percent'):
                    change = item.get('change_percent') or item.get('calculated_change_percent')
                    if change is not None:
                        avg_change_percent += float(change)
                
                valid_items += 1
            
            if valid_items > 0:
                avg_pe_ratio /= valid_items
                avg_change_percent /= valid_items
            
            return {
                'total_stocks_analyzed': len(financial_data),
                'total_market_cap': total_market_cap,
                'average_pe_ratio': round(avg_pe_ratio, 2),
                'average_change_percent': round(avg_change_percent, 2),
                'market_sentiment': 'positive' if avg_change_percent > 0 else 'negative' if avg_change_percent < 0 else 'neutral'
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _create_stock_analysis(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Create individual stock analysis"""
        try:
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            stock_analysis = {}
            
            for item in financial_data:
                symbol = item.get('symbol')
                if symbol:
                    stock_analysis[symbol] = {
                        'current_price': item.get('current_price'),
                        'change': item.get('change') or item.get('calculated_change_percent'),
                        'volume': item.get('volume'),
                        'market_cap': item.get('market_cap'),
                        'pe_ratio': item.get('pe_ratio'),
                        'technical_indicators': item.get('technical_indicators', {}),
                        'predictions': {
                            'price': ml_predictions.get('price_predictions', {}).get(symbol),
                            'trend': ml_predictions.get('trend_analysis', {}).get(symbol)
                        }
                    }
            
            return stock_analysis
            
        except Exception as e:
            return {'error': str(e)}
    
    def _compile_sentiment_data(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Compile sentiment analysis data"""
        try:
            sentiment_summary = ml_predictions.get('sentiment_analysis', {}).get('summary', {})
            
            return {
                'overall_sentiment_distribution': {
                    'positive': sentiment_summary.get('positive_percentage', 0),
                    'negative': sentiment_summary.get('negative_percentage', 0),
                    'neutral': sentiment_summary.get('neutral_percentage', 0)
                },
                'total_texts_analyzed': sentiment_summary.get('total_texts', 0),
                'average_confidence': sentiment_summary.get('average_confidence', 0),
                'sentiment_by_source': self._analyze_sentiment_by_source(aggregated_data)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _analyze_sentiment_by_source(self, aggregated_data: Dict) -> Dict:
        """Analyze sentiment by data source"""
        try:
            sentiment_by_source = {}
            
            # Analyze social media sentiment
            social_data = aggregated_data.get('social_data', {}).get('data', [])
            for item in social_data:
                source = item.get('platform', 'unknown')
                sentiment = item.get('sentiment', {}).get('label', 'neutral')
                
                if source not in sentiment_by_source:
                    sentiment_by_source[source] = {'positive': 0, 'negative': 0, 'neutral': 0, 'total': 0}
                
                sentiment_by_source[source][sentiment] += 1
                sentiment_by_source[source]['total'] += 1
            
            # Analyze news sentiment
            news_data = aggregated_data.get('news_data', {}).get('data', [])
            for item in news_data:
                source = item.get('source', 'news')
                sentiment = item.get('sentiment', {}).get('label', 'neutral')
                
                if source not in sentiment_by_source:
                    sentiment_by_source[source] = {'positive': 0, 'negative': 0, 'neutral': 0, 'total': 0}
                
                sentiment_by_source[source][sentiment] += 1
                sentiment_by_source[source]['total'] += 1
            
            # Calculate percentages
            for source in sentiment_by_source:
                total = sentiment_by_source[source]['total']
                if total > 0:
                    for sentiment in ['positive', 'negative', 'neutral']:
                        count = sentiment_by_source[source][sentiment]
                        sentiment_by_source[source][f'{sentiment}_percentage'] = (count / total) * 100
            
            return sentiment_by_source
            
        except Exception as e:
            return {'error': str(e)}
    
    def _create_news_highlights(self, aggregated_data: Dict) -> List[Dict]:
        """Create news highlights section"""
        try:
            news_data = aggregated_data.get('news_data', {}).get('data', [])
            
            # Sort by relevance/sentiment and take top stories
            highlights = []
            
            for item in news_data[:10]:  # Top 10 stories
                highlight = {
                    'title': item.get('title', ''),
                    'source': item.get('source', 'unknown'),
                    'published_at': item.get('published_at') or item.get('timestamp'),
                    'sentiment': item.get('sentiment', {}).get('label', 'neutral'),
                    'mentioned_symbols': item.get('mentioned_symbols', []),
                    'keywords': item.get('keywords', []),
                    'url': item.get('url', '')
                }
                highlights.append(highlight)
            
            return highlights
            
        except Exception as e:
            return [{'error': str(e)}]
    
    def _create_social_insights(self, aggregated_data: Dict) -> Dict:
        """Create social media insights"""
        try:
            social_data = aggregated_data.get('social_data', {}).get('data', [])
            
            # Analyze by platform
            platform_stats = {}
            symbol_mentions = {}
            
            for item in social_data:
                platform = item.get('platform', 'unknown')
                symbols = item.get('mentioned_symbols', [])
                
                # Platform statistics
                if platform not in platform_stats:
                    platform_stats[platform] = {'count': 0, 'engagement': 0}
                
                platform_stats[platform]['count'] += 1
                
                # Engagement metrics
                engagement = 0
                for metric in ['score', 'like_count', 'retweet_count', 'upvote_ratio']:
                    value = item.get(metric, 0)
                    if value:
                        engagement += value
                
                platform_stats[platform]['engagement'] += engagement
                
                # Symbol mentions
                for symbol in symbols:
                    if symbol not in symbol_mentions:
                        symbol_mentions[symbol] = 0
                    symbol_mentions[symbol] += 1
            
            return {
                'platform_statistics': platform_stats,
                'most_mentioned_symbols': dict(sorted(symbol_mentions.items(), key=lambda x: x[1], reverse=True)[:10]),
                'total_social_posts': len(social_data)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _format_ml_predictions(self, ml_predictions: Dict) -> Dict:
        """Format ML predictions for output"""
        try:
            formatted = {}
            
            # Format sentiment predictions
            if 'sentiment_analysis' in ml_predictions:
                formatted['sentiment_analysis'] = ml_predictions['sentiment_analysis']
            
            # Format price predictions
            if 'price_predictions' in ml_predictions:
                formatted['price_predictions'] = {}
                for symbol, prediction in ml_predictions['price_predictions'].items():
                    if prediction is not None:
                        formatted['price_predictions'][symbol] = {
                            'predicted_price': prediction,
                            'prediction_type': '1_day_ahead'
                        }
            
            # Format trend predictions
            if 'trend_analysis' in ml_predictions:
                formatted['trend_analysis'] = ml_predictions['trend_analysis']
            
            formatted['prediction_timestamp'] = ml_predictions.get('timestamp', datetime.now().isoformat())
            
            return formatted
            
        except Exception as e:
            return {'error': str(e)}
    
    def _create_risk_assessment(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Create risk assessment section"""
        try:
            # This is a simplified risk assessment
            # In a real implementation, you would use more sophisticated risk metrics
            
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            sentiment_data = ml_predictions.get('sentiment_analysis', {}).get('summary', {})
            
            # Calculate basic risk metrics
            volatility_indicators = []
            sentiment_risk = 0
            
            for item in financial_data:
                # Use change percentage as a volatility indicator
                change = item.get('calculated_change_percent') or item.get('change_percent', 0)
                if change is not None:
                    volatility_indicators.append(abs(float(change)))
            
            avg_volatility = np.mean(volatility_indicators) if volatility_indicators else 0
            
            # Sentiment risk (higher negative sentiment = higher risk)
            negative_percentage = sentiment_data.get('negative_percentage', 0)
            sentiment_risk = negative_percentage / 100
            
            # Overall risk score (0-100)
            overall_risk = min(100, (avg_volatility + sentiment_risk * 50))
            
            risk_level = 'low' if overall_risk < 30 else 'medium' if overall_risk < 70 else 'high'
            
            return {
                'overall_risk_score': round(overall_risk, 2),
                'risk_level': risk_level,
                'volatility_metric': round(avg_volatility, 2),
                'sentiment_risk_factor': round(sentiment_risk, 2),
                'risk_factors': self._identify_risk_factors(aggregated_data, ml_predictions)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _identify_risk_factors(self, aggregated_data: Dict, ml_predictions: Dict) -> List[str]:
        """Identify key risk factors"""
        risk_factors = []
        
        try:
            # Check sentiment
            sentiment_summary = ml_predictions.get('sentiment_analysis', {}).get('summary', {})
            negative_percentage = sentiment_summary.get('negative_percentage', 0)
            
            if negative_percentage > 40:
                risk_factors.append("High negative sentiment in social media and news")
            
            # Check price volatility
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            high_volatility_count = 0
            
            for item in financial_data:
                change = item.get('calculated_change_percent') or item.get('change_percent', 0)
                if change and abs(float(change)) > 5:  # More than 5% change
                    high_volatility_count += 1
            
            if high_volatility_count > len(financial_data) * 0.3:  # 30% of stocks
                risk_factors.append("High price volatility across multiple stocks")
            
            # Check trend predictions
            trend_predictions = ml_predictions.get('trend_analysis', {})
            down_trends = sum(1 for pred in trend_predictions.values() 
                            if pred and pred.get('trend_direction') == 'down')
            
            if down_trends > len(trend_predictions) * 0.5:  # More than 50% down trends
                risk_factors.append("ML models predict downward trends for majority of stocks")
            
            return risk_factors
            
        except Exception as e:
            return [f"Error identifying risk factors: {str(e)}"]
    
    def _create_executive_summary(self, aggregated_data: Dict, ml_predictions: Dict) -> Dict:
        """Create executive summary"""
        try:
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            
            # Key metrics
            total_stocks = len(financial_data)
            positive_changes = sum(1 for item in financial_data 
                                 if (item.get('calculated_change_percent') or item.get('change_percent', 0)) > 0)
            
            sentiment_summary = ml_predictions.get('sentiment_analysis', {}).get('summary', {})
            
            summary = {
                'key_metrics': {
                    'total_stocks_analyzed': total_stocks,
                    'stocks_with_positive_movement': positive_changes,
                    'market_sentiment': 'positive' if positive_changes > total_stocks/2 else 'negative',
                    'total_data_points': (
                        len(aggregated_data.get('financial_data', {}).get('data', [])) +
                        len(aggregated_data.get('social_data', {}).get('data', [])) +
                        len(aggregated_data.get('news_data', {}).get('data', []))
                    )
                },
                'sentiment_overview': sentiment_summary,
                'recommendations': self._generate_recommendations(aggregated_data, ml_predictions),
                'data_quality': self._assess_data_quality(aggregated_data)
            }
            
            return summary
            
        except Exception as e:
            return {'error': str(e)}
    
    def _generate_recommendations(self, aggregated_data: Dict, ml_predictions: Dict) -> List[str]:
        """Generate basic recommendations"""
        recommendations = []
        
        try:
            # Based on sentiment
            sentiment_summary = ml_predictions.get('sentiment_analysis', {}).get('summary', {})
            positive_percentage = sentiment_summary.get('positive_percentage', 0)
            
            if positive_percentage > 60:
                recommendations.append("Strong positive sentiment suggests favorable market conditions")
            elif positive_percentage < 30:
                recommendations.append("High negative sentiment suggests caution and risk management")
            
            # Based on trends
            trend_predictions = ml_predictions.get('trend_analysis', {})
            up_trends = sum(1 for pred in trend_predictions.values() 
                          if pred and pred.get('trend_direction') == 'up')
            
            if up_trends > len(trend_predictions) * 0.7:
                recommendations.append("ML models suggest strong upward trends - consider growth opportunities")
            elif up_trends < len(trend_predictions) * 0.3:
                recommendations.append("ML models suggest downward trends - consider defensive strategies")
            
            # Data quality recommendations
            data_quality = self._assess_data_quality(aggregated_data)
            if data_quality.get('completeness_score', 0) < 0.7:
                recommendations.append("Consider improving data collection for more reliable analysis")
            
            return recommendations
            
        except Exception as e:
            return [f"Error generating recommendations: {str(e)}"]
    
    def _assess_data_quality(self, aggregated_data: Dict) -> Dict:
        """Assess the quality of collected data"""
        try:
            total_expected_fields = 0
            total_available_fields = 0
            
            # Check financial data completeness
            financial_data = aggregated_data.get('financial_data', {}).get('data', [])
            expected_financial_fields = ['symbol', 'current_price', 'volume', 'timestamp']
            
            for item in financial_data:
                total_expected_fields += len(expected_financial_fields)
                total_available_fields += sum(1 for field in expected_financial_fields if item.get(field) is not None)
            
            # Check social data completeness  
            social_data = aggregated_data.get('social_data', {}).get('data', [])
            expected_social_fields = ['platform', 'timestamp', 'sentiment']
            
            for item in social_data:
                total_expected_fields += len(expected_social_fields)
                total_available_fields += sum(1 for field in expected_social_fields if item.get(field) is not None)
            
            # Check news data completeness
            news_data = aggregated_data.get('news_data', {}).get('data', [])
            expected_news_fields = ['title', 'source', 'timestamp']
            
            for item in news_data:
                total_expected_fields += len(expected_news_fields)
                total_available_fields += sum(1 for field in expected_news_fields if item.get(field) is not None)
            
            completeness_score = total_available_fields / total_expected_fields if total_expected_fields > 0 else 0
            
            return {
                'completeness_score': round(completeness_score, 2),
                'total_data_points': len(financial_data) + len(social_data) + len(news_data),
                'financial_records': len(financial_data),
                'social_records': len(social_data),
                'news_records': len(news_data),
                'quality_rating': 'high' if completeness_score > 0.8 else 'medium' if completeness_score > 0.6 else 'low'
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    # Helper methods for stock-specific reports
    def _filter_financial_data_by_symbol(self, aggregated_data: Dict, symbol: str) -> List[Dict]:
        """Filter financial data for a specific symbol"""
        financial_data = aggregated_data.get('financial_data', {}).get('data', [])
        return [item for item in financial_data if item.get('symbol') == symbol]
    
    def _filter_social_data_by_symbol(self, aggregated_data: Dict, symbol: str) -> List[Dict]:
        """Filter social data for a specific symbol"""
        social_data = aggregated_data.get('social_data', {}).get('data', [])
        return [item for item in social_data 
                if symbol in item.get('mentioned_symbols', [])]
    
    def _filter_news_data_by_symbol(self, aggregated_data: Dict, symbol: str) -> List[Dict]:
        """Filter news data for a specific symbol"""
        news_data = aggregated_data.get('news_data', {}).get('data', [])
        return [item for item in news_data 
                if symbol in item.get('mentioned_symbols', [])]
    
    def _get_all_symbols(self, aggregated_data: Dict) -> List[str]:
        """Get all symbols mentioned in the data"""
        symbols = set()
        
        # From financial data
        financial_data = aggregated_data.get('financial_data', {}).get('data', [])
        for item in financial_data:
            if item.get('symbol'):
                symbols.add(item['symbol'])
        
        # From social and news data
        for source_type in ['social_data', 'news_data']:
            data = aggregated_data.get(source_type, {}).get('data', [])
            for item in data:
                symbols.update(item.get('mentioned_symbols', []))
        
        return list(symbols)
    
    def _create_data_summary(self, aggregated_data: Dict) -> Dict:
        """Create a summary of the aggregated data"""
        return {
            'financial_records': len(aggregated_data.get('financial_data', {}).get('data', [])),
            'social_records': len(aggregated_data.get('social_data', {}).get('data', [])),
            'news_records': len(aggregated_data.get('news_data', {}).get('data', [])),
            'total_errors': (
                len(aggregated_data.get('financial_data', {}).get('errors', [])) +
                len(aggregated_data.get('social_data', {}).get('errors', [])) +
                len(aggregated_data.get('news_data', {}).get('errors', []))
            ),
            'symbols_covered': len(self._get_all_symbols(aggregated_data)),
            'data_sources': self._get_data_sources(aggregated_data)
        }
    
    # Additional helper methods for stock-specific reports would go here...
    def _get_current_stock_data(self, stock_financial_data: List[Dict]) -> Dict:
        """Get current stock data"""
        if not stock_financial_data:
            return {}
        
        latest = stock_financial_data[0]  # Assuming first is most recent
        return {
            'current_price': latest.get('current_price'),
            'change': latest.get('change'),
            'change_percent': latest.get('calculated_change_percent') or latest.get('change_percent'),
            'volume': latest.get('volume'),
            'market_cap': latest.get('market_cap'),
            'pe_ratio': latest.get('pe_ratio'),
            'last_updated': latest.get('timestamp')
        }
    
    def _get_historical_performance(self, stock_financial_data: List[Dict]) -> Dict:
        """Get historical performance data"""
        if not stock_financial_data:
            return {}
        
        item = stock_financial_data[0]
        historical_data = item.get('historical_data', [])
        
        if not historical_data:
            return {}
        
        # Calculate performance metrics
        prices = [point.get('close', 0) for point in historical_data if point.get('close')]
        
        if len(prices) < 2:
            return {}
        
        returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
        
        return {
            'total_data_points': len(historical_data),
            'price_range': {
                'min': min(prices),
                'max': max(prices),
                'current': prices[-1] if prices else 0
            },
            'volatility': np.std(returns) if returns else 0,
            'average_return': np.mean(returns) if returns else 0,
            'total_return': ((prices[-1] - prices[0]) / prices[0]) * 100 if len(prices) > 1 else 0
        }
    
    def _get_technical_indicators(self, stock_financial_data: List[Dict]) -> Dict:
        """Get technical indicators"""
        if not stock_financial_data:
            return {}
        
        return stock_financial_data[0].get('technical_indicators', {})
    
    def _get_stock_sentiment(self, stock_social_data: List[Dict], stock_news_data: List[Dict]) -> Dict:
        """Get sentiment analysis for a specific stock"""
        sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
        total_items = 0
        
        for item in stock_social_data + stock_news_data:
            sentiment = item.get('sentiment', {}).get('label', 'neutral')
            sentiment_counts[sentiment] += 1
            total_items += 1
        
        if total_items == 0:
            return {}
        
        return {
            'distribution': {
                'positive_percentage': (sentiment_counts['positive'] / total_items) * 100,
                'negative_percentage': (sentiment_counts['negative'] / total_items) * 100,
                'neutral_percentage': (sentiment_counts['neutral'] / total_items) * 100
            },
            'total_mentions': total_items,
            'overall_sentiment': max(sentiment_counts.items(), key=lambda x: x[1])[0]
        }
    
    def _get_stock_news_analysis(self, stock_news_data: List[Dict]) -> Dict:
        """Get news analysis for a specific stock"""
        return {
            'total_articles': len(stock_news_data),
            'recent_headlines': [item.get('title', '') for item in stock_news_data[:5]],
            'news_sources': list(set(item.get('source', '') for item in stock_news_data)),
            'keywords': self._extract_common_keywords(stock_news_data)
        }
    
    def _get_social_mentions(self, stock_social_data: List[Dict]) -> Dict:
        """Get social media mentions for a specific stock"""
        platform_counts = {}
        total_engagement = 0
        
        for item in stock_social_data:
            platform = item.get('platform', 'unknown')
            platform_counts[platform] = platform_counts.get(platform, 0) + 1
            
            # Calculate engagement
            engagement = 0
            for metric in ['score', 'like_count', 'retweet_count']:
                engagement += item.get(metric, 0)
            total_engagement += engagement
        
        return {
            'total_mentions': len(stock_social_data),
            'platform_breakdown': platform_counts,
            'total_engagement': total_engagement,
            'recent_posts': [item.get('title', '') or item.get('text', '')[:100] 
                           for item in stock_social_data[:3]]
        }
    
    def _get_stock_predictions(self, symbol: str, ml_predictions: Dict) -> Dict:
        """Get ML predictions for a specific stock"""
        return {
            'price_prediction': ml_predictions.get('price_predictions', {}).get(symbol),
            'trend_prediction': ml_predictions.get('trend_analysis', {}).get(symbol)
        }
    
    def _calculate_stock_risk_metrics(self, stock_financial_data: List[Dict]) -> Dict:
        """Calculate risk metrics for a specific stock"""
        if not stock_financial_data:
            return {}
        
        item = stock_financial_data[0]
        historical_data = item.get('historical_data', [])
        
        if len(historical_data) < 2:
            return {}
        
        prices = [point.get('close', 0) for point in historical_data if point.get('close')]
        returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
        
        volatility = np.std(returns) if returns else 0
        
        return {
            'volatility': round(volatility * 100, 2),  # Convert to percentage
            'risk_level': 'high' if volatility > 0.05 else 'medium' if volatility > 0.02 else 'low',
            'beta': item.get('beta'),
            'risk_factors': self._identify_stock_risk_factors(item)
        }
    
    def _identify_stock_risk_factors(self, stock_item: Dict) -> List[str]:
        """Identify risk factors for a specific stock"""
        risk_factors = []
        
        # High volatility
        change_percent = stock_item.get('calculated_change_percent') or stock_item.get('change_percent', 0)
        if change_percent and abs(float(change_percent)) > 10:
            risk_factors.append("High price volatility")
        
        # High P/E ratio
        pe_ratio = stock_item.get('pe_ratio')
        if pe_ratio and pe_ratio > 30:
            risk_factors.append("High P/E ratio")
        
        # Low volume
        volume = stock_item.get('volume', 0)
        avg_volume = stock_item.get('avg_volume', 0)
        if volume and avg_volume and volume < avg_volume * 0.5:
            risk_factors.append("Low trading volume")
        
        return risk_factors
    
    def _extract_common_keywords(self, news_data: List[Dict]) -> List[str]:
        """Extract common keywords from news data"""
        all_keywords = []
        for item in news_data:
            keywords = item.get('keywords', [])
            all_keywords.extend(keywords)
        
        # Count frequency and return top keywords
        from collections import Counter
        keyword_counts = Counter(all_keywords)
        return [keyword for keyword, count in keyword_counts.most_common(10)]