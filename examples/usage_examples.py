#!/usr/bin/env python3
"""
Example usage script for the Financial Data Webscraper API
Demonstrates various ways to interact with the scraping system
"""

import asyncio
import json
import requests
import time
from typing import List, Dict, Any

# API Base URL
BASE_URL = "http://localhost:8000"

class FinancialScraperClient:
    """Client for interacting with the Financial Webscraper API"""
    
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self) -> bool:
        """Check if the API is running"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def scrape_data(self, symbols: List[str], 
                   include_social: bool = True,
                   include_news: bool = True,
                   include_predictions: bool = True,
                   period: str = "1y") -> Dict[str, Any]:
        """Scrape financial data for given symbols"""
        payload = {
            "symbols": symbols,
            "include_social": include_social,
            "include_news": include_news,
            "include_predictions": include_predictions,
            "period": period
        }
        
        response = self.session.post(f"{self.base_url}/scrape", json=payload)
        response.raise_for_status()
        return response.json()
    
    def schedule_scraping(self, symbols: List[str], interval_minutes: int = 60) -> Dict[str, Any]:
        """Schedule periodic scraping"""
        payload = {
            "symbols": symbols,
            "interval_minutes": interval_minutes,
            "include_social": True,
            "include_news": True,
            "include_predictions": True
        }
        
        response = self.session.post(f"{self.base_url}/schedule", json=payload)
        response.raise_for_status()
        return response.json()
    
    def get_status(self) -> Dict[str, Any]:
        """Get current scraping status"""
        response = self.session.get(f"{self.base_url}/status")
        response.raise_for_status()
        return response.json()
    
    def get_data_files(self) -> List[str]:
        """Get list of generated data files"""
        response = self.session.get(f"{self.base_url}/data/files")
        response.raise_for_status()
        return response.json()["files"]
    
    def get_file_content(self, filename: str) -> Dict[str, Any]:
        """Get content of a specific data file"""
        response = self.session.get(f"{self.base_url}/data/file/{filename}")
        response.raise_for_status()
        return response.json()

def example_basic_scraping():
    """Example 1: Basic scraping of a few stocks"""
    print("=== Example 1: Basic Stock Scraping ===")
    
    client = FinancialScraperClient()
    
    # Check if API is running
    if not client.health_check():
        print("❌ API is not running. Please start it first with: python api/main.py")
        return
    
    print("✅ API is running")
    
    # Scrape data for major tech stocks
    symbols = ["AAPL", "GOOGL", "MSFT", "AMZN"]
    print(f"📊 Scraping data for: {', '.join(symbols)}")
    
    try:
        result = client.scrape_data(symbols, period="6mo")
        print(f"✅ Scraping completed. Task ID: {result.get('task_id')}")
        print(f"📁 Output files: {result.get('output_files', [])}")
        
        # Get the latest data file
        data_files = client.get_data_files()
        if data_files:
            latest_file = sorted(data_files)[-1]
            print(f"📋 Latest report: {latest_file}")
            
            # Get a preview of the data
            file_content = client.get_file_content(latest_file)
            if 'market_overview' in file_content:
                overview = file_content['market_overview']
                print(f"📈 Market Overview:")
                print(f"   Total stocks: {overview.get('total_stocks_analyzed', 'N/A')}")
                print(f"   Average change: {overview.get('average_change_percent', 'N/A')}%")
                print(f"   Market sentiment: {overview.get('market_sentiment', 'N/A')}")
    
    except Exception as e:
        print(f"❌ Error during scraping: {e}")

def example_advanced_scraping():
    """Example 2: Advanced scraping with custom parameters"""
    print("\n=== Example 2: Advanced Scraping Configuration ===")
    
    client = FinancialScraperClient()
    
    # Scrape with specific settings
    symbols = ["TSLA", "NVDA", "AMD", "NFLX"]
    print(f"🔧 Advanced scraping for: {', '.join(symbols)}")
    
    try:
        result = client.scrape_data(
            symbols=symbols,
            include_social=True,    # Include Reddit, Twitter sentiment
            include_news=True,      # Include financial news
            include_predictions=True, # Include ML predictions
            period="1y"            # 1 year of historical data
        )
        
        print(f"✅ Advanced scraping completed. Task ID: {result.get('task_id')}")
        
        # Check status while processing
        status = client.get_status()
        print(f"📊 Current status: {status.get('status', 'Unknown')}")
        if status.get('active_tasks'):
            print(f"🔄 Active tasks: {len(status['active_tasks'])}")
    
    except Exception as e:
        print(f"❌ Error during advanced scraping: {e}")

def example_scheduled_scraping():
    """Example 3: Set up scheduled scraping"""
    print("\n=== Example 3: Scheduled Scraping ===")
    
    client = FinancialScraperClient()
    
    # Set up hourly scraping for key stocks
    symbols = ["SPY", "QQQ", "DIA"]  # ETFs for broad market tracking
    print(f"⏰ Setting up hourly scraping for: {', '.join(symbols)}")
    
    try:
        result = client.schedule_scraping(
            symbols=symbols,
            interval_minutes=60  # Every hour
        )
        
        print(f"✅ Scheduled scraping set up. Schedule ID: {result.get('schedule_id')}")
        print("📅 Data will be collected every hour")
        print("💡 You can check status with the /status endpoint")
    
    except Exception as e:
        print(f"❌ Error setting up scheduled scraping: {e}")

def example_data_analysis():
    """Example 4: Analyze generated data"""
    print("\n=== Example 4: Data Analysis ===")
    
    client = FinancialScraperClient()
    
    try:
        # Get all available data files
        data_files = client.get_data_files()
        print(f"📁 Available data files: {len(data_files)}")
        
        if not data_files:
            print("⚠️  No data files found. Run scraping first.")
            return
        
        # Analyze the latest comprehensive report
        latest_file = None
        for file in sorted(data_files, reverse=True):
            if "comprehensive" in file:
                latest_file = file
                break
        
        if not latest_file:
            latest_file = sorted(data_files)[-1]
        
        print(f"📊 Analyzing: {latest_file}")
        
        data = client.get_file_content(latest_file)
        
        # Extract key insights
        print("\n🔍 Key Insights:")
        
        if 'market_overview' in data:
            overview = data['market_overview']
            print(f"   📈 Total stocks analyzed: {overview.get('total_stocks_analyzed', 'N/A')}")
            print(f"   📊 Average price change: {overview.get('average_change_percent', 'N/A')}%")
            print(f"   💭 Market sentiment: {overview.get('market_sentiment', 'N/A')}")
        
        if 'individual_stocks' in data:
            stocks = data['individual_stocks']
            print(f"\n📋 Individual Stock Performance:")
            for symbol, stock_data in list(stocks.items())[:5]:  # Show first 5
                price = stock_data.get('current_price', 'N/A')
                change = stock_data.get('change_percent', 'N/A')
                print(f"   {symbol}: ${price} ({change:+.2f}%)" if isinstance(change, (int, float)) else f"   {symbol}: ${price} ({change})")
        
        if 'sentiment_analysis' in data:
            sentiment = data['sentiment_analysis']
            if 'overall_sentiment_distribution' in sentiment:
                dist = sentiment['overall_sentiment_distribution']
                print(f"\n💭 Sentiment Distribution:")
                print(f"   Positive: {dist.get('positive', 0):.1f}%")
                print(f"   Negative: {dist.get('negative', 0):.1f}%")
                print(f"   Neutral: {dist.get('neutral', 0):.1f}%")
        
        if 'risk_assessment' in data:
            risk = data['risk_assessment']
            print(f"\n⚠️  Risk Assessment:")
            print(f"   Overall risk level: {risk.get('overall_risk_level', 'N/A')}")
            if 'key_risks' in risk:
                print(f"   Key risks identified: {len(risk['key_risks'])}")
    
    except Exception as e:
        print(f"❌ Error during data analysis: {e}")

def example_monitoring():
    """Example 5: Monitor system status"""
    print("\n=== Example 5: System Monitoring ===")
    
    client = FinancialScraperClient()
    
    try:
        # Get current status
        status = client.get_status()
        
        print("🖥️  System Status:")
        print(f"   Status: {status.get('status', 'Unknown')}")
        print(f"   Uptime: {status.get('uptime', 'Unknown')}")
        
        if status.get('active_tasks'):
            print(f"   Active tasks: {len(status['active_tasks'])}")
            for task in status['active_tasks'][:3]:  # Show first 3
                print(f"     - {task.get('type', 'Unknown')}: {task.get('progress', 'N/A')}%")
        
        if status.get('scheduled_jobs'):
            print(f"   Scheduled jobs: {len(status['scheduled_jobs'])}")
        
        # Get recent data files
        data_files = client.get_data_files()
        recent_files = sorted(data_files)[-5:] if data_files else []
        
        print(f"\n📁 Recent Data Files ({len(recent_files)}):")
        for file in reversed(recent_files):
            print(f"   - {file}")
    
    except Exception as e:
        print(f"❌ Error during monitoring: {e}")

def main():
    """Run all examples"""
    print("🚀 Financial Data Webscraper - Example Usage")
    print("=" * 50)
    
    # Run examples in sequence
    example_basic_scraping()
    time.sleep(2)  # Small delay between examples
    
    example_advanced_scraping()
    time.sleep(2)
    
    example_scheduled_scraping()
    time.sleep(2)
    
    example_data_analysis()
    time.sleep(2)
    
    example_monitoring()
    
    print("\n✅ All examples completed!")
    print("\n💡 Tips:")
    print("   - Check the data/output/ directory for generated JSON files")
    print("   - Visit http://localhost:8000/docs for interactive API documentation")
    print("   - Monitor logs in the logs/ directory for detailed information")
    print("   - Use the scheduled scraping feature for continuous monitoring")

if __name__ == "__main__":
    main()