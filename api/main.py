"""
Main FastAPI application for the Financial Webscraper
"""

import os
import sys
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import schedule
import threading
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config
from scrapers.financial_scrapers import YahooFinanceScraper, AlphaVantageScraper, FinnhubScraper
from scrapers.social_scrapers import SocialMediaAggregator
from scrapers.news_scrapers import NewsAggregator
from utils.data_processing import DataAggregator
from models.ml_models import ModelManager
from utils.helpers import setup_logging, save_json, FileManager

# Pydantic models for API
class ScrapeRequest(BaseModel):
    symbols: Optional[List[str]] = None
    include_social: bool = True
    include_news: bool = True
    include_predictions: bool = True
    period: str = "1y"

class ScrapeResponse(BaseModel):
    status: str
    message: str
    timestamp: str
    data_file: Optional[str] = None
    summary: Optional[Dict] = None

class ScheduleRequest(BaseModel):
    symbols: Optional[List[str]] = None
    interval_minutes: int = 60
    include_social: bool = True
    include_news: bool = True
    include_predictions: bool = True

# Initialize FastAPI app
app = FastAPI(
    title="Financial Data Webscraper API",
    description="Comprehensive financial data scraping with ML analysis",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
config = Config()
logger = setup_logging(config)
file_manager = FileManager(os.path.join(os.path.dirname(__file__), '..', 'data'))

# Initialize scrapers and processors
financial_scrapers = {
    'yahoo': YahooFinanceScraper(config),
    'alpha_vantage': AlphaVantageScraper(config),
    'finnhub': FinnhubScraper(config)
}

social_aggregator = SocialMediaAggregator(config)
news_aggregator = NewsAggregator(config)
data_aggregator = DataAggregator(config)
model_manager = ModelManager(config)

# Load models on startup
models_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
model_manager.load_all_models(models_dir)

# Background task scheduler
scheduler_thread = None
scheduled_jobs = {}

class FinancialWebscraper:
    """Main webscraper orchestrator"""
    
    def __init__(self):
        self.is_running = False
        self.current_job_id = None
    
    async def scrape_all_data(self, symbols: List[str] = None, include_social: bool = True, 
                            include_news: bool = True, include_predictions: bool = True,
                            period: str = "1y") -> Dict[str, Any]:
        """Scrape data from all sources"""
        
        if not symbols:
            symbols = config.DEFAULT_SYMBOLS
        
        self.is_running = True
        start_time = datetime.now()
        
        try:
            logger.info(f"Starting data scraping for symbols: {symbols}")
            
            # Initialize results structure
            results = {
                'financial_data': {'data': [], 'errors': []},
                'social_data': {'data': [], 'errors': []},
                'news_data': {'data': [], 'errors': []},
                'ml_predictions': {},
                'metadata': {
                    'start_time': start_time.isoformat(),
                    'symbols': symbols,
                    'sources_enabled': {
                        'financial': True,
                        'social': include_social,
                        'news': include_news,
                        'predictions': include_predictions
                    }
                }
            }
            
            # Create thread pool for parallel scraping
            with ThreadPoolExecutor(max_workers=4) as executor:
                # Financial data scraping
                financial_futures = []
                for name, scraper in financial_scrapers.items():
                    if config.FINANCIAL_SOURCES.get(name, {}).get('enabled', False):
                        future = executor.submit(scraper.scrape, symbols, period=period)
                        financial_futures.append((name, future))
                
                # Social media scraping
                social_future = None
                if include_social:
                    social_future = executor.submit(social_aggregator.scrape_all, symbols)
                
                # News scraping
                news_future = None
                if include_news:
                    news_future = executor.submit(news_aggregator.scrape_all, symbols)
                
                # Collect financial data results
                for name, future in financial_futures:
                    try:
                        data = future.result(timeout=300)  # 5 minute timeout
                        results['financial_data']['data'].extend(data.get('data', []))
                        results['financial_data']['errors'].extend(data.get('errors', []))
                        logger.info(f"Collected {len(data.get('data', []))} records from {name}")
                    except Exception as e:
                        logger.error(f"Error collecting data from {name}: {e}")
                        results['financial_data']['errors'].append(f"Error from {name}: {str(e)}")
                
                # Collect social media results
                if social_future:
                    try:
                        results['social_data'] = social_future.result(timeout=300)
                        logger.info(f"Collected {len(results['social_data'].get('data', []))} social media records")
                    except Exception as e:
                        logger.error(f"Error collecting social media data: {e}")
                        results['social_data']['errors'].append(f"Social media error: {str(e)}")
                
                # Collect news results
                if news_future:
                    try:
                        results['news_data'] = news_future.result(timeout=300)
                        logger.info(f"Collected {len(results['news_data'].get('data', []))} news records")
                    except Exception as e:
                        logger.error(f"Error collecting news data: {e}")
                        results['news_data']['errors'].append(f"News error: {str(e)}")
            
            # Process and aggregate data
            aggregated_data = data_aggregator.aggregate_all_data(
                results['financial_data'],
                results['social_data'],
                results['news_data']
            )
            
            # Run ML predictions if requested
            if include_predictions:
                try:
                    # Prepare text data for sentiment analysis
                    text_data = []
                    for item in results['social_data'].get('data', []):
                        for field in ['title', 'content', 'text', 'body']:
                            if field in item and item[field]:
                                text_data.append(item[field])
                    
                    for item in results['news_data'].get('data', []):
                        for field in ['title', 'content', 'description', 'summary']:
                            if field in item and item[field]:
                                text_data.append(item[field])
                    
                    # Run predictions
                    predictions = model_manager.predict_all(results['financial_data'], text_data)
                    results['ml_predictions'] = predictions
                    logger.info("ML predictions completed")
                    
                except Exception as e:
                    logger.error(f"Error running ML predictions: {e}")
                    results['ml_predictions'] = {'error': str(e)}
            
            # Add final metadata
            end_time = datetime.now()
            results['metadata'].update({
                'end_time': end_time.isoformat(),
                'duration_seconds': (end_time - start_time).total_seconds(),
                'total_financial_records': len(results['financial_data'].get('data', [])),
                'total_social_records': len(results['social_data'].get('data', [])),
                'total_news_records': len(results['news_data'].get('data', [])),
                'total_errors': (len(results['financial_data'].get('errors', [])) + 
                               len(results['social_data'].get('errors', [])) + 
                               len(results['news_data'].get('errors', []))),
                'aggregated_data': aggregated_data
            })
            
            logger.info(f"Data scraping completed in {results['metadata']['duration_seconds']:.2f} seconds")
            return results
            
        except Exception as e:
            logger.error(f"Error in scrape_all_data: {e}")
            raise
        finally:
            self.is_running = False
    
    def save_results(self, results: Dict[str, Any], filename: str = None) -> str:
        """Save scraping results to JSON file"""
        try:
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"financial_data_{timestamp}.json"
            
            filepath = file_manager.get_file_path('output', filename)
            success = save_json(results, filepath)
            
            if success:
                logger.info(f"Results saved to {filepath}")
                return filepath
            else:
                raise Exception("Failed to save results")
                
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise

# Global webscraper instance
webscraper = FinancialWebscraper()

@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    logger.info("Starting Financial Webscraper API")
    
    # Create necessary directories
    os.makedirs('logs', exist_ok=True)
    
    # Clean up old files
    file_manager.cleanup_old_files(config.DATA_PROCESSING['max_age_days'])
    
    logger.info("API startup completed")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Financial Webscraper API")
    
    # Stop scheduler if running
    global scheduler_thread
    if scheduler_thread and scheduler_thread.is_alive():
        scheduler_thread.join(timeout=5)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Financial Webscraper API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "is_scraping": webscraper.is_running
    }

@app.post("/scrape", response_model=ScrapeResponse)
async def scrape_data(request: ScrapeRequest, background_tasks: BackgroundTasks):
    """Scrape financial data"""
    
    if webscraper.is_running:
        raise HTTPException(status_code=409, detail="Scraping job already in progress")
    
    try:
        # Start scraping
        results = await webscraper.scrape_all_data(
            symbols=request.symbols,
            include_social=request.include_social,
            include_news=request.include_news,
            include_predictions=request.include_predictions,
            period=request.period
        )
        
        # Save results
        filepath = webscraper.save_results(results)
        
        # Create summary
        summary = {
            'symbols_processed': len(request.symbols) if request.symbols else len(config.DEFAULT_SYMBOLS),
            'total_records': (
                results['metadata']['total_financial_records'] +
                results['metadata']['total_social_records'] +
                results['metadata']['total_news_records']
            ),
            'duration_seconds': results['metadata']['duration_seconds'],
            'errors_count': results['metadata']['total_errors']
        }
        
        return ScrapeResponse(
            status="success",
            message="Data scraping completed successfully",
            timestamp=datetime.now().isoformat(),
            data_file=os.path.basename(filepath),
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Error in scrape endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def get_status():
    """Get current scraping status"""
    return {
        "is_running": webscraper.is_running,
        "current_job_id": webscraper.current_job_id,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/data/files")
async def list_data_files():
    """List available data files"""
    try:
        output_dir = file_manager.get_file_path('output', '')
        files = []
        
        if os.path.exists(output_dir):
            for filename in os.listdir(output_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(output_dir, filename)
                    stat = os.stat(filepath)
                    files.append({
                        'filename': filename,
                        'size_bytes': stat.st_size,
                        'created': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat()
                    })
        
        return {
            'files': sorted(files, key=lambda x: x['modified'], reverse=True),
            'total_files': len(files)
        }
        
    except Exception as e:
        logger.error(f"Error listing files: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/data/file/{filename}")
async def get_data_file(filename: str):
    """Get a specific data file"""
    try:
        filepath = file_manager.get_file_path('output', filename)
        
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="File not found")
        
        # Load and return JSON data
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")
    except Exception as e:
        logger.error(f"Error retrieving file {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/schedule")
async def schedule_scraping(request: ScheduleRequest):
    """Schedule periodic scraping"""
    try:
        global scheduled_jobs
        
        job_id = f"job_{len(scheduled_jobs) + 1}"
        
        # Create scheduled job
        def run_scheduled_scrape():
            try:
                asyncio.run(webscraper.scrape_all_data(
                    symbols=request.symbols,
                    include_social=request.include_social,
                    include_news=request.include_news,
                    include_predictions=request.include_predictions
                ))
            except Exception as e:
                logger.error(f"Error in scheduled scrape: {e}")
        
        # Schedule the job
        schedule.every(request.interval_minutes).minutes.do(run_scheduled_scrape)
        
        scheduled_jobs[job_id] = {
            'interval_minutes': request.interval_minutes,
            'symbols': request.symbols,
            'created': datetime.now().isoformat(),
            'status': 'active'
        }
        
        # Start scheduler thread if not running
        global scheduler_thread
        if not scheduler_thread or not scheduler_thread.is_alive():
            def run_scheduler():
                while True:
                    schedule.run_pending()
                    time.sleep(1)
            
            scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
            scheduler_thread.start()
        
        return {
            'status': 'success',
            'job_id': job_id,
            'message': f'Scraping scheduled every {request.interval_minutes} minutes',
            'next_run': 'In approximately {} minutes'.format(request.interval_minutes)
        }
        
    except Exception as e:
        logger.error(f"Error scheduling scraping: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/schedule/jobs")
async def list_scheduled_jobs():
    """List all scheduled jobs"""
    return {
        'jobs': scheduled_jobs,
        'total_jobs': len(scheduled_jobs)
    }

@app.delete("/schedule/jobs/{job_id}")
async def cancel_scheduled_job(job_id: str):
    """Cancel a scheduled job"""
    if job_id not in scheduled_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    try:
        # Clear all scheduled jobs (simple approach)
        schedule.clear()
        
        # Mark job as cancelled
        scheduled_jobs[job_id]['status'] = 'cancelled'
        
        return {
            'status': 'success',
            'message': f'Job {job_id} cancelled successfully'
        }
        
    except Exception as e:
        logger.error(f"Error cancelling job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config")
async def get_config():
    """Get current configuration"""
    return {
        'default_symbols': config.DEFAULT_SYMBOLS,
        'financial_sources': config.FINANCIAL_SOURCES,
        'social_media_sources': config.SOCIAL_MEDIA_SOURCES,
        'news_sources': config.NEWS_SOURCES,
        'model_config': config.MODEL_CONFIG
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )