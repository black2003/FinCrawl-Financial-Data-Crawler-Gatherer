"""
Training script for ML models
Run this script to train and save all machine learning models
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import argparse

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config
from models.ml_models import PricePredictionModel, TrendAnalysisModel, SentimentAnalysisModel
from utils.helpers import setup_logging, save_json

class ModelTrainer:
    """Main class for training all ML models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logging(config)
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Initialize models
        self.price_model = PricePredictionModel(config)
        self.trend_model = TrendAnalysisModel(config)
        self.sentiment_model = SentimentAnalysisModel(config)
        
    def collect_training_data(self, symbols: list = None, period: str = "2y") -> dict:
        """Collect historical data for training"""
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        training_data = {}
        
        self.logger.info(f"Collecting training data for {len(symbols)} symbols")
        
        for symbol in symbols:
            try:
                self.logger.info(f"Downloading data for {symbol}")
                
                # Download historical data
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period=period)
                
                if not hist.empty:
                    # Reset index to get date as column
                    hist.reset_index(inplace=True)
                    hist['Date'] = pd.to_datetime(hist['Date'])
                    
                    # Rename columns to lowercase
                    hist.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
                    
                    # Keep only required columns
                    hist = hist[['date', 'open', 'high', 'low', 'close', 'volume']]
                    
                    training_data[symbol] = hist
                    self.logger.info(f"Collected {len(hist)} data points for {symbol}")
                
            except Exception as e:
                self.logger.error(f"Error collecting data for {symbol}: {e}")
        
        return training_data
    
    def train_price_prediction_models(self, training_data: dict) -> bool:
        """Train price prediction models for all symbols"""
        self.logger.info("Training price prediction models")
        
        success_count = 0
        total_count = len(training_data)
        
        for symbol, data in training_data.items():
            try:
                self.logger.info(f"Training price model for {symbol}")
                
                if len(data) < 100:  # Need minimum data for LSTM
                    self.logger.warning(f"Insufficient data for {symbol}, skipping")
                    continue
                
                # Train model
                success = self.price_model.train(data, epochs=30, batch_size=16)
                
                if success:
                    # Save model with symbol-specific name
                    model_path = os.path.join(self.models_dir, f'price_model_{symbol}.pth')
                    self.price_model.save_model(model_path)
                    success_count += 1
                    self.logger.info(f"Successfully trained and saved price model for {symbol}")
                
            except Exception as e:
                self.logger.error(f"Error training price model for {symbol}: {e}")
        
        self.logger.info(f"Price model training completed: {success_count}/{total_count} successful")
        return success_count > 0
    
    def train_trend_analysis_models(self, training_data: dict) -> bool:
        """Train trend analysis models for all symbols"""
        self.logger.info("Training trend analysis models")
        
        success_count = 0
        total_count = len(training_data)
        
        for symbol, data in training_data.items():
            try:
                self.logger.info(f"Training trend model for {symbol}")
                
                if len(data) < 50:  # Need minimum data for trend analysis
                    self.logger.warning(f"Insufficient data for {symbol}, skipping")
                    continue
                
                # Train model
                success = self.trend_model.train(data)
                
                if success:
                    # Save model with symbol-specific name
                    model_path = os.path.join(self.models_dir, f'trend_model_{symbol}.pkl')
                    self.trend_model.save_model(model_path)
                    success_count += 1
                    self.logger.info(f"Successfully trained and saved trend model for {symbol}")
                
            except Exception as e:
                self.logger.error(f"Error training trend model for {symbol}: {e}")
        
        self.logger.info(f"Trend model training completed: {success_count}/{total_count} successful")
        return success_count > 0
    
    def prepare_sentiment_model(self) -> bool:
        """Prepare (download) the sentiment analysis model"""
        self.logger.info("Preparing sentiment analysis model")
        
        try:
            # Load the pre-trained model to ensure it's available
            success = self.sentiment_model.load_model()
            
            if success:
                # Save the model to our models directory
                model_path = os.path.join(self.models_dir, 'sentiment_model')
                os.makedirs(model_path, exist_ok=True)
                self.sentiment_model.save_model(model_path)
                self.logger.info("Sentiment model prepared successfully")
                return True
            else:
                self.logger.error("Failed to load sentiment model")
                return False
                
        except Exception as e:
            self.logger.error(f"Error preparing sentiment model: {e}")
            return False
    
    def create_training_report(self, training_data: dict) -> dict:
        """Create a training report"""
        report = {
            'training_timestamp': datetime.now().isoformat(),
            'symbols_trained': list(training_data.keys()),
            'total_symbols': len(training_data),
            'data_summary': {},
            'model_files': []
        }
        
        # Add data summary
        for symbol, data in training_data.items():
            report['data_summary'][symbol] = {
                'data_points': len(data),
                'date_range': {
                    'start': str(data['date'].min()),
                    'end': str(data['date'].max())
                }
            }
        
        # List saved model files
        try:
            for file in os.listdir(self.models_dir):
                if file.endswith(('.pth', '.pkl')) or os.path.isdir(os.path.join(self.models_dir, file)):
                    report['model_files'].append(file)
        except:
            pass
        
        return report
    
    def run_full_training(self, symbols: list = None, period: str = "2y") -> bool:
        """Run complete training pipeline"""
        self.logger.info("Starting full model training pipeline")
        
        try:
            # Step 1: Collect training data
            training_data = self.collect_training_data(symbols, period)
            
            if not training_data:
                self.logger.error("No training data collected")
                return False
            
            # Step 2: Train price prediction models
            price_success = self.train_price_prediction_models(training_data)
            
            # Step 3: Train trend analysis models
            trend_success = self.train_trend_analysis_models(training_data)
            
            # Step 4: Prepare sentiment model
            sentiment_success = self.prepare_sentiment_model()
            
            # Step 5: Create training report
            report = self.create_training_report(training_data)
            report['training_results'] = {
                'price_models': price_success,
                'trend_models': trend_success,
                'sentiment_model': sentiment_success
            }
            
            # Save training report
            report_path = os.path.join(self.models_dir, 'training_report.json')
            save_json(report, report_path)
            
            # Overall success
            overall_success = any([price_success, trend_success, sentiment_success])
            
            if overall_success:
                self.logger.info("Model training pipeline completed successfully")
            else:
                self.logger.error("Model training pipeline failed")
            
            return overall_success
            
        except Exception as e:
            self.logger.error(f"Error in training pipeline: {e}")
            return False

def main():
    """Main function for running training"""
    parser = argparse.ArgumentParser(description='Train financial ML models')
    parser.add_argument('--symbols', nargs='+', help='Stock symbols to train on', default=None)
    parser.add_argument('--period', type=str, help='Data period (1y, 2y, 5y, max)', default='2y')
    parser.add_argument('--models', nargs='+', help='Models to train (price, trend, sentiment, all)', default=['all'])
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = Config()
    
    # Initialize trainer
    trainer = ModelTrainer(config)
    
    # Run training based on arguments
    if 'all' in args.models:
        success = trainer.run_full_training(args.symbols, args.period)
    else:
        # Collect training data
        training_data = trainer.collect_training_data(args.symbols, args.period)
        success = True
        
        if 'price' in args.models:
            success &= trainer.train_price_prediction_models(training_data)
        
        if 'trend' in args.models:
            success &= trainer.train_trend_analysis_models(training_data)
        
        if 'sentiment' in args.models:
            success &= trainer.prepare_sentiment_model()
    
    if success:
        print("Training completed successfully!")
        print(f"Models saved to: {trainer.models_dir}")
    else:
        print("Training failed. Check logs for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()