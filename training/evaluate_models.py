"""
Model evaluation and validation script
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config
from models.ml_models import PricePredictionModel, TrendAnalysisModel, SentimentAnalysisModel
from utils.helpers import setup_logging, save_json

class ModelEvaluator:
    """Evaluate trained models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logging(config)
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
        self.results_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
    def evaluate_price_models(self, symbols: list = None, test_period: str = "3mo") -> dict:
        """Evaluate price prediction models"""
        self.logger.info("Evaluating price prediction models")
        
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        evaluation_results = {}
        
        for symbol in symbols:
            try:
                # Load model
                model_path = os.path.join(self.models_dir, f'price_model_{symbol}.pth')
                if not os.path.exists(model_path):
                    self.logger.warning(f"No saved model found for {symbol}")
                    continue
                
                model = PricePredictionModel(self.config)
                if not model.load_model(model_path):
                    continue
                
                # Get test data
                ticker = yf.Ticker(symbol)
                test_data = ticker.history(period=test_period)
                
                if test_data.empty:
                    continue
                
                test_data.reset_index(inplace=True)
                test_data.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
                test_data = test_data[['date', 'open', 'high', 'low', 'close', 'volume']]
                
                # Make predictions
                predictions = []
                actual_prices = []
                
                # Use sliding window for evaluation
                for i in range(60, len(test_data)):  # Start after sequence_length
                    window_data = test_data.iloc[:i]
                    prediction = model.predict(window_data)
                    
                    if prediction is not None:
                        predictions.append(prediction)
                        actual_prices.append(test_data.iloc[i]['close'])
                
                if len(predictions) > 0:
                    # Calculate metrics
                    mse = mean_squared_error(actual_prices, predictions)
                    rmse = np.sqrt(mse)
                    mae = np.mean(np.abs(np.array(actual_prices) - np.array(predictions)))
                    mape = np.mean(np.abs((np.array(actual_prices) - np.array(predictions)) / np.array(actual_prices))) * 100
                    
                    evaluation_results[symbol] = {
                        'mse': float(mse),
                        'rmse': float(rmse),
                        'mae': float(mae),
                        'mape': float(mape),
                        'num_predictions': len(predictions),
                        'avg_actual_price': float(np.mean(actual_prices)),
                        'avg_predicted_price': float(np.mean(predictions))
                    }
                    
                    self.logger.info(f"Price model evaluation for {symbol}: RMSE={rmse:.2f}, MAPE={mape:.2f}%")
                
            except Exception as e:
                self.logger.error(f"Error evaluating price model for {symbol}: {e}")
        
        return evaluation_results
    
    def evaluate_trend_models(self, symbols: list = None, test_period: str = "6mo") -> dict:
        """Evaluate trend analysis models"""
        self.logger.info("Evaluating trend analysis models")
        
        if not symbols:
            symbols = self.config.DEFAULT_SYMBOLS
        
        evaluation_results = {}
        
        for symbol in symbols:
            try:
                # Load model
                model_path = os.path.join(self.models_dir, f'trend_model_{symbol}.pkl')
                if not os.path.exists(model_path):
                    self.logger.warning(f"No saved trend model found for {symbol}")
                    continue
                
                model = TrendAnalysisModel(self.config)
                if not model.load_model(model_path):
                    continue
                
                # Get test data
                ticker = yf.Ticker(symbol)
                test_data = ticker.history(period=test_period)
                
                if test_data.empty:
                    continue
                
                test_data.reset_index(inplace=True)
                test_data.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
                test_data = test_data[['date', 'open', 'high', 'low', 'close', 'volume']]
                
                # Prepare features and labels
                features_df = model.prepare_features(test_data)
                labels = model.create_labels(features_df, future_days=5)
                
                # Make predictions
                predictions = []
                actual_labels = []
                
                for i in range(50, len(features_df)):  # Need enough data for features
                    window_data = features_df.iloc[:i]
                    prediction = model.predict(window_data)
                    
                    if prediction is not None and i < len(labels) and not pd.isna(labels.iloc[i]):
                        pred_label = 1 if prediction['trend_direction'] == 'up' else 0
                        predictions.append(pred_label)
                        actual_labels.append(int(labels.iloc[i]))
                
                if len(predictions) > 0:
                    # Calculate metrics
                    accuracy = accuracy_score(actual_labels, predictions)
                    precision = precision_score(actual_labels, predictions, average='weighted', zero_division=0)
                    recall = recall_score(actual_labels, predictions, average='weighted', zero_division=0)
                    f1 = f1_score(actual_labels, predictions, average='weighted', zero_division=0)
                    
                    evaluation_results[symbol] = {
                        'accuracy': float(accuracy),
                        'precision': float(precision),
                        'recall': float(recall),
                        'f1_score': float(f1),
                        'num_predictions': len(predictions),
                        'actual_up_ratio': float(np.mean(actual_labels)),
                        'predicted_up_ratio': float(np.mean(predictions))
                    }
                    
                    self.logger.info(f"Trend model evaluation for {symbol}: Accuracy={accuracy:.3f}, F1={f1:.3f}")
                
            except Exception as e:
                self.logger.error(f"Error evaluating trend model for {symbol}: {e}")
        
        return evaluation_results
    
    def evaluate_sentiment_model(self, test_texts: list = None) -> dict:
        """Evaluate sentiment analysis model"""
        self.logger.info("Evaluating sentiment analysis model")
        
        if not test_texts:
            # Use some sample financial texts for testing
            test_texts = [
                "Stock prices are soaring as the company reports record profits",
                "The market crashed today amid fears of recession",
                "Earnings were in line with expectations, showing steady growth",
                "Investors are optimistic about the company's future prospects",
                "The stock fell sharply after disappointing quarterly results"
            ]
        
        try:
            model = SentimentAnalysisModel(self.config)
            if not model.load_model():
                return {'error': 'Failed to load sentiment model'}
            
            # Get predictions
            predictions = model.predict(test_texts)
            
            # Basic evaluation (since we don't have ground truth labels)
            evaluation_results = {
                'num_texts': len(test_texts),
                'predictions': predictions,
                'sentiment_distribution': {
                    'positive': sum(1 for p in predictions if p['label'] == 'positive'),
                    'negative': sum(1 for p in predictions if p['label'] == 'negative'),
                    'neutral': sum(1 for p in predictions if p['label'] == 'neutral')
                },
                'average_confidence': float(np.mean([p['confidence'] for p in predictions]))
            }
            
            self.logger.info(f"Sentiment model evaluation: Avg confidence={evaluation_results['average_confidence']:.3f}")
            
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"Error evaluating sentiment model: {e}")
            return {'error': str(e)}
    
    def create_evaluation_report(self, price_results: dict, trend_results: dict, sentiment_results: dict) -> dict:
        """Create comprehensive evaluation report"""
        report = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'price_model_evaluation': price_results,
            'trend_model_evaluation': trend_results,
            'sentiment_model_evaluation': sentiment_results,
            'summary': {}
        }
        
        # Add summary statistics
        if price_results:
            price_rmse_values = [r['rmse'] for r in price_results.values()]
            price_mape_values = [r['mape'] for r in price_results.values()]
            
            report['summary']['price_models'] = {
                'num_models': len(price_results),
                'avg_rmse': float(np.mean(price_rmse_values)),
                'avg_mape': float(np.mean(price_mape_values)),
                'best_model': min(price_results.items(), key=lambda x: x[1]['rmse'])[0]
            }
        
        if trend_results:
            trend_accuracy_values = [r['accuracy'] for r in trend_results.values()]
            trend_f1_values = [r['f1_score'] for r in trend_results.values()]
            
            report['summary']['trend_models'] = {
                'num_models': len(trend_results),
                'avg_accuracy': float(np.mean(trend_accuracy_values)),
                'avg_f1_score': float(np.mean(trend_f1_values)),
                'best_model': max(trend_results.items(), key=lambda x: x[1]['accuracy'])[0]
            }
        
        if sentiment_results and 'error' not in sentiment_results:
            report['summary']['sentiment_model'] = {
                'avg_confidence': sentiment_results.get('average_confidence', 0),
                'sentiment_distribution': sentiment_results.get('sentiment_distribution', {})
            }
        
        return report
    
    def run_full_evaluation(self, symbols: list = None) -> dict:
        """Run complete evaluation pipeline"""
        self.logger.info("Starting full model evaluation")
        
        try:
            # Evaluate all model types
            price_results = self.evaluate_price_models(symbols)
            trend_results = self.evaluate_trend_models(symbols)
            sentiment_results = self.evaluate_sentiment_model()
            
            # Create comprehensive report
            report = self.create_evaluation_report(price_results, trend_results, sentiment_results)
            
            # Save evaluation report
            report_path = os.path.join(self.results_dir, 'evaluation_report.json')
            save_json(report, report_path)
            
            self.logger.info("Model evaluation completed successfully")
            return report
            
        except Exception as e:
            self.logger.error(f"Error in evaluation pipeline: {e}")
            return {'error': str(e)}

def main():
    """Main function for running evaluation"""
    parser = argparse.ArgumentParser(description='Evaluate trained financial ML models')
    parser.add_argument('--symbols', nargs='+', help='Stock symbols to evaluate', default=None)
    parser.add_argument('--models', nargs='+', help='Models to evaluate (price, trend, sentiment, all)', default=['all'])
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = Config()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(config)
    
    # Run evaluation
    if 'all' in args.models:
        results = evaluator.run_full_evaluation(args.symbols)
    else:
        results = {}
        
        if 'price' in args.models:
            results['price_models'] = evaluator.evaluate_price_models(args.symbols)
        
        if 'trend' in args.models:
            results['trend_models'] = evaluator.evaluate_trend_models(args.symbols)
        
        if 'sentiment' in args.models:
            results['sentiment_model'] = evaluator.evaluate_sentiment_model()
    
    # Print summary
    if 'error' not in results:
        print("Evaluation completed successfully!")
        
        if 'summary' in results:
            summary = results['summary']
            
            if 'price_models' in summary:
                print(f"Price Models: {summary['price_models']['num_models']} models, "
                      f"Avg RMSE: {summary['price_models']['avg_rmse']:.2f}, "
                      f"Avg MAPE: {summary['price_models']['avg_mape']:.2f}%")
            
            if 'trend_models' in summary:
                print(f"Trend Models: {summary['trend_models']['num_models']} models, "
                      f"Avg Accuracy: {summary['trend_models']['avg_accuracy']:.3f}, "
                      f"Avg F1: {summary['trend_models']['avg_f1_score']:.3f}")
            
            if 'sentiment_model' in summary:
                print(f"Sentiment Model: Avg Confidence: {summary['sentiment_model']['avg_confidence']:.3f}")
        
        print(f"Detailed results saved to: {evaluator.results_dir}")
    else:
        print(f"Evaluation failed: {results['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()