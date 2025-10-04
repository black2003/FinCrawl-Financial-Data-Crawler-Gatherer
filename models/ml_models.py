"""
Machine Learning and Deep Learning models for financial analysis
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import joblib
import pickle
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
import xgboost as xgb
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

from ..config.config import Config

class SentimentAnalysisModel:
    """Financial sentiment analysis using pre-trained FinBERT"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model_name = config.MODEL_CONFIG['sentiment_analysis']['model_name']
        self.max_length = config.MODEL_CONFIG['sentiment_analysis']['max_length']
        
        # Initialize tokenizer and model
        self.tokenizer = None
        self.model = None
        self.sentiment_pipeline = None
        
    def load_model(self):
        """Load pre-trained FinBERT model"""
        try:
            self.logger.info(f"Loading sentiment model: {self.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            
            # Create sentiment analysis pipeline
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True
            )
            
            self.logger.info("Sentiment model loaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading sentiment model: {e}")
            return False
    
    def predict(self, texts: List[str]) -> List[Dict]:
        """Predict sentiment for a list of texts"""
        if not self.sentiment_pipeline:
            if not self.load_model():
                return [{'label': 'neutral', 'score': 0.0} for _ in texts]
        
        try:
            results = []
            
            for text in texts:
                if not text or len(text.strip()) == 0:
                    results.append({'label': 'neutral', 'score': 0.0})
                    continue
                
                # Truncate text if too long
                if len(text) > self.max_length:
                    text = text[:self.max_length]
                
                # Get sentiment prediction
                prediction = self.sentiment_pipeline(text)
                
                # Find the highest scoring sentiment
                best_prediction = max(prediction[0], key=lambda x: x['score'])
                
                # Map FinBERT labels to our format
                label_mapping = {
                    'positive': 'positive',
                    'negative': 'negative',
                    'neutral': 'neutral'
                }
                
                result = {
                    'label': label_mapping.get(best_prediction['label'].lower(), 'neutral'),
                    'score': best_prediction['score'],
                    'confidence': best_prediction['score']
                }
                
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error predicting sentiment: {e}")
            return [{'label': 'neutral', 'score': 0.0} for _ in texts]
    
    def save_model(self, path: str):
        """Save the model to disk"""
        try:
            if self.model and self.tokenizer:
                self.model.save_pretrained(path)
                self.tokenizer.save_pretrained(path)
                self.logger.info(f"Sentiment model saved to {path}")
                return True
        except Exception as e:
            self.logger.error(f"Error saving sentiment model: {e}")
            return False

class LSTMPricePredictor(nn.Module):
    """LSTM model for stock price prediction"""
    
    def __init__(self, input_size: int, hidden_size: int = 50, num_layers: int = 2, output_size: int = 1):
        super(LSTMPricePredictor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        
        return out

class PricePredictionModel:
    """Price prediction model using LSTM"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.sequence_length = config.MODEL_CONFIG['price_prediction']['sequence_length']
        self.features = config.MODEL_CONFIG['price_prediction']['features']
        self.prediction_days = config.MODEL_CONFIG['price_prediction']['prediction_days']
        
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_trained = False
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LSTM training"""
        try:
            # Ensure we have the required features
            required_features = ['close']
            if not all(feature in df.columns for feature in required_features):
                raise ValueError(f"Missing required features: {required_features}")
            
            # Use available features
            available_features = [f for f in self.features if f in df.columns]
            if not available_features:
                available_features = ['close']
            
            # Prepare feature matrix
            data = df[available_features].values
            
            # Scale the data
            scaled_data = self.scaler.fit_transform(data)
            
            # Create sequences
            X, y = [], []
            for i in range(self.sequence_length, len(scaled_data)):
                X.append(scaled_data[i-self.sequence_length:i])
                y.append(scaled_data[i, 0])  # Predict close price (first feature)
            
            return np.array(X), np.array(y)
            
        except Exception as e:
            self.logger.error(f"Error preparing data: {e}")
            return np.array([]), np.array([])
    
    def train(self, df: pd.DataFrame, epochs: int = 50, batch_size: int = 32) -> bool:
        """Train the LSTM model"""
        try:
            self.logger.info("Training price prediction model")
            
            # Prepare data
            X, y = self.prepare_data(df)
            
            if len(X) == 0:
                self.logger.error("No data available for training")
                return False
            
            # Split data
            train_size = int(0.8 * len(X))
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train)
            y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
            X_test_tensor = torch.FloatTensor(X_test)
            y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)
            
            # Create data loaders
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            # Initialize model
            input_size = X.shape[2]
            self.model = LSTMPricePredictor(input_size)
            
            # Loss and optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            
            # Training loop
            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                if (epoch + 1) % 10 == 0:
                    avg_loss = total_loss / len(train_loader)
                    self.logger.info(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
            
            # Evaluate model
            self.model.eval()
            with torch.no_grad():
                test_predictions = self.model(X_test_tensor)
                test_loss = criterion(test_predictions, y_test_tensor)
                self.logger.info(f"Test Loss: {test_loss.item():.4f}")
            
            self.is_trained = True
            self.logger.info("Price prediction model training completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Error training price prediction model: {e}")
            return False
    
    def predict(self, df: pd.DataFrame, days_ahead: int = 1) -> Optional[float]:
        """Predict future price"""
        if not self.is_trained or not self.model:
            self.logger.error("Model not trained")
            return None
        
        try:
            # Prepare the last sequence for prediction
            available_features = [f for f in self.features if f in df.columns]
            if not available_features:
                available_features = ['close']
            
            data = df[available_features].tail(self.sequence_length).values
            scaled_data = self.scaler.transform(data)
            
            # Predict
            self.model.eval()
            with torch.no_grad():
                input_tensor = torch.FloatTensor(scaled_data).unsqueeze(0)
                prediction = self.model(input_tensor)
                
                # Inverse transform to get actual price
                prediction_scaled = prediction.numpy()
                
                # Create dummy array for inverse transform
                dummy = np.zeros((1, len(available_features)))
                dummy[0, 0] = prediction_scaled[0, 0]
                
                predicted_price = self.scaler.inverse_transform(dummy)[0, 0]
                
                return float(predicted_price)
                
        except Exception as e:
            self.logger.error(f"Error predicting price: {e}")
            return None
    
    def save_model(self, path: str):
        """Save the model and scaler"""
        try:
            if self.model and self.is_trained:
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'scaler': self.scaler,
                    'sequence_length': self.sequence_length,
                    'features': self.features
                }, path)
                self.logger.info(f"Price prediction model saved to {path}")
                return True
        except Exception as e:
            self.logger.error(f"Error saving price prediction model: {e}")
            return False
    
    def load_model(self, path: str):
        """Load the model and scaler"""
        try:
            checkpoint = torch.load(path)
            
            # Restore model architecture (need to know input size)
            # This is a simplified version - in practice, save architecture info
            input_size = len(self.features)
            self.model = LSTMPricePredictor(input_size)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            self.scaler = checkpoint['scaler']
            self.sequence_length = checkpoint['sequence_length']
            self.features = checkpoint['features']
            self.is_trained = True
            
            self.logger.info(f"Price prediction model loaded from {path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading price prediction model: {e}")
            return False

class TrendAnalysisModel:
    """Ensemble model for trend analysis"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.models = config.MODEL_CONFIG['trend_analysis']['models']
        
        # Initialize models
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.xgb_model = xgb.XGBClassifier(random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for trend analysis"""
        try:
            features_df = df.copy()
            
            # Calculate technical indicators
            if 'close' in features_df.columns:
                # Moving averages
                features_df['ma_5'] = features_df['close'].rolling(5).mean()
                features_df['ma_10'] = features_df['close'].rolling(10).mean()
                features_df['ma_20'] = features_df['close'].rolling(20).mean()
                
                # Price ratios
                features_df['price_ma5_ratio'] = features_df['close'] / features_df['ma_5']
                features_df['price_ma20_ratio'] = features_df['close'] / features_df['ma_20']
                
                # Volatility
                features_df['volatility'] = features_df['close'].rolling(10).std()
                
                # Returns
                features_df['return_1d'] = features_df['close'].pct_change(1)
                features_df['return_5d'] = features_df['close'].pct_change(5)
                
                # Volume indicators
                if 'volume' in features_df.columns:
                    features_df['volume_ma'] = features_df['volume'].rolling(10).mean()
                    features_df['volume_ratio'] = features_df['volume'] / features_df['volume_ma']
                
                # RSI
                delta = features_df['close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                rs = gain / loss
                features_df['rsi'] = 100 - (100 / (1 + rs))
            
            return features_df.dropna()
            
        except Exception as e:
            self.logger.error(f"Error preparing features: {e}")
            return pd.DataFrame()
    
    def create_labels(self, df: pd.DataFrame, future_days: int = 5) -> pd.Series:
        """Create trend labels (0: down, 1: up)"""
        try:
            future_returns = df['close'].shift(-future_days) / df['close'] - 1
            labels = (future_returns > 0).astype(int)
            return labels
            
        except Exception as e:
            self.logger.error(f"Error creating labels: {e}")
            return pd.Series()
    
    def train(self, df: pd.DataFrame) -> bool:
        """Train the ensemble model"""
        try:
            self.logger.info("Training trend analysis model")
            
            # Prepare features
            features_df = self.prepare_features(df)
            
            if len(features_df) < 50:  # Need minimum data for training
                self.logger.error("Insufficient data for training trend model")
                return False
            
            # Create labels
            labels = self.create_labels(features_df)
            
            # Select feature columns
            feature_columns = [col for col in features_df.columns 
                             if col not in ['close', 'open', 'high', 'low', 'volume', 'date']]
            
            X = features_df[feature_columns].fillna(0)
            y = labels
            
            # Remove rows where labels are NaN
            valid_idx = ~y.isna()
            X = X[valid_idx]
            y = y[valid_idx]
            
            if len(X) == 0:
                self.logger.error("No valid data for training")
                return False
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train Random Forest
            self.rf_model.fit(X_train, y_train)
            rf_pred = self.rf_model.predict(X_test)
            rf_accuracy = accuracy_score(y_test, rf_pred)
            
            # Train XGBoost
            self.xgb_model.fit(X_train, y_train)
            xgb_pred = self.xgb_model.predict(X_test)
            xgb_accuracy = accuracy_score(y_test, xgb_pred)
            
            self.logger.info(f"Random Forest Accuracy: {rf_accuracy:.4f}")
            self.logger.info(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
            
            # Store feature names for prediction
            self.feature_columns = feature_columns
            self.is_trained = True
            
            self.logger.info("Trend analysis model training completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Error training trend analysis model: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Optional[Dict]:
        """Predict trend direction"""
        if not self.is_trained:
            self.logger.error("Model not trained")
            return None
        
        try:
            # Prepare features
            features_df = self.prepare_features(df)
            
            if len(features_df) == 0:
                return None
            
            # Get the latest data point
            latest_features = features_df[self.feature_columns].fillna(0).iloc[-1:].values
            latest_scaled = self.scaler.transform(latest_features)
            
            # Get predictions from both models
            rf_pred = self.rf_model.predict(latest_scaled)[0]
            rf_proba = self.rf_model.predict_proba(latest_scaled)[0]
            
            xgb_pred = self.xgb_model.predict(latest_scaled)[0]
            xgb_proba = self.xgb_model.predict_proba(latest_scaled)[0]
            
            # Ensemble prediction (simple averaging)
            ensemble_proba = (rf_proba + xgb_proba) / 2
            ensemble_pred = np.argmax(ensemble_proba)
            
            return {
                'trend_direction': 'up' if ensemble_pred == 1 else 'down',
                'confidence': float(np.max(ensemble_proba)),
                'rf_prediction': 'up' if rf_pred == 1 else 'down',
                'xgb_prediction': 'up' if xgb_pred == 1 else 'down',
                'probabilities': {
                    'down': float(ensemble_proba[0]),
                    'up': float(ensemble_proba[1])
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error predicting trend: {e}")
            return None
    
    def save_model(self, path: str):
        """Save the ensemble model"""
        try:
            if self.is_trained:
                model_data = {
                    'rf_model': self.rf_model,
                    'xgb_model': self.xgb_model,
                    'scaler': self.scaler,
                    'feature_columns': self.feature_columns,
                    'is_trained': self.is_trained
                }
                
                with open(path, 'wb') as f:
                    pickle.dump(model_data, f)
                
                self.logger.info(f"Trend analysis model saved to {path}")
                return True
        except Exception as e:
            self.logger.error(f"Error saving trend analysis model: {e}")
            return False
    
    def load_model(self, path: str):
        """Load the ensemble model"""
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.rf_model = model_data['rf_model']
            self.xgb_model = model_data['xgb_model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = model_data['is_trained']
            
            self.logger.info(f"Trend analysis model loaded from {path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading trend analysis model: {e}")
            return False

class ModelManager:
    """Manager class for all ML models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize models
        self.sentiment_model = SentimentAnalysisModel(config)
        self.price_model = PricePredictionModel(config)
        self.trend_model = TrendAnalysisModel(config)
        
    def load_all_models(self, models_dir: str):
        """Load all trained models"""
        try:
            import os
            
            # Load sentiment model
            sentiment_path = os.path.join(models_dir, 'sentiment_model')
            if os.path.exists(sentiment_path):
                self.sentiment_model.load_model()
            
            # Load price prediction model
            price_path = os.path.join(models_dir, 'price_model.pth')
            if os.path.exists(price_path):
                self.price_model.load_model(price_path)
            
            # Load trend analysis model
            trend_path = os.path.join(models_dir, 'trend_model.pkl')
            if os.path.exists(trend_path):
                self.trend_model.load_model(trend_path)
            
            self.logger.info("All models loaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
            return False
    
    def predict_all(self, financial_data: Dict, text_data: List[str]) -> Dict:
        """Run predictions using all models"""
        try:
            results = {
                'sentiment_analysis': {},
                'price_predictions': {},
                'trend_analysis': {},
                'timestamp': datetime.now().isoformat()
            }
            
            # Sentiment analysis
            if text_data:
                sentiment_results = self.sentiment_model.predict(text_data)
                results['sentiment_analysis'] = {
                    'predictions': sentiment_results,
                    'summary': self._summarize_sentiment(sentiment_results)
                }
            
            # Financial predictions for each symbol
            for item in financial_data.get('data', []):
                symbol = item.get('symbol')
                if symbol and 'historical_data' in item:
                    # Convert to DataFrame
                    df = pd.DataFrame(item['historical_data'])
                    
                    if len(df) > 0:
                        # Price prediction
                        price_pred = self.price_model.predict(df)
                        
                        # Trend analysis
                        trend_pred = self.trend_model.predict(df)
                        
                        results['price_predictions'][symbol] = price_pred
                        results['trend_analysis'][symbol] = trend_pred
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in predict_all: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def _summarize_sentiment(self, sentiment_results: List[Dict]) -> Dict:
        """Summarize sentiment analysis results"""
        try:
            if not sentiment_results:
                return {}
            
            positive = sum(1 for s in sentiment_results if s['label'] == 'positive')
            negative = sum(1 for s in sentiment_results if s['label'] == 'negative')
            neutral = sum(1 for s in sentiment_results if s['label'] == 'neutral')
            total = len(sentiment_results)
            
            avg_confidence = np.mean([s['confidence'] for s in sentiment_results])
            
            return {
                'total_texts': total,
                'positive_count': positive,
                'negative_count': negative,
                'neutral_count': neutral,
                'positive_percentage': (positive / total) * 100 if total > 0 else 0,
                'negative_percentage': (negative / total) * 100 if total > 0 else 0,
                'neutral_percentage': (neutral / total) * 100 if total > 0 else 0,
                'average_confidence': float(avg_confidence)
            }
            
        except Exception as e:
            self.logger.error(f"Error summarizing sentiment: {e}")
            return {}