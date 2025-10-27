"""Mock model for testing without TensorFlow."""

import numpy as np
from typing import Tuple, List, Dict, Any
from models.base_model import BaseModel
from datetime import datetime


class MockModel(BaseModel):
    """Mock model that simulates training without TensorFlow."""
    
    def __init__(self, input_shape: Tuple[int, int], output_dim: int, **kwargs):
        """Initialize mock model."""
        super().__init__(input_shape, output_dim, **kwargs)
        self.model_type = "mock"
        self.weights = [np.random.randn(10, 10) for _ in range(3)]  # Fake weights
        self.db_session = kwargs.get('db_session', None)
        self.user_id = kwargs.get('user_id', None)
        
    def build_model(self):
        """Build mock model (returns None, uses numpy arrays)."""
        print("[MockModel] Using mock model (TensorFlow not required)")
        return None
    
    def preprocess_data(self, transactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess transaction data using data pipeline architecture.
        
        Features: [income_bracket, household_size, city, merchant_category, 
                   avg_monthly_spend, peer_avg_spend, seasonality_factor, previous_month_diff]
        Target: spending_difference_percent
        """
        if not self.db_session or not self.user_id:
            print("⚠️  Warning: db_session and user_id required for new preprocessing")
            # Fallback to simple preprocessing
            return self._fallback_preprocessing(transactions)
        
        # Use data aggregation utility
        from utils.data_aggregation import DataAggregator
        
        X_features, y_targets = DataAggregator.aggregate_user_data(
            self.db_session, self.user_id, transactions
        )
        
        if len(X_features) == 0:
            return np.array([]).reshape(0, *self.input_shape), np.array([]).reshape(0, self.output_dim)
        
        # Create sequences
        X, y = [], []
        sequence_length = self.input_shape[0]
        
        if len(X_features) < sequence_length + 1:
            # Pad sequences
            for i in range(len(X_features)):
                if i == 0:
                    sequence = np.tile(X_features[i], (sequence_length, 1))
                else:
                    start_idx = max(0, i - sequence_length + 1)
                    sequence = X_features[start_idx:i+1]
                    if len(sequence) < sequence_length:
                        padding = np.tile(X_features[0], (sequence_length - len(sequence), 1))
                        sequence = np.vstack([padding, sequence])
                
                X.append(sequence)
                y.append(y_targets[i])
        else:
            for i in range(len(X_features) - sequence_length):
                X.append(X_features[i:i + sequence_length])
                y.append(y_targets[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def _fallback_preprocessing(self, transactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback preprocessing for backward compatibility."""
        if len(transactions) < self.input_shape[0] + 1:
            return np.array([]).reshape(0, *self.input_shape), np.array([]).reshape(0, self.output_dim)
        
        # Simple feature extraction with 8 features
        sorted_transactions = sorted(transactions, key=lambda x: x.get('timestamp', datetime.now()))
        
        features = []
        for txn in sorted_transactions:
            amount = float(txn.get('amount', 0))
            # Create 8 dummy features for compatibility
            feature_vec = [
                amount / 5000.0,  # normalized amount
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5  # dummy features
            ]
            features.append(feature_vec)
        
        features = np.array(features)
        
        X, y = [], []
        sequence_length = self.input_shape[0]
        
        for i in range(len(features) - sequence_length):
            X.append(features[i:i + sequence_length])
            y.append([features[i + sequence_length][0]])
        
        return np.array(X), np.array(y)
    
    def compile_model(self, learning_rate: float = 0.001):
        """Mock compile."""
        print("[MockModel] Model compiled (mock)")
        pass
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              epochs: int = 10, batch_size: int = 32, verbose: int = 0) -> Dict[str, Any]:
        """Mock training - just simulate results."""
        print(f"[MockModel] Simulating training on {len(X_train)} sequences...")
        
        # Simulate training loss decreasing
        initial_loss = 0.5
        final_loss = initial_loss * (0.9 ** epochs)
        
        return {
            'loss': float(final_loss),
            'mae': float(final_loss * 0.8),
            'val_loss': float(final_loss * 1.1)
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Mock prediction."""
        return np.random.randn(len(X), self.output_dim) * 0.5
    
    def get_weights(self) -> list:
        """Get mock weights."""
        return self.weights
    
    def set_weights(self, weights: list):
        """Set mock weights."""
        self.weights = weights
    
    def save_weights(self, filepath: str):
        """Save mock weights."""
        np.save(filepath, self.weights)
    
    def load_weights(self, filepath: str):
        """Load mock weights."""
        self.weights = np.load(filepath, allow_pickle=True)
    
    def get_config(self) -> Dict[str, Any]:
        """Get config."""
        config = super().get_config()
        config['note'] = 'Mock model - TensorFlow not required'
        return config



