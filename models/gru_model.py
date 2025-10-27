"""GRU model implementation for spending prediction."""

import numpy as np
import tensorflow as tf
from typing import Tuple, List, Dict, Any
from models.base_model import BaseModel
from datetime import datetime


class GRUModel(BaseModel):
    """GRU-based model for spending comparison prediction."""
    
    def __init__(self, input_shape: Tuple[int, int], output_dim: int, 
                 gru_units: int = 64, dropout: float = 0.2, **kwargs):
        """
        Initialize GRU model.
        
        Args:
            input_shape: Shape of input data (sequence_length, num_features=8)
            output_dim: Dimension of output (1 for spending_difference_percent)
            gru_units: Number of GRU units
            dropout: Dropout rate
        """
        super().__init__(input_shape, output_dim, **kwargs)
        self.gru_units = gru_units
        self.dropout = dropout
        self.model_type = "gru"
        self.db_session = kwargs.get('db_session', None)
        self.user_id = kwargs.get('user_id', None)
        
    def build_model(self) -> tf.keras.Model:
        """Build the GRU model architecture."""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=self.input_shape),
            tf.keras.layers.GRU(
                self.gru_units,
                return_sequences=True,
                dropout=self.dropout
            ),
            tf.keras.layers.GRU(
                self.gru_units // 2,
                dropout=self.dropout
            ),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(self.dropout),
            tf.keras.layers.Dense(self.output_dim, activation='linear')
        ])
        
        return model
    
    def preprocess_data(self, transactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess transaction data using data pipeline architecture.
        
        Features: [income_bracket, household_size, city, merchant_category, 
                   avg_monthly_spend, peer_avg_spend, seasonality_factor, previous_month_diff]
        Target: spending_difference_percent
        
        Args:
            transactions: List of transaction dictionaries
            
        Returns:
            X: Input sequences (num_sequences, sequence_length, num_features=8)
            y: Target values (num_sequences, output_dim=1)
        """
        if not self.db_session or not self.user_id:
            print("⚠️  Warning: db_session and user_id required for new preprocessing")
            # Fallback to simple preprocessing for backward compatibility
            return self._fallback_preprocessing(transactions)
        
        # Use data aggregation utility
        from utils.data_aggregation import DataAggregator
        
        X_features, y_targets = DataAggregator.aggregate_user_data(
            self.db_session, self.user_id, transactions
        )
        
        if len(X_features) == 0:
            return np.array([]).reshape(0, *self.input_shape), np.array([]).reshape(0, self.output_dim)
        
        # Create sequences for temporal learning
        X, y = [], []
        sequence_length = self.input_shape[0]
        
        if len(X_features) < sequence_length + 1:
            # Not enough data for sequences, use as single samples
            # Pad or replicate to create sequences
            for i in range(len(X_features)):
                if i == 0:
                    # Replicate first sample to fill sequence
                    sequence = np.tile(X_features[i], (sequence_length, 1))
                else:
                    # Use available history
                    start_idx = max(0, i - sequence_length + 1)
                    sequence = X_features[start_idx:i+1]
                    if len(sequence) < sequence_length:
                        # Pad with first sample
                        padding = np.tile(X_features[0], (sequence_length - len(sequence), 1))
                        sequence = np.vstack([padding, sequence])
                
                X.append(sequence)
                y.append(y_targets[i])
        else:
            # Create sliding window sequences
            for i in range(len(X_features) - sequence_length):
                X.append(X_features[i:i + sequence_length])
                y.append(y_targets[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def _fallback_preprocessing(self, transactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback preprocessing for backward compatibility."""
        if len(transactions) < self.input_shape[0] + 1:
            return np.array([]).reshape(0, *self.input_shape), np.array([]).reshape(0, self.output_dim)
        
        # Simple feature extraction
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
    
    def get_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        config = super().get_config()
        config.update({
            'gru_units': self.gru_units,
            'dropout': self.dropout
        })
        return config

