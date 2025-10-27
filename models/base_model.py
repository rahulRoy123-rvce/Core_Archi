"""Base model class for all ML models."""

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Dict, Any

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("⚠️  TensorFlow not available. Using mock models only.")


class BaseModel(ABC):
    """Abstract base class for all models to enable easy swapping."""
    
    def __init__(self, input_shape: Tuple[int, int], output_dim: int, **kwargs):
        """
        Initialize the base model.
        
        Args:
            input_shape: Shape of input data (sequence_length, num_features)
            output_dim: Dimension of output
            **kwargs: Additional model-specific parameters
        """
        self.input_shape = input_shape
        self.output_dim = output_dim
        self.model = None
        self.model_type = "base"
        
    @abstractmethod
    def build_model(self):
        """Build and return the model architecture."""
        pass
    
    @abstractmethod
    def preprocess_data(self, transactions: list) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess transaction data for training."""
        pass
    
    def compile_model(self, learning_rate: float = 0.001):
        """Compile the model with optimizer and loss function."""
        if self.model is None:
            self.model = self.build_model()
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              epochs: int = 10, batch_size: int = 32, verbose: int = 0) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            epochs: Number of epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.model is None:
            self.compile_model()
            
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            validation_split=0.2
        )
        
        return {
            'loss': float(history.history['loss'][-1]),
            'mae': float(history.history['mae'][-1]),
            'val_loss': float(history.history.get('val_loss', [0])[-1]) if history.history.get('val_loss') else None
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        return self.model.predict(X, verbose=0)
    
    def get_weights(self) -> list:
        """Get model weights."""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        return self.model.get_weights()
    
    def set_weights(self, weights: list):
        """Set model weights."""
        if self.model is None:
            self.build_model()
        self.model.set_weights(weights)
    
    def save_weights(self, filepath: str):
        """Save model weights to file."""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        self.model.save_weights(filepath)
    
    def load_weights(self, filepath: str):
        """Load model weights from file."""
        if self.model is None:
            self.model = self.build_model()
        self.model.load_weights(filepath)
    
    def get_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            'model_type': self.model_type,
            'input_shape': self.input_shape,
            'output_dim': self.output_dim
        }

