"""Factory for creating different model types."""

from typing import Type, Dict, Any
from models.base_model import BaseModel, TENSORFLOW_AVAILABLE

# Import models based on availability
if TENSORFLOW_AVAILABLE:
    from models.gru_model import GRUModel
else:
    GRUModel = None

from models.mock_model import MockModel


class ModelFactory:
    """Factory class to create model instances."""
    
    _models: Dict[str, Type[BaseModel]] = {
        'mock': MockModel,  # Always available
    }
    
    # Add TensorFlow models if available
    if TENSORFLOW_AVAILABLE and GRUModel is not None:
        _models['gru'] = GRUModel
        # Easy to add more models:
        # 'lstm': LSTMModel,
        # 'transformer': TransformerModel,
    else:
        # Fallback to mock if TensorFlow not available
        _models['gru'] = MockModel
    
    @classmethod
    def create_model(cls, model_type: str, **kwargs) -> BaseModel:
        """
        Create a model instance based on type.
        
        Args:
            model_type: Type of model ('gru', 'lstm', etc.)
            **kwargs: Model-specific parameters
            
        Returns:
            Model instance
        """
        model_type = model_type.lower()
        
        if model_type not in cls._models:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available types: {list(cls._models.keys())}"
            )
        
        model_class = cls._models[model_type]
        return model_class(**kwargs)
    
    @classmethod
    def register_model(cls, model_type: str, model_class: Type[BaseModel]):
        """
        Register a new model type.
        
        Args:
            model_type: Name of the model type
            model_class: Model class (must inherit from BaseModel)
        """
        if not issubclass(model_class, BaseModel):
            raise ValueError("Model class must inherit from BaseModel")
        
        cls._models[model_type] = model_class
    
    @classmethod
    def get_available_models(cls) -> list:
        """Get list of available model types."""
        return list(cls._models.keys())

