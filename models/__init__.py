"""ML Models for the wallet application."""

from models.base_model import BaseModel, TENSORFLOW_AVAILABLE
from models.mock_model import MockModel
from models.model_factory import ModelFactory

if TENSORFLOW_AVAILABLE:
    from models.gru_model import GRUModel
    __all__ = ['BaseModel', 'GRUModel', 'MockModel', 'ModelFactory', 'TENSORFLOW_AVAILABLE']
else:
    GRUModel = MockModel
    __all__ = ['BaseModel', 'MockModel', 'ModelFactory', 'TENSORFLOW_AVAILABLE']

