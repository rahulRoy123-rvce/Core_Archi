"""Configuration settings for the smart wallet system."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Configuration class for the application."""
    
    # Backend API Configuration
    BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
    BACKEND_PORT = int(os.getenv("BACKEND_PORT", 8000))
    BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
    
    # Device Server Configuration
    DEVICE_HOST = os.getenv("DEVICE_HOST", "127.0.0.1")
    DEVICE_PORT = int(os.getenv("DEVICE_PORT", 8001))
    DEVICE_URL = f"http://{DEVICE_HOST}:{DEVICE_PORT}"
    
    # Federated Server Configuration
    FEDERATED_HOST = os.getenv("FEDERATED_HOST", "127.0.0.1")
    FEDERATED_PORT = int(os.getenv("FEDERATED_PORT", 8002))
    FEDERATED_URL = f"http://{FEDERATED_HOST}:{FEDERATED_PORT}"
    
    # Database
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./wallet_data.db")
    
    # Model Configuration
    MODEL_TYPE = os.getenv("MODEL_TYPE", "gru")
    GRU_UNITS = int(os.getenv("GRU_UNITS", 64))
    SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", 10))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
    EPOCHS = int(os.getenv("EPOCHS", 10))
    
    # Federated Learning
    MIN_CLIENTS = int(os.getenv("MIN_CLIENTS", 1))
    DP_EPSILON = float(os.getenv("DP_EPSILON", 1.0))
    DP_DELTA = float(os.getenv("DP_DELTA", 1e-5))
    NOISE_MULTIPLIER = float(os.getenv("NOISE_MULTIPLIER", 1.1))
    
    # Training Schedule
    TRAINING_CONDITIONS = os.getenv("TRAINING_CONDITIONS", "idle,charging,wifi")


config = Config()

