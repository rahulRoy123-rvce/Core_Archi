"""Setup environment file."""

env_content = """# Backend API Configuration
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8000

# Device Server Configuration
DEVICE_HOST=127.0.0.1
DEVICE_PORT=8001

# Federated Server Configuration
FEDERATED_HOST=127.0.0.1
FEDERATED_PORT=8002

# Database
DATABASE_URL=sqlite:///./wallet_data.db

# Model Configuration
MODEL_TYPE=gru
GRU_UNITS=64
SEQUENCE_LENGTH=10
BATCH_SIZE=32
EPOCHS=10

# Federated Learning
MIN_CLIENTS=1
DP_EPSILON=1.0
DP_DELTA=1e-5
NOISE_MULTIPLIER=1.1

# Training Schedule
TRAINING_CONDITIONS=idle,charging,wifi
"""

with open('.env', 'w') as f:
    f.write(env_content)

print("✓ .env file created successfully!")

