# Smart ML Wallet - Federated Learning POC

A privacy-preserving smart wallet that provides AI-powered spending insights using federated learning and differential privacy.

## Architecture

This POC implements a two-server architecture:

1. **Backend API Server**: Handles transaction input and database storage
2. **Device Server**: Simulates on-device local training with lightweight GRU model
3. **Federated Learning Server**: Aggregates model updates with differential privacy

## Features

- Transaction data processing and storage
- Swappable ML models (default: GRU, easily extensible)
- Local model training triggered by conditions (idle, charging, wifi)
- Secure federated learning with FedAvg algorithm
- Differential privacy noise addition
- Smart spending insights generation
- Complete privacy preservation

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment file
cp .env.example .env

# Run database migrations
python -m database.init_db
```

## Running the Servers

```bash
# Terminal 1: Backend API
python backend/main.py

# Terminal 2: Device Server
python device_server/main.py

# Terminal 3: Federated Learning Server
python federated_server/main.py
```

## Testing

```bash
# Add sample transactions
python tests/test_workflow.py

# Test the complete federated learning workflow
python tests/test_federated_flow.py
```

## Project Structure

```
Core_Archi/
├── backend/              # Main backend API
├── device_server/        # On-device simulation
├── federated_server/     # Federated learning server
├── models/              # ML model definitions
├── database/            # Database models
├── utils/               # Utilities (DP, encryption)
├── tests/               # Test scripts
└── requirements.txt
```

## Insights Examples

- "Your grocery spending is 18% higher than similar families in Bengaluru"
- "Your food delivery spending is in the bottom 25% of your peer group"
- "Your transport costs are 42% lower than the average for your commute distance"

All while keeping your personal financial data completely private!
