# Quick Start Guide

Get started with the Smart ML Wallet POC in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Create a `.env` file (or copy from `.env.example`):

```bash
# Backend API Configuration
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
```

### 3. Initialize Database

```bash
python -m database.init_db
```

## Running the System

### Option 1: Start All Servers Together (Recommended)

```bash
python start_all_servers.py
```

This will start all three servers automatically. Press `Ctrl+C` to stop all servers.

### Option 2: Start Servers Manually

Open three separate terminal windows:

**Terminal 1 - Backend API:**
```bash
python backend/main.py
```

**Terminal 2 - Device Server:**
```bash
python device_server/main.py
```

**Terminal 3 - Federated Server:**
```bash
python federated_server/main.py
```

## Running Tests

In a new terminal (with servers running):

```bash
python run_tests.py
```

Or run individual tests:

```bash
# Test single user workflow
python tests/test_single_user.py

# Test complete federated learning workflow
python tests/test_workflow.py
```

## What Happens During Tests

### Test Flow

1. **Health Checks**: Verify all servers are running
2. **Create Transactions**: Generate sample spending data
3. **Local Training**: Train GRU model on each device
4. **Weight Submission**: Send encrypted weights to federated server
5. **Aggregation**: FedAvg algorithm aggregates updates
6. **Privacy**: Differential privacy noise is applied
7. **Insights**: Generate personalized spending insights

### Expected Output

```
============================================================
SMART ML WALLET - FEDERATED LEARNING POC
Complete Workflow Test
============================================================

STEP 1: Testing Backend Server Health
============================================================
✓ Backend Status: healthy

STEP 2: Testing Device Server Health
============================================================
✓ Device Server Status: healthy

...

STEP 8: Requesting Insights for User: user_001
============================================================
✓ Generated 5 insights:

  📊 Your grocery spending is 18.3% higher than similar users in Bengaluru
     Category: grocery
     Your spending: ₹4,250.00

  📊 Your transport spending is 24.7% lower than similar users in Bengaluru
     Category: transport
     Your spending: ₹1,890.00

============================================================
✅ WORKFLOW TEST COMPLETED!
============================================================
```

## API Documentation

Once servers are running, visit:

- Backend API: http://127.0.0.1:8000/docs
- Device Server: http://127.0.0.1:8001/docs
- Federated Server: http://127.0.0.1:8002/docs

## Manual API Testing

### 1. Create a Transaction

```bash
curl -X POST http://127.0.0.1:8000/transactions \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_123",
    "amount": 1500.0,
    "category": "grocery",
    "timestamp": "2024-01-15T10:30:00",
    "geo_stamp": "Bengaluru",
    "description": "Weekly groceries"
  }'
```

### 2. Get User Transactions

```bash
curl http://127.0.0.1:8000/transactions/user_123
```

### 3. Trigger Local Training

```bash
curl -X POST http://127.0.0.1:8001/train/trigger \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_123",
    "conditions_met": "idle,charging,wifi"
  }'
```

### 4. Check Aggregation Status

```bash
curl http://127.0.0.1:8002/aggregate/status
```

### 5. Get Privacy Metrics

```bash
curl http://127.0.0.1:8002/privacy/metrics
```

### 6. Request Insights

```bash
curl -X POST http://127.0.0.1:8000/insights/request \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_123",
    "geo_stamp": "Bengaluru"
  }'
```

## Understanding the Results

### Training Metrics

- **Loss**: Mean Squared Error of predictions (lower is better)
- **MAE**: Mean Absolute Error (lower is better)
- **Samples**: Number of transactions used for training

### Privacy Metrics

- **Epsilon Spent**: Privacy budget consumed (lower is more private)
- **Delta**: Probability of privacy breach (very small)
- **Privacy Remaining**: How much budget is left

### Insights

Insights compare your spending against aggregated statistics:
- **% Higher/Lower**: Relative to peer group average
- **Percentile**: Your ranking among peers (25th, 50th, 75th)
- **Category**: Spending category being compared

## Troubleshooting

### Servers Won't Start

**Issue**: Port already in use

**Solution**: Change ports in `.env` file or kill existing processes:
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac
lsof -ti:8000 | xargs kill -9
```

### Training Fails

**Issue**: Not enough data

**Solution**: Create more transactions (minimum 15-20 for meaningful training)

### No Insights Generated

**Issue**: Aggregated data not available

**Solution**: Run multiple training sessions to populate aggregated statistics

### Import Errors

**Issue**: Missing dependencies

**Solution**: Reinstall requirements:
```bash
pip install -r requirements.txt --upgrade
```

## Next Steps

1. **Explore the Code**: Check out `ARCHITECTURE.md` for detailed explanations
2. **Add More Users**: Test with multiple users to see federated learning in action
3. **Try Different Models**: Change `MODEL_TYPE` in `.env` to experiment
4. **Customize Insights**: Modify `utils/insights_generator.py` for different comparisons
5. **Add New Categories**: Extend transaction categories in the system

## Key Concepts

### Federated Learning
Your data stays on your device. Only model updates (weights) are shared.

### Differential Privacy
Mathematical guarantee that your individual data cannot be reverse-engineered from the global model.

### On-Device Training
Training happens locally on your device when idle, charging, and on WiFi.

### Smart Insights
AI compares your spending to aggregated statistics while keeping your data private.

## Support

For issues or questions:
1. Check `ARCHITECTURE.md` for detailed documentation
2. Review test files in `tests/` for usage examples
3. Examine the code - it's well-commented!

## Performance Tips

- **Faster Training**: Reduce `EPOCHS` in `.env` (trade-off: less accuracy)
- **Better Accuracy**: Increase `GRU_UNITS` (trade-off: slower, larger model)
- **More Privacy**: Lower `DP_EPSILON` (trade-off: noisier results)
- **Less Privacy, Better Insights**: Increase `DP_EPSILON` (not recommended)

Enjoy exploring privacy-preserving machine learning! 🚀
