# Smart ML Wallet - Quick Reference Cheatsheet

## 🚀 Quick Start (30 seconds)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Init DB
python -m database.init_db

# 3. Start all servers
python start_all_servers.py

# 4. Run tests (in new terminal)
python run_tests.py
```

## 📡 Server URLs

| Server | URL | Port |
|--------|-----|------|
| Backend API | http://127.0.0.1:8000 | 8000 |
| Device Server | http://127.0.0.1:8001 | 8001 |
| Federated Server | http://127.0.0.1:8002 | 8002 |

## 🔧 API Endpoints

### Backend API (8000)

```bash
# Health check
GET /health

# Create transaction
POST /transactions
{
  "user_id": "user_123",
  "amount": 1500.0,
  "category": "grocery",
  "timestamp": "2024-01-15T10:30:00",
  "geo_stamp": "Bengaluru"
}

# Get user transactions
GET /transactions/{user_id}

# Request insights
POST /insights/request
{
  "user_id": "user_123",
  "geo_stamp": "Bengaluru"
}
```

### Device Server (8001)

```bash
# Trigger training
POST /train/trigger
{
  "user_id": "user_123",
  "conditions_met": "idle,charging,wifi"
}

# Local inference
POST /inference/local?user_id=user_123

# Model status
GET /model/status/{user_id}
```

### Federated Server (8002)

```bash
# Aggregation status
GET /aggregate/status

# Privacy metrics
GET /privacy/metrics

# Global model
GET /model/global
```

## 📊 Transaction Categories

- `grocery`
- `food_delivery`
- `transport`
- `healthcare`
- `clothing`
- `entertainment`
- `utilities`
- `other`

## ⚙️ Configuration (.env)

```bash
# Model
MODEL_TYPE=gru              # Model type (gru, lstm, transformer)
GRU_UNITS=64               # Number of GRU units
SEQUENCE_LENGTH=10         # Sequence length for training
EPOCHS=10                  # Training epochs
BATCH_SIZE=32              # Batch size

# Privacy
DP_EPSILON=1.0             # Privacy budget per round (lower = more private)
DP_DELTA=1e-5              # Privacy breach probability
NOISE_MULTIPLIER=1.1       # Noise scale multiplier

# Federated
MIN_CLIENTS=1              # Minimum clients for aggregation

# Training
TRAINING_CONDITIONS=idle,charging,wifi  # Conditions for training
```

## 🧪 Testing Commands

```bash
# All tests
python run_tests.py

# Single user test
python tests/test_single_user.py

# Complete workflow
python tests/test_workflow.py

# Manual test transaction
curl -X POST http://127.0.0.1:8000/transactions \
  -H "Content-Type: application/json" \
  -d '{"user_id":"test_user","amount":1500,"category":"grocery","timestamp":"2024-01-15T10:30:00","geo_stamp":"Bengaluru"}'
```

## 📁 Project Structure

```
Core_Archi/
├── backend/              # Backend API (8000)
├── device_server/        # Device simulation (8001)
├── federated_server/     # Federated learning (8002)
├── models/              # ML models (GRU, etc.)
├── database/            # Database layer
├── utils/               # DP, encryption, insights
├── tests/               # Test suite
└── *.py                 # Scripts & config
```

## 🔐 Privacy Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| ε (epsilon) | 1.0 | Privacy budget (lower = more private) |
| δ (delta) | 1e-5 | Probability of privacy breach |
| Noise Multiplier | 1.1 | Scale of Gaussian noise |
| Min Clients | 1 | Minimum for aggregation |

**Privacy Guarantee**: (1.0, 1e-5)-differential privacy per round

## 🎯 Common Tasks

### Add a new transaction

```python
import httpx
import asyncio

async def add_transaction():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://127.0.0.1:8000/transactions",
            json={
                "user_id": "user_001",
                "amount": 2500.0,
                "category": "grocery",
                "timestamp": "2024-01-15T14:30:00",
                "geo_stamp": "Bengaluru",
                "description": "Weekly shopping"
            }
        )
        print(response.json())

asyncio.run(add_transaction())
```

### Trigger training

```python
import httpx
import asyncio

async def trigger_training():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://127.0.0.1:8001/train/trigger",
            json={
                "user_id": "user_001",
                "conditions_met": "manual"
            }
        )
        print(response.json())

asyncio.run(trigger_training())
```

### Get insights

```python
import httpx
import asyncio

async def get_insights():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://127.0.0.1:8000/insights/request",
            json={
                "user_id": "user_001",
                "geo_stamp": "Bengaluru"
            }
        )
        print(response.json())

asyncio.run(get_insights())
```

## 🐛 Troubleshooting

### Port already in use
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac
lsof -ti:8000 | xargs kill -9
```

### Module not found
```bash
pip install -r requirements.txt --upgrade
```

### Database locked
```bash
rm wallet_data.db
python -m database.init_db
```

### Training fails (not enough data)
Create at least 15-20 transactions first

### No insights generated
Run training for multiple users first to populate aggregated data

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| Model size | ~50KB (GRU-64) |
| Training time | 5-10 seconds |
| Inference time | <100ms |
| Network usage | ~50-100KB per update |

## 🔄 Typical Workflow

1. **Setup**: Install dependencies, init DB
2. **Start servers**: Run all three servers
3. **Create data**: Add transactions for users
4. **Train**: Trigger local training
5. **Aggregate**: Federated server aggregates weights
6. **Insights**: Request personalized insights

## 📚 Documentation Files

| File | Description |
|------|-------------|
| `README.md` | Project overview |
| `QUICKSTART.md` | Quick start guide |
| `ARCHITECTURE.md` | Detailed architecture |
| `PROJECT_SUMMARY.md` | Executive summary |
| `SYSTEM_FLOW.md` | Visual diagrams |
| `CHEATSHEET.md` | This file! |

## 🔗 API Documentation (Swagger)

- Backend: http://127.0.0.1:8000/docs
- Device: http://127.0.0.1:8001/docs
- Federated: http://127.0.0.1:8002/docs

## 💡 Tips

- **Faster training**: Reduce `EPOCHS` in .env
- **Better accuracy**: Increase `GRU_UNITS`
- **More privacy**: Lower `DP_EPSILON`
- **Less privacy**: Increase `DP_EPSILON` (not recommended)
- **Test quickly**: Set `MIN_CLIENTS=1`
- **Production**: Set `MIN_CLIENTS=10+`

## 🎓 Key Concepts

**Federated Learning**: Train on device, share only model updates

**Differential Privacy**: Mathematical privacy guarantee (ε, δ)

**FedAvg**: Weighted average of client model updates

**On-Device Training**: Training happens locally when idle+charging+wifi

**Aggregated Insights**: Privacy-safe statistics for comparison

## ⚡ One-Liners

```bash
# Quick test with curl
curl http://127.0.0.1:8000/health

# Check if all servers running
curl http://127.0.0.1:8000/health && curl http://127.0.0.1:8001/health && curl http://127.0.0.1:8002/health

# View aggregation status
curl http://127.0.0.1:8002/aggregate/status | python -m json.tool

# View privacy metrics
curl http://127.0.0.1:8002/privacy/metrics | python -m json.tool
```

## 🚦 Status Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 201 | Created |
| 400 | Bad request |
| 404 | Not found |
| 500 | Server error |

## 📞 Support

1. Check documentation files
2. Review test files for examples
3. Examine code comments
4. Check API docs at /docs endpoints

---

**Quick Reference**: Keep this handy while developing! 🚀



