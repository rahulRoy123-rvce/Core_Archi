# Smart ML Wallet - Architecture Documentation

## Overview

This is a Proof of Concept (POC) for a privacy-preserving smart wallet that provides AI-powered spending insights using **Federated Learning** and **Differential Privacy**.

## Key Features

- **Privacy-First Design**: User data never leaves their device in raw form
- **Federated Learning**: Learn from millions of users without seeing individual data
- **Differential Privacy**: Mathematical guarantee of privacy protection
- **Swappable ML Models**: Easy to experiment with different model architectures
- **Smart Insights**: AI-powered spending comparisons and recommendations

## Architecture Components

### 1. Backend API Server (`backend/`)

**Purpose**: Handle transaction input and database storage

**Responsibilities**:
- Receive transaction data from users
- Store transactions in database
- Provide transaction retrieval endpoints
- Generate insights using aggregated statistics
- Serve as the data layer for the system

**Key Endpoints**:
- `POST /transactions` - Create a new transaction
- `POST /transactions/batch` - Create multiple transactions
- `GET /transactions/{user_id}` - Retrieve user transactions
- `POST /insights/request` - Request personalized insights

### 2. Device Server (`device_server/`)

**Purpose**: Simulate on-device local training

**Responsibilities**:
- Manage local model training
- Check training conditions (idle, charging, wifi)
- Prepare local data for training
- Train lightweight ML models locally
- Send encrypted weight updates to federated server
- Perform local inference for insights

**Key Endpoints**:
- `POST /train/trigger` - Trigger local training
- `POST /inference/local` - Generate local insights
- `GET /model/status/{user_id}` - Get model status

**Training Conditions**:
The system trains only when specific conditions are met:
- Device is idle
- Device is charging
- Connected to WiFi

This ensures minimal impact on user experience and battery life.

### 3. Federated Learning Server (`federated_server/`)

**Purpose**: Aggregate model updates and maintain global model

**Responsibilities**:
- Receive encrypted model updates from devices
- Implement FedAvg (Federated Averaging) algorithm
- Apply differential privacy noise to aggregated weights
- Maintain global model state
- Track privacy budget
- Distribute updated global model to devices

**Key Endpoints**:
- `POST /aggregate/submit` - Submit client model update
- `GET /aggregate/status` - Get aggregation status
- `GET /model/global` - Retrieve global model
- `GET /privacy/metrics` - Get privacy metrics

## Data Flow

```
User Transaction → Backend API → Database
                                    ↓
                            Device Server retrieves data
                                    ↓
                            Local Model Training
                                    ↓
                            Weight Delta (Δw)
                                    ↓
                            Encryption + DP Noise
                                    ↓
                            Federated Server
                                    ↓
                            FedAvg Aggregation
                                    ↓
                            Global Model Update
                                    ↓
                            Distribute to all devices
                                    ↓
                            Local Inference → Insights
```

## ML Model Architecture

### Base Model Design

All models inherit from `BaseModel` class, making them easily swappable:

```python
class BaseModel(ABC):
    def build_model(self) -> tf.keras.Model
    def preprocess_data(self, transactions) -> (X, y)
    def train(self, X, y) -> metrics
    def get_weights() -> weights
    def set_weights(weights)
```

### GRU Model (Default)

**Architecture**:
```
Input (sequence_length=10, features=4)
    ↓
GRU Layer (64 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
GRU Layer (32 units)
    ↓
Dropout (0.2)
    ↓
Dense (32, activation='relu')
    ↓
Dense (output_dim, activation='linear')
```

**Features**:
- Amount (normalized)
- Category (encoded)
- Day of week
- Hour of day

**Why GRU?**
- Lightweight (32-64 units)
- Fast training on device
- Good for time-series data
- Lower memory footprint than LSTM

### Adding New Models

To add a new model type:

1. Create a new model class inheriting from `BaseModel`:
```python
class TransformerModel(BaseModel):
    def build_model(self):
        # Your transformer architecture
        pass
```

2. Register it in `ModelFactory`:
```python
ModelFactory.register_model('transformer', TransformerModel)
```

3. Update `.env`:
```
MODEL_TYPE=transformer
```

## Federated Learning Process

### 1. Local Training

Each device trains on its own data:
- Retrieves local transactions from database
- Preprocesses data into sequences
- Trains model for N epochs
- Computes weight updates (Δw)

### 2. Secure Aggregation

Weight updates are prepared for transmission:
- Serialize weights
- Apply encryption
- Send to federated server

### 3. FedAvg Algorithm

The server aggregates updates:

```python
# Weighted average based on number of samples
global_weights = Σ(n_i/N × weights_i)

where:
  n_i = number of samples for client i
  N = total samples across all clients
```

### 4. Differential Privacy

Add calibrated Gaussian noise to weights:

```python
noise = N(0, σ²)
σ = noise_multiplier × sensitivity × √(2×ln(1.25/δ)) / ε

where:
  ε (epsilon) = privacy budget (default: 1.0)
  δ (delta) = probability of privacy breach (default: 1e-5)
```

**Privacy Guarantee**: (ε, δ)-differential privacy

This ensures that:
- Individual contributions are mathematically protected
- Adversaries cannot determine if a user participated
- Privacy degrades gracefully with more training rounds

### 5. Model Distribution

Updated global model is distributed to all devices for next round.

## Database Schema

### Transaction Table
```sql
- id: INTEGER (primary key)
- user_id: STRING (indexed)
- amount: FLOAT
- category: STRING
- timestamp: DATETIME
- geo_stamp: STRING (location)
- description: STRING (optional)
```

### ModelVersion Table
```sql
- id: INTEGER (primary key)
- version: INTEGER
- model_type: STRING
- global_round: INTEGER
- num_clients: INTEGER
- performance_metrics: JSON
- created_at: DATETIME
```

### DeviceTrainingLog Table
```sql
- id: INTEGER (primary key)
- user_id: STRING
- model_version: INTEGER
- training_started: DATETIME
- training_completed: DATETIME
- num_samples: INTEGER
- loss: FLOAT
- conditions_met: STRING
```

### AggregatedInsights Table
```sql
- id: INTEGER (primary key)
- category: STRING
- geo_stamp: STRING
- demographic: STRING
- avg_spending: FLOAT
- percentile_25: FLOAT
- percentile_50: FLOAT
- percentile_75: FLOAT
- sample_count: INTEGER
- last_updated: DATETIME
```

## Insights Generation

Insights are generated by comparing user spending with aggregated statistics:

### Example Insights

1. **Category Comparison**:
   - "Your grocery spending is 18% higher than similar families in Bengaluru"

2. **Percentile Ranking**:
   - "Your food delivery spending is in the bottom 25% of your peer group"

3. **Distance-Based**:
   - "Your transport costs are 42% lower than average for your commute distance"

4. **Demographic Comparison**:
   - "You spend 29% less on clothing than people in your income bracket"

### How It Works

1. User's spending is calculated from local transactions
2. Aggregated statistics are retrieved from server
3. Comparison is performed locally
4. Insights are generated without sharing raw data

## Privacy Guarantees

### What's Protected

- **Individual Transactions**: Never sent to server
- **Spending Amounts**: Only learned in aggregate
- **Patterns**: Protected by differential privacy
- **Identity**: Decoupled from model updates

### What's Shared

- **Encrypted Model Updates**: Weight deltas only
- **Aggregate Statistics**: Noised averages and percentiles
- **Metadata**: Number of samples (for weighted averaging)

### Privacy Budget

- Total budget: 10.0 epsilon
- Per-round cost: 1.0 epsilon
- Maximum rounds: ~10 before refresh needed
- Can be configured in `.env`

## Configuration

All configuration is in `.env` file:

```bash
# Server Ports
BACKEND_PORT=8000
DEVICE_PORT=8001
FEDERATED_PORT=8002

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

# Training Conditions
TRAINING_CONDITIONS=idle,charging,wifi
```

## Performance Considerations

### Model Size
- GRU (64 units): ~50KB weights
- GRU (32 units): ~20KB weights
- Suitable for mobile devices

### Training Time
- 10 epochs on 50 transactions: ~5-10 seconds
- Depends on device capabilities
- Background training minimizes impact

### Network Usage
- Weight upload: ~50-100KB per update
- Compressed and encrypted
- Only during WiFi connection

### Battery Impact
- Training only when charging
- Background process with low priority
- Minimal impact on device performance

## Security Considerations

### Encryption
- Weights encrypted during transmission
- Uses Fernet (symmetric encryption)
- Key management per session

### Authentication
- User ID based authentication (POC)
- Should use OAuth/JWT in production
- Rate limiting on API endpoints

### Data Validation
- Input validation on all endpoints
- SQL injection protection (SQLAlchemy ORM)
- Type checking with Pydantic

## Testing

### Test Suite

1. **Single User Test**: Tests basic workflow for one user
2. **Multi-User Test**: Tests federated learning with multiple users
3. **Privacy Test**: Validates differential privacy implementation

### Running Tests

```bash
# Start all servers
python start_all_servers.py

# In another terminal, run tests
python run_tests.py

# Or run individual tests
python tests/test_single_user.py
python tests/test_workflow.py
```

## Future Enhancements

### Model Improvements
- Add LSTM model option
- Add Transformer model for longer sequences
- Ensemble models for better accuracy

### Privacy Enhancements
- Advanced composition for privacy budget
- Secure multi-party computation
- Homomorphic encryption for aggregation

### Features
- Real-time insights
- Spending predictions
- Budget recommendations
- Anomaly detection (fraud)
- Category auto-classification

### Production Readiness
- Kubernetes deployment
- Load balancing
- Model versioning
- A/B testing framework
- Monitoring and logging
- User authentication (OAuth)
- Rate limiting
- Caching layer

## References

- **Federated Learning**: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (2017)
- **Differential Privacy**: Dwork and Roth, "The Algorithmic Foundations of Differential Privacy" (2014)
- **FedAvg**: McMahan et al., "Federated Learning: Strategies for Improving Communication Efficiency" (2017)

## License

This is a POC for educational and demonstration purposes.



