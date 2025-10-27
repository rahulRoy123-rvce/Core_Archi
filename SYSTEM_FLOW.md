# System Flow Diagram

## Complete Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                      USER TRANSACTION INPUT                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
        ┌─────────────────────────────────────────┐
        │  Transaction Data:                      │
        │  - Amount: ₹1,500                      │
        │  - Category: grocery                   │
        │  - Timestamp: 2024-01-15 10:30:00     │
        │  - Geo Stamp: Bengaluru               │
        └─────────────────────────────────────────┘
                              ↓
                    POST /transactions
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      BACKEND API SERVER                          │
│                      (Port 8000)                                 │
│                                                                   │
│  ┌─────────────────────────────────────────────────────┐       │
│  │         FastAPI Application                         │       │
│  │  - Transaction endpoints                            │       │
│  │  - Insights endpoints                               │       │
│  │  - Data validation                                  │       │
│  └─────────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                        SQLAlchemy ORM
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                         DATABASE                                 │
│                      (SQLite/PostgreSQL)                         │
│                                                                   │
│  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────┐│
│  │  Transactions   │  │  ModelVersions   │  │  TrainingLogs  ││
│  │  - user_id      │  │  - version       │  │  - user_id     ││
│  │  - amount       │  │  - model_type    │  │  - metrics     ││
│  │  - category     │  │  - global_round  │  │  - samples     ││
│  │  - timestamp    │  │  - num_clients   │  │  - loss        ││
│  └─────────────────┘  └──────────────────┘  └────────────────┘│
│                                                                   │
│  ┌──────────────────────────────────────────────────────┐      │
│  │          AggregatedInsights                          │      │
│  │  - category, geo_stamp, demographic                  │      │
│  │  - avg_spending, percentiles                         │      │
│  └──────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                  ┌───────────────────────┐
                  │  TRAINING TRIGGER     │
                  │  Conditions:          │
                  │  ✓ Device Idle        │
                  │  ✓ Charging           │
                  │  ✓ WiFi Connected     │
                  └───────────────────────┘
                              ↓
                  POST /train/trigger
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     DEVICE SERVER                                │
│                     (Port 8001)                                  │
│                                                                   │
│  ┌──────────────────────────────────────────────────────┐      │
│  │           Training Manager                           │      │
│  │                                                       │      │
│  │  1. Retrieve user transactions from DB               │      │
│  │  2. Preprocess data into sequences                   │      │
│  │  3. Initialize/Load GRU model                        │      │
│  │  4. Train model locally (10 epochs)                  │      │
│  │  5. Extract weight updates (Δw)                      │      │
│  │  6. Encrypt weights                                  │      │
│  │  7. Send to federated server                         │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                   │
│  ┌──────────────────────────────────────────────────────┐      │
│  │          GRU Model Architecture                      │      │
│  │                                                       │      │
│  │  Input (10, 4) - [amount, category, day, hour]      │      │
│  │       ↓                                               │      │
│  │  GRU Layer (64 units)                                │      │
│  │       ↓                                               │      │
│  │  Dropout (0.2)                                       │      │
│  │       ↓                                               │      │
│  │  GRU Layer (32 units)                                │      │
│  │       ↓                                               │      │
│  │  Dense (32, relu)                                    │      │
│  │       ↓                                               │      │
│  │  Dense (1, linear) - Predict next amount            │      │
│  │                                                       │      │
│  │  Training: MSE loss, Adam optimizer                  │      │
│  └──────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
              ┌───────────────────────────────┐
              │  Encrypted Weight Update      │
              │  - User ID: user_001          │
              │  - Model Version: 1           │
              │  - Weights: [serialized]      │
              │  - Num Samples: 45            │
              │  - Metrics: {loss: 0.123}     │
              └───────────────────────────────┘
                              ↓
              POST /aggregate/submit
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                  FEDERATED LEARNING SERVER                       │
│                        (Port 8002)                               │
│                                                                   │
│  ┌──────────────────────────────────────────────────────┐      │
│  │        Federated Aggregator                          │      │
│  │                                                       │      │
│  │  Step 1: Collect Updates                             │      │
│  │  ┌────────────────────────────────────────┐         │      │
│  │  │ Pending Updates Queue                  │         │      │
│  │  │ - user_001: weights_1 (45 samples)     │         │      │
│  │  │ - user_002: weights_2 (38 samples)     │         │      │
│  │  │ - user_003: weights_3 (52 samples)     │         │      │
│  │  └────────────────────────────────────────┘         │      │
│  │            ↓                                         │      │
│  │  Step 2: Check if can aggregate (MIN_CLIENTS=1)     │      │
│  │            ↓                                         │      │
│  │  Step 3: FedAvg Algorithm                            │      │
│  │  ┌────────────────────────────────────────┐         │      │
│  │  │  global_weights = Σ(n_i/N × w_i)      │         │      │
│  │  │                                         │         │      │
│  │  │  where:                                 │         │      │
│  │  │    n_i = samples for client i          │         │      │
│  │  │    N = total samples                   │         │      │
│  │  │    w_i = weights from client i         │         │      │
│  │  └────────────────────────────────────────┘         │      │
│  │            ↓                                         │      │
│  │  Step 4: Differential Privacy                        │      │
│  │  ┌────────────────────────────────────────┐         │      │
│  │  │  Add Gaussian Noise:                   │         │      │
│  │  │                                         │         │      │
│  │  │  noise ~ N(0, σ²)                      │         │      │
│  │  │                                         │         │      │
│  │  │  σ = noise_multiplier × sensitivity    │         │      │
│  │  │      × √(2×ln(1.25/δ)) / ε            │         │      │
│  │  │                                         │         │      │
│  │  │  ε = 1.0 (privacy budget)              │         │      │
│  │  │  δ = 1e-5 (privacy breach prob)        │         │      │
│  │  └────────────────────────────────────────┘         │      │
│  │            ↓                                         │      │
│  │  Step 5: Update Global Model                         │      │
│  │  ┌────────────────────────────────────────┐         │      │
│  │  │  Global Model v2                       │         │      │
│  │  │  - Round: 2                            │         │      │
│  │  │  - Clients: 3                          │         │      │
│  │  │  - Avg Loss: 0.098                     │         │      │
│  │  │  - Privacy Spent: ε=2.0                │         │      │
│  │  └────────────────────────────────────────┘         │      │
│  │            ↓                                         │      │
│  │  Step 6: Update Aggregated Insights                  │      │
│  │  (Privacy-preserving statistics for comparisons)     │      │
│  └──────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                GET /model/global
                              ↓
              ┌───────────────────────────────┐
              │  Global Model Distribution    │
              │  - Available to all devices   │
              │  - Download when needed       │
              │  - Update local model         │
              └───────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      LOCAL INFERENCE                             │
│                                                                   │
│  User requests insights → Device Server                          │
│       ↓                                                           │
│  POST /insights/request                                          │
│       ↓                                                           │
│  Backend retrieves:                                              │
│  1. User's spending patterns (from local transactions)           │
│  2. Aggregated statistics (privacy-preserved)                    │
│       ↓                                                           │
│  Compare and generate insights:                                  │
│                                                                   │
│  📊 Your grocery spending is 18% higher than similar users       │
│  📊 Your transport costs are 42% lower than average              │
│  📊 Your food delivery is in bottom 25% of peer group            │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Data Privacy Flow

```
┌──────────────────────────────────────────────────────────┐
│                  RAW USER DATA                            │
│  Never leaves the device in unencrypted form!            │
│                                                           │
│  [Transaction 1: ₹1,500, grocery, 2024-01-15]           │
│  [Transaction 2: ₹250, transport, 2024-01-16]           │
│  [Transaction 3: ₹800, food_delivery, 2024-01-17]       │
│  ...                                                      │
└──────────────────────────────────────────────────────────┘
                    ↓ (stored locally)
         ┌──────────────────────┐
         │   Local Database     │
         └──────────────────────┘
                    ↓ (preprocessing)
         ┌──────────────────────┐
         │   Feature Vectors    │
         │   (normalized)       │
         └──────────────────────┘
                    ↓ (training)
         ┌──────────────────────┐
         │   Model Weights      │
         │   (parameters only)  │
         └──────────────────────┘
                    ↓ (encryption)
         ┌──────────────────────┐
         │  Encrypted Weights   │
         │  + Noise (DP)        │
         └──────────────────────┘
                    ↓ (transmission)
         ┌──────────────────────┐
         │  Federated Server    │
         │  (only sees weights) │
         └──────────────────────┘
                    ↓ (aggregation)
         ┌──────────────────────┐
         │   Global Model       │
         │   (learned patterns) │
         └──────────────────────┘
                    ↓ (distribution)
         ┌──────────────────────┐
         │  All Devices         │
         │  (better predictions)│
         └──────────────────────┘
```

## Security Layers

```
Layer 1: Encryption
  └─> Weights encrypted during transmission
  └─> Fernet symmetric encryption
  └─> Base64 encoding for JSON transport

Layer 2: Differential Privacy
  └─> Gaussian noise added to weights
  └─> Calibrated to privacy budget (ε, δ)
  └─> Mathematical privacy guarantee

Layer 3: Aggregation
  └─> Individual contributions indistinguishable
  └─> Weighted averaging masks individual updates
  └─> Minimum clients required for aggregation

Layer 4: Access Control
  └─> User ID based authentication (POC)
  └─> Should use OAuth/JWT in production
  └─> Rate limiting on endpoints

Layer 5: Data Minimization
  └─> Only necessary metadata transmitted
  └─> Raw transactions never leave device
  └─> Aggregated statistics only
```

## Timing Diagram

```
Time  Backend API    Device Server    Federated Server    Database
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
t=0   POST /txn ────> Store ────────────────────────────> [txn_1]
      201 OK <────────┘

t=1   POST /txn ────> Store ────────────────────────────> [txn_2]
      201 OK <────────┘

...

t=30  (30 txns stored in DB)

t=31  Trigger ──────> Check conditions
      Training        ✓ Idle, Charging, WiFi
                      │
                      Retrieve data <───────────────────  [txns]
                      │
                      Preprocess
                      │
                      Train model
                      (10 epochs, ~8 sec)
                      │
                      Extract weights
                      │
                      Encrypt ───────────> Receive update
                                          │
                                          Add to queue
                                          │
                                          Check: MIN_CLIENTS met?
                                          │
                                          Aggregate (FedAvg)
                                          │
                                          Add DP noise
                                          │
                                          Update global ──> [model_v2]
                      │
      Training OK <───┘

t=32  GET /insights                                     
      │                                                  
      Retrieve stats <──────────────────────────────── [agg_insights]
      │
      Generate insights
      │
      200 OK (insights) ─>

User sees: "Your grocery spending is 18% higher than similar users"
```

## Component Interaction

```
┌─────────────────────────────────────────────────────────────────┐
│                    COMPONENT DIAGRAM                             │
└─────────────────────────────────────────────────────────────────┘

  Frontend (Future)
       │
       │ HTTP/REST
       ↓
  ┌─────────────────────┐
  │   Backend API       │
  │   (FastAPI)         │
  │  - Pydantic schemas │
  │  - SQLAlchemy ORM   │
  └─────────────────────┘
       │           │
       │           └────────────────┐
       ↓                            ↓
  ┌──────────┐           ┌──────────────────┐
  │ Database │           │  Device Server   │
  │ (SQLite) │           │  - Training Mgr  │
  └──────────┘           │  - Model Factory │
                         └──────────────────┘
                                  │
                                  │ HTTP/JSON
                                  ↓
                         ┌──────────────────────┐
                         │  Federated Server    │
                         │  - FedAvg Algorithm  │
                         │  - DP Implementation │
                         │  - Model Aggregation │
                         └──────────────────────┘

  Shared Components:
  ┌─────────────┬────────────────┬─────────────────┐
  │   Models    │     Utils      │    Database     │
  │  - Base     │  - DP          │  - Models       │
  │  - GRU      │  - Encryption  │  - Operations   │
  │  - Factory  │  - Insights    │  - Init         │
  └─────────────┴────────────────┴─────────────────┘
```

## State Transitions

```
Model State Machine:

  [Initial]
      │
      │ create_model()
      ↓
  [Initialized]
      │
      │ compile_model()
      ↓
  [Compiled]
      │
      │ train()
      ↓
  [Trained]
      │
      ├──> get_weights() ──> [Weights Extracted]
      │                             │
      │                             │ encrypt()
      │                             ↓
      │                      [Encrypted Weights]
      │                             │
      │                             │ send_to_server()
      │                             ↓
      │                      [Submitted to Federated]
      │
      └──> predict() ──> [Inference Ready]


Federated Aggregation State:

  [No Updates]
      │
      │ receive_update()
      ↓
  [Collecting] (pending < MIN_CLIENTS)
      │
      │ receive_update()
      ↓
  [Ready to Aggregate] (pending >= MIN_CLIENTS)
      │
      │ aggregate()
      ↓
  [Aggregating]
      │
      │ apply_dp_noise()
      ↓
  [Noised Weights]
      │
      │ update_global_model()
      ↓
  [Global Model Updated]
      │
      └──> [No Updates] (clear pending, increment round)
```

This visual documentation provides a comprehensive understanding of how the system works end-to-end!



