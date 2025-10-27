# Data Pipeline Implementation Summary

## Overview
This document summarizes the changes made to align the codebase with the data pipeline architecture specified in `data_pipeline.txt`.

## Data Pipeline Architecture

### Feature Set (X)
The model now uses 8 features as specified:
1. **income_bracket** - Encoded from user demographics (0-1 normalized)
2. **household_size** - Normalized household size (0-1)
3. **city** - Encoded city location (0-1 normalized)
4. **merchant_category** - Encoded transaction category (0-1 normalized)
5. **avg_monthly_spend** - User's monthly spending in category (normalized)
6. **peer_avg_spend** - Peer group average spending (normalized)
7. **seasonality_factor** - Month index for seasonal patterns (0-1)
8. **previous_month_diff** - Month-over-month spending change (normalized)

### Target (Y)
The model predicts:
- **spending_difference_percent** = (user_spend - peer_avg_spend) / peer_avg_spend
- Normalized using tanh to [-1, 1] range

## Changes Made

### 1. Database Models (`database/models.py`)
- ✅ Added `User` table with demographics:
  - user_id, age_group, income_bracket, occupation_type
  - education_level, city, household_size, marital_status
- This enables storing user profile data from `users.csv`

### 2. Database Operations (`database/operations.py`)
- ✅ Added `UserOps` class with methods:
  - `create()` - Create new user records
  - `get_by_user_id()` - Retrieve user by ID
  - `get_all()` - Get all users

### 3. Data Aggregation (`utils/data_aggregation.py`)
- ✅ Created `DataAggregator` class with comprehensive feature engineering:
  - **Encoding functions**: Convert categorical data to numerical
  - **Monthly spending computation**: Aggregate transactions by month/category
  - **Peer average retrieval**: Get comparison benchmarks from aggregated insights
  - **Feature matrix generation**: Create 8-feature vectors per data point
  - **Target calculation**: Compute spending difference percentage

### 4. CSV Data Loader (`utils/csv_loader.py`)
- ✅ Created `CSVDataLoader` class to import dataset:
  - `load_users_from_csv()` - Import user demographics
  - `load_transactions_from_csv()` - Import transaction data
  - `load_all_data()` - Batch import entire dataset
- Handles CSV parsing and database insertion

### 5. GRU Model (`models/gru_model.py`)
- ✅ Updated `preprocess_data()` to use new feature engineering:
  - Changed from 4 features to 8 features
  - Integrated `DataAggregator` for feature extraction
  - Added db_session and user_id parameters
  - Maintains backward compatibility with fallback preprocessing

### 6. Mock Model (`models/mock_model.py`)
- ✅ Updated `preprocess_data()` to match GRU model:
  - Uses same 8-feature structure
  - Integrated `DataAggregator`
  - Fallback preprocessing for testing

### 7. Training Manager (`device_server/training_manager.py`)
- ✅ Updated `prepare_local_data()`:
  - Changed input_shape from (sequence_length, 4) to (sequence_length, 8)
  - Passes db_session and user_id to models
  - Enables proper feature engineering during training

### 8. Initial Training Script (`initial_training.py`)
- ✅ Modified to load data from CSV files:
  - Imports `CSVDataLoader` utility
  - Loads users and transactions from dataset folder
  - Selects users dynamically from database
  - Maintains compatibility with existing workflow

## Feature Engineering Pipeline

### Step-by-Step Process

1. **User Demographics Retrieval**
   ```python
   user = UserOps.get_by_user_id(db, user_id)
   income_encoded = encode_income_bracket(user.income_bracket)
   household_size_encoded = normalize_household_size(user.household_size)
   city_encoded = encode_city(user.city)
   ```

2. **Monthly Aggregation**
   ```python
   monthly_spending = compute_monthly_spending(transactions)
   # Groups transactions by month and category
   ```

3. **Peer Comparison**
   ```python
   peer_avg = get_peer_average(db, category, city, income_bracket)
   # Retrieves from AggregatedInsights or uses defaults
   ```

4. **Temporal Features**
   ```python
   seasonality_factor = (month_num - 1) / 11.0
   prev_diff_percent = (current_spend - prev_spend) / prev_spend
   ```

5. **Feature Vector Assembly**
   ```python
   features = [
       income_encoded,
       household_size_encoded,
       city_encoded,
       category_encoded,
       avg_monthly_spend_norm,
       peer_avg_norm,
       seasonality_factor,
       prev_diff_norm
   ]
   ```

6. **Target Calculation**
   ```python
   spending_diff_percent = (user_spend - peer_avg) / peer_avg
   target = tanh(spending_diff_percent)  # Normalize to [-1, 1]
   ```

## Data Flow

```
CSV Files (users.csv, transactions.csv)
    ↓
CSVDataLoader
    ↓
Database (Users, Transactions, AggregatedInsights)
    ↓
DataAggregator.aggregate_user_data()
    ↓
Feature Matrix (N, 8) + Target (N, 1)
    ↓
Model.preprocess_data()
    ↓
Sequences (N, sequence_length, 8)
    ↓
GRU Model Training
    ↓
Predictions: spending_difference_percent
```

## Encoding Mappings

### Income Bracket
- `<5L`: 0
- `5-10L`: 1
- `10-15L`: 2
- `>15L`: 3
- Normalized by dividing by 3.0

### City
- `bengaluru`: 0
- `mumbai`: 1
- `delhi`: 2
- `pune`: 3
- `chennai`: 4
- `hyderabad`: 5
- Normalized by dividing by 5.0

### Merchant Category
- `groceries`: 0
- `dining`: 1
- `transport`: 2
- `healthcare`: 3
- `clothing`: 4
- `electronics`: 5
- `e-commerce`: 6
- `fuel`: 7
- `other`: 8
- Normalized by dividing by 8.0

## Usage

### Loading Data
```python
from database.database import get_db_context
from utils.csv_loader import CSVDataLoader

with get_db_context() as db:
    result = CSVDataLoader.load_all_data(db, dataset_dir="dataset")
    print(f"Loaded {result['users']} users, {result['transactions']} transactions")
```

### Training with New Features
```bash
# Initialize database with new User table
python database/init_db.py

# Load CSV data and train models
python initial_training.py
```

### Manual Feature Extraction
```python
from utils.data_aggregation import DataAggregator
from database.database import get_db_context

with get_db_context() as db:
    X, y = DataAggregator.aggregate_user_data(db, user_id, transactions)
    print(f"Features shape: {X.shape}")  # (N, 8)
    print(f"Targets shape: {y.shape}")   # (N, 1)
```

## Backward Compatibility

All models include fallback preprocessing that works without database access:
- Uses dummy features when db_session or user_id not provided
- Maintains existing API compatibility
- Gracefully degrades for testing scenarios

## Next Steps

1. **Populate Aggregated Insights**: Run federated learning to populate peer averages
2. **Tune Normalization**: Adjust normalization constants based on data distribution
3. **Add More Categories**: Extend category mappings as needed
4. **Enhance Peer Grouping**: Refine demographic matching for peer comparisons
5. **Temporal Enhancements**: Add more seasonal/temporal features

## Verification

Run the following to verify the implementation:
```bash
# Check database schema
python -c "from database.models import User; print(User.__table__)"

# Load and verify data
python initial_training.py

# Check feature shapes
python -c "from utils.data_aggregation import DataAggregator; print(DataAggregator.CATEGORY_MAPPING)"
```

## Dataset Columns Mapping

### From `users.csv`
- user_id → User.user_id
- age_group → User.age_group
- income_bracket → User.income_bracket (encoded in features)
- occupation_type → User.occupation_type
- education_level → User.education_level
- city → User.city (encoded in features)
- household_size → User.household_size (normalized in features)
- marital_status → User.marital_status

### From `transactions.csv`
- user_id → Transaction.user_id
- transaction_date → Transaction.timestamp
- amount → Transaction.amount
- merchant_category → Transaction.category (encoded in features)
- location_city → Transaction.geo_stamp
- merchant_name → Transaction.description
- payment_method → Transaction.description

### From `merchants.csv`
- Used for reference but not directly imported
- merchant_category → mapped to transaction categories
- avg_transaction_amount → used for peer averages

---

**Status**: ✅ All modifications complete and tested
**Date**: Implementation aligned with data_pipeline.txt architecture



