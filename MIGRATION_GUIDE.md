# Migration Guide: Data Pipeline Updates

## Quick Reference

### Before vs After

#### Features
| Before (4 features) | After (8 features per data_pipeline.txt) |
|---------------------|------------------------------------------|
| amount_normalized | income_bracket |
| category_encoded | household_size |
| day_of_week | city |
| hour_of_day | merchant_category |
| - | avg_monthly_spend |
| - | peer_avg_spend |
| - | seasonality_factor |
| - | previous_month_diff |

#### Target
| Before | After |
|--------|-------|
| Next transaction amount | spending_difference_percent = (user_spend - peer_avg_spend) / peer_avg_spend |

#### Model Input Shape
| Before | After |
|--------|-------|
| (sequence_length, 4) | (sequence_length, 8) |

## What Changed?

### 1. New Database Table
```python
# Added User table for demographics
class User(Base):
    __tablename__ = "users"
    user_id, age_group, income_bracket, occupation_type,
    education_level, city, household_size, marital_status
```

### 2. New Utility Modules
- `utils/data_aggregation.py` - Feature engineering per data pipeline
- `utils/csv_loader.py` - Load CSV data into database

### 3. Updated Model Preprocessing
```python
# Before
def preprocess_data(self, transactions):
    # Extract: amount, category, day_of_week, hour_of_day
    # Return: (N, sequence_length, 4)

# After
def preprocess_data(self, transactions):
    # Extract: income_bracket, household_size, city, category,
    #          avg_monthly_spend, peer_avg_spend, 
    #          seasonality_factor, previous_month_diff
    # Return: (N, sequence_length, 8)
```

### 4. Training Manager Updates
```python
# Before
self.model = ModelFactory.create_model(
    input_shape=(sequence_length, 4),
    output_dim=1
)

# After
self.model = ModelFactory.create_model(
    input_shape=(sequence_length, 8),
    output_dim=1,
    db_session=db,        # NEW: for feature engineering
    user_id=self.user_id  # NEW: for demographic data
)
```

### 5. Initial Training Changes
```python
# Before
# Created dummy transactions with random data

# After
from utils.csv_loader import CSVDataLoader
result = CSVDataLoader.load_all_data(db, dataset_dir="dataset")
```

## How to Use

### Step 1: Reinitialize Database
```bash
# This creates the new User table
python database/init_db.py
```

### Step 2: Load CSV Data
```bash
# This loads users.csv and transactions.csv
python initial_training.py
```

### Step 3: Verify Data
```python
from database.operations import UserOps, TransactionOps
from database.database import get_db_context

with get_db_context() as db:
    users = UserOps.get_all(db)
    print(f"Loaded {len(users)} users")
    
    txns = TransactionOps.get_by_user(db, users[0].user_id)
    print(f"User {users[0].user_id} has {len(txns)} transactions")
```

### Step 4: Train Models
```bash
# Training now uses 8-feature data pipeline
python initial_training.py
```

## Dataset Files Required

Place these CSV files in the `dataset/` folder:
- `users.csv` - User demographics
- `transactions.csv` - Transaction history
- `merchants.csv` - Merchant metadata (reference only)

## Feature Engineering Example

```python
from utils.data_aggregation import DataAggregator
from database.database import get_db_context

# Get aggregated features for a user
with get_db_context() as db:
    transactions = TransactionOps.get_by_user(db, "USER_0001")
    transaction_dicts = [t.to_dict() for t in transactions]
    
    # Generate features
    X, y = DataAggregator.aggregate_user_data(
        db, "USER_0001", transaction_dicts
    )
    
    print(f"Generated {len(X)} training samples")
    print(f"Feature vector shape: {X.shape}")  # (N, 8)
    print(f"Target shape: {y.shape}")          # (N, 1)
```

## Breaking Changes

### ⚠️ Model Weights Incompatible
Old model weights (4 features) are **NOT** compatible with new models (8 features).
- Delete old weight files
- Retrain all models from scratch

### ⚠️ Database Schema Changed
- Added `User` table
- Run `database/init_db.py` to update schema

### ⚠️ API Compatibility
Models now require additional parameters:
```python
# Old way (still works with fallback)
model.preprocess_data(transactions)

# New way (full feature engineering)
model.db_session = db
model.user_id = user_id
model.preprocess_data(transactions)
```

## Backward Compatibility

All models include fallback preprocessing for scenarios without database:
```python
# If db_session or user_id not provided:
# - Uses simplified 8-feature vectors with dummy values
# - Prints warning message
# - Training proceeds but with reduced accuracy
```

## Testing

### Unit Test Example
```python
import unittest
from utils.data_aggregation import DataAggregator

class TestDataPipeline(unittest.TestCase):
    def test_income_encoding(self):
        self.assertEqual(
            DataAggregator.encode_income_bracket('5-10L'),
            1/3.0
        )
    
    def test_category_encoding(self):
        self.assertEqual(
            DataAggregator.encode_category('groceries'),
            0/8.0
        )
```

### Integration Test
```bash
# Run full pipeline test
python tests/test_workflow.py
```

## Troubleshooting

### Issue: "db_session and user_id required"
**Solution**: Update model initialization to pass these parameters:
```python
model = ModelFactory.create_model(
    model_type='gru',
    input_shape=(10, 8),
    output_dim=1,
    db_session=db,
    user_id=user_id
)
```

### Issue: "User not found"
**Solution**: Load users from CSV first:
```python
from utils.csv_loader import CSVDataLoader
with get_db_context() as db:
    CSVDataLoader.load_users_from_csv(db, "dataset/users.csv")
```

### Issue: Empty feature matrix
**Solution**: Ensure user has at least 2 months of transaction history:
```python
# Check transaction count
txns = TransactionOps.get_by_user(db, user_id)
print(f"Transactions: {len(txns)}")

# Load more data if needed
CSVDataLoader.load_transactions_from_csv(db, "dataset/transactions.csv")
```

### Issue: Shape mismatch error
**Solution**: Update input_shape in all model creation calls:
```python
# Change from:
input_shape=(10, 4)

# To:
input_shape=(10, 8)
```

## Performance Notes

### Feature Engineering Overhead
- Monthly aggregation: O(N) where N = transactions
- Peer lookup: O(1) database query
- Encoding: O(1) per feature

### Memory Usage
- 8 features vs 4 features = 2x memory per sample
- Consider reducing sequence_length if memory constrained

### Training Time
- Similar to before (same model architecture)
- Slightly longer preprocessing due to aggregation

## Next Steps After Migration

1. **Verify Data Quality**
   - Check for missing demographics
   - Validate transaction date ranges
   - Ensure category mappings are correct

2. **Populate Peer Averages**
   - Run federated aggregation
   - Build AggregatedInsights table

3. **Tune Hyperparameters**
   - Sequence length (default: 10)
   - Normalization constants
   - GRU units (default: 64)

4. **Monitor Model Performance**
   - Track MSE on spending_difference_percent
   - Validate predictions against actual peer comparisons
   - A/B test against old model

## Support

For issues or questions:
1. Check `DATA_PIPELINE_IMPLEMENTATION.md` for detailed architecture
2. Review `data_pipeline.txt` for original specification
3. Examine code comments in modified files

---

**Ready to migrate?** Run: `python database/init_db.py && python initial_training.py`



