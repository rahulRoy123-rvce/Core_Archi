"""Script to perform initial training of the model."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import asyncio
import httpx
from datetime import datetime, timedelta
import random
from config import config


async def initial_training():
    """Perform initial training for the model."""
    
    print("="*60)
    print("Initial Model Training")
    print("="*60)
    
    backend_url = config.BACKEND_URL
    device_url = config.DEVICE_URL
    
    # Step 1: Check if servers are running
    print("\n[1/4] Checking server health...")
    try:
        async with httpx.AsyncClient() as client:
            backend_health = await client.get(f"{backend_url}/health", timeout=5.0)
            device_health = await client.get(f"{device_url}/health", timeout=5.0)
            
            if backend_health.status_code == 200 and device_health.status_code == 200:
                print("✓ All servers are running")
            else:
                print("✗ Servers not responding properly")
                return
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        print("\nPlease start servers first:")
        print("  python start_all_servers.py")
        return
    
    # Step 2: Load training data from CSV
    print("\n[2/4] Loading training data from CSV files...")
    
    from database.database import get_db_context
    from utils.csv_loader import CSVDataLoader
    
    with get_db_context() as db:
        # Load users and transactions from CSV
        result = CSVDataLoader.load_all_data(db, dataset_dir="dataset", transaction_limit=500)
        print(f"  ✓ Loaded {result['users']} users and {result['transactions']} transactions")
    
    # Get list of users for training
    from database.operations import UserOps
    with get_db_context() as db:
        all_users = UserOps.get_all(db)
        users = [user.user_id for user in all_users[:3]]  # Train first 3 users
    
    print(f"  Selected users for training: {users}")
    
    # Step 3: Trigger training for each user
    print("\n[3/4] Triggering local training...")
    
    for user_id in users:
        print(f"\n  Training model for {user_id}...")
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{device_url}/train/trigger",
                    json={
                        "user_id": user_id,
                        "conditions_met": "manual"
                    },
                    timeout=120.0  # Training can take time
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if result['status'] == 'success':
                        metrics = result['data']['training_metrics']
                        print(f"  ✓ Training completed for {user_id}")
                        print(f"    Loss: {metrics['loss']:.4f}")
                        print(f"    MAE: {metrics['mae']:.4f}")
                        print(f"    Samples: {result['data']['num_samples']}")
                    else:
                        print(f"  ✗ Training failed: {result.get('message', 'Unknown error')}")
                else:
                    print(f"  ✗ Training request failed: {response.status_code}")
            except Exception as e:
                print(f"  ✗ Training error: {str(e)}")
        
        # Small delay between training sessions
        await asyncio.sleep(2)
    
    # Step 4: Check federated aggregation status
    print("\n[4/4] Checking federated aggregation...")
    
    federated_url = config.FEDERATED_URL
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{federated_url}/aggregate/status", timeout=5.0)
            if response.status_code == 200:
                result = response.json()
                data = result['data']
                print(f"\n  ✓ Federated Learning Status:")
                print(f"    Global Round: {data['global_round']}")
                print(f"    Pending Clients: {data['pending_clients']}")
                print(f"    Can Aggregate: {data['can_aggregate']}")
        except Exception as e:
            print(f"  ✗ Could not check aggregation status: {str(e)}")
    
    # Check privacy metrics
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{federated_url}/privacy/metrics", timeout=5.0)
            if response.status_code == 200:
                result = response.json()
                data = result['data']
                print(f"\n  ✓ Privacy Metrics:")
                print(f"    Epsilon Spent: {data['epsilon_spent']:.4f}")
                print(f"    Delta: {data['delta']}")
                print(f"    Privacy Remaining: {data['privacy_remaining']:.4f}")
        except Exception as e:
            print(f"  ✗ Could not check privacy metrics: {str(e)}")
    
    print("\n" + "="*60)
    print("✅ Initial Training Completed!")
    print("="*60)
    print("\nYour model is now trained and ready to generate insights.")
    print("\nNext steps:")
    print("  1. Request insights: python -c 'import asyncio; from tests.test_workflow import WorkflowTester; asyncio.run(WorkflowTester().request_insights(\"user_001\"))'")
    print("  2. Add more users and retrain for better federated learning")
    print("  3. Check API docs at http://127.0.0.1:8000/docs")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(initial_training())

