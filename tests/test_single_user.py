"""Test workflow for a single user."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import asyncio
import httpx
from datetime import datetime, timedelta
import random
from config import config


async def test_single_user():
    """Test the workflow for a single user."""
    
    backend_url = config.BACKEND_URL
    device_url = config.DEVICE_URL
    
    user_id = "test_user_001"
    
    print("\n" + "="*60)
    print("Testing Single User Workflow")
    print("="*60)
    
    # Step 1: Create transactions
    print(f"\n1. Creating transactions for {user_id}...")
    
    categories = ['grocery', 'food_delivery', 'transport', 'healthcare', 'clothing']
    transactions = []
    base_date = datetime.utcnow() - timedelta(days=30)
    
    for i in range(40):
        transactions.append({
            "user_id": user_id,
            "amount": round(random.uniform(100, 3000), 2),
            "category": random.choice(categories),
            "timestamp": (base_date + timedelta(hours=i*18)).isoformat(),
            "geo_stamp": "Bengaluru",
            "description": f"Transaction {i+1}"
        })
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{backend_url}/transactions/batch",
            json={"transactions": transactions},
            timeout=30.0
        )
        print(f"   ✓ Created {response.json()['data']['count']} transactions")
    
    # Step 2: Retrieve transactions
    print(f"\n2. Retrieving transactions for {user_id}...")
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{backend_url}/transactions/{user_id}",
            timeout=10.0
        )
        txns = response.json()
        print(f"   ✓ Retrieved {len(txns)} transactions")
        print(f"   Sample: Amount: ₹{txns[0]['amount']}, Category: {txns[0]['category']}")
    
    # Step 3: Trigger training
    print(f"\n3. Triggering local training for {user_id}...")
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{device_url}/train/trigger",
            json={
                "user_id": user_id,
                "conditions_met": "manual"
            },
            timeout=60.0
        )
        result = response.json()
        
        if result['status'] == 'success':
            metrics = result['data']['training_metrics']
            print(f"   ✓ Training completed")
            print(f"   Loss: {metrics['loss']:.4f}, MAE: {metrics['mae']:.4f}")
        else:
            print(f"   ✗ Training failed: {result['message']}")
    
    # Step 4: Check model status
    print(f"\n4. Checking model status for {user_id}...")
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{device_url}/model/status/{user_id}",
            timeout=5.0
        )
        status = response.json()
        print(f"   ✓ Model Type: {status['data']['model_type']}")
        print(f"   ✓ Model Initialized: {status['data']['model_initialized']}")
    
    print("\n" + "="*60)
    print("✅ Single User Test Completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(test_single_user())

