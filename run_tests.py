"""Run all tests for the smart wallet system."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import subprocess
import asyncio
import httpx
from config import config


async def check_servers():
    """Check if all servers are running."""
    servers = [
        ("Backend", config.BACKEND_URL),
        ("Device", config.DEVICE_URL),
        ("Federated", config.FEDERATED_URL),
    ]
    
    all_running = True
    
    print("Checking server status...")
    for name, url in servers:
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{url}/health", timeout=5.0)
                if response.status_code == 200:
                    print(f"  ✓ {name} Server: Running")
                else:
                    print(f"  ✗ {name} Server: Not responding")
                    all_running = False
        except Exception:
            print(f"  ✗ {name} Server: Not running")
            all_running = False
    
    return all_running


async def main():
    """Main test runner."""
    print("\n" + "="*60)
    print("Smart ML Wallet - Test Suite")
    print("="*60 + "\n")
    
    # Check if servers are running
    servers_running = await check_servers()
    
    if not servers_running:
        print("\n⚠️  Not all servers are running!")
        print("\nPlease start the servers first:")
        print("  python start_all_servers.py")
        print("\nOr manually in separate terminals:")
        print("  Terminal 1: python backend/main.py")
        print("  Terminal 2: python device_server/main.py")
        print("  Terminal 3: python federated_server/main.py")
        return
    
    print("\n✅ All servers are running!\n")
    
    # Run tests
    print("="*60)
    print("Running Test Suite")
    print("="*60 + "\n")
    
    tests = [
        ("tests/test_single_user.py", "Single User Test"),
        ("tests/test_workflow.py", "Complete Workflow Test"),
    ]
    
    for test_file, test_name in tests:
        print(f"\n{'='*60}")
        print(f"Running: {test_name}")
        print(f"{'='*60}\n")
        
        result = subprocess.run(
            [sys.executable, test_file],
            capture_output=False
        )
        
        if result.returncode == 0:
            print(f"\n✅ {test_name} passed")
        else:
            print(f"\n❌ {test_name} failed")
    
    print("\n" + "="*60)
    print("✅ Test Suite Completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())

