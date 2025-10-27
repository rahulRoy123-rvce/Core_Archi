"""Start all servers in separate processes."""

import subprocess
import sys
import time
import os
from pathlib import Path

def start_server(script_name, server_name, port):
    """Start a server in a subprocess."""
    print(f"Starting {server_name} on port {port}...")
    
    # Use python from current environment
    python_exe = sys.executable
    
    process = subprocess.Popen(
        [python_exe, script_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        bufsize=1
    )
    
    return process

def main():
    """Start all servers."""
    print("="*60)
    print("Starting Smart ML Wallet - All Servers")
    print("="*60)
    
    # Initialize database first
    print("\nInitializing database...")
    subprocess.run([sys.executable, "-m", "database.init_db"], check=True)
    print("✓ Database initialized\n")
    
    servers = [
        ("backend/main.py", "Backend API", 8000),
        ("device_server/main.py", "Device Server", 8001),
        ("federated_server/main.py", "Federated Server", 8002),
    ]
    
    processes = []
    
    try:
        for script, name, port in servers:
            proc = start_server(script, name, port)
            processes.append((proc, name))
            time.sleep(2)  # Wait between server starts
        
        print("\n" + "="*60)
        print("✅ All servers started successfully!")
        print("="*60)
        print("\nServer URLs:")
        print("  Backend API:        http://127.0.0.1:8000")
        print("  Device Server:      http://127.0.0.1:8001")
        print("  Federated Server:   http://127.0.0.1:8002")
        print("\nPress Ctrl+C to stop all servers")
        print("="*60 + "\n")
        
        # Keep running and show output
        while True:
            for proc, name in processes:
                # Check if process is still running
                if proc.poll() is not None:
                    print(f"\n⚠️  {name} stopped unexpectedly")
                    print(f"\nError output from {name}:")
                    print("=" * 60)
                    # Read any error output
                    if proc.stderr:
                        error_output = proc.stderr.read()
                        if error_output:
                            print(error_output)
                    if proc.stdout:
                        stdout_output = proc.stdout.read()
                        if stdout_output:
                            print(stdout_output)
                    print("=" * 60)
                    raise KeyboardInterrupt
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\nStopping all servers...")
        for proc, name in processes:
            proc.terminate()
            print(f"✓ Stopped {name}")
        print("\n✅ All servers stopped\n")

if __name__ == "__main__":
    main()

