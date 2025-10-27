"""Federated Averaging (FedAvg) implementation."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from typing import List, Dict, Any, Tuple
from datetime import datetime

from utils.differential_privacy import DifferentialPrivacy
from utils.encryption import SecureAggregation


class FederatedAggregator:
    """Implements Federated Averaging algorithm with differential privacy."""
    
    def __init__(self, min_clients: int = 1):
        """
        Initialize federated aggregator.
        
        Args:
            min_clients: Minimum number of clients required for aggregation
        """
        self.min_clients = min_clients
        self.pending_updates: List[Dict[str, Any]] = []
        self.global_weights: List[np.ndarray] = None
        self.global_round = 0
        self.dp = DifferentialPrivacy()
        self.secure_agg = SecureAggregation()
        
    def add_client_update(self, client_update: Dict[str, Any]) -> bool:
        """
        Add a client's model update to pending updates.
        
        Args:
            client_update: Dictionary containing client's weights and metadata
            
        Returns:
            True if update added successfully
        """
        # Deserialize weights
        weights_str = client_update['weights']
        weights = self.secure_agg.deserialize_weights(weights_str)
        
        # Store update with deserialized weights
        update = {
            'user_id': client_update['user_id'],
            'weights': weights,
            'num_samples': client_update['num_samples'],
            'metrics': client_update['metrics'],
            'timestamp': datetime.utcnow()
        }
        
        self.pending_updates.append(update)
        
        print(f"[FedAvg] Received update from client {client_update['user_id']}")
        print(f"[FedAvg] Pending updates: {len(self.pending_updates)}/{self.min_clients}")
        
        return True
    
    def can_aggregate(self) -> bool:
        """
        Check if enough clients have submitted updates.
        
        Returns:
            True if aggregation can proceed
        """
        return len(self.pending_updates) >= self.min_clients
    
    def aggregate_weights(self) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Perform federated averaging of client weights.
        
        Uses weighted averaging based on number of samples per client.
        Applies differential privacy noise to aggregated weights.
        
        Returns:
            Tuple of (aggregated_weights, aggregation_stats)
        """
        if not self.can_aggregate():
            raise ValueError(f"Not enough clients. Need {self.min_clients}, have {len(self.pending_updates)}")
        
        print(f"\n{'='*60}")
        print(f"[FedAvg] Starting aggregation round {self.global_round + 1}")
        print(f"[FedAvg] Aggregating {len(self.pending_updates)} client updates")
        print(f"{'='*60}\n")
        
        # Calculate total samples
        total_samples = sum(update['num_samples'] for update in self.pending_updates)
        
        # Initialize aggregated weights
        if self.global_weights is None:
            # First round - use structure from first client
            self.global_weights = [np.zeros_like(w) for w in self.pending_updates[0]['weights']]
        else:
            # Reset to zeros for new aggregation
            self.global_weights = [np.zeros_like(w) for w in self.global_weights]
        
        # Weighted averaging
        for update in self.pending_updates:
            weight_factor = update['num_samples'] / total_samples
            
            for i, weight in enumerate(update['weights']):
                self.global_weights[i] += weight * weight_factor
        
        # Apply differential privacy
        print("[FedAvg] Applying differential privacy...")
        noised_weights = self.dp.add_noise_to_weights(
            self.global_weights,
            sensitivity=1.0
        )
        
        # Calculate aggregation statistics
        avg_loss = np.mean([u['metrics'].get('loss', 0) for u in self.pending_updates])
        avg_mae = np.mean([u['metrics'].get('mae', 0) for u in self.pending_updates])
        
        stats = {
            'global_round': self.global_round + 1,
            'num_clients': len(self.pending_updates),
            'total_samples': total_samples,
            'avg_loss': float(avg_loss),
            'avg_mae': float(avg_mae),
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # Update global weights
        self.global_weights = noised_weights
        self.global_round += 1
        
        # Clear pending updates
        self.pending_updates.clear()
        
        print(f"[FedAvg] Aggregation complete!")
        print(f"[FedAvg] Round: {self.global_round}, Clients: {stats['num_clients']}, Avg Loss: {avg_loss:.4f}")
        print(f"{'='*60}\n")
        
        return noised_weights, stats
    
    def get_global_weights(self) -> List[np.ndarray]:
        """
        Get the current global model weights.
        
        Returns:
            Global weights
        """
        if self.global_weights is None:
            raise ValueError("No global weights available. Perform aggregation first.")
        
        return self.global_weights
    
    def validate_update(self, client_update: Dict[str, Any]) -> bool:
        """
        Validate a client update before accepting it.
        
        Args:
            client_update: Client's update
            
        Returns:
            True if valid
        """
        # Check required fields
        required_fields = ['user_id', 'weights', 'num_samples', 'metrics']
        
        for field in required_fields:
            if field not in client_update:
                return False
        
        # Validate num_samples
        if client_update['num_samples'] <= 0:
            return False
        
        return True
    
    def compute_aggregation_metrics(self) -> Dict[str, Any]:
        """
        Compute metrics about the aggregation process.
        
        Returns:
            Aggregation metrics
        """
        if not self.pending_updates:
            return {
                'pending_clients': 0,
                'can_aggregate': False
            }
        
        return {
            'pending_clients': len(self.pending_updates),
            'can_aggregate': self.can_aggregate(),
            'min_clients_required': self.min_clients,
            'global_round': self.global_round
        }

