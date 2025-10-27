"""Simple encryption utilities without cryptography library."""

import numpy as np
import pickle
import base64
from typing import List


class SecureAggregation:
    """Simple secure aggregation without cryptography dependency."""
    
    def __init__(self):
        """Initialize simple aggregation."""
        print("[SecureAggregation] Using simplified encryption (for POC)")
        
    def encrypt_weights(self, weights: List[np.ndarray]) -> bytes:
        """Serialize weights (no encryption in simple mode)."""
        weights_bytes = pickle.dumps(weights)
        return weights_bytes
    
    def decrypt_weights(self, encrypted_weights: bytes) -> List[np.ndarray]:
        """Deserialize weights."""
        weights = pickle.loads(encrypted_weights)
        return weights
    
    def serialize_weights(self, weights: List[np.ndarray]) -> str:
        """Serialize weights to base64 string."""
        weights_bytes = pickle.dumps(weights)
        return base64.b64encode(weights_bytes).decode('utf-8')
    
    def deserialize_weights(self, weights_str: str) -> List[np.ndarray]:
        """Deserialize weights from base64 string."""
        weights_bytes = base64.b64decode(weights_str.encode('utf-8'))
        return pickle.loads(weights_bytes)
    
    def compute_checksum(self, weights: List[np.ndarray]) -> str:
        """Compute checksum for integrity verification."""
        weights_bytes = pickle.dumps(weights)
        return str(hash(weights_bytes))



