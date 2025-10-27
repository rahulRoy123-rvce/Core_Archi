"""Secure aggregation and encryption utilities."""

import numpy as np
from typing import List
import pickle
import base64

try:
    from cryptography.fernet import Fernet
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    print("⚠️  Cryptography not available. Using simple serialization only.")


class SecureAggregation:
    """Implements secure aggregation for federated learning."""
    
    def __init__(self):
        """Initialize secure aggregation."""
        if CRYPTO_AVAILABLE:
            self.key = Fernet.generate_key()
            self.cipher = Fernet(self.key)
        else:
            self.key = None
            self.cipher = None
            print("[SecureAggregation] Using simple mode without encryption")
        
    def encrypt_weights(self, weights: List[np.ndarray]) -> bytes:
        """
        Encrypt model weights for secure transmission.
        
        Args:
            weights: List of weight arrays
            
        Returns:
            Encrypted weights as bytes
        """
        # Serialize weights
        weights_bytes = pickle.dumps(weights)
        
        if CRYPTO_AVAILABLE and self.cipher:
            # Encrypt
            encrypted = self.cipher.encrypt(weights_bytes)
            return encrypted
        else:
            # Return serialized without encryption (POC mode)
            return weights_bytes
    
    def decrypt_weights(self, encrypted_weights: bytes) -> List[np.ndarray]:
        """
        Decrypt model weights.
        
        Args:
            encrypted_weights: Encrypted weights
            
        Returns:
            Decrypted weights
        """
        if CRYPTO_AVAILABLE and self.cipher:
            # Decrypt
            decrypted_bytes = self.cipher.decrypt(encrypted_weights)
            # Deserialize
            weights = pickle.loads(decrypted_bytes)
        else:
            # Deserialize without decryption (POC mode)
            weights = pickle.loads(encrypted_weights)
        
        return weights
    
    def serialize_weights(self, weights: List[np.ndarray]) -> str:
        """
        Serialize weights to base64 string for transmission.
        
        Args:
            weights: List of weight arrays
            
        Returns:
            Base64 encoded string
        """
        weights_bytes = pickle.dumps(weights)
        return base64.b64encode(weights_bytes).decode('utf-8')
    
    def deserialize_weights(self, weights_str: str) -> List[np.ndarray]:
        """
        Deserialize weights from base64 string.
        
        Args:
            weights_str: Base64 encoded weights
            
        Returns:
            List of weight arrays
        """
        weights_bytes = base64.b64decode(weights_str.encode('utf-8'))
        return pickle.loads(weights_bytes)
    
    def compute_checksum(self, weights: List[np.ndarray]) -> str:
        """
        Compute checksum for integrity verification.
        
        Args:
            weights: List of weight arrays
            
        Returns:
            Checksum string
        """
        weights_bytes = pickle.dumps(weights)
        # Simple hash for demonstration
        return str(hash(weights_bytes))

