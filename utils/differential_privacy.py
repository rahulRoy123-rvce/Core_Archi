"""Differential Privacy implementation for model updates."""

import numpy as np
from typing import List
import os


class DifferentialPrivacy:
    """Implements differential privacy for model weight updates."""
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, 
                 noise_multiplier: float = 1.1):
        """
        Initialize differential privacy mechanism.
        
        Args:
            epsilon: Privacy budget (lower = more privacy)
            delta: Probability of privacy breach
            noise_multiplier: Multiplier for Gaussian noise
        """
        self.epsilon = float(os.getenv("DP_EPSILON", epsilon))
        self.delta = float(os.getenv("DP_DELTA", delta))
        self.noise_multiplier = float(os.getenv("NOISE_MULTIPLIER", noise_multiplier))
        
    def add_noise_to_weights(self, weights: List[np.ndarray], 
                            sensitivity: float = 1.0) -> List[np.ndarray]:
        """
        Add Gaussian noise to model weights for differential privacy.
        
        Args:
            weights: List of weight arrays
            sensitivity: Sensitivity of the mechanism
            
        Returns:
            Noised weights
        """
        noised_weights = []
        
        for weight in weights:
            # Calculate noise scale based on DP parameters
            noise_scale = self.noise_multiplier * sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
            
            # Generate Gaussian noise
            noise = np.random.normal(0, noise_scale, weight.shape)
            
            # Add noise to weights
            noised_weight = weight + noise
            noised_weights.append(noised_weight)
        
        return noised_weights
    
    def clip_gradients(self, gradients: List[np.ndarray], 
                       clip_norm: float = 1.0) -> List[np.ndarray]:
        """
        Clip gradients to bound sensitivity.
        
        Args:
            gradients: List of gradient arrays
            clip_norm: Maximum norm for clipping
            
        Returns:
            Clipped gradients
        """
        clipped_gradients = []
        
        # Calculate global norm
        global_norm = np.sqrt(sum([np.sum(g ** 2) for g in gradients]))
        
        # Clip if necessary
        if global_norm > clip_norm:
            scale = clip_norm / global_norm
            clipped_gradients = [g * scale for g in gradients]
        else:
            clipped_gradients = gradients
        
        return clipped_gradients
    
    def compute_privacy_spent(self, num_rounds: int, 
                             num_samples: int) -> dict:
        """
        Compute privacy budget spent after training.
        
        Args:
            num_rounds: Number of training rounds
            num_samples: Number of samples
            
        Returns:
            Privacy metrics
        """
        # Simple composition (can be improved with advanced composition)
        epsilon_spent = self.epsilon * num_rounds
        
        return {
            'epsilon_spent': epsilon_spent,
            'delta': self.delta,
            'num_rounds': num_rounds,
            'privacy_remaining': max(0, 10.0 - epsilon_spent)  # Assuming budget of 10
        }
    
    def validate_privacy_budget(self, epsilon_spent: float, 
                               budget: float = 10.0) -> bool:
        """
        Check if privacy budget is still available.
        
        Args:
            epsilon_spent: Total epsilon spent so far
            budget: Total privacy budget
            
        Returns:
            True if budget available, False otherwise
        """
        return epsilon_spent < budget



