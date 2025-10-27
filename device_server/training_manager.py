"""Training manager for on-device model training."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import os
import numpy as np
from typing import Dict, Any, List
from datetime import datetime
import httpx

from models.model_factory import ModelFactory
from database.database import get_db_context
from database.operations import TransactionOps, DeviceTrainingLogOps, ModelVersionOps


class TrainingManager:
    """Manages local model training on the device."""
    
    def __init__(self, user_id: str):
        """
        Initialize training manager.
        
        Args:
            user_id: User identifier
        """
        self.user_id = user_id
        self.model = None
        self.model_type = os.getenv("MODEL_TYPE", "gru")
        self.sequence_length = int(os.getenv("SEQUENCE_LENGTH", 10))
        self.gru_units = int(os.getenv("GRU_UNITS", 64))
        self.batch_size = int(os.getenv("BATCH_SIZE", 32))
        self.epochs = int(os.getenv("EPOCHS", 10))
        self.federated_server_url = f"http://{os.getenv('FEDERATED_HOST', '127.0.0.1')}:{os.getenv('FEDERATED_PORT', 8002)}"
        
    def check_training_conditions(self, conditions: str = "manual") -> bool:
        """
        Check if training conditions are met.
        
        Args:
            conditions: Training conditions (idle, charging, wifi, manual)
            
        Returns:
            True if conditions are met
        """
        # In a real implementation, this would check device state
        # For POC, we simulate the conditions
        required_conditions = set(conditions.split(','))
        
        # Simulate condition checking
        device_conditions = {
            'idle': True,  # Simulated
            'charging': True,  # Simulated
            'wifi': True,  # Simulated
            'manual': True
        }
        
        return all(device_conditions.get(cond.strip(), False) for cond in required_conditions)
    
    def prepare_local_data(self) -> tuple:
        """
        Prepare local data for training.
        
        Returns:
            Tuple of (X_train, y_train, num_samples)
        """
        with get_db_context() as db:
            # Get user's transactions
            transactions = TransactionOps.get_by_user(
                db=db, user_id=self.user_id, limit=1000
            )
            
            if not transactions:
                return None, None, 0
            
            # Convert to dict format for preprocessing
            transaction_dicts = [txn.to_dict() for txn in transactions]
            
            # Initialize model if not exists
            if self.model is None:
                self.model = ModelFactory.create_model(
                    model_type=self.model_type,
                    input_shape=(self.sequence_length, 8),  # 8 features per data pipeline
                    output_dim=1,
                    gru_units=self.gru_units,
                    db_session=db,  # Pass db session for feature engineering
                    user_id=self.user_id  # Pass user_id for demographic data
                )
            
            # Preprocess data
            X_train, y_train = self.model.preprocess_data(transaction_dicts)
            
            return X_train, y_train, len(transaction_dicts)
    
    def train_local_model(self, conditions: str = "manual") -> Dict[str, Any]:
        """
        Train the model locally on device.
        
        Args:
            conditions: Training conditions that triggered this training
            
        Returns:
            Training results including weights and metrics
        """
        print(f"[Device {self.user_id}] Starting local training...")
        
        # Check conditions
        if not self.check_training_conditions(conditions):
            return {
                'success': False,
                'message': 'Training conditions not met'
            }
        
        # Prepare data
        X_train, y_train, num_samples = self.prepare_local_data()
        
        if X_train is None or len(X_train) == 0:
            return {
                'success': False,
                'message': 'Insufficient data for training'
            }
        
        # Get current model version
        with get_db_context() as db:
            model_version_record = ModelVersionOps.get_latest(db=db, model_type=self.model_type)
            model_version = model_version_record.version if model_version_record else 0
            
            # Create training log
            log = DeviceTrainingLogOps.create(
                db=db,
                user_id=self.user_id,
                model_version=model_version,
                num_samples=num_samples,
                conditions_met=conditions
            )
            log_id = log.id
        
        # Initialize or compile model
        if self.model is None:
            self.model = ModelFactory.create_model(
                model_type=self.model_type,
                input_shape=(self.sequence_length, 4),
                output_dim=1,
                gru_units=self.gru_units
            )
        
        self.model.compile_model()
        
        # Train model
        print(f"[Device {self.user_id}] Training on {len(X_train)} sequences...")
        metrics = self.model.train(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0
        )
        
        # Get trained weights
        weights = self.model.get_weights()
        
        # Update training log
        with get_db_context() as db:
            DeviceTrainingLogOps.complete_training(
                db=db,
                log_id=log_id,
                loss=metrics['loss']
            )
        
        print(f"[Device {self.user_id}] Training completed. Loss: {metrics['loss']:.4f}")
        
        return {
            'success': True,
            'user_id': self.user_id,
            'model_version': model_version,
            'weights': weights,
            'metrics': metrics,
            'num_samples': num_samples,
            'conditions': conditions
        }
    
    async def send_weights_to_federated_server(self, training_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Send trained weights to federated learning server.
        
        Args:
            training_result: Result from local training
            
        Returns:
            Response from federated server
        """
        if not training_result['success']:
            return {'success': False, 'message': 'Training failed'}
        
        print(f"[Device {self.user_id}] Sending weights to federated server...")
        
        # Serialize weights
        from utils.encryption import SecureAggregation
        secure_agg = SecureAggregation()
        weights_serialized = secure_agg.serialize_weights(training_result['weights'])
        
        # Prepare payload
        payload = {
            'user_id': training_result['user_id'],
            'model_version': training_result['model_version'],
            'model_type': self.model_type,
            'weights': weights_serialized,
            'num_samples': training_result['num_samples'],
            'metrics': training_result['metrics']
        }
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.federated_server_url}/aggregate/submit",
                    json=payload
                )
                response.raise_for_status()
                result = response.json()
                
                print(f"[Device {self.user_id}] Weights submitted successfully")
                return result
        except Exception as e:
            print(f"[Device {self.user_id}] Failed to submit weights: {str(e)}")
            return {
                'success': False,
                'message': f'Failed to submit weights: {str(e)}'
            }
    
    async def get_global_model(self) -> bool:
        """
        Retrieve the latest global model from federated server and update local model.
        
        Returns:
            True if successful
        """
        print(f"[Device {self.user_id}] Retrieving global model...")
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(
                    f"{self.federated_server_url}/model/global"
                )
                response.raise_for_status()
                result = response.json()
                
                if result['status'] == 'not_available':
                    print(f"[Device {self.user_id}] No global model available yet")
                    return False
                
                # Get the serialized weights
                weights_serialized = result['data']['weights']
                global_round = result['data']['global_round']
                
                # Deserialize weights
                from utils.encryption import SecureAggregation
                secure_agg = SecureAggregation()
                global_weights = secure_agg.deserialize_weights(weights_serialized)
                
                # Update local model with global weights
                if self.model is None:
                    # Initialize model if needed
                    self.model = ModelFactory.create_model(
                        model_type=self.model_type,
                        input_shape=(self.sequence_length, 4),
                        output_dim=1,
                        gru_units=self.gru_units
                    )
                    self.model.compile_model()
                
                # Set the global weights to local model
                self.model.set_weights(global_weights)
                
                print(f"[Device {self.user_id}] Updated to global model version {global_round}")
                
                # Log the update in database
                with get_db_context() as db:
                    ModelVersionOps.create_or_update(
                        db=db,
                        user_id=self.user_id,
                        model_version=global_round,
                        model_type=self.model_type
                    )
                
                return True
                
        except Exception as e:
            print(f"[Device {self.user_id}] Failed to retrieve global model: {str(e)}")
            return False

