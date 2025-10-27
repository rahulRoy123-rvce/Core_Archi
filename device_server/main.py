"""Device server simulating on-device training."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from dotenv import load_dotenv
from typing import Dict, Any

from device_server.training_manager import TrainingManager
from backend.schemas import StatusResponse, TrainingTrigger

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Device Server",
    description="On-device training server for federated learning",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store training managers (in production, this would be one per device)
training_managers: Dict[str, TrainingManager] = {}


@app.get("/", response_model=StatusResponse)
async def root():
    """Root endpoint."""
    return StatusResponse(
        status="success",
        message="Device Server is running"
    )


@app.get("/health", response_model=StatusResponse)
async def health_check():
    """Health check endpoint."""
    return StatusResponse(
        status="healthy",
        message="Device server is operational"
    )


@app.post("/train/trigger", response_model=StatusResponse)
async def trigger_training(trigger: TrainingTrigger):
    """
    Trigger local training on device.
    
    This simulates the on-device training process that would be triggered
    when conditions are met (idle + charging + wifi).
    """
    try:
        user_id = trigger.user_id
        conditions = trigger.conditions_met
        
        print(f"\n{'='*60}")
        print(f"Training triggered for user: {user_id}")
        print(f"Conditions: {conditions}")
        print(f"{'='*60}\n")
        
        # Get or create training manager
        if user_id not in training_managers:
            training_managers[user_id] = TrainingManager(user_id)
        
        manager = training_managers[user_id]
        
        # Perform local training
        training_result = manager.train_local_model(conditions=conditions)
        
        if not training_result['success']:
            return StatusResponse(
                status="failed",
                message=training_result['message']
            )
        
        # Send weights to federated server
        federated_result = await manager.send_weights_to_federated_server(training_result)
        
        return StatusResponse(
            status="success",
            message="Local training completed and weights submitted",
            data={
                'training_metrics': training_result['metrics'],
                'num_samples': training_result['num_samples'],
                'federated_response': federated_result
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )


@app.post("/inference/local", response_model=StatusResponse)
async def local_inference(user_id: str):
    """
    Perform local inference for a user.
    
    This generates insights using the local model without sending data to server.
    """
    try:
        if user_id not in training_managers:
            training_managers[user_id] = TrainingManager(user_id)
        
        manager = training_managers[user_id]
        
        # Prepare data
        X_train, y_train, num_samples = manager.prepare_local_data()
        
        if X_train is None or len(X_train) == 0:
            return StatusResponse(
                status="failed",
                message="Insufficient data for inference"
            )
        
        # Get insights (in real implementation, this would use the trained model)
        from utils.insights_generator import InsightsGenerator
        from database.database import get_db_context
        
        with get_db_context() as db:
            insights_gen = InsightsGenerator()
            insights = insights_gen.generate_insights(db=db, user_id=user_id)
        
        return StatusResponse(
            status="success",
            message=f"Generated {len(insights)} insights",
            data={'insights': insights}
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {str(e)}"
        )


@app.get("/model/status/{user_id}", response_model=StatusResponse)
async def get_model_status(user_id: str):
    """Get the status of the local model for a user."""
    try:
        if user_id not in training_managers:
            return StatusResponse(
                status="not_initialized",
                message="No training manager for this user"
            )
        
        manager = training_managers[user_id]
        
        return StatusResponse(
            status="success",
            message="Model status retrieved",
            data={
                'user_id': user_id,
                'model_type': manager.model_type,
                'model_initialized': manager.model is not None
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model status: {str(e)}"
        )


if __name__ == "__main__":
    host = os.getenv("DEVICE_HOST", "127.0.0.1")
    port = int(os.getenv("DEVICE_PORT", 8001))
    
    print(f"Starting Device Server on {host}:{port}")
    print("This server simulates on-device training with local data")
    uvicorn.run(app, host=host, port=port)

