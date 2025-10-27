"""Federated Learning Server with FedAvg and Differential Privacy."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from dotenv import load_dotenv
from typing import Dict, Any

from federated_server.federated_aggregator import FederatedAggregator
from backend.schemas import StatusResponse
from database.database import get_db_context
from database.operations import ModelVersionOps, AggregatedInsightsOps
from pydantic import BaseModel
import numpy as np

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Federated Learning Server",
    description="Secure federated learning server with FedAvg and differential privacy",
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

# Initialize federated aggregator
min_clients = int(os.getenv("MIN_CLIENTS", 1))
aggregator = FederatedAggregator(min_clients=min_clients)


class ClientUpdate(BaseModel):
    """Schema for client model update."""
    user_id: str
    model_version: int
    model_type: str
    weights: str  # Serialized weights
    num_samples: int
    metrics: Dict[str, Any]


@app.get("/", response_model=StatusResponse)
async def root():
    """Root endpoint."""
    return StatusResponse(
        status="success",
        message="Federated Learning Server is running"
    )


@app.get("/health", response_model=StatusResponse)
async def health_check():
    """Health check endpoint."""
    return StatusResponse(
        status="healthy",
        message="Federated server is operational"
    )


@app.post("/aggregate/submit", response_model=StatusResponse)
async def submit_client_update(
    update: ClientUpdate,
    background_tasks: BackgroundTasks
):
    """
    Submit client model update for aggregation.
    
    This endpoint receives encrypted model updates from devices,
    validates them, and adds them to the pending aggregation queue.
    """
    try:
        print(f"\n[Federated Server] Received update from client: {update.user_id}")
        
        # Validate update
        update_dict = update.dict()
        
        if not aggregator.validate_update(update_dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid client update"
            )
        
        # Add to pending updates
        aggregator.add_client_update(update_dict)
        
        # Check if we can aggregate
        if aggregator.can_aggregate():
            print("[Federated Server] Enough clients available. Triggering aggregation...")
            # Perform aggregation in background
            background_tasks.add_task(perform_aggregation)
        
        return StatusResponse(
            status="success",
            message="Client update received",
            data={
                'user_id': update.user_id,
                'pending_clients': len(aggregator.pending_updates),
                'can_aggregate': aggregator.can_aggregate()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process client update: {str(e)}"
        )


async def perform_aggregation():
    """
    Perform federated aggregation.
    
    This applies FedAvg algorithm, adds differential privacy noise,
    and updates the global model.
    """
    try:
        print("[Federated Server] Starting aggregation process...")
        
        # Aggregate weights
        global_weights, stats = aggregator.aggregate_weights()
        
        # Save model version to database
        with get_db_context() as db:
            model_version = ModelVersionOps.create(
                db=db,
                version=aggregator.global_round,
                model_type="gru",
                global_round=aggregator.global_round,
                num_clients=stats['num_clients']
            )
            
            # Update performance metrics
            import json
            ModelVersionOps.update_metrics(
                db=db,
                version_id=model_version.id,
                metrics=json.dumps(stats)
            )
        
        # Update aggregated insights (simulated)
        update_aggregated_insights(stats)
        
        print(f"[Federated Server] Aggregation complete. Global model updated to version {aggregator.global_round}")
        
    except Exception as e:
        print(f"[Federated Server] Aggregation failed: {str(e)}")


def update_aggregated_insights(stats: Dict[str, Any]):
    """
    Update aggregated insights based on federated learning results.
    
    In a real implementation, this would compute privacy-preserving
    statistics from the aggregated model.
    """
    try:
        with get_db_context() as db:
            # Simulate aggregated insights for different categories and locations
            categories = ['grocery', 'food_delivery', 'transport', 'healthcare', 'clothing']
            locations = ['Bengaluru', 'Mumbai', 'Delhi']
            demographics = ['mid_income', 'high_income', 'family_4']
            
            for category in categories:
                for location in locations:
                    for demographic in demographics:
                        # Simulate statistics (in real implementation, these would come from the model)
                        base_avg = np.random.uniform(1000, 5000)
                        
                        AggregatedInsightsOps.upsert(
                            db=db,
                            category=category,
                            geo_stamp=location,
                            demographic=demographic,
                            avg_spending=base_avg,
                            percentile_25=base_avg * 0.7,
                            percentile_50=base_avg * 1.0,
                            percentile_75=base_avg * 1.3,
                            sample_count=stats.get('total_samples', 100)
                        )
            
            print("[Federated Server] Aggregated insights updated")
            
    except Exception as e:
        print(f"[Federated Server] Failed to update insights: {str(e)}")


@app.get("/aggregate/status", response_model=StatusResponse)
async def get_aggregation_status():
    """Get the current status of the aggregation process."""
    try:
        metrics = aggregator.compute_aggregation_metrics()
        
        return StatusResponse(
            status="success",
            message="Aggregation status retrieved",
            data=metrics
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get aggregation status: {str(e)}"
        )


@app.get("/model/global", response_model=StatusResponse)
async def get_global_model():
    """
    Get the current global model.
    
    Devices can download this to update their local models.
    """
    try:
        if aggregator.global_weights is None:
            return StatusResponse(
                status="not_available",
                message="No global model available yet"
            )
        
        # Serialize weights
        weights_serialized = aggregator.secure_agg.serialize_weights(aggregator.global_weights)
        
        return StatusResponse(
            status="success",
            message="Global model retrieved",
            data={
                'global_round': aggregator.global_round,
                'weights': weights_serialized
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get global model: {str(e)}"
        )


@app.get("/privacy/metrics", response_model=StatusResponse)
async def get_privacy_metrics():
    """Get differential privacy metrics."""
    try:
        privacy_metrics = aggregator.dp.compute_privacy_spent(
            num_rounds=aggregator.global_round,
            num_samples=1000  # Approximate
        )
        
        return StatusResponse(
            status="success",
            message="Privacy metrics retrieved",
            data=privacy_metrics
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get privacy metrics: {str(e)}"
        )


if __name__ == "__main__":
    host = os.getenv("FEDERATED_HOST", "127.0.0.1")
    port = int(os.getenv("FEDERATED_PORT", 8002))
    
    print(f"Starting Federated Learning Server on {host}:{port}")
    print(f"Minimum clients required for aggregation: {min_clients}")
    uvicorn.run(app, host=host, port=port)

