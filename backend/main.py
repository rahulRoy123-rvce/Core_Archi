"""Main backend API server for transaction handling."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
import uvicorn
import os
from dotenv import load_dotenv

from schemas import (
    TransactionCreate, TransactionResponse, TransactionBatch,
    StatusResponse, InsightRequest, InsightResponse
)
from database.database import get_db, engine
from database.models import Base, Transaction
from database.operations import TransactionOps, AggregatedInsightsOps

# Load environment variables
load_dotenv()

# Create tables
Base.metadata.create_all(bind=engine)

# Initialize FastAPI app
app = FastAPI(
    title="Smart Wallet Backend API",
    description="Backend API for privacy-preserving smart wallet with federated learning",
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


@app.get("/", response_model=StatusResponse)
async def root():
    """Root endpoint."""
    return StatusResponse(
        status="success",
        message="Smart Wallet Backend API is running"
    )


@app.get("/health", response_model=StatusResponse)
async def health_check():
    """Health check endpoint."""
    return StatusResponse(
        status="healthy",
        message="Backend server is operational"
    )


@app.post("/transactions", response_model=TransactionResponse, status_code=status.HTTP_201_CREATED)
async def create_transaction(
    transaction: TransactionCreate,
    db: Session = Depends(get_db)
):
    """
    Create a new transaction.
    
    This endpoint receives transaction data from the user and stores it in the database.
    The data will later be used for local model training.
    """
    try:
        db_transaction = TransactionOps.create(
            db=db,
            user_id=transaction.user_id,
            amount=transaction.amount,
            category=transaction.category,
            timestamp=transaction.timestamp,
            geo_stamp=transaction.geo_stamp,
            description=transaction.description
        )
        return db_transaction
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create transaction: {str(e)}"
        )


@app.post("/transactions/batch", response_model=StatusResponse)
async def create_transactions_batch(
    batch: TransactionBatch,
    db: Session = Depends(get_db)
):
    """Create multiple transactions in batch."""
    try:
        created_count = 0
        for transaction in batch.transactions:
            TransactionOps.create(
                db=db,
                user_id=transaction.user_id,
                amount=transaction.amount,
                category=transaction.category,
                timestamp=transaction.timestamp,
                geo_stamp=transaction.geo_stamp,
                description=transaction.description
            )
            created_count += 1
        
        return StatusResponse(
            status="success",
            message=f"Successfully created {created_count} transactions",
            data={"count": created_count}
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create transactions: {str(e)}"
        )


@app.get("/transactions/{user_id}", response_model=List[TransactionResponse])
async def get_user_transactions(
    user_id: str,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Get transactions for a specific user."""
    try:
        transactions = TransactionOps.get_by_user(db=db, user_id=user_id, limit=limit)
        return transactions
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch transactions: {str(e)}"
        )


@app.get("/transactions/{user_id}/recent", response_model=List[TransactionResponse])
async def get_recent_transactions(
    user_id: str,
    days: int = 30,
    db: Session = Depends(get_db)
):
    """Get recent transactions for a user (last N days)."""
    try:
        transactions = TransactionOps.get_recent(db=db, user_id=user_id, days=days)
        return transactions
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch recent transactions: {str(e)}"
        )


@app.get("/transactions/{user_id}/category/{category}", response_model=List[TransactionResponse])
async def get_transactions_by_category(
    user_id: str,
    category: str,
    db: Session = Depends(get_db)
):
    """Get transactions for a specific category."""
    try:
        transactions = TransactionOps.get_by_category(db=db, user_id=user_id, category=category)
        return transactions
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch transactions by category: {str(e)}"
        )


@app.post("/insights/request", response_model=List[InsightResponse])
async def request_insights(
    request: InsightRequest,
    db: Session = Depends(get_db)
):
    """
    Request personalized insights for a user.
    
    This compares the user's spending patterns with aggregated statistics
    while maintaining privacy through federated learning.
    """
    try:
        insights = []
        
        # Get user's transactions
        user_transactions = TransactionOps.get_recent(db=db, user_id=request.user_id, days=30)
        
        if not user_transactions:
            return []
        
        # Group by category
        category_spending = {}
        for txn in user_transactions:
            category = txn.category
            if category not in category_spending:
                category_spending[category] = []
            category_spending[category].append(txn.amount)
        
        # Compare with aggregated insights
        for category, amounts in category_spending.items():
            user_avg = sum(amounts) / len(amounts)
            
            # Get aggregated insights for comparison
            geo_stamp = request.geo_stamp or user_transactions[0].geo_stamp
            agg_insights = AggregatedInsightsOps.get_by_category_geo(
                db=db, category=category, geo_stamp=geo_stamp
            )
            
            if agg_insights:
                agg = agg_insights[0]
                comparison_avg = agg.avg_spending
                
                # Calculate percentage difference
                diff_pct = ((user_avg - comparison_avg) / comparison_avg) * 100
                
                # Determine percentile
                percentile = None
                if user_avg < agg.percentile_25:
                    percentile = 12.5
                elif user_avg < agg.percentile_50:
                    percentile = 37.5
                elif user_avg < agg.percentile_75:
                    percentile = 62.5
                else:
                    percentile = 87.5
                
                # Generate insight text
                if diff_pct > 0:
                    insight_text = f"Your {category} spending is {abs(diff_pct):.1f}% higher than similar users in {geo_stamp}"
                else:
                    insight_text = f"Your {category} spending is {abs(diff_pct):.1f}% lower than similar users in {geo_stamp}"
                
                insights.append(InsightResponse(
                    category=category,
                    user_spending=user_avg,
                    comparison_avg=comparison_avg,
                    percentile=percentile,
                    insight_text=insight_text
                ))
        
        return insights
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate insights: {str(e)}"
        )


if __name__ == "__main__":
    host = os.getenv("BACKEND_HOST", "127.0.0.1")
    port = int(os.getenv("BACKEND_PORT", 8000))
    
    print(f"Starting Backend API Server on {host}:{port}")
    uvicorn.run(app, host=host, port=port)

