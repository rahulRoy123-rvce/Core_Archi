"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional, List


class TransactionCreate(BaseModel):
    """Schema for creating a transaction."""
    user_id: str = Field(..., description="User identifier")
    amount: float = Field(..., gt=0, description="Transaction amount")
    category: str = Field(..., description="Transaction category")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Transaction timestamp")
    geo_stamp: str = Field(..., description="Geographic location")
    description: Optional[str] = Field(None, description="Optional description")


class TransactionResponse(BaseModel):
    """Schema for transaction response."""
    id: int
    user_id: str
    amount: float
    category: str
    timestamp: datetime
    geo_stamp: str
    description: Optional[str]
    
    class Config:
        from_attributes = True


class TransactionBatch(BaseModel):
    """Schema for batch transaction creation."""
    transactions: List[TransactionCreate]


class StatusResponse(BaseModel):
    """Generic status response."""
    status: str
    message: str
    data: Optional[dict] = None


class TrainingTrigger(BaseModel):
    """Schema for triggering training."""
    user_id: str
    conditions_met: str = "manual"  # idle, charging, wifi, manual


class InsightRequest(BaseModel):
    """Schema for requesting insights."""
    user_id: str
    geo_stamp: Optional[str] = None
    demographic: Optional[str] = None


class InsightResponse(BaseModel):
    """Schema for insight response."""
    category: str
    user_spending: float
    comparison_avg: float
    percentile: Optional[float]
    insight_text: str

