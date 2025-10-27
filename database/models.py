"""Database models for the wallet application."""

from sqlalchemy import Column, Integer, Float, String, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class Transaction(Base):
    """Transaction model storing user spending data."""
    
    __tablename__ = "transactions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    amount = Column(Float, nullable=False)
    category = Column(String, nullable=False)  # grocery, food_delivery, transport, etc.
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    geo_stamp = Column(String, nullable=True)  # City/region
    description = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "amount": self.amount,
            "category": self.category,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "geo_stamp": self.geo_stamp,
            "description": self.description
        }


class ModelVersion(Base):
    """Track model versions and updates."""
    
    __tablename__ = "model_versions"
    
    id = Column(Integer, primary_key=True, index=True)
    version = Column(Integer, nullable=False)
    model_type = Column(String, nullable=False)  # gru, lstm, transformer, etc.
    global_round = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    num_clients = Column(Integer, default=0)
    performance_metrics = Column(String, nullable=True)  # JSON string
    
    def to_dict(self):
        return {
            "id": self.id,
            "version": self.version,
            "model_type": self.model_type,
            "global_round": self.global_round,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "num_clients": self.num_clients,
            "performance_metrics": self.performance_metrics
        }


class DeviceTrainingLog(Base):
    """Log of local training sessions on devices."""
    
    __tablename__ = "device_training_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    model_version = Column(Integer, nullable=False)
    training_started = Column(DateTime, default=datetime.utcnow)
    training_completed = Column(DateTime, nullable=True)
    num_samples = Column(Integer, default=0)
    loss = Column(Float, nullable=True)
    conditions_met = Column(String, nullable=True)  # idle, charging, wifi
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "model_version": self.model_version,
            "training_started": self.training_started.isoformat() if self.training_started else None,
            "training_completed": self.training_completed.isoformat() if self.training_completed else None,
            "num_samples": self.num_samples,
            "loss": self.loss,
            "conditions_met": self.conditions_met
        }


class User(Base):
    """User demographics and profile information."""
    
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, index=True, nullable=False)
    age_group = Column(String, nullable=True)
    income_bracket = Column(String, nullable=True)  # <5L, 5-10L, 10-15L, >15L
    occupation_type = Column(String, nullable=True)
    education_level = Column(String, nullable=True)
    city = Column(String, nullable=True)
    household_size = Column(Integer, nullable=True)
    marital_status = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "age_group": self.age_group,
            "income_bracket": self.income_bracket,
            "occupation_type": self.occupation_type,
            "education_level": self.education_level,
            "city": self.city,
            "household_size": self.household_size,
            "marital_status": self.marital_status
        }


class AggregatedInsights(Base):
    """Store aggregated insights for comparison (privacy-preserved)."""
    
    __tablename__ = "aggregated_insights"
    
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String, nullable=False)
    geo_stamp = Column(String, nullable=False)
    demographic = Column(String, nullable=True)  # income_bracket, family_size, etc.
    avg_spending = Column(Float, nullable=False)
    percentile_25 = Column(Float, nullable=True)
    percentile_50 = Column(Float, nullable=True)
    percentile_75 = Column(Float, nullable=True)
    sample_count = Column(Integer, default=0)
    last_updated = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "category": self.category,
            "geo_stamp": self.geo_stamp,
            "demographic": self.demographic,
            "avg_spending": self.avg_spending,
            "percentile_25": self.percentile_25,
            "percentile_50": self.percentile_50,
            "percentile_75": self.percentile_75,
            "sample_count": self.sample_count,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None
        }



