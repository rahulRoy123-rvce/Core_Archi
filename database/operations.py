"""Database operations for CRUD functionality."""

from sqlalchemy.orm import Session
from database.models import Transaction, ModelVersion, DeviceTrainingLog, AggregatedInsights, User
from typing import List, Optional
from datetime import datetime, timedelta


class TransactionOps:
    """Operations for Transaction table."""
    
    @staticmethod
    def create(db: Session, user_id: str, amount: float, category: str, 
               timestamp: datetime, geo_stamp: str, description: str = None) -> Transaction:
        """Create a new transaction."""
        transaction = Transaction(
            user_id=user_id,
            amount=amount,
            category=category,
            timestamp=timestamp,
            geo_stamp=geo_stamp,
            description=description
        )
        db.add(transaction)
        db.commit()
        db.refresh(transaction)
        return transaction
    
    @staticmethod
    def get_by_user(db: Session, user_id: str, limit: int = 100) -> List[Transaction]:
        """Get transactions for a specific user."""
        return db.query(Transaction).filter(
            Transaction.user_id == user_id
        ).order_by(Transaction.timestamp.desc()).limit(limit).all()
    
    @staticmethod
    def get_recent(db: Session, user_id: str, days: int = 30) -> List[Transaction]:
        """Get recent transactions for a user."""
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        return db.query(Transaction).filter(
            Transaction.user_id == user_id,
            Transaction.timestamp >= cutoff_date
        ).order_by(Transaction.timestamp.desc()).all()
    
    @staticmethod
    def get_by_category(db: Session, user_id: str, category: str) -> List[Transaction]:
        """Get transactions by category."""
        return db.query(Transaction).filter(
            Transaction.user_id == user_id,
            Transaction.category == category
        ).order_by(Transaction.timestamp.desc()).all()


class ModelVersionOps:
    """Operations for ModelVersion table."""
    
    @staticmethod
    def create(db: Session, version: int, model_type: str, 
               global_round: int = 0, num_clients: int = 0) -> ModelVersion:
        """Create a new model version record."""
        model_version = ModelVersion(
            version=version,
            model_type=model_type,
            global_round=global_round,
            num_clients=num_clients
        )
        db.add(model_version)
        db.commit()
        db.refresh(model_version)
        return model_version
    
    @staticmethod
    def get_latest(db: Session, model_type: str) -> Optional[ModelVersion]:
        """Get the latest model version."""
        return db.query(ModelVersion).filter(
            ModelVersion.model_type == model_type
        ).order_by(ModelVersion.version.desc()).first()
    
    @staticmethod
    def update_metrics(db: Session, version_id: int, metrics: str):
        """Update performance metrics for a model version."""
        model_version = db.query(ModelVersion).filter(ModelVersion.id == version_id).first()
        if model_version:
            model_version.performance_metrics = metrics
            db.commit()


class DeviceTrainingLogOps:
    """Operations for DeviceTrainingLog table."""
    
    @staticmethod
    def create(db: Session, user_id: str, model_version: int, 
               num_samples: int, conditions_met: str) -> DeviceTrainingLog:
        """Create a new training log entry."""
        log = DeviceTrainingLog(
            user_id=user_id,
            model_version=model_version,
            num_samples=num_samples,
            conditions_met=conditions_met
        )
        db.add(log)
        db.commit()
        db.refresh(log)
        return log
    
    @staticmethod
    def complete_training(db: Session, log_id: int, loss: float):
        """Mark training as completed with final loss."""
        log = db.query(DeviceTrainingLog).filter(DeviceTrainingLog.id == log_id).first()
        if log:
            log.training_completed = datetime.utcnow()
            log.loss = loss
            db.commit()
    
    @staticmethod
    def get_by_user(db: Session, user_id: str) -> List[DeviceTrainingLog]:
        """Get training logs for a user."""
        return db.query(DeviceTrainingLog).filter(
            DeviceTrainingLog.user_id == user_id
        ).order_by(DeviceTrainingLog.training_started.desc()).all()


class UserOps:
    """Operations for User table."""
    
    @staticmethod
    def create(db: Session, user_id: str, age_group: str = None, income_bracket: str = None,
               occupation_type: str = None, education_level: str = None, city: str = None,
               household_size: int = None, marital_status: str = None) -> User:
        """Create a new user."""
        user = User(
            user_id=user_id,
            age_group=age_group,
            income_bracket=income_bracket,
            occupation_type=occupation_type,
            education_level=education_level,
            city=city,
            household_size=household_size,
            marital_status=marital_status
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    
    @staticmethod
    def get_by_user_id(db: Session, user_id: str) -> Optional[User]:
        """Get user by user_id."""
        return db.query(User).filter(User.user_id == user_id).first()
    
    @staticmethod
    def get_all(db: Session) -> List[User]:
        """Get all users."""
        return db.query(User).all()


class AggregatedInsightsOps:
    """Operations for AggregatedInsights table."""
    
    @staticmethod
    def upsert(db: Session, category: str, geo_stamp: str, demographic: str,
               avg_spending: float, percentile_25: float, percentile_50: float,
               percentile_75: float, sample_count: int) -> AggregatedInsights:
        """Create or update aggregated insights."""
        insight = db.query(AggregatedInsights).filter(
            AggregatedInsights.category == category,
            AggregatedInsights.geo_stamp == geo_stamp,
            AggregatedInsights.demographic == demographic
        ).first()
        
        if insight:
            insight.avg_spending = avg_spending
            insight.percentile_25 = percentile_25
            insight.percentile_50 = percentile_50
            insight.percentile_75 = percentile_75
            insight.sample_count = sample_count
            insight.last_updated = datetime.utcnow()
        else:
            insight = AggregatedInsights(
                category=category,
                geo_stamp=geo_stamp,
                demographic=demographic,
                avg_spending=avg_spending,
                percentile_25=percentile_25,
                percentile_50=percentile_50,
                percentile_75=percentile_75,
                sample_count=sample_count
            )
            db.add(insight)
        
        db.commit()
        db.refresh(insight)
        return insight
    
    @staticmethod
    def get_by_category_geo(db: Session, category: str, geo_stamp: str) -> List[AggregatedInsights]:
        """Get insights by category and location."""
        return db.query(AggregatedInsights).filter(
            AggregatedInsights.category == category,
            AggregatedInsights.geo_stamp == geo_stamp
        ).all()



