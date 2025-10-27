"""Data aggregation utilities for feature engineering per data pipeline architecture."""

import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime
from collections import defaultdict
from sqlalchemy.orm import Session
from database.operations import TransactionOps, UserOps, AggregatedInsightsOps


class DataAggregator:
    """
    Aggregates transaction and user data to create features per data pipeline:
    Features: [income_bracket, household_size, city, merchant_category, 
               avg_monthly_spend, peer_avg_spend, seasonality_factor, previous_month_diff]
    Target: spending_difference_percent = (user_spend - peer_avg_spend) / peer_avg_spend
    """
    
    # Encoding mappings
    INCOME_BRACKET_MAPPING = {
        '<5L': 0,
        '5-10L': 1,
        '10-15L': 2,
        '>15L': 3,
        'unknown': -1
    }
    
    CITY_MAPPING = {
        'bengaluru': 0,
        'mumbai': 1,
        'delhi': 2,
        'pune': 3,
        'chennai': 4,
        'hyderabad': 5,
        'unknown': -1
    }
    
    CATEGORY_MAPPING = {
        'groceries': 0,
        'dining': 1,
        'transport': 2,
        'healthcare': 3,
        'clothing': 4,
        'electronics': 5,
        'e-commerce': 6,
        'fuel': 7,
        'other': 8
    }
    
    @staticmethod
    def encode_income_bracket(income_bracket: str) -> float:
        """Encode income bracket to numerical value."""
        return DataAggregator.INCOME_BRACKET_MAPPING.get(income_bracket, -1) / 3.0
    
    @staticmethod
    def encode_city(city: str) -> float:
        """Encode city to numerical value."""
        city_lower = city.lower() if city else 'unknown'
        return DataAggregator.CITY_MAPPING.get(city_lower, -1) / 5.0
    
    @staticmethod
    def encode_category(category: str) -> float:
        """Encode category to numerical value."""
        category_lower = category.lower() if category else 'other'
        return DataAggregator.CATEGORY_MAPPING.get(category_lower, 8) / 8.0
    
    @staticmethod
    def normalize_household_size(size: int) -> float:
        """Normalize household size (1-10 range)."""
        return min(size, 10) / 10.0 if size else 0.5
    
    @staticmethod
    def compute_monthly_spending(transactions: List[Dict]) -> Dict[str, Dict[str, float]]:
        """
        Compute monthly spending per category.
        
        Returns:
            Dict[month_key, Dict[category, total_amount]]
        """
        monthly_spend = defaultdict(lambda: defaultdict(float))
        
        for txn in transactions:
            timestamp = txn.get('timestamp')
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            
            month_key = timestamp.strftime('%Y-%m') if timestamp else 'unknown'
            category = txn.get('category', 'other').lower()
            amount = float(txn.get('amount', 0))
            
            monthly_spend[month_key][category] += amount
        
        return dict(monthly_spend)
    
    @staticmethod
    def get_peer_average(db: Session, category: str, city: str, income_bracket: str) -> float:
        """
        Get peer average spending from aggregated insights.
        If not available, return estimated average.
        """
        insights = AggregatedInsightsOps.get_by_category_geo(db, category, city)
        
        if insights:
            # Find matching demographic
            for insight in insights:
                if insight.demographic == income_bracket:
                    return insight.avg_spending
            
            # If no exact match, use overall average for that category/city
            return sum(i.avg_spending for i in insights) / len(insights)
        
        # Default fallback based on category
        default_averages = {
            'groceries': 2000.0,
            'dining': 1500.0,
            'transport': 2000.0,
            'healthcare': 1500.0,
            'clothing': 1000.0,
            'electronics': 2500.0,
            'e-commerce': 1200.0,
            'fuel': 1500.0,
            'other': 1000.0
        }
        return default_averages.get(category.lower(), 1000.0)
    
    @staticmethod
    def aggregate_user_data(db: Session, user_id: str, transactions: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aggregate user data to create feature matrix and target values.
        
        Args:
            db: Database session
            user_id: User identifier
            transactions: List of transaction dictionaries
            
        Returns:
            X: Feature matrix (num_samples, 8)
            y: Target values (num_samples, 1)
        """
        # Get user demographics
        user = UserOps.get_by_user_id(db, user_id)
        if not user:
            return np.array([]), np.array([])
        
        # Encode user demographics
        income_encoded = DataAggregator.encode_income_bracket(user.income_bracket or 'unknown')
        household_size_encoded = DataAggregator.normalize_household_size(user.household_size or 3)
        city_encoded = DataAggregator.encode_city(user.city or 'unknown')
        
        # Compute monthly spending
        monthly_spending = DataAggregator.compute_monthly_spending(transactions)
        
        if len(monthly_spending) < 2:
            # Need at least 2 months for previous_month_diff
            return np.array([]), np.array([])
        
        # Sort months chronologically
        sorted_months = sorted(monthly_spending.keys())
        
        X_list = []
        y_list = []
        
        # Create samples for each month (starting from second month)
        for i in range(1, len(sorted_months)):
            current_month = sorted_months[i]
            previous_month = sorted_months[i - 1]
            
            # Get seasonality factor (month index 1-12)
            month_num = int(current_month.split('-')[1])
            seasonality_factor = (month_num - 1) / 11.0  # Normalize 0-1
            
            # Process each category in current month
            for category, current_spend in monthly_spending[current_month].items():
                # Get peer average
                peer_avg = DataAggregator.get_peer_average(
                    db, category, user.city or 'unknown', user.income_bracket or 'unknown'
                )
                
                # Calculate previous month difference
                prev_spend = monthly_spending[previous_month].get(category, 0)
                if prev_spend > 0:
                    prev_diff_percent = (current_spend - prev_spend) / prev_spend
                else:
                    prev_diff_percent = 0.0
                
                # Normalize spending values
                avg_monthly_spend_norm = current_spend / 5000.0  # Normalize by 5000
                peer_avg_norm = peer_avg / 5000.0
                prev_diff_norm = np.tanh(prev_diff_percent)  # Squash to [-1, 1]
                
                # Encode category
                category_encoded = DataAggregator.encode_category(category)
                
                # Create feature vector
                features = [
                    income_encoded,
                    household_size_encoded,
                    city_encoded,
                    category_encoded,
                    avg_monthly_spend_norm,
                    peer_avg_norm,
                    seasonality_factor,
                    prev_diff_norm
                ]
                
                # Calculate target: spending_difference_percent
                if peer_avg > 0:
                    spending_diff_percent = (current_spend - peer_avg) / peer_avg
                else:
                    spending_diff_percent = 0.0
                
                # Normalize target to reasonable range
                target = np.tanh(spending_diff_percent)  # Squash to [-1, 1]
                
                X_list.append(features)
                y_list.append([target])
        
        if not X_list:
            return np.array([]), np.array([])
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        return X, y



