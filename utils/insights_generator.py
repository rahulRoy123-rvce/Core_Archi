"""Generate personalized insights from spending data."""

import numpy as np
from typing import List, Dict, Any
from database.operations import TransactionOps, AggregatedInsightsOps
from sqlalchemy.orm import Session


class InsightsGenerator:
    """Generate AI-powered spending insights."""
    
    def __init__(self):
        """Initialize insights generator."""
        self.insight_templates = {
            'higher': "Your {category} spending is {percent:.1f}% higher than similar users in {location}",
            'lower': "Your {category} spending is {percent:.1f}% lower than similar users in {location}",
            'percentile_top': "Your {category} spending is in the top {percentile:.0f}% of your peer group",
            'percentile_bottom': "Your {category} spending is in the bottom {percentile:.0f}% of your peer group",
            'average': "Your {category} spending is about average for users in {location}"
        }
    
    def generate_insights(self, db: Session, user_id: str, 
                         geo_stamp: str = None, days: int = 30) -> List[Dict[str, Any]]:
        """
        Generate personalized insights for a user.
        
        Args:
            db: Database session
            user_id: User identifier
            geo_stamp: Geographic location
            days: Number of days to analyze
            
        Returns:
            List of insight dictionaries
        """
        insights = []
        
        # Get user transactions
        transactions = TransactionOps.get_recent(db=db, user_id=user_id, days=days)
        
        if not transactions:
            return insights
        
        # Group by category
        category_spending = {}
        for txn in transactions:
            category = txn.category
            if category not in category_spending:
                category_spending[category] = []
            category_spending[category].append(txn.amount)
        
        # Get location from first transaction if not provided
        if not geo_stamp and transactions:
            geo_stamp = transactions[0].geo_stamp
        
        # Generate insights for each category
        for category, amounts in category_spending.items():
            insight = self._generate_category_insight(
                db, category, amounts, geo_stamp
            )
            if insight:
                insights.append(insight)
        
        return insights
    
    def _generate_category_insight(self, db: Session, category: str, 
                                   amounts: List[float], geo_stamp: str) -> Dict[str, Any]:
        """Generate insight for a specific category."""
        user_avg = np.mean(amounts)
        user_total = np.sum(amounts)
        
        # Get aggregated data
        agg_insights = AggregatedInsightsOps.get_by_category_geo(
            db=db, category=category, geo_stamp=geo_stamp
        )
        
        if not agg_insights:
            return None
        
        agg = agg_insights[0]
        comparison_avg = agg.avg_spending
        
        # Calculate percentage difference
        diff_pct = ((user_avg - comparison_avg) / comparison_avg) * 100
        
        # Determine percentile
        percentile = self._calculate_percentile(
            user_avg, agg.percentile_25, agg.percentile_50, agg.percentile_75
        )
        
        # Generate insight text
        if abs(diff_pct) < 10:
            insight_text = self.insight_templates['average'].format(
                category=category.replace('_', ' ').title(),
                location=geo_stamp
            )
        elif diff_pct > 0:
            insight_text = self.insight_templates['higher'].format(
                category=category.replace('_', ' ').title(),
                percent=abs(diff_pct),
                location=geo_stamp
            )
        else:
            insight_text = self.insight_templates['lower'].format(
                category=category.replace('_', ' ').title(),
                percent=abs(diff_pct),
                location=geo_stamp
            )
        
        return {
            'category': category,
            'user_spending': user_total,
            'user_avg_per_transaction': user_avg,
            'comparison_avg': comparison_avg,
            'difference_percent': diff_pct,
            'percentile': percentile,
            'insight_text': insight_text,
            'num_transactions': len(amounts)
        }
    
    def _calculate_percentile(self, value: float, p25: float, 
                             p50: float, p75: float) -> float:
        """Calculate approximate percentile."""
        if value < p25:
            return 12.5
        elif value < p50:
            return 37.5
        elif value < p75:
            return 62.5
        else:
            return 87.5



