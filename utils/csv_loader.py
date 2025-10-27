"""Utility to load data from CSV files into the database."""

import csv
from datetime import datetime
from pathlib import Path
from typing import List, Dict
from database.operations import UserOps, TransactionOps
from sqlalchemy.orm import Session


class CSVDataLoader:
    """Load users and transactions from CSV files."""
    
    @staticmethod
    def load_users_from_csv(db: Session, csv_path: str) -> int:
        """
        Load users from CSV file.
        
        Args:
            db: Database session
            csv_path: Path to users.csv file
            
        Returns:
            Number of users loaded
        """
        csv_file = Path(csv_path)
        if not csv_file.exists():
            print(f"⚠️  CSV file not found: {csv_path}")
            return 0
        
        count = 0
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Check if user already exists
                existing_user = UserOps.get_by_user_id(db, row['user_id'])
                if existing_user:
                    continue
                
                # Create new user
                try:
                    UserOps.create(
                        db=db,
                        user_id=row['user_id'],
                        age_group=row.get('age_group'),
                        income_bracket=row.get('income_bracket'),
                        occupation_type=row.get('occupation_type'),
                        education_level=row.get('education_level'),
                        city=row.get('city'),
                        household_size=int(row['household_size']) if row.get('household_size') else None,
                        marital_status=row.get('marital_status')
                    )
                    count += 1
                except Exception as e:
                    print(f"⚠️  Error loading user {row.get('user_id')}: {e}")
        
        return count
    
    @staticmethod
    def load_transactions_from_csv(db: Session, csv_path: str, limit: int = None) -> int:
        """
        Load transactions from CSV file.
        
        Args:
            db: Database session
            csv_path: Path to transactions.csv file
            limit: Maximum number of transactions to load (optional)
            
        Returns:
            Number of transactions loaded
        """
        csv_file = Path(csv_path)
        if not csv_file.exists():
            print(f"⚠️  CSV file not found: {csv_path}")
            return 0
        
        count = 0
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if limit and count >= limit:
                    break
                
                # Parse transaction date
                try:
                    transaction_date = datetime.strptime(row['transaction_date'], '%Y-%m-%d')
                except:
                    print(f"⚠️  Invalid date format: {row.get('transaction_date')}")
                    continue
                
                # Create transaction
                try:
                    TransactionOps.create(
                        db=db,
                        user_id=row['user_id'],
                        amount=float(row['amount']),
                        category=row.get('merchant_category', 'other'),
                        timestamp=transaction_date,
                        geo_stamp=row.get('location_city'),
                        description=f"{row.get('merchant_name')} - {row.get('payment_method')}"
                    )
                    count += 1
                except Exception as e:
                    print(f"⚠️  Error loading transaction {row.get('transaction_id')}: {e}")
        
        return count
    
    @staticmethod
    def load_all_data(db: Session, dataset_dir: str = "dataset", 
                      transaction_limit: int = None) -> Dict[str, int]:
        """
        Load all data from CSV files in the dataset directory.
        
        Args:
            db: Database session
            dataset_dir: Directory containing CSV files
            transaction_limit: Maximum transactions to load (optional)
            
        Returns:
            Dictionary with counts of loaded records
        """
        dataset_path = Path(dataset_dir)
        
        print("📊 Loading data from CSV files...")
        
        # Load users
        users_csv = dataset_path / "users.csv"
        users_count = CSVDataLoader.load_users_from_csv(db, str(users_csv))
        print(f"  ✓ Loaded {users_count} users")
        
        # Load transactions
        transactions_csv = dataset_path / "transactions.csv"
        transactions_count = CSVDataLoader.load_transactions_from_csv(
            db, str(transactions_csv), limit=transaction_limit
        )
        print(f"  ✓ Loaded {transactions_count} transactions")
        
        return {
            'users': users_count,
            'transactions': transactions_count
        }



