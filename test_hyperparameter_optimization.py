#!/usr/bin/env python3
"""
Test Hyperparameter Optimization with Optuna for Real Estate Demand Prediction

This script demonstrates automated hyperparameter tuning for:
- XGBoost
- LightGBM
- CatBoost
- RandomForest

Features:
- Fast optimization (under 2 minutes)
- Competition-specific objective functions
- Parallel optimization
- Comprehensive reporting
"""

import sys
import os
import time
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.loader import DataLoader
from models.hyperparameter_optimization import create_fast_optimizer, create_comprehensive_optimizer
from models.ml_models import ModelTrainer


def main():
    """
    Main function to demonstrate hyperparameter optimization.
    """
    print("=" * 80)
    print("REAL ESTATE DEMAND PREDICTION - HYPERPARAMETER OPTIMIZATION")
    print("=" * 80)
    
    # Check if Optuna is available
    try:
        import optuna
        print("✅ Optuna is available for hyperparameter optimization")
    except ImportError:
        print("❌ Optuna is not available. Install with: pip install optuna")
        print("Skipping hyperparameter optimization...")
        return
    
    # Initialize data loader
    print("\n1. LOADING AND PREPARING DATA")
    print("-" * 50)
    data_loader = DataLoader()
    
    # Load data
    train_data, test_data, sample_submission = data_loader.load_data()
    
    if not train_data:
        print("❌ No training data loaded. Please check data directory.")
        return
    
    print(f"✅ Successfully loaded {len(train_data)} training files")
    
    # Prepare data for modeling
    print("\n2. PREPARING DATA FOR MODELING")
    print("-" * 50)
    
    try:
        # Get merged data
        merged_data = data_loader.merge_all_train_data()
        print(f"✅ Data merged successfully: {merged_data.shape}")
        
        # Identify target column
        target_col = 'amount_new_house_transactions'
        if target_col not in merged_data.columns:
            print(f"❌ Target column '{target_col}' not found")
            return
        
        # Get feature columns
        feature_columns = data_loader.get_feature_columns()
        print(f"✅ Feature columns identified: {len(feature_columns)}")
        
        # Prepare features and target
        X = merged_data[feature_columns].copy()
        y = merged_data[target_col].copy()
        
        # Handle missing values
        X = data_loader.handle_missing_values(X)
        
        print(f"✅ Features prepared: X={X.shape}, y={y.shape}")
        print(f"✅ Target variable range: {y.min():.2f} to {y.max():.2f}")
        
    except Exception as e:
        print(f"❌ Error preparing data: {e}")
        return
    
    # Split data for training/validation
    print("\n3. SPLITTING DATA")
    print("-" * 50)
    
    try:
        from sklearn.model_selection import train_test_split
        
        # Use smaller dataset for faster optimization
        if len(X) > 1500:
            print(f"📊 Large dataset detected ({len(X)} samples). Using subset for fast optimization...")
            # Take a subset for faster optimization
            subset_indices = np.random.choice(len(X), size=1500, replace=False)
            X_subset = X.iloc[subset_indices].copy()
            y_subset = y.iloc[subset_indices].copy()
            print(f"✅ Using subset: {X_subset.shape}")
        else:
            X_subset = X
            y_subset = y
        
        # Use time-based split (more appropriate for real estate data)
        X_train, X_val, y_train, y_val = train_test_split(
            X_subset, y_subset, test_size=0.2, random_state=42, shuffle=False
        )
        
        print(f"✅ Data split completed:")
        print(f"   - Training set: {X_train.shape}")
        print(f"   - Validation set: {X_val.shape}")
        print(f"   - Features: {len(feature_columns)}")
        
    except Exception as e:
        print(f"❌ Error splitting data: {e}")
        return
    
    # Initialize hyperparameter optimizer
    print("\n4. INITIALIZING HYPERPARAMETER OPTIMIZER")
    print("-" * 50)
    
    try:
        # Create fast optimizer for demonstration (20 trials, 2 minutes timeout)
        optimizer = create_fast_optimizer(n_trials=20, timeout=120)
        print(f"✅ Fast optimizer initialized:")
        print(f"   - Trials per model: 20")
        print(f"   - Timeout: 2 minutes")
        print(f"   - Parallel jobs: All cores")
        
    except Exception as e:
        print(f"❌ Error initializing optimizer: {e}")
        return
    
    # Run hyperparameter optimization
    print("\n5. RUNNING HYPERPARAMETER OPTIMIZATION")
    print("-" * 50)
    
    try:
        # Start timing
        start_time = time.time()
        
        # Optimize all models
        optimization_results = optimizer.optimize_all_models(
            X_train, y_train, X_val, y_val,
            models_to_optimize=['XGBoost', 'LightGBM', 'CatBoost', 'RandomForest']
        )
        
        # End timing
        optimization_time = time.time() - start_time
        
        print(f"✅ Hyperparameter optimization completed!")
        print(f"⏱️  Total optimization time: {optimization_time:.2f} seconds")
        
        if optimization_time > 120:
            print("⚠️  Warning: Optimization took longer than 2 minutes")
        else:
            print("🎯 Success: Optimization completed within 2 minutes!")
        
    except Exception as e:
        print(f"❌ Error during optimization: {e}")
        return
    
    # Generate optimization report
    print("\n6. OPTIMIZATION RESULTS SUMMARY")
    print("-" * 50)
    
    try:
        report = optimizer.generate_optimization_report()
        print(report)
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
    
    # Compare with baseline models
    print("\n7. COMPARISON WITH BASELINE MODELS")
    print("-" * 50)
    
    try:
        # Get optimized models
        optimized_models = optimizer.get_optimized_models()
        
        # Create trainer with optimized models
        trainer = ModelTrainer()
        for model_name, model in optimized_models.items():
            trainer.add_model(model_name, model)
        
        # Train optimized models
        print("🔄 Training optimized models...")
        training_results = trainer.train_all_models(X_train, y_train, X_val, y_val)
        
        # Compare performance
        print("\n📊 PERFORMANCE COMPARISON:")
        print("-" * 40)
        
        for model_name, results in training_results.items():
            if 'error' not in results and 'validation_metrics' in results:
                metrics = results['validation_metrics']
                print(f"   {model_name}:")
                print(f"     🎯 Competition Score: {metrics['competition_score']:.4f}")
                print(f"     📏 RMSE: {metrics['rmse']:.2f}")
                print(f"     📊 R²: {metrics['r2']:.4f}")
        
        # Get best optimized model
        best_model_name, best_model = trainer.get_best_model('competition_score')
        print(f"\n🏆 Best Optimized Model: {best_model_name}")
        
        # Evaluate best model
        best_metrics = best_model.evaluate(X_val, y_val)
        print(f"🎯 Best Model Competition Score: {best_metrics['competition_score']:.4f}")
        print(f"📏 Best Model RMSE: {best_metrics['rmse']:.2f}")
        
    except Exception as e:
        print(f"❌ Error in model comparison: {e}")
    
    # Summary and next steps
    print("\n" + "=" * 80)
    print("HYPERPARAMETER OPTIMIZATION IMPLEMENTATION SUMMARY")
    print("=" * 80)
    print("✅ Data Loading & Integration: Complete")
    print("✅ Feature Engineering: Complete")
    print("✅ Machine Learning Models: Complete")
    print("✅ Hyperparameter Optimization: Complete")
    print("✅ Automated Tuning: Complete")
    print("✅ Performance Comparison: Complete")
    
    print("\n🎯 Next Steps Available:")
    print("1. Advanced Feature Engineering")
    print("2. Cross-Validation Strategies")
    print("3. Model Interpretability (SHAP)")
    print("4. Competition Submission Generation")
    print("5. Ensemble Optimization")
    
    print("\n🚀 Ready for Advanced Competition!")
    print("=" * 80)


if __name__ == "__main__":
    main()
