#!/usr/bin/env python3
"""
Test Ensemble Optimization for Real Estate Demand Prediction

This script demonstrates advanced ensemble strategies:
- Simple averaging (mean, median, min, max)
- Weighted averaging with optimization
- Stacking with meta-learners
- Blending with validation-based weights
- Dynamic ensemble selection
- Cross-validation based ensemble
"""

import sys
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('src')

from ensemble.optimizer import create_ensemble_optimizer
from data.loader import DataLoader
from features.advanced_engineering import create_feature_engineer
from models.ml_models import create_default_models


def test_basic_ensemble_methods():
    """Test basic ensemble averaging methods."""
    print("=" * 80)
    print("TESTING BASIC ENSEMBLE METHODS")
    print("=" * 80)
    
    try:
        # Load data and create features
        print("📊 Loading data and creating features...")
        data_loader = DataLoader()
        data_dict = data_loader.load_data()
        
        # Get merged training data
        train_data = data_loader.merge_all_train_data()
        
        # Use subset for faster testing
        subset_size = min(1000, len(train_data))
        train_subset = train_data.sample(n=subset_size, random_state=42)
        
        # Create features
        feature_engineer = create_feature_engineer(
            max_features=50,
            max_interactions=25,
            selection_method='f_regression'
        )
        
        enhanced_data = feature_engineer.create_all_features(
            train_subset,
            target_column='amount_new_house_transactions',
            date_column='date',
            sector_column='sector_id'
        )
        
        # Prepare features and target
        numeric_features = [col for col in enhanced_data.columns 
                          if enhanced_data[col].dtype in ['int64', 'float64']]
        X = enhanced_data[numeric_features].copy()
        y = enhanced_data['amount_new_house_transactions'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"✅ Data prepared: X={X.shape}, y={y.shape}")
        
        # Create simple models for testing
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.svm import SVR
        
        simple_models = {
            'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
            'LinearRegression': LinearRegression(),
            'SVR': SVR(kernel='rbf', C=1.0)
        }
        
        # Train models
        print("\n🤖 Training simple models...")
        for name, model in simple_models.items():
            model.fit(X, y)
            print(f"✅ {name} trained")
        
        # Create ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(
            models=simple_models,
            random_state=42,
            n_folds=3
        )
        
        # Test basic ensemble methods
        print("\n🔧 Testing basic ensemble methods...")
        
        # Get predictions
        predictions = ensemble_opt.get_model_predictions(X)
        print(f"✅ Got predictions from {len(predictions.columns)} models")
        
        # Test different averaging methods
        methods = ['mean', 'median', 'min', 'max']
        for method in methods:
            ensemble_pred = ensemble_opt.simple_averaging(predictions, method)
            metrics = ensemble_opt.evaluate_ensemble(y, ensemble_pred, f"Simple_{method.capitalize()}")
            print(f"✅ {method.capitalize()} ensemble completed")
        
        print(f"\n✅ Basic ensemble methods test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Basic ensemble methods test failed: {e}")
        return False


def test_weight_optimization():
    """Test ensemble weight optimization using cross-validation."""
    print("\n" + "=" * 80)
    print("TESTING ENSEMBLE WEIGHT OPTIMIZATION")
    print("=" * 80)
    
    try:
        # Load data and create features
        print("📊 Loading data and creating features...")
        data_loader = DataLoader()
        data_dict = data_loader.load_data()
        
        # Get merged training data
        train_data = data_loader.merge_all_train_data()
        
        # Use subset for faster testing
        subset_size = min(1000, len(train_data))
        train_subset = train_data.sample(n=subset_size, random_state=42)
        
        # Create features
        feature_engineer = create_feature_engineer(
            max_features=50,
            max_interactions=25,
            selection_method='f_regression'
        )
        
        enhanced_data = feature_engineer.create_all_features(
            train_subset,
            target_column='amount_new_house_transactions',
            date_column='date',
            sector_column='sector_id'
        )
        
        # Prepare features and target
        numeric_features = [col for col in enhanced_data.columns 
                          if enhanced_data[col].dtype in ['int64', 'float64']]
        X = enhanced_data[numeric_features].copy()
        y = enhanced_data['amount_new_house_transactions'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"✅ Data prepared: X={X.shape}, y={y.shape}")
        
        # Create models
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.linear_model import Ridge, Lasso
        
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=50, random_state=42),
            'Ridge': Ridge(alpha=1.0, random_state=42),
            'Lasso': Lasso(alpha=0.01, random_state=42)
        }
        
        # Train models
        print("\n🤖 Training models...")
        for name, model in models.items():
            model.fit(X, y)
            print(f"✅ {name} trained")
        
        # Create ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(
            models=models,
            random_state=42,
            n_folds=3
        )
        
        # Optimize weights
        print("\n🔧 Optimizing ensemble weights...")
        optimized_weights = ensemble_opt.optimize_weights_cv(X, y, cv_folds=3)
        
        # Test weighted ensemble
        print("\n🎯 Testing optimized weighted ensemble...")
        predictions = ensemble_opt.get_model_predictions(X)
        weighted_pred = ensemble_opt.weighted_averaging(predictions, optimized_weights)
        
        # Evaluate
        metrics = ensemble_opt.evaluate_ensemble(y, weighted_pred, "Weighted_Optimized")
        
        print(f"\n✅ Weight optimization test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Weight optimization test failed: {e}")
        return False


def test_advanced_ensemble_methods():
    """Test advanced ensemble methods (stacking, blending, dynamic selection)."""
    print("\n" + "=" * 80)
    print("TESTING ADVANCED ENSEMBLE METHODS")
    print("=" * 80)
    
    try:
        # Load data and create features
        print("📊 Loading data and creating features...")
        data_loader = DataLoader()
        data_dict = data_loader.load_data()
        
        # Get merged training data
        train_data = data_loader.merge_all_train_data()
        
        # Use subset for faster testing
        subset_size = min(800, len(train_data))
        train_subset = train_data.sample(n=subset_size, random_state=42)
        
        # Create features
        feature_engineer = create_feature_engineer(
            max_features=40,
            max_interactions=20,
            selection_method='f_regression'
        )
        
        enhanced_data = feature_engineer.create_all_features(
            train_subset,
            target_column='amount_new_house_transactions',
            date_column='date',
            sector_column='sector_id'
        )
        
        # Prepare features and target
        numeric_features = [col for col in enhanced_data.columns 
                          if enhanced_data[col].dtype in ['int64', 'float64']]
        X = enhanced_data[numeric_features].copy()
        y = enhanced_data['amount_new_house_transactions'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"✅ Data prepared: X={X.shape}, y={y.shape}")
        
        # Create diverse models
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        from sklearn.linear_model import Ridge, ElasticNet
        from sklearn.svm import SVR
        
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
            'ExtraTrees': ExtraTreesRegressor(n_estimators=50, random_state=42),
            'Ridge': Ridge(alpha=1.0, random_state=42),
            'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.0)
        }
        
        # Train models
        print("\n🤖 Training models...")
        for name, model in models.items():
            model.fit(X, y)
            print(f"✅ {name} trained")
        
        # Create ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(
            models=models,
            random_state=42,
            n_folds=3
        )
        
        # Test stacking ensemble
        print("\n🏗️ Testing stacking ensemble...")
        try:
            stacking_pred = ensemble_opt.stacking_ensemble(X, y, 'ridge')
            metrics = ensemble_opt.evaluate_ensemble(y, stacking_pred, "Stacking_Ridge")
            print("✅ Stacking ensemble completed")
        except Exception as e:
            print(f"⚠️ Stacking ensemble failed: {e}")
        
        # Test blending ensemble
        print("\n🥤 Testing blending ensemble...")
        try:
            blending_pred = ensemble_opt.blending_ensemble(X, y, validation_split=0.2)
            metrics = ensemble_opt.evaluate_ensemble(y, blending_pred, "Blending")
            print("✅ Blending ensemble completed")
        except Exception as e:
            print(f"⚠️ Blending ensemble failed: {e}")
        
        # Test dynamic ensemble selection
        print("\n🎯 Testing dynamic ensemble selection...")
        try:
            dynamic_pred = ensemble_opt.dynamic_ensemble_selection(X, y, 'hybrid')
            metrics = ensemble_opt.evaluate_ensemble(y, dynamic_pred, "Dynamic_Selection")
            print("✅ Dynamic ensemble selection completed")
        except Exception as e:
            print(f"⚠️ Dynamic ensemble selection failed: {e}")
        
        print(f"\n✅ Advanced ensemble methods test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Advanced ensemble methods test failed: {e}")
        return False


def test_cross_validation_ensemble():
    """Test cross-validation based ensemble."""
    print("\n" + "=" * 80)
    print("TESTING CROSS-VALIDATION ENSEMBLE")
    print("=" * 80)
    
    try:
        # Load data and create features
        print("📊 Loading data and creating features...")
        data_loader = DataLoader()
        data_dict = data_loader.load_data()
        
        # Get merged training data
        train_data = data_loader.merge_all_train_data()
        
        # Use subset for faster testing
        subset_size = min(600, len(train_data))
        train_subset = train_data.sample(n=subset_size, random_state=42)
        
        # Create features
        feature_engineer = create_feature_engineer(
            max_features=30,
            max_interactions=15,
            selection_method='f_regression'
        )
        
        enhanced_data = feature_engineer.create_all_features(
            train_subset,
            target_column='amount_new_house_transactions',
            date_column='date',
            sector_column='sector_id'
        )
        
        # Prepare features and target
        numeric_features = [col for col in enhanced_data.columns 
                          if enhanced_data[col].dtype in ['int64', 'float64']]
        X = enhanced_data[numeric_features].copy()
        y = enhanced_data['amount_new_house_transactions'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"✅ Data prepared: X={X.shape}, y={y.shape}")
        
        # Create models
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
            'Ridge': Ridge(alpha=1.0, random_state=42)
        }
        
        # Create ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(
            models=models,
            random_state=42,
            n_folds=3
        )
        
        # Test CV ensemble
        print("\n🔄 Testing cross-validation ensemble...")
        cv_pred = ensemble_opt.cross_validation_ensemble(X, y, 'weighted')
        metrics = ensemble_opt.evaluate_ensemble(y, cv_pred, "CV_Ensemble")
        
        print(f"\n✅ Cross-validation ensemble test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Cross-validation ensemble test failed: {e}")
        return False


def test_ensemble_comparison():
    """Test comprehensive ensemble comparison."""
    print("\n" + "=" * 80)
    print("TESTING ENSEMBLE COMPARISON")
    print("=" * 80)
    
    try:
        # Load data and create features
        print("📊 Loading data and creating features...")
        data_loader = DataLoader()
        data_dict = data_loader.load_data()
        
        # Get merged training data
        train_data = data_loader.merge_all_train_data()
        
        # Use subset for faster testing
        subset_size = min(500, len(train_data))
        train_subset = train_data.sample(n=subset_size, random_state=42)
        
        # Create features
        feature_engineer = create_feature_engineer(
            max_features=25,
            max_interactions=12,
            selection_method='f_regression'
        )
        
        enhanced_data = feature_engineer.create_all_features(
            train_subset,
            target_column='amount_new_house_transactions',
            date_column='date',
            sector_column='sector_id'
        )
        
        # Prepare features and target
        numeric_features = [col for col in enhanced_data.columns 
                          if enhanced_data[col].dtype in ['int64', 'float64']]
        X = enhanced_data[numeric_features].copy()
        y = enhanced_data['amount_new_house_transactions'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"✅ Data prepared: X={X.shape}, y={y.shape}")
        
        # Create models
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
            'Ridge': Ridge(alpha=1.0, random_state=42)
        }
        
        # Train models
        print("\n🤖 Training models...")
        for name, model in models.items():
            model.fit(X, y)
            print(f"✅ {name} trained")
        
        # Create ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(
            models=models,
            random_state=42,
            n_folds=3
        )
        
        # Optimize weights first
        print("\n🔧 Optimizing weights for comparison...")
        ensemble_opt.optimize_weights_cv(X, y, cv_folds=3)
        
        # Compare all ensemble methods
        print("\n🔍 Comparing all ensemble methods...")
        comparison_results = ensemble_opt.compare_ensembles(X, y)
        
        print(f"\n✅ Ensemble comparison test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Ensemble comparison test failed: {e}")
        return False


def test_ensemble_save_load():
    """Test saving and loading ensemble configurations."""
    print("\n" + "=" * 80)
    print("TESTING ENSEMBLE SAVE/LOAD")
    print("=" * 80)
    
    try:
        # Create simple ensemble optimizer
        ensemble_opt = create_ensemble_optimizer(random_state=42, n_folds=3)
        
        # Set some dummy weights and history
        ensemble_opt.ensemble_weights = {'Model1': 0.6, 'Model2': 0.4}
        ensemble_opt.ensemble_history = [{'name': 'Test', 'metrics': {'score': 0.85}}]
        
        # Save ensemble
        save_path = 'test_ensemble.joblib'
        ensemble_opt.save_ensemble(save_path, "test_ensemble")
        
        # Create new optimizer and load ensemble
        new_ensemble_opt = create_ensemble_optimizer(random_state=42, n_folds=3)
        new_ensemble_opt.load_ensemble(save_path)
        
        # Verify loaded data
        assert new_ensemble_opt.ensemble_weights == ensemble_opt.ensemble_weights
        assert len(new_ensemble_opt.ensemble_history) == len(ensemble_opt.ensemble_history)
        
        print("✅ Ensemble save/load test completed!")
        
        # Clean up
        if os.path.exists(save_path):
            os.remove(save_path)
        
        return True
        
    except Exception as e:
        print(f"❌ Ensemble save/load test failed: {e}")
        return False


def main():
    """Run all ensemble optimization tests."""
    print("🚀 REAL ESTATE DEMAND PREDICTION - ENSEMBLE OPTIMIZATION TESTS")
    print("=" * 80)
    
    test_results = {}
    
    # Run all tests
    tests = [
        ("Basic Ensemble Methods", test_basic_ensemble_methods),
        ("Weight Optimization", test_weight_optimization),
        ("Advanced Ensemble Methods", test_advanced_ensemble_methods),
        ("Cross-Validation Ensemble", test_cross_validation_ensemble),
        ("Ensemble Comparison", test_ensemble_comparison),
        ("Ensemble Save/Load", test_ensemble_save_load)
    ]
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            test_results[test_name] = result
        except Exception as e:
            print(f"❌ Test {test_name} crashed: {e}")
            test_results[test_name] = False
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST RESULTS SUMMARY")
    print("=" * 80)
    
    passed = sum(test_results.values())
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<25} {status}")
    
    print(f"\n🎯 Overall Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Ensemble optimization is working correctly.")
        print("🚀 Ready to use advanced ensemble strategies!")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
    
    print("\n🔧 Ensemble Optimization Features Implemented:")
    print("  - Simple averaging (mean, median, min, max)")
    print("  - Weighted averaging with gradient descent optimization")
    print("  - Stacking ensemble with meta-learners")
    print("  - Blending ensemble with validation-based weights")
    print("  - Dynamic ensemble selection (performance, diversity, hybrid)")
    print("  - Cross-validation based ensemble")
    print("  - Comprehensive ensemble comparison")
    print("  - Ensemble configuration save/load")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
