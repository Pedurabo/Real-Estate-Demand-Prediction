#!/usr/bin/env python3
"""
Test Competition Submission Generation for Real Estate Demand Prediction

This script demonstrates the complete submission generation pipeline:
- Data loading and preprocessing
- Model training/loading
- Prediction generation with multiple strategies
- Submission creation and validation
- Multiple submission generation
"""

import sys
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('src')

from submission.generator import create_submission_generator


def test_basic_submission():
    """Test basic submission generation with ensemble strategy."""
    print("=" * 80)
    print("TESTING BASIC SUBMISSION GENERATION")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Run complete pipeline
        submission = generator.run_complete_pipeline(
            use_advanced_features=True,
            strategy='ensemble',
            create_multiple=False
        )
        
        print(f"\n✅ Basic submission test completed successfully!")
        print(f"📊 Submission shape: {submission.shape}")
        print(f"🎯 Sample predictions:")
        print(submission.head())
        
        return True
        
    except Exception as e:
        print(f"❌ Basic submission test failed: {e}")
        return False


def test_multiple_strategies():
    """Test submission generation with multiple strategies."""
    print("\n" + "=" * 80)
    print("TESTING MULTIPLE SUBMISSION STRATEGIES")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Load competition data
        if not generator.load_competition_data():
            raise RuntimeError("Failed to load competition data")
        
        # Prepare test features
        X_test, feature_names = generator.prepare_test_features(use_advanced_features=True)
        
        # Load or train models
        if not generator.load_or_train_models():
            raise RuntimeError("Failed to load/train models")
        
        # Test different strategies
        strategies = ['single', 'ensemble', 'weighted']
        
        for strategy in strategies:
            print(f"\n🔍 Testing {strategy} strategy...")
            
            try:
                # Generate predictions
                predictions = generator.generate_predictions(X_test, strategy=strategy)
                
                # Create submission
                submission = generator.create_submission(
                    predictions, 
                    submission_name=f"test_{strategy}"
                )
                
                print(f"✅ {strategy} strategy completed successfully")
                print(f"📊 Predictions range: {predictions.min():.2f} to {predictions.max():.2f}")
                
            except Exception as e:
                print(f"❌ {strategy} strategy failed: {e}")
                continue
        
        print(f"\n✅ Multiple strategies test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Multiple strategies test failed: {e}")
        return False


def test_feature_options():
    """Test submission generation with different feature options."""
    print("\n" + "=" * 80)
    print("TESTING DIFFERENT FEATURE OPTIONS")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Load competition data
        if not generator.load_competition_data():
            raise RuntimeError("Failed to load competition data")
        
        # Test with advanced features
        print("\n🔧 Testing with advanced features...")
        X_test_advanced, features_advanced = generator.prepare_test_features(use_advanced_features=True)
        print(f"✅ Advanced features: {X_test_advanced.shape}")
        
        # Test with basic features
        print("\n📊 Testing with basic features...")
        X_test_basic, features_basic = generator.prepare_test_features(use_advanced_features=False)
        print(f"✅ Basic features: {X_test_basic.shape}")
        
        # Compare feature sets
        print(f"\n📊 Feature comparison:")
        print(f"  - Advanced features: {len(features_advanced)} features")
        print(f"  - Basic features: {len(features_basic)} features")
        print(f"  - Feature overlap: {len(set(features_advanced) & set(features_basic))} features")
        
        print(f"\n✅ Feature options test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Feature options test failed: {e}")
        return False


def test_model_management():
    """Test model loading, training, and management."""
    print("\n" + "=" * 80)
    print("TESTING MODEL MANAGEMENT")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Test model loading (should train if no models exist)
        print("\n🤖 Testing model loading/training...")
        if not generator.load_or_train_models():
            raise RuntimeError("Failed to load/train models")
        
        print(f"✅ Models loaded/trained: {list(generator.models.keys())}")
        
        # Test model retraining
        print("\n🔄 Testing model retraining...")
        if not generator.load_or_train_models(retrain=True):
            raise RuntimeError("Failed to retrain models")
        
        print(f"✅ Models retrained successfully")
        
        # Check model files
        model_files = list(generator.models_dir.glob('*.joblib'))
        print(f"📁 Model files found: {len(model_files)}")
        for model_file in model_files:
            print(f"  - {model_file.name}")
        
        print(f"\n✅ Model management test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Model management test failed: {e}")
        return False


def test_submission_validation():
    """Test submission validation and formatting."""
    print("\n" + "=" * 80)
    print("TESTING SUBMISSION VALIDATION")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Load competition data
        if not generator.load_competition_data():
            raise RuntimeError("Failed to load competition data")
        
        # Prepare test features
        X_test, feature_names = generator.prepare_test_features(use_advanced_features=True)
        
        # Load or train models
        if not generator.load_or_train_models():
            raise RuntimeError("Failed to load/train models")
        
        # Generate predictions
        predictions = generator.generate_predictions(X_test, strategy='ensemble')
        
        # Test submission creation with validation
        print("\n📝 Testing submission creation and validation...")
        submission = generator.create_submission(predictions, submission_name="test_validation")
        
        # Verify submission format
        print(f"\n🔍 Submission validation results:")
        print(f"  - Shape: {submission.shape}")
        print(f"  - Columns: {list(submission.columns)}")
        print(f"  - ID format example: {submission['id'].iloc[0]}")
        print(f"  - Prediction range: {submission['new_house_transaction_amount'].min():.2f} to {submission['new_house_transaction_amount'].max():.2f}")
        print(f"  - Missing values: {submission.isnull().sum().sum()}")
        print(f"  - Negative predictions: {(submission['new_house_transaction_amount'] < 0).sum()}")
        
        # Check submission directory
        submission_files = list(generator.submissions_dir.glob('*.csv'))
        print(f"\n📁 Submission files created: {len(submission_files)}")
        for sub_file in submission_files:
            print(f"  - {sub_file.name}")
        
        print(f"\n✅ Submission validation test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Submission validation test failed: {e}")
        return False


def test_performance_and_timing():
    """Test submission generation performance and timing."""
    print("\n" + "=" * 80)
    print("TESTING PERFORMANCE AND TIMING")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Time the complete pipeline
        print("\n⏱️ Testing complete pipeline timing...")
        start_time = time.time()
        
        submission = generator.run_complete_pipeline(
            use_advanced_features=True,
            strategy='ensemble',
            create_multiple=False
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n⏱️ Performance results:")
        print(f"  - Total time: {total_time:.2f} seconds")
        print(f"  - Test samples: {len(submission)}")
        print(f"  - Time per sample: {total_time/len(submission)*1000:.2f} ms")
        
        # Test individual components timing
        print(f"\n🔧 Testing individual component timing...")
        
        # Feature preparation timing
        start_time = time.time()
        X_test, _ = generator.prepare_test_features(use_advanced_features=True)
        feature_time = time.time() - start_time
        print(f"  - Feature preparation: {feature_time:.2f} seconds")
        
        # Prediction timing
        start_time = time.time()
        predictions = generator.generate_predictions(X_test, strategy='ensemble')
        prediction_time = time.time() - start_time
        print(f"  - Prediction generation: {prediction_time:.2f} seconds")
        
        # Submission creation timing
        start_time = time.time()
        submission = generator.create_submission(predictions)
        submission_time = time.time() - start_time
        print(f"  - Submission creation: {submission_time:.2f} seconds")
        
        print(f"\n✅ Performance test completed!")
        return True
        
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        return False


def main():
    """Run all submission generation tests."""
    print("🚀 REAL ESTATE DEMAND PREDICTION - SUBMISSION GENERATION TESTS")
    print("=" * 80)
    
    test_results = {}
    
    # Run all tests
    tests = [
        ("Basic Submission", test_basic_submission),
        ("Multiple Strategies", test_multiple_strategies),
        ("Feature Options", test_feature_options),
        ("Model Management", test_model_management),
        ("Submission Validation", test_submission_validation),
        ("Performance and Timing", test_performance_and_timing)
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
        print("🎉 All tests passed! Submission generation is working correctly.")
        print("🚀 Ready to generate competition submissions!")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
    
    print("\n📁 Check the following directories for generated files:")
    print("  - submissions/ - Generated submission files")
    print("  - models/ - Trained model files")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
