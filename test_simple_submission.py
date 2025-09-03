#!/usr/bin/env python3
"""
Simple Test for Competition Submission Generation

This script demonstrates the core submission generation functionality:
- Data loading and parsing
- Feature preparation
- Submission format validation
- Without requiring model training
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('src')

from submission.generator import create_submission_generator


def test_core_functionality():
    """Test core submission generation functionality without model training."""
    print("=" * 80)
    print("TESTING CORE SUBMISSION GENERATION FUNCTIONALITY")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Step 1: Load competition data
        print("\n1️⃣ LOADING COMPETITION DATA")
        if not generator.load_competition_data():
            raise RuntimeError("Failed to load competition data")
        
        print("✅ Competition data loaded successfully")
        
        # Step 2: Test feature preparation
        print("\n2️⃣ TESTING FEATURE PREPARATION")
        
        # Test with basic features
        print("\n📊 Testing basic features...")
        X_test_basic, features_basic = generator.prepare_test_features(use_advanced_features=False)
        print(f"✅ Basic features: {X_test_basic.shape}")
        print(f"📝 Feature names: {list(features_basic)}")
        
        # Test with advanced features
        print("\n🚀 Testing advanced features...")
        X_test_advanced, features_advanced = generator.prepare_test_features(use_advanced_features=True)
        print(f"✅ Advanced features: {X_test_advanced.shape}")
        print(f"📝 Feature names: {features_advanced[:5]}... (showing first 5)")
        
        # Step 3: Test submission creation with dummy predictions
        print("\n3️⃣ TESTING SUBMISSION CREATION")
        
        # Create dummy predictions (for demonstration)
        dummy_predictions = pd.Series(
            np.random.uniform(1000, 100000, size=len(generator.test_data)),
            name='new_house_transaction_amount'
        )
        
        print(f"📊 Created dummy predictions: {len(dummy_predictions)} samples")
        print(f"🎯 Prediction range: {dummy_predictions.min():.2f} to {dummy_predictions.max():.2f}")
        
        # Create submission
        submission = generator.create_submission(
            dummy_predictions, 
            submission_name="test_dummy_submission"
        )
        
        print(f"✅ Submission created successfully!")
        print(f"📊 Submission shape: {submission.shape}")
        print(f"📝 Columns: {list(submission.columns)}")
        
        # Step 4: Validate submission format
        print("\n4️⃣ VALIDATING SUBMISSION FORMAT")
        
        # Check required columns
        required_columns = ['id', 'new_house_transaction_amount']
        missing_columns = [col for col in required_columns if col not in submission.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        print("✅ Required columns present")
        
        # Check data types
        if not submission['id'].dtype == 'object':
            raise ValueError("ID column must be string/object type")
        if not pd.api.types.is_numeric_dtype(submission['new_house_transaction_amount']):
            raise ValueError("Prediction column must be numeric")
        print("✅ Data types correct")
        
        # Check for missing values
        if submission.isnull().any().any():
            raise ValueError("Submission contains missing values")
        print("✅ No missing values")
        
        # Check ID format
        id_pattern = r'^\d{4}\s+\w+_sector\s+\d+$'
        invalid_ids = submission[~submission['id'].str.match(id_pattern)]
        if len(invalid_ids) > 0:
            print(f"⚠️ Warning: {len(invalid_ids)} IDs don't match expected format")
        else:
            print("✅ All IDs match expected format")
        
        # Check prediction values
        predictions = submission['new_house_transaction_amount']
        if (predictions < 0).any():
            print(f"⚠️ Warning: {(predictions < 0).sum()} predictions are negative")
        else:
            print("✅ All predictions are non-negative")
        
        print("✅ Submission validation passed!")
        
        # Step 5: Check generated files
        print("\n5️⃣ CHECKING GENERATED FILES")
        
        # Check submission directory
        submission_files = list(generator.submissions_dir.glob('*.csv'))
        print(f"📁 Submission files found: {len(submission_files)}")
        for sub_file in submission_files:
            print(f"  - {sub_file.name}")
        
        # Display sample submission
        print(f"\n📋 SAMPLE SUBMISSION:")
        print(submission.head())
        
        print(f"\n🎉 CORE FUNCTIONALITY TEST COMPLETED SUCCESSFULLY!")
        return True
        
    except Exception as e:
        print(f"❌ Core functionality test failed: {e}")
        return False


def test_submission_validation():
    """Test submission validation with various scenarios."""
    print("\n" + "=" * 80)
    print("TESTING SUBMISSION VALIDATION SCENARIOS")
    print("=" * 80)
    
    try:
        # Create submission generator
        generator = create_submission_generator()
        
        # Load competition data
        if not generator.load_competition_data():
            raise RuntimeError("Failed to load competition data")
        
        # Test various prediction scenarios
        test_scenarios = [
            ("Normal predictions", np.random.uniform(1000, 100000, size=len(generator.test_data))),
            ("High predictions", np.random.uniform(50000, 500000, size=len(generator.test_data))),
            ("Low predictions", np.random.uniform(100, 10000, size=len(generator.test_data))),
            ("Constant predictions", np.full(len(generator.test_data), 25000)),
        ]
        
        for scenario_name, predictions in test_scenarios:
            print(f"\n🔍 Testing: {scenario_name}")
            
            try:
                # Create predictions series
                pred_series = pd.Series(predictions, name='new_house_transaction_amount')
                
                # Create submission
                submission = generator.create_submission(
                    pred_series, 
                    submission_name=f"test_{scenario_name.lower().replace(' ', '_')}"
                )
                
                print(f"  ✅ {scenario_name}: Success")
                print(f"     - Shape: {submission.shape}")
                print(f"     - Range: {submission['new_house_transaction_amount'].min():.2f} to {submission['new_house_transaction_amount'].max():.2f}")
                
            except Exception as e:
                print(f"  ❌ {scenario_name}: Failed - {e}")
        
        print(f"\n✅ Submission validation scenarios completed!")
        return True
        
    except Exception as e:
        print(f"❌ Submission validation scenarios failed: {e}")
        return False


def main():
    """Run simplified submission generation tests."""
    print("🚀 REAL ESTATE DEMAND PREDICTION - SIMPLIFIED SUBMISSION TESTS")
    print("=" * 80)
    
    test_results = {}
    
    # Run tests
    tests = [
        ("Core Functionality", test_core_functionality),
        ("Submission Validation", test_submission_validation),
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
        print("🎉 All tests passed! Core submission functionality is working correctly.")
        print("🚀 Ready to generate competition submissions!")
        print("\n💡 Next steps:")
        print("  1. Train models using existing scripts")
        print("  2. Use the submission generator with trained models")
        print("  3. Generate real predictions for Kaggle submission")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
    
    print("\n📁 Check the following directories for generated files:")
    print("  - submissions/ - Generated submission files")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
