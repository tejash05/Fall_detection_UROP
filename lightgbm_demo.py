"""
lightgbm.py
-----------
Script to load the trained LightGBM model and make predictions on real data.
Shows actual vs predicted values with accuracy metrics.
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set up paths
project_root = Path(__file__).parent
data_path = project_root / "data" / "processed" / "merged_dataset.csv"
model_path = project_root / "models" / "lightgbm_tuned.pkl"
scaler_path = project_root / "models" / "scaler.pkl"

def load_model_and_scaler():
    """Load the trained LightGBM model and scaler."""
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        print("   Please train the model first using the notebook or main.py")
        return None, None
    
    if not scaler_path.exists():
        print(f"❌ Scaler file not found: {scaler_path}")
        print("   Please train the model first using the notebook or main.py")
        return None, None
    
    print("📦 Loading model and scaler...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(" Model and scaler loaded successfully!")
    return model, scaler

def load_and_prepare_data():
    """Load and prepare the dataset."""
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return None, None, None, None
    
    print(f"\n📂 Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f" Dataset loaded! Shape: {df.shape}")
    
    # Separate features and target
    X = df.drop(columns=['class'])
    y = df['class']
    
    # Split into train/test (using same random_state as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f" Data split: Train={X_train.shape[0]} samples, Test={X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test

def show_predictions(model, scaler, X_test, y_test, num_examples=10):
    """Show predictions on test data with actual vs predicted values."""
    print("\n" + "="*80)
    print("🔮 MAKING PREDICTIONS ON TEST DATA")
    print("="*80)
    
    # Scale the test data (preserve column names)
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n OVERALL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\n" + "-"*80)
    
    # Show detailed classification report
    print("\n DETAILED CLASSIFICATION REPORT:")
    print("-"*80)
    print(classification_report(y_test, y_pred, 
                                target_names=['ADL (Normal Activity)', 'Fall'], 
                                digits=4))
    
    # Show confusion matrix
    print("\n CONFUSION MATRIX:")
    print("-"*80)
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted")
    print(f"              ADL    Fall")
    print(f"Actual ADL    {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"       Fall   {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    # Show example predictions
    print("\n" + "="*80)
    print(f" EXAMPLE PREDICTIONS (showing first {num_examples} test samples):")
    print("="*80)
    print(f"{'Sample':<8} {'Actual':<12} {'Predicted':<12} {'Confidence':<15} {'Status':<15}")
    print("-"*80)
    
    for i in range(min(num_examples, len(X_test))):
        actual = "Fall" if y_test.iloc[i] == 1 else "ADL"
        predicted = "Fall" if y_pred[i] == 1 else "ADL"
        confidence = y_pred_proba[i][int(y_pred[i])] * 100
        status = " Correct" if y_test.iloc[i] == y_pred[i] else "❌ Wrong"
        
        print(f"{i+1:<8} {actual:<12} {predicted:<12} {confidence:>6.2f}%       {status:<15}")
    
    # Show some feature values for context
    print("\n" + "="*80)
    print(" FEATURE VALUES FOR FIRST 5 EXAMPLES:")
    print("="*80)
    feature_cols = ['HeightWidthRatio', 'MajorMinorRatio', 'BoundingBoxOccupancy', 
                    'MaxStdXZ', 'HHmaxRatio', 'H', 'D', 'P40']
    
    for i in range(min(5, len(X_test))):
        print(f"\nExample {i+1}:")
        print(f"  Actual Class: {'Fall' if y_test.iloc[i] == 1 else 'ADL'}")
        print(f"  Predicted: {'Fall' if y_pred[i] == 1 else 'ADL'} "
              f"(Confidence: {y_pred_proba[i][int(y_pred[i])]*100:.2f}%)")
        print(f"  Key Features:")
        for col in feature_cols[:4]:  # Show first 4 features
            print(f"    {col}: {X_test.iloc[i][col]:.4f}")
    
    return accuracy, y_pred, y_pred_proba

def predict_single_sample(model, scaler, sample_data):
    """
    Predict on a single sample.
    
    Parameters:
    -----------
    sample_data : dict or pd.Series
        Dictionary or Series with feature values
        Required features: HeightWidthRatio, MajorMinorRatio, BoundingBoxOccupancy,
                          MaxStdXZ, HHmaxRatio, H, D, P40, label
    """
    # Convert to DataFrame if needed
    if isinstance(sample_data, dict):
        df_sample = pd.DataFrame([sample_data])
    else:
        df_sample = pd.DataFrame([sample_data])
    
    # Ensure all required columns are present
    required_cols = ['HeightWidthRatio', 'MajorMinorRatio', 'BoundingBoxOccupancy',
                     'MaxStdXZ', 'HHmaxRatio', 'H', 'D', 'P40']
    
    # Drop 'class' and 'label' if present (not needed for prediction)
    df_sample = df_sample.drop(columns=['class', 'label'], errors='ignore')
    
    # Scale the sample (preserve column names)
    sample_scaled = pd.DataFrame(
        scaler.transform(df_sample),
        columns=df_sample.columns
    )
    
    # Make prediction
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    
    return prediction, probability

def main():
    """Main function to run predictions."""
    print("="*80)
    print("🚀 LightGBM Fall Detection - Prediction Demo")
    print("="*80)
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        return
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    if X_test is None:
        return
    
    # Show predictions on test data
    accuracy, y_pred, y_pred_proba = show_predictions(
        model, scaler, X_test, y_test, num_examples=15
    )
    
    # Show some incorrect predictions for analysis
    print("\n" + "="*80)
    print("🔍 ANALYZING INCORRECT PREDICTIONS:")
    print("="*80)
    
    incorrect_indices = np.where(y_test.values != y_pred)[0]
    if len(incorrect_indices) > 0:
        print(f"\nFound {len(incorrect_indices)} incorrect predictions out of {len(y_test)} total")
        print(f"\nFirst 5 incorrect predictions:")
        print("-"*80)
        
        for i, idx in enumerate(incorrect_indices[:5]):
            actual = "Fall" if y_test.iloc[idx] == 1 else "ADL"
            predicted = "Fall" if y_pred[idx] == 1 else "ADL"
            confidence = y_pred_proba[idx][int(y_pred[idx])] * 100
            actual_confidence = y_pred_proba[idx][int(y_test.iloc[idx])] * 100
            
            print(f"\nSample {idx+1}:")
            print(f"  Actual: {actual} (model confidence: {actual_confidence:.2f}%)")
            print(f"  Predicted: {predicted} (confidence: {confidence:.2f}%)")
            print(f"  Features: HeightWidthRatio={X_test.iloc[idx]['HeightWidthRatio']:.2f}, "
                  f"MajorMinorRatio={X_test.iloc[idx]['MajorMinorRatio']:.2f}")
    else:
        print("\n🎉 Perfect predictions! All samples classified correctly!")
    
    print("\n" + "="*80)
    print(" Prediction demo completed!")
    print("="*80)

if __name__ == "__main__":
    main()

