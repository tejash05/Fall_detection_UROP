"""
test_random_data.py
-------------------
Generate random test data samples and test them with the LightGBM model.
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Set up paths
project_root = Path(__file__).parent
model_path = project_root / "models" / "lightgbm_tuned.pkl"
scaler_path = project_root / "models" / "scaler.pkl"

def load_model_and_scaler():
    """Load the trained LightGBM model and scaler."""
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return None, None
    
    if not scaler_path.exists():
        print(f"❌ Scaler file not found: {scaler_path}")
        return None, None
    
    print("📦 Loading model and scaler...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("✅ Model and scaler loaded successfully!\n")
    return model, scaler

def generate_random_sample(sample_type="random"):
    """
    Generate a random test sample.
    
    Parameters:
    -----------
    sample_type : str
        'random' - completely random within data ranges
        'fall' - random sample that looks like a fall
        'adl' - random sample that looks like normal activity
    """
    # Feature ranges based on dataset statistics
    if sample_type == "fall":
        # Fall characteristics: higher HeightWidthRatio, higher MajorMinorRatio
        HeightWidthRatio = np.random.uniform(2.0, 4.0)
        MajorMinorRatio = np.random.uniform(2.5, 3.8)
        BoundingBoxOccupancy = np.random.uniform(0.4, 0.6)
        MaxStdXZ = np.random.uniform(115.0, 130.0)
        HHmaxRatio = np.random.uniform(0.9, 1.2)
        H = np.random.uniform(1800.0, 2100.0)
        D = np.random.uniform(1050.0, 1150.0)
        P40 = np.random.uniform(0.04, 0.06)
        label = np.random.choice([-1.0, 0.0, 1.0])
        
    elif sample_type == "adl":
        # ADL characteristics: lower HeightWidthRatio, more varied
        HeightWidthRatio = np.random.uniform(0.5, 2.5)
        MajorMinorRatio = np.random.uniform(1.0, 2.5)
        BoundingBoxOccupancy = np.random.uniform(0.5, 0.8)
        MaxStdXZ = np.random.uniform(100.0, 200.0)
        HHmaxRatio = np.random.uniform(0.8, 1.1)
        H = np.random.uniform(1500.0, 2000.0)
        D = np.random.uniform(1000.0, 1100.0)
        P40 = np.random.uniform(0.08, 0.15)
        label = np.random.choice([-1.0, 0.0, 1.0])
        
    else:  # random
        # Completely random within full data ranges
        HeightWidthRatio = np.random.uniform(0.2, 7.0)
        MajorMinorRatio = np.random.uniform(1.0, 4.0)
        BoundingBoxOccupancy = np.random.uniform(0.3, 0.9)
        MaxStdXZ = np.random.uniform(100.0, 250.0)
        HHmaxRatio = np.random.uniform(0.7, 1.3)
        H = np.random.uniform(1500.0, 2200.0)
        D = np.random.uniform(1000.0, 1200.0)
        P40 = np.random.uniform(0.0, 0.3)
        label = np.random.choice([-1.0, 0.0, 1.0])
    
    sample = {
        'label': label,
        'HeightWidthRatio': HeightWidthRatio,
        'MajorMinorRatio': MajorMinorRatio,
        'BoundingBoxOccupancy': BoundingBoxOccupancy,
        'MaxStdXZ': MaxStdXZ,
        'HHmaxRatio': HHmaxRatio,
        'H': H,
        'D': D,
        'P40': P40
    }
    
    return sample

def predict_sample(model, scaler, sample):
    """Make prediction on a single sample."""
    # Convert to DataFrame
    df_sample = pd.DataFrame([sample])
    
    # Drop 'class' if present (not needed for prediction)
    df_sample = df_sample.drop(columns=['class'], errors='ignore')
    
    # Scale the sample
    sample_scaled = pd.DataFrame(
        scaler.transform(df_sample),
        columns=df_sample.columns
    )
    
    # Make prediction
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    
    return prediction, probability

def main():
    """Main function to test random samples."""
    print("="*80)
    print("🎲 Random Data Testing with LightGBM Model")
    print("="*80)
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        return
    
    # Generate and test multiple random samples
    print("Generating random test samples...\n")
    
    test_cases = [
        ("Random Sample 1 (completely random)", "random"),
        ("Random Sample 2 (completely random)", "random"),
        ("Sample 3 (fall-like characteristics)", "fall"),
        ("Sample 4 (ADL-like characteristics)", "adl"),
        ("Sample 5 (random)", "random"),
    ]
    
    for i, (description, sample_type) in enumerate(test_cases, 1):
        print("="*80)
        print(f"Test Case {i}: {description}")
        print("="*80)
        
        # Generate random sample
        sample = generate_random_sample(sample_type)
        
        # Display sample features
        print("\n📊 Generated Sample Features:")
        print("-"*80)
        print(f"  HeightWidthRatio:      {sample['HeightWidthRatio']:.4f}")
        print(f"  MajorMinorRatio:        {sample['MajorMinorRatio']:.4f}")
        print(f"  BoundingBoxOccupancy:   {sample['BoundingBoxOccupancy']:.4f}")
        print(f"  MaxStdXZ:               {sample['MaxStdXZ']:.4f}")
        print(f"  HHmaxRatio:             {sample['HHmaxRatio']:.4f}")
        print(f"  H:                      {sample['H']:.4f}")
        print(f"  D:                      {sample['D']:.4f}")
        print(f"  P40:                    {sample['P40']:.4f}")
        print(f"  label:                  {sample['label']:.1f}")
        
        # Make prediction
        prediction, probability = predict_sample(model, scaler, sample)
        
        # Display results
        print("\n🔮 Prediction Results:")
        print("-"*80)
        predicted_class = "Fall" if prediction == 1 else "ADL (Normal Activity)"
        confidence = probability[int(prediction)] * 100
        
        print(f"  Predicted Class:        {predicted_class}")
        print(f"  Confidence:            {confidence:.2f}%")
        print(f"  Probability (ADL):      {probability[0]*100:.2f}%")
        print(f"  Probability (Fall):     {probability[1]*100:.2f}%")
        
        print()
    
    # Generate a custom sample for user to test
    print("="*80)
    print("📝 Custom Test Sample (You can modify the values below)")
    print("="*80)
    
    custom_sample = {
        'label': -1.0,
        'HeightWidthRatio': 2.5,
        'MajorMinorRatio': 2.8,
        'BoundingBoxOccupancy': 0.55,
        'MaxStdXZ': 120.0,
        'HHmaxRatio': 1.05,
        'H': 1900.0,
        'D': 1080.0,
        'P40': 0.05
    }
    
    print("\nCustom Sample Features:")
    print("-"*80)
    for key, value in custom_sample.items():
        print(f"  {key}: {value}")
    
    prediction, probability = predict_sample(model, scaler, custom_sample)
    predicted_class = "Fall" if prediction == 1 else "ADL (Normal Activity)"
    confidence = probability[int(prediction)] * 100
    
    print("\n🔮 Prediction:")
    print("-"*80)
    print(f"  Predicted Class:        {predicted_class}")
    print(f"  Confidence:            {confidence:.2f}%")
    print(f"  Probability (ADL):      {probability[0]*100:.2f}%")
    print(f"  Probability (Fall):     {probability[1]*100:.2f}%")
    
    print("\n" + "="*80)
    print("✅ Testing completed!")
    print("="*80)
    print("\n💡 Tip: You can modify the 'custom_sample' dictionary in the code")
    print("   to test with your own feature values!")

if __name__ == "__main__":
    main()


