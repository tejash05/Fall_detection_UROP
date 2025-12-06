"""
main.py
-------
Main entry point for the Fall Detection project.
Runs the complete pipeline: preprocessing, training, and evaluation.
"""

import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from preprocess import load_and_prepare_data
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import json
from datetime import datetime

def train_models(X_train, X_test, y_train, y_test, models_dir):
    """Train multiple models and save them."""
    models_dir = Path(models_dir)
    models_dir.mkdir(exist_ok=True)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, models_dir / "scaler.pkl")
    print("✅ Scaler saved")
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM": SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n🔄 Training {name}...")
        
        # Use scaled data for SVM, original for Random Forest
        if name == "SVM":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        results[name] = {
            "accuracy": accuracy,
            "precision": report["weighted avg"]["precision"],
            "recall": report["weighted avg"]["recall"],
            "f1_score": report["weighted avg"]["f1-score"]
        }
        
        # Save model
        model_file = models_dir / f"{name.lower().replace(' ', '_')}_model.pkl"
        joblib.dump(model, model_file)
        print(f"✅ {name} trained and saved (Accuracy: {accuracy:.4f})")
    
    return results

def main():
    """Main pipeline execution."""
    print("=" * 60)
    print("🚀 Fall Detection Pipeline")
    print("=" * 60)
    
    # Paths
    data_raw = project_root / "data" / "raw"
    data_processed = project_root / "data" / "processed"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    
    # Create directories
    data_processed.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    
    # Step 1: Preprocess data
    print("\n📊 Step 1: Preprocessing data...")
    df = load_and_prepare_data(
        raw_dir=str(data_raw),
        save_dir=str(data_processed)
    )
    
    # Step 2: Prepare features and split
    print("\n🔧 Step 2: Preparing features and splitting data...")
    X = df.drop(columns=['class'])
    y = df['class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Step 3: Train models
    print("\n🤖 Step 3: Training models...")
    results = train_models(X_train, X_test, y_train, y_test, models_dir)
    
    # Step 4: Save results
    print("\n💾 Step 4: Saving results...")
    metrics_file = reports_dir / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create summary
    summary_file = reports_dir / "results_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("Fall Detection Model Results\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        for name, metrics in results.items():
            f.write(f"{name}:\n")
            f.write(f"  Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall:    {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score:  {metrics['f1_score']:.4f}\n\n")
    
    print(f"✅ Results saved to {reports_dir}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("📈 Results Summary")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    print("\n✅ Pipeline completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()


