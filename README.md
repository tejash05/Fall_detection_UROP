# Fall Detection using URFD Dataset

A machine learning project for fall detection using the UR Fall Detection Dataset (URFD). This project implements multiple classification models to detect falls from sensor data.

## Project Structure

```
fall-detection-urfd/
├── data/
│   ├── raw/                    # Raw dataset files
│   │   ├── urfall-cam0-falls.csv
│   │   └── urfall-cam0-adls.csv
│   ├── processed/              # Processed and merged datasets
│   └── visuals/                # Generated visualizations
├── models/                     # Trained model files (.pkl)
├── notebooks/                  # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation_visuals.ipynb
├── reports/                    # Evaluation results and metrics
├── src/                        # Source code modules
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── evaluate.py
├── main.py                     # Main entry point (to be implemented)
└── requirements.txt            # Python dependencies
```

## Setup

### 1. Install Dependencies

Create a virtual environment (recommended) and install required packages:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Data Files

Ensure the raw data files are present in `data/raw/`:
- `urfall-cam0-falls.csv`
- `urfall-cam0-adls.csv`

## Running the Project

### Option 1: Using Jupyter Notebooks (Recommended for Exploration)

1. **Start Jupyter Lab:**
   ```bash
   jupyter lab
   ```

2. **Run notebooks in order:**
   - `01_data_exploration.ipynb` - Explore the dataset
   - `02_preprocessing.ipynb` - Preprocess and merge data
   - `03_model_training.ipynb` - Train ML models
   - `04_evaluation_visuals.ipynb` - Evaluate and visualize results

### Option 2: Using Python Scripts

#### Step 1: Preprocess Data

```bash
# From project root
python -m src.preprocess
```

Or run directly:
```bash
cd src
python preprocess.py
```

This will:
- Load raw CSV files from `data/raw/`
- Clean and merge the datasets
- Save processed data to `data/processed/merged_dataset.csv`

#### Step 2: Train Models

Currently, model training is primarily done through the Jupyter notebook `03_model_training.ipynb`. You can also create a training script based on the notebook code.

#### Step 3: Evaluate Models

Run the evaluation notebook `04_evaluation_visuals.ipynb` or create an evaluation script.

#### Step 4: Test LightGBM Model with Real Predictions

To see the LightGBM model in action with real input/output and accuracy:

```bash
python lightgbm_demo.py
```

This script will:
- Load the trained LightGBM model (highest accuracy: 96.93%)
- Make predictions on test data
- Show actual vs predicted values
- Display accuracy metrics and confusion matrix
- Show example predictions with confidence scores

## Models Included

The project includes trained models for:
- Random Forest (`random_forest.pkl`)
- SVM (`svm_model.pkl`)
- XGBoost (`xgboost_model.pkl`)
- LightGBM (`lightgbm_model.pkl`, `lightgbm_tuned.pkl`)

## Features

The dataset includes the following features:
- `HeightWidthRatio`
- `MajorMinorRatio`
- `BoundingBoxOccupancy`
- `MaxStdXZ`
- `HHmaxRatio`
- `H`
- `D`
- `P40`
- `label` (original label)
- `class` (binary: 1 = fall, 0 = ADL)

## Results

Model evaluation results are saved in:
- `reports/metrics.json` - Performance metrics
- `reports/results_summary.txt` - Text summary
- `reports/graphs/` - Visualization plots

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Make sure you've activated the virtual environment and installed all dependencies.

2. **FileNotFoundError**: Verify that raw data files exist in `data/raw/` directory.

3. **Path issues**: If running scripts from different directories, use absolute paths or ensure you're in the project root.

## Next Steps

- Implement a complete `main.py` script to run the full pipeline
- Add command-line arguments for configuration
- Create evaluation scripts for model comparison
- Add model inference/prediction functionality

## License

[Add your license information here]

