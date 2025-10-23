"""
Configuration file for Digital Twin Building Performance Project
Contains all paths, parameters, and settings
"""

import os
from pathlib import Path

# ==================== PROJECT PATHS ====================
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = BASE_DIR / 'models'
PLOTS_DIR = BASE_DIR / 'plots'
LOGS_DIR = BASE_DIR / 'logs'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'
SRC_DIR = BASE_DIR / 'src'

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
                  MODELS_DIR, PLOTS_DIR, LOGS_DIR, NOTEBOOKS_DIR, SRC_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

print(f"✅ Configuration loaded")
print(f"📁 Base directory: {BASE_DIR}")

# ==================== KAGGLE DATASET ====================
KAGGLE_COMPETITION = 'ashrae-energy-prediction'

# Dataset files
DATASET_FILES = {
    'building_metadata': 'building_metadata.csv',
    'weather_train': 'weather_train.csv',
    'train': 'train.csv'
}

# ==================== DATA PROCESSING SETTINGS ====================

# FULL DATASET MODE - Set to True for production training
SAMPLE_BUILDINGS = None         # None = use ALL buildings (1,449)
SAMPLE_FRACTION = 1.0           # 1.0 = use 100% of data
USE_FULL_DATA = True            # True = full dataset mode

# Date range
TRAIN_START_DATE = '2016-01-01'
TRAIN_END_DATE = '2016-12-31'

# Missing value handling
MAX_MISSING_RATIO = 0.3         # Drop features with >30% missing

# ==================== FEATURE ENGINEERING ====================

# Lag features (in hours)
LAG_FEATURES = [1, 2, 3, 24, 168]  # 1h, 2h, 3h, 1day, 1week

# Rolling window sizes (in hours)
ROLLING_WINDOWS = [3, 6, 12, 24, 168]  # 3h, 6h, 12h, 1day, 1week

# Meter types mapping
METER_TYPES = {
    0: 'electricity',
    1: 'chilledwater',
    2: 'steam',
    3: 'hotwater'
}

# ==================== MODEL PARAMETERS ====================

# Train/Validation/Test split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_STATE = 42

# Random Forest parameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbose': 1
}

# XGBoost parameters
XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': 1
}

# LightGBM parameters (if installed)
LIGHTGBM_PARAMS = {
    'n_estimators': 100,
    'max_depth': 8,
    'learning_rate': 0.1,
    'num_leaves': 31,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbose': -1
}

# ==================== MLFLOW TRACKING ====================

# MLflow experiment name
MLFLOW_EXPERIMENT_NAME = 'building-energy-prediction'

# MLflow tracking URI (local by default)
MLFLOW_TRACKING_URI = "./mlruns"

# ==================== CARBON FOOTPRINT ====================

# CO2 emissions factors (kg CO2 per kWh)
# Source: EPA, varies by region and energy source
CO2_FACTORS = {
    'electricity': 0.475,       # Grid average
    'chilledwater': 0.180,      # Cooling systems
    'steam': 0.200,             # Steam generation
    'hotwater': 0.150           # Hot water heating
}

# ==================== VISUALIZATION ====================

# Plot style
PLOT_STYLE = 'seaborn-v0_8'
FIGURE_SIZE = (12, 6)
DPI = 100

# Color palette
COLOR_PALETTE = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'success': '#2ca02c',
    'danger': '#d62728',
    'warning': '#ff9800',
    'info': '#17a2b8'
}

# ==================== LOGGING ====================

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = LOGS_DIR / 'digital_twin.log'

# ==================== DASHBOARD ====================

DASHBOARD_TITLE = '🏢 Digital Twin: Sustainable Building Performance'
DASHBOARD_PORT = 8501

# ==================== FILE PATHS ====================

# Processed data files
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / 'train_processed.parquet'
PROCESSED_VAL_FILE = PROCESSED_DATA_DIR / 'val_processed.parquet'
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / 'test_processed.parquet'

# Model files
BEST_MODEL_FILE = MODELS_DIR / 'best_model.pkl'
SCALER_FILE = MODELS_DIR / 'scaler.pkl'
FEATURE_COLS_FILE = MODELS_DIR / 'feature_columns.pkl'

print(f"📊 Data directory: {DATA_DIR}")
print(f"🤖 Models directory: {MODELS_DIR}")
print(f"📈 Plots directory: {PLOTS_DIR}")

# ==================== MODE INFORMATION ====================

if USE_FULL_DATA:
    print("\n🚀 FULL DATASET MODE ENABLED")
    print(f"   Buildings: ALL ({SAMPLE_BUILDINGS or 'all'})")
    print(f"   Data fraction: {SAMPLE_FRACTION*100:.0f}%")
    print(f"   ⚠️  Processing will take 30-60 minutes")
else:
    print("\n⚡ SAMPLE MODE ENABLED")
    print(f"   Buildings: {SAMPLE_BUILDINGS}")
    print(f"   Data fraction: {SAMPLE_FRACTION*100:.0f}%")
    print(f"   ⚡ Fast processing for development")