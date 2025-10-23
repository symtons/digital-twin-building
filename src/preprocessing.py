"""
Data Preprocessing Module
Cleans, merges, and engineers features for building energy prediction
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import logging
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles all data preprocessing steps for building energy prediction
    """
    
    def __init__(self):
        """Initialize preprocessor with config settings"""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
        logger.info("✅ DataPreprocessor initialized")
    
    def merge_datasets(self, buildings_df, weather_df, energy_df):
        """
        Merge building metadata, weather, and energy consumption data
        
        Args:
            buildings_df: Building metadata DataFrame
            weather_df: Weather data DataFrame
            energy_df: Energy consumption DataFrame
            
        Returns:
            pd.DataFrame: Merged dataset
        """
        logger.info("🔗 Merging datasets...")
        
        # Merge energy with buildings
        logger.info("   Merging energy + buildings...")
        df = energy_df.merge(buildings_df, on='building_id', how='left')
        logger.info(f"   After buildings merge: {len(df):,} rows")
        
        # Merge with weather
        logger.info("   Merging with weather...")
        df = df.merge(weather_df, on=['site_id', 'timestamp'], how='left')
        logger.info(f"   After weather merge: {len(df):,} rows")
        
        logger.info(f"✅ Merge complete: {df.shape}")
        return df
    
    def handle_missing_values(self, df):
        """
        Handle missing values using appropriate strategies
        
        Args:
            df: DataFrame with missing values
            
        Returns:
            pd.DataFrame: DataFrame with missing values handled
        """
        logger.info("🔧 Handling missing values...")
        
        initial_missing = df.isnull().sum().sum()
        logger.info(f"   Initial missing values: {initial_missing:,}")
        
        # Building metadata - fill with mode/median
        if 'year_built' in df.columns:
            df['year_built'].fillna(df['year_built'].median(), inplace=True)
        
        if 'floor_count' in df.columns:
            df['floor_count'].fillna(df['floor_count'].median(), inplace=True)
        
        # Weather - forward fill then backward fill
        weather_cols = ['air_temperature', 'cloud_coverage', 'dew_temperature',
                       'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction', 'wind_speed']
        
        for col in weather_cols:
            if col in df.columns:
                # Forward fill within each site
                df[col] = df.groupby('site_id')[col].ffill()
                # Backward fill remaining
                df[col] = df.groupby('site_id')[col].bfill()
                # Fill any remaining with median
                df[col].fillna(df[col].median(), inplace=True)
        
        final_missing = df.isnull().sum().sum()
        logger.info(f"   Final missing values: {final_missing:,}")
        logger.info(f"   ✅ Handled {initial_missing - final_missing:,} missing values")
        
        return df
    
    def create_time_features(self, df):
        """
        Create time-based features from timestamp
        
        Args:
            df: DataFrame with timestamp column
            
        Returns:
            pd.DataFrame: DataFrame with time features added
        """
        logger.info("⏰ Creating time features...")
        
        # Extract time components
        df['hour'] = df['timestamp'].dt.hour
        df['day'] = df['timestamp'].dt.day
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['quarter'] = df['timestamp'].dt.quarter
        df['year'] = df['timestamp'].dt.year
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week
        
        # Binary features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_holiday'] = 0  # TODO: Add actual holiday calendar
        
        # Cyclical encoding (preserves circular nature of time)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Season
        df['season'] = df['month'].map({
            12: 'winter', 1: 'winter', 2: 'winter',
            3: 'spring', 4: 'spring', 5: 'spring',
            6: 'summer', 7: 'summer', 8: 'summer',
            9: 'fall', 10: 'fall', 11: 'fall'
        })
        
        logger.info(f"   ✅ Created {15} time features")
        return df
    
    def create_lag_features(self, df, target_col='meter_reading', lags=None):
        """
        Create lag features for time series
        
        Args:
            df: DataFrame with time series data
            target_col: Column to create lags for
            lags: List of lag periods (default from config)
            
        Returns:
            pd.DataFrame: DataFrame with lag features
        """
        logger.info(f"📊 Creating lag features for {target_col}...")
        
        if lags is None:
            lags = config.LAG_FEATURES
        
        # Sort by building and time
        df = df.sort_values(['building_id', 'timestamp'])
        
        for lag in tqdm(lags, desc="Creating lags"):
            col_name = f'{target_col}_lag_{lag}h'
            df[col_name] = df.groupby(['building_id', 'meter'])[target_col].shift(lag)
        
        logger.info(f"   ✅ Created {len(lags)} lag features")
        return df
    
    def create_rolling_features(self, df, target_col='meter_reading', windows=None):
        """
        Create rolling window statistics
        
        Args:
            df: DataFrame with time series data
            target_col: Column to calculate rolling stats for
            windows: List of window sizes (default from config)
            
        Returns:
            pd.DataFrame: DataFrame with rolling features
        """
        logger.info(f"📈 Creating rolling features for {target_col}...")
        
        if windows is None:
            windows = config.ROLLING_WINDOWS
        
        # Sort by building and time
        df = df.sort_values(['building_id', 'timestamp'])
        
        for window in tqdm(windows, desc="Creating rolling features"):
            # Rolling mean
            col_name = f'{target_col}_rolling_mean_{window}h'
            df[col_name] = df.groupby(['building_id', 'meter'])[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            
            # Rolling std (for larger windows only)
            if window >= 24:
                col_name = f'{target_col}_rolling_std_{window}h'
                df[col_name] = df.groupby(['building_id', 'meter'])[target_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).std()
                )
        
        logger.info(f"   ✅ Created rolling features")
        return df
    
    def create_building_features(self, df):
        """
        Engineer building-specific features
        
        Args:
            df: DataFrame with building data
            
        Returns:
            pd.DataFrame: DataFrame with building features
        """
        logger.info("🏢 Creating building features...")
        
        # Building age
        if 'year_built' in df.columns:
            current_year = pd.Timestamp.now().year
            df['building_age'] = current_year - df['year_built']
        
        # Size categories
        if 'square_feet' in df.columns:
            df['log_square_feet'] = np.log1p(df['square_feet'])
            
            # Categorize building size
            df['size_category'] = pd.cut(
                df['square_feet'],
                bins=[0, 50000, 150000, 500000, float('inf')],
                labels=['small', 'medium', 'large', 'very_large']
            )
        
        # Floor area per floor
        if 'square_feet' in df.columns and 'floor_count' in df.columns:
            df['area_per_floor'] = df['square_feet'] / df['floor_count'].replace(0, 1)
        
        logger.info("   ✅ Created building features")
        return df
    
    def create_weather_aggregations(self, df):
        """
        Create weather aggregation features
        
        Args:
            df: DataFrame with weather data
            
        Returns:
            pd.DataFrame: DataFrame with weather aggregations
        """
        logger.info("🌦️ Creating weather aggregations...")
        
        # Temperature differences
        if 'air_temperature' in df.columns and 'dew_temperature' in df.columns:
            df['temp_dew_diff'] = df['air_temperature'] - df['dew_temperature']
        
        # Wind chill (simplified formula)
        if 'air_temperature' in df.columns and 'wind_speed' in df.columns:
            df['feels_like_temp'] = df['air_temperature'] - (df['wind_speed'] * 0.5)
        
        # Precipitation binary
        if 'precip_depth_1_hr' in df.columns:
            df['is_raining'] = (df['precip_depth_1_hr'] > 0).astype(int)
        
        logger.info("   ✅ Created weather aggregations")
        return df
    
    def remove_outliers(self, df, target_col='meter_reading', method='iqr', threshold=3):
        """
        Remove or cap outliers in target variable
        
        Args:
            df: DataFrame
            target_col: Column to check for outliers
            method: 'iqr' or 'zscore'
            threshold: IQR multiplier or z-score threshold
            
        Returns:
            pd.DataFrame: DataFrame with outliers handled
        """
        logger.info(f"🔍 Removing outliers from {target_col} using {method} method...")
        
        initial_count = len(df)
        
        if method == 'iqr':
            Q1 = df[target_col].quantile(0.25)
            Q3 = df[target_col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            df = df[(df[target_col] >= lower_bound) & (df[target_col] <= upper_bound)]
        
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(df[target_col]))
            df = df[z_scores < threshold]
        
        # Also remove negative readings
        df = df[df[target_col] >= 0]
        
        removed_count = initial_count - len(df)
        logger.info(f"   ✅ Removed {removed_count:,} outliers ({removed_count/initial_count*100:.2f}%)")
        
        return df
    
    def encode_categorical(self, df):
        """
        Encode categorical variables
        
        Args:
            df: DataFrame with categorical columns
            
        Returns:
            pd.DataFrame: DataFrame with encoded categories
        """
        logger.info("🏷️ Encoding categorical variables...")
        
        # One-hot encode primary_use (building type)
        if 'primary_use' in df.columns:
            df = pd.get_dummies(df, columns=['primary_use'], prefix='use', drop_first=True)
        
        # One-hot encode season
        if 'season' in df.columns:
            df = pd.get_dummies(df, columns=['season'], prefix='season', drop_first=True)
        
        # One-hot encode size_category
        if 'size_category' in df.columns:
            df = pd.get_dummies(df, columns=['size_category'], prefix='size', drop_first=True)
        
        # Label encode meter type (ordinal)
        if 'meter' in df.columns:
            df['meter'] = df['meter'].astype('category')
        
        logger.info("   ✅ Categorical encoding complete")
        return df
    
    def scale_features(self, df, exclude_cols=None):
        """
        Scale numerical features
        
        Args:
            df: DataFrame to scale
            exclude_cols: Columns to exclude from scaling
            
        Returns:
            pd.DataFrame: Scaled DataFrame
        """
        logger.info("⚖️ Scaling features...")
        
        if exclude_cols is None:
            exclude_cols = ['building_id', 'timestamp', 'meter_reading', 'meter']
        
        # Get numerical columns to scale
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cols_to_scale = [col for col in numeric_cols if col not in exclude_cols]
        
        # Fit and transform
        df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
        
        # DON'T set self.feature_columns here - it will be set in split_data()
        
        logger.info(f"   ✅ Scaled {len(cols_to_scale)} features")
        return df
    
    def split_data(self, df, target_col='meter_reading'):
        """
        Split data into train/val/test sets (chronological split)
        
        Args:
            df: DataFrame to split
            target_col: Target variable column name
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("✂️ Splitting data chronologically...")
        
        # Sort by timestamp
        df = df.sort_values('timestamp')
        
        # Calculate split indices
        n = len(df)
        train_end = int(n * config.TRAIN_RATIO)
        val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))
        
        # Split
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        logger.info(f"   Train: {len(train_df):,} ({config.TRAIN_RATIO*100}%)")
        logger.info(f"   Val:   {len(val_df):,} ({config.VAL_RATIO*100}%)")
        logger.info(f"   Test:  {len(test_df):,} ({config.TEST_RATIO*100}%)")
        
        # CRITICAL: Define feature columns BEFORE separating X and y
        # This ensures we save the EXACT columns needed for prediction later
        feature_cols = [col for col in df.columns if col not in 
                       ['timestamp', target_col, 'building_id']]
        
        # Save feature columns NOW (before any further processing)
        self.feature_columns = feature_cols
        
        logger.info(f"   ✅ Feature columns saved: {len(feature_cols)}")
        
        # Separate features and target
        X_train = train_df[feature_cols]
        X_val = val_df[feature_cols]
        X_test = test_df[feature_cols]
        
        y_train = train_df[target_col]
        y_val = val_df[target_col]
        y_test = test_df[target_col]
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """
        Save processed datasets and preprocessing artifacts
        
        Args:
            X_train, X_val, X_test: Feature sets
            y_train, y_val, y_test: Target sets
        """
        logger.info("💾 Saving processed data...")
        
        # Save datasets
        train_df = pd.concat([X_train, y_train], axis=1)
        val_df = pd.concat([X_val, y_val], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        train_df.to_parquet(config.PROCESSED_TRAIN_FILE, index=False)
        val_df.to_parquet(config.PROCESSED_VAL_FILE, index=False)
        test_df.to_parquet(config.PROCESSED_TEST_FILE, index=False)
        
        logger.info(f"   ✅ Saved train: {config.PROCESSED_TRAIN_FILE}")
        logger.info(f"   ✅ Saved val: {config.PROCESSED_VAL_FILE}")
        logger.info(f"   ✅ Saved test: {config.PROCESSED_TEST_FILE}")
        
        # Save preprocessing artifacts
        joblib.dump(self.scaler, config.SCALER_FILE)
        joblib.dump(self.feature_columns, config.FEATURE_COLS_FILE)
        
        logger.info(f"   ✅ Saved scaler: {config.SCALER_FILE}")
        logger.info(f"   ✅ Saved feature list: {config.FEATURE_COLS_FILE}")
        logger.info(f"   📊 Total features: {len(self.feature_columns)}")
    
    def preprocess_pipeline(self, buildings_df, weather_df, energy_df):
        """
        Complete preprocessing pipeline
        
        Args:
            buildings_df: Building metadata
            weather_df: Weather data
            energy_df: Energy consumption data
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("="*60)
        logger.info("STARTING PREPROCESSING PIPELINE")
        logger.info("="*60)
        
        # Step 1: Merge datasets
        df = self.merge_datasets(buildings_df, weather_df, energy_df)
        
        # Step 2: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 3: Create features
        df = self.create_time_features(df)
        df = self.create_building_features(df)
        df = self.create_weather_aggregations(df)
        
        # Step 4: Create lag and rolling features (computationally expensive)
        logger.info("⚠️  Creating lag and rolling features (this may take time)...")
        df = self.create_lag_features(df)
        df = self.create_rolling_features(df)
        
        # Step 5: Remove outliers
        df = self.remove_outliers(df)
        
        # Step 6: Encode categorical variables
        df = self.encode_categorical(df)
        
        # Step 7: Drop remaining NaN from lag/rolling features
        logger.info(f"   Rows before dropping NaN: {len(df):,}")
        df = df.dropna()
        logger.info(f"   Rows after dropping NaN: {len(df):,}")
        
        # Step 8: Scale features
        df = self.scale_features(df)
        
        # Step 9: Split data (THIS saves feature_columns correctly)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(df)
        
        # Step 10: Save processed data
        self.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test)
        
        logger.info("="*60)
        logger.info("✅ PREPROCESSING COMPLETE!")
        logger.info("="*60)
        
        return X_train, X_val, X_test, y_train, y_val, y_test


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    """
    Run preprocessing pipeline on sample data
    """
    from src.data_loader import ASHRAEDataLoader
    
    print("="*60)
    print("DATA PREPROCESSING PIPELINE")
    print("="*60)
    
    # Load data
    print("\n📦 Loading sample data...")
    loader = ASHRAEDataLoader()
    buildings_df, weather_df, energy_df = loader.load_sample_dataset(
        n_buildings=config.SAMPLE_BUILDINGS,
        sample_fraction=config.SAMPLE_FRACTION
    )
    
    # Preprocess
    print("\n🔧 Starting preprocessing...")
    preprocessor = DataPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
        buildings_df, weather_df, energy_df
    )
    
    # Summary
    print("\n✅ Preprocessing Summary:")
    print(f"   Train set: {X_train.shape}")
    print(f"   Val set: {X_val.shape}")
    print(f"   Test set: {X_test.shape}")
    print(f"   Total features: {X_train.shape[1]}")
    print(f"   Feature columns saved: {len(preprocessor.feature_columns)}")
    
    print("\n✅ Preprocessing pipeline complete!")
    print(f"\n💾 Files saved to:")
    print(f"   {config.PROCESSED_DATA_DIR}")
    print(f"   {config.MODELS_DIR}")