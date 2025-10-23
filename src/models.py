"""
Model Training Module
Trains and evaluates machine learning models for energy prediction
Tracks experiments with MLflow
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
import time

# ML models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# MLflow for experiment tracking
import mlflow
import mlflow.sklearn

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Handles model training, evaluation, and tracking
    """
    
    def __init__(self):
        """Initialize model trainer"""
        self.models = {}
        self.results = {}
        
        # Set up MLflow
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
        
        logger.info("✅ ModelTrainer initialized")
        logger.info(f"📊 MLflow tracking: {config.MLFLOW_TRACKING_URI}")
    
    def calculate_metrics(self, y_true, y_pred, model_name="Model"):
        """
        Calculate evaluation metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            
        Returns:
            dict: Dictionary of metrics
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape
        }
        
        logger.info(f"\n📊 {model_name} Metrics:")
        logger.info(f"   RMSE: {rmse:.4f}")
        logger.info(f"   MAE:  {mae:.4f}")
        logger.info(f"   R²:   {r2:.4f}")
        logger.info(f"   MAPE: {mape:.2f}%")
        
        return metrics
    
    def train_linear_regression(self, X_train, y_train, X_val, y_val):
        """
        Train baseline Linear Regression model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            tuple: (model, metrics)
        """
        logger.info("="*60)
        logger.info("TRAINING: Linear Regression (Baseline)")
        logger.info("="*60)
        
        with mlflow.start_run(run_name="Linear_Regression"):
            # Train
            start_time = time.time()
            model = LinearRegression()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Metrics
            train_metrics = self.calculate_metrics(y_train, y_pred_train, "Linear Regression (Train)")
            val_metrics = self.calculate_metrics(y_val, y_pred_val, "Linear Regression (Val)")
            
            # Log to MLflow
            mlflow.log_params({
                'model_type': 'LinearRegression',
                'n_features': X_train.shape[1]
            })
            
            mlflow.log_metrics({
                'train_rmse': train_metrics['rmse'],
                'train_mae': train_metrics['mae'],
                'train_r2': train_metrics['r2'],
                'val_rmse': val_metrics['rmse'],
                'val_mae': val_metrics['mae'],
                'val_r2': val_metrics['r2'],
                'training_time': training_time
            })
            
            mlflow.sklearn.log_model(model, "model")
            
            logger.info(f"⏱️  Training time: {training_time:.2f} seconds")
            logger.info("✅ Linear Regression training complete")
        
        self.models['linear_regression'] = model
        self.results['linear_regression'] = {
            'train': train_metrics,
            'val': val_metrics,
            'training_time': training_time
        }
        
        return model, val_metrics
    
    def train_random_forest(self, X_train, y_train, X_val, y_val, params=None):
        """
        Train Random Forest model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            params: Model parameters (default from config)
            
        Returns:
            tuple: (model, metrics)
        """
        logger.info("="*60)
        logger.info("TRAINING: Random Forest")
        logger.info("="*60)
        
        if params is None:
            params = config.RANDOM_FOREST_PARAMS
        
        with mlflow.start_run(run_name="Random_Forest"):
            # Train
            start_time = time.time()
            model = RandomForestRegressor(**params)
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Metrics
            train_metrics = self.calculate_metrics(y_train, y_pred_train, "Random Forest (Train)")
            val_metrics = self.calculate_metrics(y_val, y_pred_val, "Random Forest (Val)")
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            logger.info(f"\n🔝 Top 10 Important Features:")
            for idx, row in feature_importance.head(10).iterrows():
                logger.info(f"   {row['feature']}: {row['importance']:.4f}")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_params({'model_type': 'RandomForest'})
            
            mlflow.log_metrics({
                'train_rmse': train_metrics['rmse'],
                'train_mae': train_metrics['mae'],
                'train_r2': train_metrics['r2'],
                'val_rmse': val_metrics['rmse'],
                'val_mae': val_metrics['mae'],
                'val_r2': val_metrics['r2'],
                'training_time': training_time
            })
            
            mlflow.sklearn.log_model(model, "model")
            
            # Save feature importance plot
            self.plot_feature_importance(feature_importance, "Random Forest")
            
            logger.info(f"⏱️  Training time: {training_time:.2f} seconds")
            logger.info("✅ Random Forest training complete")
        
        self.models['random_forest'] = model
        self.results['random_forest'] = {
            'train': train_metrics,
            'val': val_metrics,
            'training_time': training_time,
            'feature_importance': feature_importance
        }
        
        return model, val_metrics
    
    def train_xgboost(self, X_train, y_train, X_val, y_val, params=None):
        """
        Train XGBoost model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            params: Model parameters (default from config)
            
        Returns:
            tuple: (model, metrics)
        """
        logger.info("="*60)
        logger.info("TRAINING: XGBoost")
        logger.info("="*60)
        
        if params is None:
            params = config.XGBOOST_PARAMS.copy()
        
        with mlflow.start_run(run_name="XGBoost"):
            # Train with early stopping
            start_time = time.time()
            model = XGBRegressor(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            training_time = time.time() - start_time
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Metrics
            train_metrics = self.calculate_metrics(y_train, y_pred_train, "XGBoost (Train)")
            val_metrics = self.calculate_metrics(y_val, y_pred_val, "XGBoost (Val)")
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            logger.info(f"\n🔝 Top 10 Important Features:")
            for idx, row in feature_importance.head(10).iterrows():
                logger.info(f"   {row['feature']}: {row['importance']:.4f}")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_params({'model_type': 'XGBoost'})
            
            mlflow.log_metrics({
                'train_rmse': train_metrics['rmse'],
                'train_mae': train_metrics['mae'],
                'train_r2': train_metrics['r2'],
                'val_rmse': val_metrics['rmse'],
                'val_mae': val_metrics['mae'],
                'val_r2': val_metrics['r2'],
                'training_time': training_time
            })
            
            mlflow.sklearn.log_model(model, "model")
            
            # Save feature importance plot
            self.plot_feature_importance(feature_importance, "XGBoost")
            
            logger.info(f"⏱️  Training time: {training_time:.2f} seconds")
            logger.info("✅ XGBoost training complete")
        
        self.models['xgboost'] = model
        self.results['xgboost'] = {
            'train': train_metrics,
            'val': val_metrics,
            'training_time': training_time,
            'feature_importance': feature_importance
        }
        
        return model, val_metrics
    
    def plot_feature_importance(self, feature_importance, model_name):
        """
        Plot and save feature importance
        
        Args:
            feature_importance: DataFrame with features and importance
            model_name: Name of the model
        """
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(20)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'{model_name} - Top 20 Feature Importance', fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        filename = config.PLOTS_DIR / f'{model_name.lower().replace(" ", "_")}_feature_importance.png'
        plt.savefig(filename, dpi=100, bbox_inches='tight')
        logger.info(f"   💾 Saved plot: {filename}")
        plt.close()
    
    def compare_models(self):
        """
        Compare all trained models and display results
        
        Returns:
            pd.DataFrame: Comparison table
        """
        logger.info("="*60)
        logger.info("MODEL COMPARISON")
        logger.info("="*60)
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'Train RMSE': results['train']['rmse'],
                'Val RMSE': results['val']['rmse'],
                'Train MAE': results['train']['mae'],
                'Val MAE': results['val']['mae'],
                'Train R²': results['train']['r2'],
                'Val R²': results['val']['r2'],
                'Training Time (s)': results['training_time']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Val RMSE')
        
        print("\n📊 Model Performance Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Save comparison
        comparison_file = config.PLOTS_DIR / 'model_comparison.csv'
        comparison_df.to_csv(comparison_file, index=False)
        logger.info(f"\n💾 Saved comparison: {comparison_file}")
        
        # Plot comparison
        self.plot_model_comparison(comparison_df)
        
        return comparison_df
    
    def plot_model_comparison(self, comparison_df):
        """
        Plot model comparison charts
        
        Args:
            comparison_df: DataFrame with model comparison
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # RMSE comparison
        axes[0, 0].bar(comparison_df['Model'], comparison_df['Val RMSE'], color='steelblue')
        axes[0, 0].set_title('Validation RMSE (Lower is Better)', fontweight='bold')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # R² comparison
        axes[0, 1].bar(comparison_df['Model'], comparison_df['Val R²'], color='green')
        axes[0, 1].set_title('Validation R² (Higher is Better)', fontweight='bold')
        axes[0, 1].set_ylabel('R² Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Training time
        axes[1, 0].bar(comparison_df['Model'], comparison_df['Training Time (s)'], color='orange')
        axes[1, 0].set_title('Training Time', fontweight='bold')
        axes[1, 0].set_ylabel('Seconds')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Train vs Val RMSE
        x = np.arange(len(comparison_df))
        width = 0.35
        axes[1, 1].bar(x - width/2, comparison_df['Train RMSE'], width, label='Train', color='lightblue')
        axes[1, 1].bar(x + width/2, comparison_df['Val RMSE'], width, label='Val', color='steelblue')
        axes[1, 1].set_title('Train vs Validation RMSE', fontweight='bold')
        axes[1, 1].set_ylabel('RMSE')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(comparison_df['Model'], rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = config.PLOTS_DIR / 'model_comparison.png'
        plt.savefig(filename, dpi=100, bbox_inches='tight')
        logger.info(f"💾 Saved comparison plot: {filename}")
        plt.close()
    
    def save_best_model(self, comparison_df):
        """
        Save the best performing model
        
        Args:
            comparison_df: Model comparison DataFrame
        """
        best_model_name = comparison_df.iloc[0]['Model'].lower().replace(' ', '_')
        best_model = self.models[best_model_name]
        
        joblib.dump(best_model, config.BEST_MODEL_FILE)
        
        logger.info(f"\n🏆 Best Model: {comparison_df.iloc[0]['Model']}")
        logger.info(f"   Val RMSE: {comparison_df.iloc[0]['Val RMSE']:.4f}")
        logger.info(f"   Val R²: {comparison_df.iloc[0]['Val R²']:.4f}")
        logger.info(f"💾 Saved to: {config.BEST_MODEL_FILE}")
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """
        Train all models and compare
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            dict: Dictionary of all trained models
        """
        logger.info("="*60)
        logger.info("TRAINING ALL MODELS")
        logger.info("="*60)
        
        # Train models
        self.train_linear_regression(X_train, y_train, X_val, y_val)
        self.train_random_forest(X_train, y_train, X_val, y_val)
        self.train_xgboost(X_train, y_train, X_val, y_val)
        
        # Compare and save best
        comparison_df = self.compare_models()
        self.save_best_model(comparison_df)
        
        logger.info("\n✅ All models trained successfully!")
        
        return self.models


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    """
    Load processed data and train models
    """
    print("="*60)
    print("MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Load processed data
    print("\n📦 Loading processed data...")
    train_df = pd.read_parquet(config.PROCESSED_TRAIN_FILE)
    val_df = pd.read_parquet(config.PROCESSED_VAL_FILE)
    
    # Separate features and target
    target_col = 'meter_reading'
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]
    
    print(f"   Train set: {X_train.shape}")
    print(f"   Val set: {X_val.shape}")
    print(f"   Features: {X_train.shape[1]}")
    
    # Train models
    print("\n🤖 Training models...")
    trainer = ModelTrainer()
    models = trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    print("\n✅ Training pipeline complete!")
    print(f"\n💡 View MLflow UI:")
    print(f"   Run: mlflow ui")
    print(f"   Then open: http://localhost:5000")