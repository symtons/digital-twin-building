"""
Data Loader Module
Downloads and loads ASHRAE Energy Prediction dataset from Kaggle
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ASHRAEDataLoader:
    """
    Handles downloading and loading ASHRAE Energy Prediction dataset from Kaggle
    """
    
    def __init__(self):
        """Initialize data loader with paths from config"""
        self.raw_data_dir = config.RAW_DATA_DIR
        self.competition = config.KAGGLE_COMPETITION
        self.dataset_files = config.DATASET_FILES
        
        logger.info(f"📁 Data directory: {self.raw_data_dir}")
    
    def check_kaggle_setup(self):
        """
        Verify Kaggle API credentials are configured
        Returns True if setup correctly, False otherwise
        """
        kaggle_dir = Path.home() / '.kaggle'
        kaggle_json = kaggle_dir / 'kaggle.json'
        
        if not kaggle_json.exists():
            logger.error("❌ Kaggle credentials not found!")
            logger.info("\n📝 To set up Kaggle API:")
            logger.info("   1. Go to https://www.kaggle.com/settings")
            logger.info("   2. Click 'Create New API Token'")
            logger.info("   3. Save kaggle.json to:")
            logger.info(f"      {kaggle_dir}")
            logger.info("   4. On Mac/Linux: chmod 600 ~/.kaggle/kaggle.json")
            return False
        
        logger.info("✅ Kaggle credentials found")
        return True
    
    def download_dataset(self, force_download=False):
        """
        Download ASHRAE dataset from Kaggle
        
        Args:
            force_download (bool): Re-download even if files exist
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Check credentials first
            if not self.check_kaggle_setup():
                return False
            
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            # Authenticate
            api = KaggleApi()
            api.authenticate()
            logger.info("🔐 Kaggle API authenticated")
            
            # Check if files already exist
            expected_files = list(self.dataset_files.values())
            all_exist = all((self.raw_data_dir / f).exists() for f in expected_files)
            
            if all_exist and not force_download:
                logger.info("✅ Dataset files already exist")
                logger.info("   Use force_download=True to re-download")
                return True
            
            # Download
            logger.info(f"⬇️  Downloading {self.competition} dataset...")
            logger.info("   This may take 5-15 minutes (dataset ~1.6 GB)")
            
            api.competition_download_files(
                self.competition,
                path=str(self.raw_data_dir),
                quiet=False
            )
            
            # Unzip
            import zipfile
            zip_file = self.raw_data_dir / f"{self.competition}.zip"
            
            if zip_file.exists():
                logger.info("📦 Extracting files...")
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(self.raw_data_dir)
                
                # Clean up
                zip_file.unlink()
                logger.info("🧹 Cleaned up zip file")
            
            logger.info("✅ Dataset download complete!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error downloading dataset: {e}")
            logger.info("\n💡 Troubleshooting:")
            logger.info("   1. Accept competition rules at:")
            logger.info(f"      https://www.kaggle.com/competitions/{self.competition}/rules")
            logger.info("   2. Verify kaggle.json credentials")
            logger.info("   3. Check internet connection")
            return False
    
    def load_building_metadata(self, sample_size=None):
        """
        Load building metadata
        
        Args:
            sample_size (int): Number of buildings to sample (None for all)
            
        Returns:
            pd.DataFrame: Building metadata
        """
        file_path = self.raw_data_dir / self.dataset_files['building_metadata']
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Building metadata not found: {file_path}\n"
                f"Run download_dataset() first"
            )
        
        logger.info("📊 Loading building metadata...")
        df = pd.read_csv(file_path)
        
        logger.info(f"   Total buildings: {len(df)}")
        logger.info(f"   Columns: {list(df.columns)}")
        logger.info(f"   Sites: {df['site_id'].nunique()}")
        logger.info(f"   Building types: {df['primary_use'].nunique()}")
        
        if sample_size:
            df = df.sample(n=min(sample_size, len(df)), random_state=config.RANDOM_STATE)
            logger.info(f"   ✂️  Sampled: {len(df)} buildings")
        
        return df
    
    def load_weather_data(self, site_ids=None):
        """
        Load weather training data
        
        Args:
            site_ids (list): List of site IDs to load (None for all)
            
        Returns:
            pd.DataFrame: Weather data
        """
        file_path = self.raw_data_dir / self.dataset_files['weather_train']
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Weather data not found: {file_path}\n"
                f"Run download_dataset() first"
            )
        
        logger.info("🌦️  Loading weather data...")
        df = pd.read_csv(file_path, parse_dates=['timestamp'])
        
        logger.info(f"   Total records: {len(df):,}")
        logger.info(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        logger.info(f"   Sites: {df['site_id'].nunique()}")
        
        if site_ids:
            df = df[df['site_id'].isin(site_ids)]
            logger.info(f"   ✂️  Filtered to sites: {site_ids}")
            logger.info(f"   Records: {len(df):,}")
        
        return df
    
    def load_energy_data(self, building_ids=None, sample_fraction=None):
        """
        Load energy consumption data
        
        Args:
            building_ids (list): List of building IDs to load (None for all)
            sample_fraction (float): Fraction of data to sample (0.0-1.0)
            
        Returns:
            pd.DataFrame: Energy meter readings
        """
        file_path = self.raw_data_dir / self.dataset_files['train']
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Energy data not found: {file_path}\n"
                f"Run download_dataset() first"
            )
        
        logger.info("⚡ Loading energy data...")
        logger.info("   This is a large file (~20M rows), may take 1-2 minutes...")
        
        # Load in chunks for memory efficiency
        if building_ids or sample_fraction:
            chunks = []
            chunk_size = 1000000  # 1M rows per chunk
            
            for chunk in tqdm(pd.read_csv(file_path, chunksize=chunk_size, 
                                         parse_dates=['timestamp']),
                             desc="Loading chunks"):
                # Filter by building IDs
                if building_ids:
                    chunk = chunk[chunk['building_id'].isin(building_ids)]
                
                # Sample
                if sample_fraction and sample_fraction < 1.0:
                    chunk = chunk.sample(frac=sample_fraction, random_state=config.RANDOM_STATE)
                
                chunks.append(chunk)
            
            df = pd.concat(chunks, ignore_index=True)
        else:
            df = pd.read_csv(file_path, parse_dates=['timestamp'])
        
        logger.info(f"   Total records: {len(df):,}")
        logger.info(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        logger.info(f"   Buildings: {df['building_id'].nunique()}")
        logger.info(f"   Meter types: {df['meter'].unique()}")
        
        return df
    
    def load_sample_dataset(self, n_buildings=100, sample_fraction=0.1):
        """
        Load a small sample of the full dataset for quick testing
        
        Args:
            n_buildings (int): Number of buildings to include
            sample_fraction (float): Fraction of energy data to sample
            
        Returns:
            tuple: (buildings_df, weather_df, energy_df)
        """
        logger.info(f"📦 Loading sample dataset ({n_buildings} buildings, {sample_fraction*100}% data)")
        
        # Load buildings
        buildings = self.load_building_metadata(sample_size=n_buildings)
        building_ids = buildings['building_id'].unique()
        site_ids = buildings['site_id'].unique()
        
        # Load weather for those sites
        weather = self.load_weather_data(site_ids=list(site_ids))
        
        # Load energy for those buildings
        energy = self.load_energy_data(
            building_ids=list(building_ids),
            sample_fraction=sample_fraction
        )
        
        logger.info("✅ Sample dataset loaded successfully!")
        return buildings, weather, energy
    
    def get_dataset_info(self):
        """
        Get information about the downloaded dataset
        
        Returns:
            dict: Dataset information
        """
        info = {
            'downloaded': False,
            'files': {}
        }
        
        for name, filename in self.dataset_files.items():
            file_path = self.raw_data_dir / filename
            if file_path.exists():
                info['files'][name] = {
                    'exists': True,
                    'size_mb': file_path.stat().st_size / (1024 * 1024),
                    'path': str(file_path)
                }
            else:
                info['files'][name] = {'exists': False}
        
        info['downloaded'] = all(f['exists'] for f in info['files'].values())
        
        return info


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    """
    Run this file directly to download and test the dataset
    """
    print("=" * 60)
    print("ASHRAE Energy Prediction - Data Loader")
    print("=" * 60)
    
    # Initialize loader
    loader = ASHRAEDataLoader()
    
    # Check dataset status
    info = loader.get_dataset_info()
    print("\n📊 Dataset Status:")
    for name, details in info['files'].items():
        if details['exists']:
            print(f"   ✅ {name}: {details['size_mb']:.1f} MB")
        else:
            print(f"   ❌ {name}: Not downloaded")
    
    # Download if needed
    if not info['downloaded']:
        print("\n⬇️  Downloading dataset...")
        success = loader.download_dataset()
        if not success:
            print("❌ Download failed. Please check the errors above.")
            sys.exit(1)
    
    # Load and display sample
    print("\n📦 Loading sample data...")
    try:
        buildings, weather, energy = loader.load_sample_dataset(
            n_buildings=config.SAMPLE_BUILDINGS,
            sample_fraction=config.SAMPLE_FRACTION
        )
        
        print("\n✅ Sample Data Summary:")
        print(f"   Buildings: {len(buildings)} rows, {len(buildings.columns)} columns")
        print(f"   Weather: {len(weather):,} rows, {len(weather.columns)} columns")
        print(f"   Energy: {len(energy):,} rows, {len(energy.columns)} columns")
        
        print("\n📋 Building Metadata Preview:")
        print(buildings.head())
        
        print("\n✅ Data loader test complete!")
        
    except Exception as e:
        print(f"❌ Error: {e}") 
        sys.exit(1)