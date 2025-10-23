"""
Digital Twin Prediction Engine
Handles energy predictions, scenarios, and carbon footprint calculations
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DigitalTwin:
    """
    Digital Twin for Building Energy Prediction and Simulation
    """
    
    def __init__(self, model_path=None):
        """
        Initialize Digital Twin with trained model
        
        Args:
            model_path: Path to trained model (default: best_model.pkl)
        """
        if model_path is None:
            model_path = config.BEST_MODEL_FILE
        
        # Load model and preprocessing artifacts
        logger.info("🤖 Loading Digital Twin components...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(config.SCALER_FILE)
        self.feature_columns = joblib.load(config.FEATURE_COLS_FILE)
        
        logger.info(f"   ✅ Model loaded: {type(self.model).__name__}")
        logger.info(f"   ✅ Features: {len(self.feature_columns)}")
        logger.info("✅ Digital Twin initialized successfully!")
    
    def predict_energy(self, input_data):
        """
        Predict energy consumption for given input data
        
        Args:
            input_data: DataFrame with features
            
        Returns:
            np.array: Predicted energy consumption
        """
        # Make a copy to avoid modifying original
        data = input_data.copy()
        
        # Ensure we have all required columns
        missing_cols = set(self.feature_columns) - set(data.columns)
        
        if missing_cols:
            logger.debug(f"Adding {len(missing_cols)} missing columns with default value 0")
            # Add missing columns with default value 0
            for col in missing_cols:
                data[col] = 0
        
        # Ensure columns match training data (same order)
        data = data[self.feature_columns]
        
        # Make predictions
        predictions = self.model.predict(data)
        
        return predictions
    
    def forecast_24h(self, building_id, current_conditions):
        """
        Generate 24-hour energy forecast for a building
        
        Args:
            building_id: Building identifier
            current_conditions: Dict with current weather and building state
            
        Returns:
            pd.DataFrame: 24-hour forecast
        """
        logger.info(f"📊 Generating 24-hour forecast for building {building_id}...")
        
        # Create 24-hour time series
        forecast_data = []
        start_time = datetime.now()
        
        for hour in range(24):
            timestamp = start_time + timedelta(hours=hour)
            
            # Create feature set (simplified - would need actual feature engineering)
            features = {
                'hour': timestamp.hour,
                'day_of_week': timestamp.weekday(),
                'month': timestamp.month,
                'is_weekend': 1 if timestamp.weekday() >= 5 else 0,
                # Add other required features from current_conditions
                **current_conditions
            }
            
            forecast_data.append(features)
        
        forecast_df = pd.DataFrame(forecast_data)
        
        # Predict
        predictions = self.predict_energy(forecast_df)
        
        # Create output DataFrame
        forecast_output = pd.DataFrame({
            'timestamp': [start_time + timedelta(hours=h) for h in range(24)],
            'predicted_energy': predictions,
            'hour': forecast_df['hour']
        })
        
        logger.info("   ✅ 24-hour forecast complete")
        return forecast_output
    
    def forecast_7d(self, building_id, current_conditions):
        """
        Generate 7-day energy forecast
        
        Args:
            building_id: Building identifier
            current_conditions: Dict with current conditions
            
        Returns:
            pd.DataFrame: 7-day forecast
        """
        logger.info(f"📊 Generating 7-day forecast for building {building_id}...")
        
        forecast_data = []
        start_time = datetime.now()
        
        # Generate hourly predictions for 7 days (168 hours)
        for hour in range(168):
            timestamp = start_time + timedelta(hours=hour)
            
            features = {
                'hour': timestamp.hour,
                'day_of_week': timestamp.weekday(),
                'month': timestamp.month,
                'is_weekend': 1 if timestamp.weekday() >= 5 else 0,
                **current_conditions
            }
            
            forecast_data.append(features)
        
        forecast_df = pd.DataFrame(forecast_data)
        predictions = self.predict_energy(forecast_df)
        
        forecast_output = pd.DataFrame({
            'timestamp': [start_time + timedelta(hours=h) for h in range(168)],
            'predicted_energy': predictions,
            'day': [h // 24 + 1 for h in range(168)]
        })
        
        # Aggregate by day
        daily_forecast = forecast_output.groupby('day').agg({
            'predicted_energy': ['mean', 'sum', 'min', 'max']
        }).reset_index()
        
        daily_forecast.columns = ['day', 'avg_energy', 'total_energy', 'min_energy', 'max_energy']
        
        logger.info("   ✅ 7-day forecast complete")
        return daily_forecast
    
    def forecast_30d(self, building_id, current_conditions):
        """
        Generate 30-day energy forecast (simplified daily averages)
        
        Args:
            building_id: Building identifier
            current_conditions: Dict with current conditions
            
        Returns:
            pd.DataFrame: 30-day forecast
        """
        logger.info(f"📊 Generating 30-day forecast for building {building_id}...")
        
        # For 30 days, we'll use daily averages
        forecast_data = []
        start_date = datetime.now().date()
        
        for day in range(30):
            date = start_date + timedelta(days=day)
            
            # Average features for the day
            features = {
                'day_of_week': date.weekday(),
                'month': date.month,
                'is_weekend': 1 if date.weekday() >= 5 else 0,
                **current_conditions
            }
            
            forecast_data.append(features)
        
        forecast_df = pd.DataFrame(forecast_data)
        predictions = self.predict_energy(forecast_df)
        
        forecast_output = pd.DataFrame({
            'date': [start_date + timedelta(days=d) for d in range(30)],
            'predicted_daily_energy': predictions,
            'day_of_week': forecast_df['day_of_week']
        })
        
        logger.info("   ✅ 30-day forecast complete")
        return forecast_output
    
    def simulate_temperature_change(self, input_data, temp_delta):
        """
        Simulate impact of temperature change on energy consumption
        
        Args:
            input_data: Current building data
            temp_delta: Temperature change in °C (e.g., +5, -3)
            
        Returns:
            dict: Comparison of current vs simulated energy
        """
        logger.info(f"🌡️  Simulating {temp_delta:+.1f}°C temperature change...")
        
        # Current prediction
        current_energy = self.predict_energy(input_data)[0]
        
        # Modify temperature features
        simulated_data = input_data.copy()
        if 'air_temperature' in simulated_data.columns:
            simulated_data['air_temperature'] += temp_delta
        if 'feels_like_temp' in simulated_data.columns:
            simulated_data['feels_like_temp'] += temp_delta
        
        # Simulated prediction
        simulated_energy = self.predict_energy(simulated_data)[0]
        
        # Calculate impact
        energy_change = simulated_energy - current_energy
        percent_change = (energy_change / (current_energy + 1e-8)) * 100
        
        result = {
            'current_energy': current_energy,
            'simulated_energy': simulated_energy,
            'energy_change': energy_change,
            'percent_change': percent_change,
            'temperature_delta': temp_delta
        }
        
        logger.info(f"   Impact: {percent_change:+.2f}% change in energy consumption")
        return result
    
    def simulate_occupancy_change(self, input_data, occupancy_factor):
        """
        Simulate impact of occupancy change on energy consumption
        
        Args:
            input_data: Current building data
            occupancy_factor: Multiplier for occupancy (e.g., 1.2 = +20%)
            
        Returns:
            dict: Comparison of current vs simulated energy
        """
        logger.info(f"👥 Simulating {(occupancy_factor-1)*100:+.0f}% occupancy change...")
        
        current_energy = self.predict_energy(input_data)[0]
        
        # Simplified: assume energy scales somewhat linearly with occupancy
        # In reality, this would affect HVAC load, lighting, etc.
        simulated_energy = current_energy * occupancy_factor
        
        energy_change = simulated_energy - current_energy
        percent_change = (energy_change / (current_energy + 1e-8)) * 100
        
        result = {
            'current_energy': current_energy,
            'simulated_energy': simulated_energy,
            'energy_change': energy_change,
            'percent_change': percent_change,
            'occupancy_factor': occupancy_factor
        }
        
        logger.info(f"   Impact: {percent_change:+.2f}% change in energy consumption")
        return result
    
    def simulate_energy_saving_measures(self, input_data, measures):
        """
        Simulate energy-saving measures impact
        
        Args:
            input_data: Current building data
            measures: Dict of measures and their expected savings (%)
                     e.g., {'led_lighting': 10, 'hvac_optimization': 15}
                     
        Returns:
            dict: Energy savings breakdown
        """
        logger.info("💡 Simulating energy-saving measures...")
        
        current_energy = self.predict_energy(input_data)[0]
        total_savings_percent = sum(measures.values())
        
        # Calculate savings
        saved_energy = current_energy * (total_savings_percent / 100)
        new_energy = current_energy - saved_energy
        
        result = {
            'current_energy': current_energy,
            'projected_energy': new_energy,
            'total_savings': saved_energy,
            'total_savings_percent': total_savings_percent,
            'measures': measures,
            'annual_savings': saved_energy * 24 * 365  # Rough annual estimate
        }
        
        logger.info(f"   Total potential savings: {total_savings_percent:.1f}%")
        return result
    
    def calculate_carbon_footprint(self, energy_consumption, meter_type='electricity'):
        """
        Calculate CO₂ emissions from energy consumption
        
        Args:
            energy_consumption: Energy in kWh
            meter_type: Type of meter (electricity, chilledwater, steam, hotwater)
            
        Returns:
            dict: Carbon footprint details
        """
        # Get CO₂ factor
        if isinstance(meter_type, int):
            meter_name = config.METER_TYPES.get(meter_type, 'electricity')
        else:
            meter_name = meter_type
            
        co2_factor = config.CO2_FACTORS.get(meter_name, 0.475)
        
        # Calculate emissions
        co2_emissions = energy_consumption * co2_factor  # kg CO₂
        co2_tons = co2_emissions / 1000  # tons CO₂
        
        # Context: equivalent to...
        trees_needed = co2_tons * 16  # Rough: 1 tree absorbs ~60kg CO₂/year
        car_miles = co2_emissions * 2.5  # Rough: 1 mile = 0.4kg CO₂
        
        result = {
            'energy_kwh': energy_consumption,
            'co2_kg': co2_emissions,
            'co2_tons': co2_tons,
            'meter_type': meter_name,
            'co2_factor': co2_factor,
            'trees_equivalent': trees_needed,
            'car_miles_equivalent': car_miles
        }
        
        return result
    
    def detect_anomalies(self, actual_energy, predicted_energy, threshold=0.3):
        """
        Detect anomalies by comparing actual vs predicted energy
        
        Args:
            actual_energy: Actual energy consumption
            predicted_energy: Predicted energy consumption
            threshold: Anomaly threshold (default: 30% deviation)
            
        Returns:
            dict: Anomaly detection results
        """
        deviation = abs(actual_energy - predicted_energy) / (predicted_energy + 1e-8)
        is_anomaly = deviation > threshold
        
        result = {
            'actual_energy': actual_energy,
            'predicted_energy': predicted_energy,
            'deviation': deviation,
            'deviation_percent': deviation * 100,
            'is_anomaly': is_anomaly,
            'threshold': threshold,
            'severity': 'high' if deviation > 0.5 else 'medium' if deviation > threshold else 'normal'
        }
        
        if is_anomaly:
            logger.warning(f"⚠️  Anomaly detected: {deviation*100:.1f}% deviation from expected")
        
        return result
    
    def get_building_insights(self, building_data, predictions):
        """
        Generate insights for a building based on predictions
        
        Args:
            building_data: Building information
            predictions: Energy predictions
            
        Returns:
            dict: Building insights
        """
        avg_energy = np.mean(predictions)
        peak_energy = np.max(predictions)
        low_energy = np.min(predictions)
        
        # Calculate EUI (Energy Use Intensity) per sq ft
        if 'square_feet' in building_data:
            eui = (avg_energy / building_data['square_feet']) * 365 * 24
        else:
            eui = None
        
        insights = {
            'average_hourly_energy': avg_energy,
            'peak_energy': peak_energy,
            'low_energy': low_energy,
            'daily_total': avg_energy * 24,
            'weekly_total': avg_energy * 24 * 7,
            'monthly_total': avg_energy * 24 * 30,
            'annual_estimate': avg_energy * 24 * 365,
            'eui': eui,
            'variability': np.std(predictions)
        }
        
        return insights


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    """
    Test the Digital Twin prediction engine
    """
    print("="*60)
    print("DIGITAL TWIN - PREDICTION ENGINE TEST")
    print("="*60)
    
    # Initialize Digital Twin
    twin = DigitalTwin()
    
    # Load some test data
    print("\n📦 Loading test data...")
    test_df = pd.read_parquet(config.PROCESSED_TEST_FILE)
    
    print(f"   Test data shape: {test_df.shape}")
    print(f"   Required features: {len(twin.feature_columns)}")
    
    # Get a sample building - drop target if present
    target_col = 'meter_reading'
    if target_col in test_df.columns:
        sample_data = test_df.drop(columns=[target_col]).head(1)
        actual_energy = test_df[target_col].head(1).values[0]
    else:
        sample_data = test_df.head(1)
        actual_energy = None
    
    print("\n🔮 Testing Predictions...")
    
    # 1. Basic prediction
    print("\n1️⃣  Basic Energy Prediction:")
    try:
        prediction = twin.predict_energy(sample_data)[0]
        print(f"   Predicted energy: {prediction:.2f} kWh")
        if actual_energy:
            print(f"   Actual energy: {actual_energy:.2f} kWh")
            print(f"   Error: {abs(prediction - actual_energy):.2f} kWh")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        prediction = 100  # Fallback
    
    # 2. Temperature scenario
    print("\n2️⃣  Temperature Change Scenario:")
    try:
        temp_result = twin.simulate_temperature_change(sample_data, temp_delta=5.0)
        print(f"   Current: {temp_result['current_energy']:.2f} kWh")
        print(f"   +5°C: {temp_result['simulated_energy']:.2f} kWh")
        print(f"   Impact: {temp_result['percent_change']:+.2f}%")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # 3. Occupancy scenario
    print("\n3️⃣  Occupancy Change Scenario:")
    try:
        occ_result = twin.simulate_occupancy_change(sample_data, occupancy_factor=1.2)
        print(f"   Current: {occ_result['current_energy']:.2f} kWh")
        print(f"   +20% occupancy: {occ_result['simulated_energy']:.2f} kWh")
        print(f"   Impact: {occ_result['percent_change']:+.2f}%")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # 4. Energy-saving measures
    print("\n4️⃣  Energy-Saving Measures:")
    try:
        measures = {
            'LED lighting': 8,
            'HVAC optimization': 12,
            'Building automation': 10
        }
        savings_result = twin.simulate_energy_saving_measures(sample_data, measures)
        print(f"   Current: {savings_result['current_energy']:.2f} kWh")
        print(f"   After measures: {savings_result['projected_energy']:.2f} kWh")
        print(f"   Total savings: {savings_result['total_savings_percent']:.1f}%")
        print(f"   Annual savings: {savings_result['annual_savings']:.2f} kWh")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # 5. Carbon footprint
    print("\n5️⃣  Carbon Footprint:")
    try:
        carbon = twin.calculate_carbon_footprint(prediction, meter_type='electricity')
        print(f"   Energy: {carbon['energy_kwh']:.2f} kWh")
        print(f"   CO₂: {carbon['co2_kg']:.2f} kg ({carbon['co2_tons']:.4f} tons)")
        print(f"   Equivalent to {carbon['trees_equivalent']:.1f} trees needed per year")
        print(f"   Equivalent to {carbon['car_miles_equivalent']:.1f} miles driven")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # 6. Anomaly detection
    print("\n6️⃣  Anomaly Detection:")
    try:
        if actual_energy:
            test_actual = actual_energy
        else:
            test_actual = prediction * 1.45  # Simulate 45% higher actual
            
        anomaly = twin.detect_anomalies(test_actual, prediction)
        print(f"   Predicted: {anomaly['predicted_energy']:.2f} kWh")
        print(f"   Actual: {anomaly['actual_energy']:.2f} kWh")
        print(f"   Deviation: {anomaly['deviation_percent']:.1f}%")
        print(f"   Anomaly: {'YES ⚠️' if anomaly['is_anomaly'] else 'NO ✅'}")
        print(f"   Severity: {anomaly['severity'].upper()}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    print("\n✅ Digital Twin test complete!")
    print("\n💡 Next steps:")
    print("   - Integrate into Streamlit dashboard")
    print("   - Add real-time monitoring")
    print("   - Connect to building IoT sensors")