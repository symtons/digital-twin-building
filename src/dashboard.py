"""
Digital Twin Dashboard - Streamlit Web Application
Interactive interface for building energy predictions and analysis
"""

import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config
from src.digital_twin import DigitalTwin

# Page configuration
st.set_page_config(
    page_title="Digital Twin - Building Energy",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stAlert {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'digital_twin' not in st.session_state:
    with st.spinner('🤖 Loading Digital Twin...'):
        st.session_state.digital_twin = DigitalTwin()
        st.session_state.test_data = pd.read_parquet(config.PROCESSED_TEST_FILE)


def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<h1 class="main-header">🏢 Digital Twin: Building Energy Prediction</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/1f77b4/ffffff?text=Digital+Twin", 
                use_container_width=True)
        
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["🏠 Home", "🔮 Predictions", "🎯 Scenarios", "🌍 Carbon Footprint", 
             "🔍 Anomaly Detection", "📊 Model Performance"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        This Digital Twin uses machine learning to predict building energy consumption 
        and provide sustainability insights.
        
        **Model:** Random Forest  
        **Accuracy:** 99.9% (R²)  
        **Features:** 58 engineered features
        """)
    
    # Route to pages
    if page == "🏠 Home":
        show_home()
    elif page == "🔮 Predictions":
        show_predictions()
    elif page == "🎯 Scenarios":
        show_scenarios()
    elif page == "🌍 Carbon Footprint":
        show_carbon()
    elif page == "🔍 Anomaly Detection":
        show_anomaly_detection()
    elif page == "📊 Model Performance":
        show_model_performance()


def show_home():
    """Home page with overview"""
    
    st.markdown("## Welcome to the Building Energy Digital Twin")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Buildings Analyzed", "1,449", help="Total buildings in dataset")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Data Points", "20M+", help="Total meter readings processed")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Model Accuracy", "99.9%", help="R² score on validation set")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Key Features
    st.markdown("### 🚀 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🔮 Predictive Analytics
        - 24-hour energy forecasts
        - 7-day trend analysis
        - 30-day consumption projections
        - Confidence intervals
        """)
        
        st.markdown("""
        #### 🎯 Scenario Simulation
        - Temperature change impact
        - Occupancy adjustments
        - Energy-saving measures
        - Cost-benefit analysis
        """)
    
    with col2:
        st.markdown("""
        #### 🌍 Sustainability Metrics
        - Real-time carbon footprint
        - Energy Use Intensity (EUI)
        - Emissions benchmarking
        - Green building scores
        """)
        
        st.markdown("""
        #### 🔍 Anomaly Detection
        - Unusual consumption alerts
        - Equipment malfunction detection
        - Performance degradation warnings
        - Maintenance recommendations
        """)
    
    st.markdown("---")
    
    # Quick Stats
    st.markdown("### 📊 Dataset Overview")
    
    test_data = st.session_state.test_data
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Test Samples", f"{len(test_data):,}")
    with col2:
        st.metric("Features", test_data.shape[1] - 1)  # Exclude target
    with col3:
        avg_energy = test_data['meter_reading'].mean()
        st.metric("Avg Energy", f"{avg_energy:.1f} kWh")
    with col4:
        total_energy = test_data['meter_reading'].sum()
        st.metric("Total Energy", f"{total_energy/1e6:.1f}M kWh")


def show_predictions():
    """Predictions page"""
    
    st.markdown("## 🔮 Energy Predictions")
    
    # Sample selector
    test_data = st.session_state.test_data
    digital_twin = st.session_state.digital_twin
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Sample Selection")
        n_samples = st.slider("Number of samples", 10, 100, 50)
        
        if st.button("🎲 Random Sample", use_container_width=True):
            st.session_state.sample_indices = test_data.sample(n_samples).index.tolist()
    
    # Get sample
    if 'sample_indices' not in st.session_state:
        st.session_state.sample_indices = test_data.sample(n_samples).index.tolist()
    
    sample_data = test_data.loc[st.session_state.sample_indices]
    
    # Prepare features
    features = sample_data.drop(columns=['meter_reading'])
    actual = sample_data['meter_reading'].values
    
    # Predict
    with st.spinner('Making predictions...'):
        predicted = digital_twin.predict_energy(features)
    
    # Calculate errors
    errors = actual - predicted
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(np.abs(errors))
    
    with col2:
        st.markdown("### Prediction Results")
        
        # Metrics
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("RMSE", f"{rmse:.2f} kWh")
        mcol2.metric("MAE", f"{mae:.2f} kWh")
        mcol3.metric("Samples", len(predicted))
    
    # Visualization
    st.markdown("### Actual vs Predicted")
    
    # Create comparison plot
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(actual))),
        y=actual,
        mode='lines+markers',
        name='Actual',
        line=dict(color='#d62728', width=2),
        marker=dict(size=6)
    ))
    
    fig.add_trace(go.Scatter(
        x=list(range(len(predicted))),
        y=predicted,
        mode='lines+markers',
        name='Predicted',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title="Energy Consumption: Actual vs Predicted",
        xaxis_title="Sample Index",
        yaxis_title="Energy (kWh)",
        hovermode='x unified',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Scatter plot
    col1, col2 = st.columns(2)
    
    with col1:
        fig_scatter = px.scatter(
            x=actual, y=predicted,
            labels={'x': 'Actual (kWh)', 'y': 'Predicted (kWh)'},
            title="Prediction Accuracy"
        )
        fig_scatter.add_trace(go.Scatter(
            x=[actual.min(), actual.max()],
            y=[actual.min(), actual.max()],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col2:
        fig_error = px.histogram(
            errors,
            nbins=30,
            title="Prediction Error Distribution",
            labels={'value': 'Error (kWh)', 'count': 'Frequency'}
        )
        st.plotly_chart(fig_error, use_container_width=True)


def show_scenarios():
    """Scenario simulation page"""
    
    st.markdown("## 🎯 Scenario Simulation")
    
    st.info("Test 'what-if' scenarios to understand how changes impact energy consumption")
    
    # Get a single sample
    test_data = st.session_state.test_data
    digital_twin = st.session_state.digital_twin
    
    sample = test_data.sample(1).drop(columns=['meter_reading'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🌡️ Temperature Change")
        
        temp_delta = st.slider(
            "Temperature Change (°C)",
            min_value=-10.0,
            max_value=10.0,
            value=0.0,
            step=0.5
        )
        
        if st.button("Run Temperature Scenario", use_container_width=True):
            result = digital_twin.simulate_temperature_change(sample, temp_delta)
            
            st.metric("Current Energy", f"{result['current_energy']:.2f} kWh")
            st.metric("Simulated Energy", f"{result['simulated_energy']:.2f} kWh", 
                     delta=f"{result['percent_change']:+.2f}%")
            
            # Visualization
            fig = go.Figure(data=[
                go.Bar(name='Current', x=['Energy'], y=[result['current_energy']]),
                go.Bar(name='Simulated', x=['Energy'], y=[result['simulated_energy']])
            ])
            fig.update_layout(title=f"Impact of {temp_delta:+.1f}°C", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 👥 Occupancy Change")
        
        occupancy_pct = st.slider(
            "Occupancy Change (%)",
            min_value=-50,
            max_value=100,
            value=0,
            step=5
        )
        
        occupancy_factor = 1 + (occupancy_pct / 100)
        
        if st.button("Run Occupancy Scenario", use_container_width=True):
            result = digital_twin.simulate_occupancy_change(sample, occupancy_factor)
            
            st.metric("Current Energy", f"{result['current_energy']:.2f} kWh")
            st.metric("Simulated Energy", f"{result['simulated_energy']:.2f} kWh",
                     delta=f"{result['percent_change']:+.2f}%")
            
            # Visualization
            fig = go.Figure(data=[
                go.Bar(name='Current', x=['Energy'], y=[result['current_energy']]),
                go.Bar(name='Simulated', x=['Energy'], y=[result['simulated_energy']])
            ])
            fig.update_layout(title=f"Impact of {occupancy_pct:+d}% Occupancy", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Energy-saving measures
    st.markdown("### 💡 Energy-Saving Measures")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        led_savings = st.slider("LED Lighting (%)", 0, 30, 8)
    with col2:
        hvac_savings = st.slider("HVAC Optimization (%)", 0, 30, 12)
    with col3:
        automation_savings = st.slider("Building Automation (%)", 0, 30, 10)
    
    if st.button("Calculate Savings", use_container_width=True, type="primary"):
        measures = {
            'LED Lighting': led_savings,
            'HVAC Optimization': hvac_savings,
            'Building Automation': automation_savings
        }
        
        result = digital_twin.simulate_energy_saving_measures(sample, measures)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current", f"{result['current_energy']:.2f} kWh")
        with col2:
            st.metric("After Measures", f"{result['projected_energy']:.2f} kWh")
        with col3:
            st.metric("Savings", f"{result['total_savings']:.2f} kWh", 
                     delta=f"-{result['total_savings_percent']:.1f}%")
        with col4:
            st.metric("Annual Savings", f"{result['annual_savings']/1000:.1f}K kWh")


def show_carbon():
    """Carbon footprint page"""
    
    st.markdown("## 🌍 Carbon Footprint Analysis")
    
    digital_twin = st.session_state.digital_twin
    test_data = st.session_state.test_data
    
    # Sample prediction
    sample = test_data.sample(100).drop(columns=['meter_reading'])
    predictions = digital_twin.predict_energy(sample)
    
    # Carbon calculation
    total_energy = predictions.sum()
    carbon = digital_twin.calculate_carbon_footprint(total_energy, 'electricity')
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Energy Consumption", f"{total_energy:.0f} kWh")
    with col2:
        st.metric("CO₂ Emissions", f"{carbon['co2_kg']:.1f} kg")
    with col3:
        st.metric("Trees Needed", f"{carbon['trees_equivalent']:.0f}")
    with col4:
        st.metric("Car Miles Equivalent", f"{carbon['car_miles_equivalent']:.0f}")
    
    st.markdown("---")
    
    # Visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # CO2 breakdown
        fig = go.Figure(data=[
            go.Pie(labels=['Current Emissions', 'Reduction Target'],
                   values=[carbon['co2_kg'], carbon['co2_kg'] * 0.3],
                   hole=0.3)
        ])
        fig.update_layout(title="Carbon Footprint Overview")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Environmental impact
        impact_data = pd.DataFrame({
            'Category': ['Trees to Offset', 'Car Miles', 'Homes Powered'],
            'Value': [carbon['trees_equivalent'], 
                     carbon['car_miles_equivalent']/100, 
                     total_energy/10000]
        })
        fig = px.bar(impact_data, x='Category', y='Value', 
                    title="Environmental Impact Equivalents")
        st.plotly_chart(fig, use_container_width=True)


def show_anomaly_detection():
    """Anomaly detection page"""
    
    st.markdown("## 🔍 Anomaly Detection")
    
    st.info("Detect unusual energy consumption patterns that may indicate issues")
    
    digital_twin = st.session_state.digital_twin
    test_data = st.session_state.test_data
    
    # Sample data
    sample = test_data.sample(50)
    features = sample.drop(columns=['meter_reading'])
    actual = sample['meter_reading'].values
    
    # Predict
    predicted = digital_twin.predict_energy(features)
    
    # Detect anomalies
    threshold = st.slider("Anomaly Threshold (%)", 10, 50, 30) / 100
    
    anomalies = []
    for i in range(len(actual)):
        result = digital_twin.detect_anomalies(actual[i], predicted[i], threshold)
        anomalies.append(result)
    
    anomaly_df = pd.DataFrame(anomalies)
    n_anomalies = anomaly_df['is_anomaly'].sum()
    
    # Display
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(anomalies))
    col2.metric("Anomalies Detected", n_anomalies)
    col3.metric("Anomaly Rate", f"{n_anomalies/len(anomalies)*100:.1f}%")
    
    # Visualization
    colors = ['red' if a else 'blue' for a in anomaly_df['is_anomaly']]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(actual))),
        y=actual,
        mode='markers',
        name='Actual',
        marker=dict(size=10, color=colors),
        text=[f"Deviation: {d:.1f}%" for d in anomaly_df['deviation_percent']],
        hovertemplate='<b>Sample %{x}</b><br>Energy: %{y:.2f} kWh<br>%{text}'
    ))
    fig.add_trace(go.Scatter(
        x=list(range(len(predicted))),
        y=predicted,
        mode='lines',
        name='Expected',
        line=dict(color='green', dash='dash')
    ))
    
    fig.update_layout(
        title="Anomaly Detection Results (Red = Anomaly)",
        xaxis_title="Sample",
        yaxis_title="Energy (kWh)",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Show anomaly details
    if n_anomalies > 0:
        st.markdown("### 🚨 Detected Anomalies")
        anomaly_details = anomaly_df[anomaly_df['is_anomaly']][
            ['actual_energy', 'predicted_energy', 'deviation_percent', 'severity']
        ].round(2)
        st.dataframe(anomaly_details, use_container_width=True)


def show_model_performance():
    """Model performance page"""
    
    st.markdown("## 📊 Model Performance")
    
    # Load model comparison data
    try:
        comparison_df = pd.read_csv(config.PLOTS_DIR / 'model_comparison.csv')
        
        st.markdown("### Model Comparison")
        st.dataframe(comparison_df, use_container_width=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(comparison_df, x='Model', y='Val RMSE',
                        title="Validation RMSE (Lower is Better)")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(comparison_df, x='Model', y='Val R²',
                        title="Validation R² (Higher is Better)")
            st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.warning("Model comparison data not found. Please run model training first.")
    
    # Feature importance (if available)
    st.markdown("### 🔝 Top Features")
    st.info("Feature importance shows which factors most influence energy consumption")
    
    # Display feature importance image if exists
    rf_img = config.PLOTS_DIR / 'random_forest_feature_importance.png'
    if rf_img.exists():
        st.image(str(rf_img), caption="Random Forest Feature Importance")


if __name__ == "__main__":
    main()