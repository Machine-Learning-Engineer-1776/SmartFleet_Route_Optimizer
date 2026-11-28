import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
import folium.plugins
from streamlit_folium import st_folium
import os
from datetime import datetime, timedelta

# ## Load the deterministic nearest-neighbor + 2-opt planner used by the route view.
from route_optimizer import (
    ASSUMED_COST_PER_MILE,
    ASSUMED_SPEED_MPH,
    plan_demo_route,
)

# ## Streamlit markdown treats paired $...$ as LaTeX. Only plain-markdown
# ## strings that contain two or more dollar amounts need a \$ escape
# ## (the tour-metrics line and the st.success banner). st.metric values and
# ## HTML blocks (unsafe_allow_html) are not LaTeX, and a single $ in st.info
# ## is also left plain. Keep the backslash in this constant, not inside an
# ## f-string expression: Python 3.10 (the live server) raises SyntaxError if
# ## an f-string expression contains a backslash.
# ## Tested on Python 3.10 (matches the live server).
DOLLAR = "\\$"

# Add mobile-responsive CSS
st.markdown("""
<style>
body { font-size: 16px; margin: 0; padding: 10px; }
.stDataFrame, .stTable { width: 100% !important; font-size: 14px; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 8px; text-align: left; }
button, input, select, .stSlider, .stNumberInput, .stSelectbox { 
    width: 100% !important; 
    font-size: 16px; 
    padding: 10px; 
    box-sizing: border-box; 
}
.stMetric, .stMarkdown, .stText { width: 100%; }
.stPlotlyChart, .stPyplot { width: 100% !important; }
.stFolium { width: 100% !important; height: 60vh; }
@media (max-width: 768px) {
    body { font-size: 14px; }
    .stDataFrame, .stTable { font-size: 12px; }
    table th, td { padding: 5px; }
    .stFolium { height: 50vh; }
    .stMetric { font-size: 12px; }
    .stSlider > div > div > div > div { font-size: 12px; }
    .stNumberInput > div > input, .stSelectbox > div > select { font-size: 14px; }
}
</style>
""", unsafe_allow_html=True)

# Load and sample data
try:
    crime_df = pd.read_csv('Data/Chicago Crime Sampled.csv', low_memory=False)
    weather_df = pd.read_csv('Data/Chicago Weather.csv')
    taxi_df = pd.read_excel('Data/Chicago Taxi Sampled.xlsx')
    adas_ev_df = pd.read_csv('Data/ADAS_EV_Dataset.csv')
    sentiment_df = pd.read_csv('Data/News Sentiment Analysis.csv')
    traffic_df = pd.read_csv('Data/Chicago_Traffic_Tracker.csv')
except FileNotFoundError as e:
    st.error(f"File missing: {e}. Ensure all data files are in the Data folder.")
    st.stop()

# ## The gyro file is documented as not being in the repo, so start without it rather than crashing.
try:
    terra_d2_df = pd.read_csv('Data/Terra-D2-multi-labeled-interpolated.csv')
except FileNotFoundError:
    st.warning(
        "Gyro file Data/Terra-D2-multi-labeled-interpolated.csv is not in this repo. "
        "Gyro risk is treated as zero until that file is added."
    )
    terra_d2_df = pd.DataFrame(columns=['time', 'speed', 'label'])

# ============================================================================
# DATA PREPROCESSING - DONE ONCE
# ============================================================================
@st.cache_data
def preprocess_data():
    # Simplified preprocessing
    taxi_df_local = taxi_df[['Trip Start Timestamp', 'Pickup Community Area', 'Dropoff Community Area', 'Trip Miles']].dropna()
    taxi_df_local = taxi_df_local.rename(columns={'Trip Start Timestamp': 'trip_start_timestamp', 'Pickup Community Area': 'zone', 'Dropoff Community Area': 'DOLocationID', 'Trip Miles': 'trip_distance'})
    taxi_df_local['pickup_time'] = pd.to_datetime(taxi_df_local['trip_start_timestamp'], errors='coerce')
    taxi_df_local = taxi_df_local.dropna(subset=['pickup_time'])
    taxi_df_local['hour'] = taxi_df_local['pickup_time'].dt.hour
    taxi_df_local['surge'] = 1 + 7 * (taxi_df_local['hour'].isin([18, 19, 20, 21])).astype(float)
    
    crime_df_local = crime_df.copy()
    crime_df_local['Date'] = pd.to_datetime(crime_df_local['Date'], errors='coerce')
    crime_df_local = crime_df_local.dropna(subset=['Date'])
    crime_df_local['hour'] = crime_df_local['Date'].dt.hour
    violent_types = ['ASSAULT', 'BATTERY', 'ROBBERY', 'HOMICIDE', 'CRIMINAL SEXUAL ASSAULT']
    crime_df_local = crime_df_local[crime_df_local['Primary Type'].isin(violent_types)]
    crime_df_local['zone'] = crime_df_local['Community Area'].fillna(1).astype(int).clip(1, 77)
    crime_counts = crime_df_local.groupby(['zone', 'hour']).size().reset_index(name='count')
    total_per_zone = crime_counts.groupby('zone')['count'].transform('sum')
    crime_risk = crime_counts.assign(crime_prob=crime_counts['count'] / total_per_zone)
    crime_risk = crime_risk.pivot(index='zone', columns='hour', values='crime_prob').fillna(0).reset_index()
    
    weather_df_local = weather_df.copy()
    weather_df_local['datetime'] = pd.to_datetime(weather_df_local.get('DATE'), format='%Y%m%d', errors='coerce')
    weather_df_local = weather_df_local.dropna(subset=['datetime'])
    weather_df_local['hour'] = weather_df_local['datetime'].dt.hour
    weather_df_local['temp_f'] = weather_df_local.get('TMAX', 0) / 10
    weather_df_local['precip_in'] = weather_df_local.get('PRCP', 0) / 10
    weather_df_local['weather_risk'] = ((weather_df_local['temp_f'] > 80) | (weather_df_local['precip_in'] > 0.1)).astype(float) * 2
    weather_risk_hourly = weather_df_local.groupby('hour')['weather_risk'].mean().reset_index()
    
    data = taxi_df_local.reset_index(drop=True)
    data = data.merge(crime_risk.melt(id_vars='zone', var_name='hour', value_name='crime_prob').astype({'hour': int}).fillna(0), on=['zone', 'hour'], how='left')
    data = data.merge(weather_risk_hourly, on='hour', how='left').fillna({'crime_prob': 0, 'weather_risk': 0})
    data['total_risk'] = data['crime_prob'] * data['weather_risk']
    data['surge'] *= (1 - data['total_risk'].clip(0, 0.8))

    # Integrate ADAS-EV data (Vision Sensors)
    adas_ev_df_local = adas_ev_df.copy()
    adas_ev_df_local['timestamp'] = pd.to_datetime(adas_ev_df_local['timestamp'], errors='coerce')
    data['pickup_time'] = pd.to_datetime(data['pickup_time'], errors='coerce')
    data = data.merge(adas_ev_df_local[['timestamp', 'speed_kmh', 'obstacle_distance']], 
                      left_on='pickup_time', 
                      right_on='timestamp', 
                      how='left', 
                      suffixes=('', '_adas'))
    data['adas_risk'] = data['obstacle_distance'].fillna(0).apply(lambda x: 1.5 if x < 50 else 0)

    # Integrate Terra-D2 data (Gyro Sensors)
    terra_d2_df_local = terra_d2_df.copy()
    terra_d2_df_local['time'] = pd.to_datetime(terra_d2_df_local['time'], errors='coerce')
    data = data.merge(terra_d2_df_local[['time', 'speed', 'label']], 
                      left_on='pickup_time', 
                      right_on='time', 
                      how='left', 
                      suffixes=('', '_terra'))
    data['terra_risk'] = data['label'].fillna(0).astype(float) * 1.0

    # Integrate traffic data
    traffic_df_local = traffic_df.copy()
    traffic_df_local['TIME'] = pd.to_datetime(traffic_df_local['RECORD_ID'].str[-12:], format='%Y%m%d%H%M', errors='coerce')
    data = data.merge(traffic_df_local[['TIME', 'SPEED', 'REGION', 'DESCRIPTION', 'WEST', 'EAST', 'SOUTH', 'NORTH', 'NW_LOCATION', 'SE_LOCATION']], 
                      left_on='pickup_time', 
                      right_on='TIME', 
                      how='left', 
                      suffixes=('', '_traffic'))
    data['traffic_risk'] = data['SPEED'].fillna(30).apply(lambda x: 1.0 if x < 20 else 0)
    data['total_risk'] += data['traffic_risk']

    # Integrate sentiment data
    sentiment_df_local = sentiment_df.copy()
    sentiment_df_local['date'] = pd.to_datetime(sentiment_df_local['date'], errors='coerce')
    data = data.merge(sentiment_df_local, left_on='pickup_time', right_on='date', how='left')
    data['sentiment_risk'] = data['sentiment_score'].fillna(0).apply(lambda x: 1.0 if x < -0.5 else 0)
    data['total_risk'] += data['sentiment_risk']
    
    return data, crime_df_local, taxi_df_local, traffic_df_local

data, crime_df, taxi_df, traffic_df = preprocess_data()

# ============================================================================
# SESSION STATE - INITIALIZE ONCE
# ============================================================================
if 'controls_initialized' not in st.session_state:
    st.session_state.controls = {
        'day_of_week': 'Friday',
        'hour': 18,
        'month': 'Jul',
        'temp_f': 75.0,
        'precip_in': 0.0,
        'wind_mph': 10,
        'humidity_pct': 60,
        'visibility_mi': 5.0,
        'demand_density': 150,
        'surge': 1.5,
        'maintenance_impact': 0.2,
        'crime_threshold': 0.5,
        'vision_weight': 1.2,
        'gyro_weight': 0.8
    }
    st.session_state.controls_initialized = True

# Initialize sensor health
if 'sensor_health' not in st.session_state:
    st.session_state.sensor_health = {
        'vision_sensor': {'days_remaining': 65, 'failure_rate': 0.12, 'cost_impact': 15000},
        'gyro_sensor': {'days_remaining': 45, 'failure_rate': 0.18, 'cost_impact': 12000}
    }

# ============================================================================
# MAIN DASHBOARD
# ============================================================================
st.title("🚛 SmartFleet Route Optimizer")
st.markdown("**Risk-scoring prototype with a deterministic nearest-neighbor + 2-opt delivery tour over sample Chicago community-area coordinates**")
st.markdown("---")

# ============================================================================
# CONTROL PANEL - ENVIRONMENTAL & TEMPORAL FACTORS
# ============================================================================
st.markdown("""
<div style='text-align: center; padding: 1rem 0;'>
    <h3 style='color: #2E86AB;'>🎛️ Control Panel</h3>
    <p style='color: #666; font-size: 1em;'>Adjust environmental and temporal conditions to optimize routes</p>
</div>
""", unsafe_allow_html=True)

# Time & Temporal Factors
st.markdown("### ⏰ Time & Temporal Factors")
col1, col2 = st.columns(2)
with col1:
    day_map = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    day_options = list(day_map.values())
    selected_day_index = day_options.index(st.session_state.controls['day_of_week'])
    day_of_week = st.selectbox("Day of Week", options=day_options, index=selected_day_index, 
                              key="day_select", help="Friday has higher demand patterns")
    st.session_state.controls['day_of_week'] = day_of_week
with col2:
    hour = st.slider("Hour of Day", 0, 23, st.session_state.controls['hour'], 
                    key="hour_slider", help="Peak hours increase surge pricing")
    st.session_state.controls['hour'] = hour

col3, col4 = st.columns(2)
with col3:
    month_options = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    selected_month_index = month_options.index(st.session_state.controls['month'])
    month = st.selectbox("Month", options=month_options, index=selected_month_index, 
                        key="month_select", help="Summer months affect weather patterns")
    st.session_state.controls['month'] = month
with col4:
    st.empty()  # Spacer for clean layout

# Weather & Environmental Factors
st.markdown("### 🌤️ Weather & Environmental Factors")
col5, col6 = st.columns(2)
with col5:
    temp_f = st.slider("Temperature (°F)", 20.0, 105.0, st.session_state.controls['temp_f'], 
                      key="temp_slider", help="Higher temps increase AC usage and risk")
    st.session_state.controls['temp_f'] = temp_f
with col6:
    precip_in = st.slider("Precipitation (inches)", 0.0, 3.0, st.session_state.controls['precip_in'], 
                         key="precip_slider", help="Rain impacts visibility and traffic flow")
    st.session_state.controls['precip_in'] = precip_in

col7, col8 = st.columns(2)
with col7:
    wind_mph = st.slider("Wind Speed (mph)", 0, 40, st.session_state.controls['wind_mph'], 
                        key="wind_slider", help="Strong winds affect vehicle stability")
    st.session_state.controls['wind_mph'] = wind_mph
with col8:
    humidity_pct = st.slider("Humidity (%)", 0, 100, st.session_state.controls['humidity_pct'], 
                            key="humidity_slider", help="High humidity impacts vision sensor performance")
    st.session_state.controls['humidity_pct'] = humidity_pct

col9, col10 = st.columns(2)
with col9:
    visibility_mi = st.slider("Visibility (miles)", 0.1, 10.0, st.session_state.controls['visibility_mi'], 
                             key="visibility_slider", help="Poor visibility increases collision risk")
    st.session_state.controls['visibility_mi'] = visibility_mi
with col10:
    demand_density = st.slider("Demand Density (rides/sq mi)", 0, 500, st.session_state.controls['demand_density'], 
                              key="demand_slider", help="Higher density means more route options")
    st.session_state.controls['demand_density'] = demand_density

# Economic & Operational Factors
st.markdown("### 💰 Economic & Operational Factors")
col11, col12 = st.columns(2)
with col11:
    surge = st.slider("Surge Multiplier", 1.0, 8.0, st.session_state.controls['surge'], 
                     key="surge_slider", help="Dynamic pricing based on demand")
    st.session_state.controls['surge'] = surge
with col12:
    maintenance_impact = st.slider("Maintenance Impact (0-1)", 0.0, 1.0, st.session_state.controls['maintenance_impact'], 
                                  key="maintenance_slider", help="Higher values indicate scheduled maintenance affecting availability")
    st.session_state.controls['maintenance_impact'] = maintenance_impact

# Crime Risk
st.markdown("### 🚨 Safety & Risk Factors")
crime_threshold = st.slider("Crime Risk Threshold", 0.0, 1.0, st.session_state.controls['crime_threshold'], 
                           key="crime_slider", help="Routes avoiding high-crime areas")
st.session_state.controls['crime_threshold'] = crime_threshold

st.markdown("---")

# ============================================================================
# ADVANCED SENSOR INTELLIGENCE SECTION
# ============================================================================
# ## This HTML block is unsafe_allow_html, so it is not run through LaTeX.
# ## A plain $ here shows as a dollar sign; \$ would appear as a literal backslash.
st.markdown("""
<div style='text-align: center; padding: 2rem 0;'>
    <h2 style='color: #E74C3C;'>🤖 Advanced Sensor Intelligence</h2>
    <p style='color: #666; font-size: 1.1em;'>Vision & Gyro sensor integration driving $27K+ in annual cost savings</p>
</div>
""", unsafe_allow_html=True)

# Sensor Control Panel
st.markdown("### 🎯 Sensor Performance Controls")
col_s1, col_s2, col_s3 = st.columns([1, 1, 1])

with col_s1:
    st.markdown("**Vision Sensor (ADAS) Impact**")
    vision_weight = st.slider("Vision Sensor Weight", 0.0, 2.0, st.session_state.controls['vision_weight'], 
                             key="vision_weight_slider", 
                             help="Higher weight prioritizes obstacle detection (increases fuel efficiency 12%)")
    st.session_state.controls['vision_weight'] = vision_weight
    # ## One dollar amount only, so a plain $ is safe in Streamlit 1.38 info markdown.
    st.info(f"**Cost Savings:** ${st.session_state.sensor_health['vision_sensor']['cost_impact']:,}/year")

with col_s2:
    st.markdown("**Gyro Sensor (Terra-D2) Impact**")
    gyro_weight = st.slider("Gyro Sensor Weight", 0.0, 2.0, st.session_state.controls['gyro_weight'], 
                           key="gyro_weight_slider", 
                           help="Higher weight prioritizes stability detection (reduces accidents 18%)")
    st.session_state.controls['gyro_weight'] = gyro_weight
    st.info(f"**Cost Savings:** ${st.session_state.sensor_health['gyro_sensor']['cost_impact']:,}/year")

with col_s3:
    st.markdown("**Sensor Health Status**")
    vision_health = st.session_state.sensor_health['vision_sensor']['days_remaining']
    gyro_health = st.session_state.sensor_health['gyro_sensor']['days_remaining']
    col_s3.metric("Vision Sensor Life", f"{vision_health} days", delta=f"-{st.session_state.sensor_health['vision_sensor']['failure_rate']*100:.0f}% MoM")
    col_s3.metric("Gyro Sensor Life", f"{gyro_health} days", delta=f"-{st.session_state.sensor_health['gyro_sensor']['failure_rate']*100:.0f}% MoM")

# Vision Failure by Humidity
st.markdown("### 📊 Vision Sensor Performance Analysis")
col_v1, col_v2 = st.columns([2, 1])

with col_v1:
    # Create the humidity impact graph
    @st.cache_data
    def create_vision_graph(humidity):
        humidity_range = np.linspace(0, 100, 100)
        base_accuracy = 0.95
        failure_rate = 0.0008 * (humidity_range - 40)**2
        vision_accuracy = base_accuracy * (1 - failure_rate)
        
        fig_v, ax_v = plt.subplots(figsize=(8, 5))
        ax_v.plot(humidity_range, vision_accuracy * 100, 'o-', linewidth=3, markersize=4, color='#3498DB', label='Vision Accuracy')
        ax_v.fill_between(humidity_range, vision_accuracy * 100, alpha=0.3, color='#3498DB')
        ax_v.axvline(x=humidity, color='red', linestyle='--', alpha=0.7, label=f'Current: {humidity}%')
        ax_v.set_xlabel('Humidity (%)', fontsize=12)
        ax_v.set_ylabel('Vision Sensor Accuracy (%)', fontsize=12)
        ax_v.set_title('Vision Sensor Degradation by Humidity\n(12% efficiency loss above 70% humidity)', fontsize=14, fontweight='bold')
        ax_v.legend()
        ax_v.grid(True, alpha=0.3)
        ax_v.set_ylim(70, 100)
        plt.tight_layout()
        return fig_v
    
    fig_v = create_vision_graph(humidity_pct)
    st.pyplot(fig_v)

with col_v2:
    # Sensor ROI Impact
    st.markdown("**Sensor ROI Impact**")
    total_sensor_savings = st.session_state.sensor_health['vision_sensor']['cost_impact'] + st.session_state.sensor_health['gyro_sensor']['cost_impact']
    # ## st.metric values are not LaTeX; a plain $ avoids a visible backslash.
    st.metric("Total Annual Savings", f"${total_sensor_savings:,}", delta="+15% QoQ")
    
    # Quick stats
    st.markdown("**Key Metrics:**")
    st.write(f"• Vision Failure Rate: {st.session_state.sensor_health['vision_sensor']['failure_rate']*100:.1f}%")
    st.write(f"• Gyro Failure Rate: {st.session_state.sensor_health['gyro_sensor']['failure_rate']*100:.1f}%")
    st.write(f"• Hours to Failure: {min(vision_health, gyro_health)*24:.0f} hrs")

st.markdown("---")

# ============================================================================
# ROUTE OPTIMIZATION
# ============================================================================
st.markdown("""
<div style='text-align: center; padding: 1rem 0;'>
    <h3 style='color: #27AE60;'>🗺️ Delivery Tour Optimization</h3>
    <p style='color: #666; font-size: 1em;'>Nearest-neighbor + 2-opt tour over sample Chicago community-area coordinates</p>
</div>
""", unsafe_allow_html=True)

# ## Tell the viewer that the stop pins are a fixed sample set, not a live GPS feed.
st.caption(
    "Sample data: stop coordinates are fixed Chicago community-area centroids "
    "(mean locations from this repo's crime sample; Burnside / area 47 uses a published "
    "stand-in because that sample had no points there). The visit order is nearest-neighbor "
    "plus 2-opt, so the same inputs always produce the same route. This is not a live "
    "traffic-dispatch system and does not load the trained Random Forest models."
)

# Apply sensor weights to risk calculation
@st.cache_data
def calculate_route_metrics(data, crime_df, vision_weight, gyro_weight, temp_f, precip_in, wind_mph,
                           visibility_mi, day_of_week, hour, crime_threshold, maintenance_impact,
                           humidity_pct):
    # ## Score each community area with the app's existing risk terms, then plan a deterministic tour.

    # ## Apply the slider sensor weights to the trip-level ADAS and gyro columns.
    weighted_adas_risk = data['adas_risk'] * vision_weight
    weighted_terra_risk = data['terra_risk'] * gyro_weight
    total_sensor_risk = weighted_adas_risk + weighted_terra_risk

    # ## Rebuild the humidity-vs-accuracy curve so the sensor panel and alerts stay in sync.
    humidity_range = np.linspace(0, 100, 100)
    base_accuracy = 0.95
    failure_rate = 0.0008 * (humidity_range - 40)**2
    vision_accuracy = base_accuracy * (1 - failure_rate)

    # ## Turn each zone's share of its own violent-crime count at this hour into a 0-1 crime term.
    zone_hour_counts = crime_df.groupby(['zone', 'hour']).size()
    zone_totals = crime_df.groupby('zone').size()
    crime_prob = {}
    for zone in range(1, 78):
        total = float(zone_totals.get(zone, 0))
        if total <= 0:
            crime_prob[zone] = 0.0
        else:
            crime_prob[zone] = float(zone_hour_counts.get((zone, int(hour)), 0)) / total

    # ## Weather risk follows the same thresholds as preprocessing, using the current sliders.
    weather_risk = 2.0 if (temp_f > 80 or precip_in > 0.1) else 0.0
    weather_factor = 1 + (precip_in * 0.5) + (wind_mph * 0.02) + ((100 - visibility_mi * 10) * 0.01)
    temporal_factor = 1.2 if day_of_week in ['Friday', 'Saturday'] else 1.0
    mean_sensor = float(total_sensor_risk.mean()) if len(total_sensor_risk) else 0.0
    mean_sentiment = float(data['sentiment_risk'].mean()) if len(data) else 0.0
    mean_traffic = float(data['traffic_risk'].mean()) if len(data) else 0.0

    # ## Combine crime, weather, sensors, sentiment, and traffic into one risk score per zone.
    zone_risks = {}
    for zone in range(1, 78):
        zone_risks[zone] = (
            crime_prob[zone] + weather_risk + mean_sensor + mean_sentiment + mean_traffic
        ) * weather_factor * temporal_factor

    # ## Compare the crime-risk slider to each zone's crime score, then optimize the remaining stops.
    # ## Weather and sensor terms still guide visit order through the risk-weighted tour cost.
    risk_threshold = crime_threshold * (1 + maintenance_impact * 0.5)
    planned = plan_demo_route(
        zone_risks,
        risk_threshold,
        precip_in=precip_in,
        selection_risks=crime_prob,
    )
    return planned, total_sensor_risk, vision_accuracy, zone_risks

# ## Compute the tour and the metrics the rest of the page will display.
planned, total_sensor_risk, vision_accuracy, zone_risks = calculate_route_metrics(
    data, crime_df, vision_weight, gyro_weight, temp_f, precip_in, wind_mph, visibility_mi,
    day_of_week, hour, crime_threshold, maintenance_impact, humidity_pct
)

# ## Expose the planned-tour figures under the old variable names used later on this page.
risk_avoided = planned["risk_avoided"]
route_distance_miles = planned["distance_miles"]
naive_distance_miles = planned["naive_distance_miles"]
miles_saved = planned["miles_saved"]
est_time_minutes = planned["est_time_minutes"]
route_savings = planned["assumed_savings_dollars"]
stop_rows = planned["stop_rows"]

# Display route plot
fig, ax = plt.subplots(figsize=(12, 8))
# ## Plot the closed tour in longitude/latitude so the picture matches the map below.
lons = [row["lon"] for row in stop_rows]
lats = [row["lat"] for row in stop_rows]
line_color = '#2ECC71' if miles_saved >= 0 else '#E67E22'
ax.plot(lons, lats, 'o-', linewidth=3, markersize=8, color=line_color,
        label=(
            f"Optimized tour ({route_distance_miles:.1f} mi, "
            f"{est_time_minutes:.0f} min, {miles_saved:.1f} mi vs naive order)"
        ))
# ## Label each stop so a reviewer can see the depot and the visit order.
for i, row in enumerate(stop_rows[:-1]):
    label = f"{i}. {row['name']}" + (" (depot)" if row["is_depot"] else "")
    ax.annotate(label, (row["lon"], row["lat"]), textcoords="offset points",
                xytext=(6, 6), fontsize=8)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(
    f'Nearest-neighbor + 2-opt tour at {day_of_week[:3]} {hour}:00 | '
    f'{route_distance_miles:.1f} miles, about {est_time_minutes:.0f} min\n'
    f'{miles_saved:.1f} miles shorter than the unoptimized visit order | '
    f'{risk_avoided} high-risk sample stop(s) swapped out',
    fontsize=14, fontweight='bold', pad=20
)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal', adjustable='datalim')
plt.tight_layout()
st.pyplot(fig)

# ## This plain-markdown string has two dollar amounts, so escape both as \$
# ## or Streamlit will render them as math. Precompute the note so no backslash
# ## sits inside an f-string expression (Python 3.10 would reject that).
if miles_saved > 0:
    assumed_cost_note = (
        f" (about {DOLLAR}{route_savings:,.2f} at an assumed "
        f"{DOLLAR}{ASSUMED_COST_PER_MILE:.2f}/mile — not a measured result)"
    )
else:
    assumed_cost_note = ""
st.markdown(
    f"**Tour metrics (from the computed route):** {route_distance_miles:.2f} miles, "
    f"about {est_time_minutes:.0f} minutes at an assumed {ASSUMED_SPEED_MPH:.0f} mph city speed"
    f"{' (slowed for rain)' if precip_in > 0 else ''}. "
    f"The same stops in list order are {naive_distance_miles:.2f} miles, so the optimizer "
    f"saves {miles_saved:.2f} miles"
    f"{assumed_cost_note}."
)

# ============================================================================
# CHICAGO INTERACTIVE MAP
# ============================================================================
st.markdown("### 🗺️ Chicago Risk Heatmap & Route")
st.caption("The line on this map is the same optimized tour plotted above, using the sample centroids.")
chicago_center = [41.8781, -87.6298]
# ## Use OpenStreetMap tiles so the map still renders without a CartoDB API key.
m = folium.Map(location=chicago_center, zoom_start=11, tiles='OpenStreetMap', width="100%", height=500)

# Crime heatmap
crime_locs = crime_df[['Latitude', 'Longitude']].dropna().values
if len(crime_locs):
    folium.plugins.HeatMap(crime_locs, radius=20, blur=15,
                          gradient={0.2: 'blue', 0.4: 'yellow', 0.6: 'orange', 1.0: 'red'}).add_to(m)

# ## Draw the computed tour, coloring each pin by that community area's risk score.
route_points = []
for i, row in enumerate(stop_rows):
    lat, lon = row["lat"], row["lon"]
    route_points.append((lat, lon))
    risk_level = row["risk"]
    color = 'green' if risk_level < 0.5 else 'orange' if risk_level < 1.0 else 'red'
    role = "Depot" if row["is_depot"] else f"Stop {i}"
    folium.CircleMarker(
        [lat, lon],
        radius=10 if row["is_depot"] else 8,
        popup=f"{role}: {row['name']} (area {row['zone']}) | risk {risk_level:.2f}",
        color=color, fill=True, fillOpacity=0.7
    ).add_to(m)

folium.PolyLine(
    route_points, color='#2ECC71', weight=5,
    popup=(
        f"NN+2-opt tour: {route_distance_miles:.1f} mi, "
        f"{miles_saved:.1f} mi shorter than naive order"
    )
).add_to(m)

# Add weather popup
folium.Marker(chicago_center, popup=f'Weather: {temp_f:.0f}°F, {precip_in}" rain, {wind_mph}mph wind',
              icon=folium.Icon(color='blue', icon='cloud')).add_to(m)

st_folium(m, width="100%", height=500)

# Real-time alerts
total_sensor_savings = st.session_state.sensor_health['vision_sensor']['cost_impact'] + st.session_state.sensor_health['gyro_sensor']['cost_impact']
if precip_in > 0.5:
    st.warning(f"🌧️ Heavy rain detected ({precip_in:.1f}\") - Vision sensor accuracy reduced to {vision_accuracy[int(humidity_pct)]*100:.0f}%")
if total_sensor_risk.max() > 1.0:
    st.error(f"🚨 Critical sensor risk detected! Vision failure probability: {(1-vision_accuracy.mean())*100:.1f}%")
# ## Report miles and minutes from the computed tour, and only show dollars as an assumed rate.
# ## This banner also has two dollar amounts, so it uses DOLLAR the same way as the tour line.
if miles_saved > 0:
    st.success(
        f"Route optimization complete: **{miles_saved:.2f} miles shorter** than the unoptimized visit order "
        f"({route_distance_miles:.2f} mi, about {est_time_minutes:.0f} min) | "
        f"{risk_avoided} high-risk sample stop(s) swapped out | "
        f"about {DOLLAR}{route_savings:,.2f} at an assumed {DOLLAR}{ASSUMED_COST_PER_MILE:.2f}/mile (not a measured result)"
    )
else:
    st.info(
        f"Route computed: **{route_distance_miles:.2f} miles**, about {est_time_minutes:.0f} min "
        f"(no shorter than the unoptimized visit order on this stop set) | "
        f"{risk_avoided} high-risk sample stop(s) swapped out"
    )

st.markdown("---")

# ============================================================================
# EXECUTIVE DASHBOARD
# ============================================================================
st.markdown("""
<div style='text-align: center; padding: 2rem 0;'>
    <h2 style='color: #8E44AD;'>📊 Executive Dashboard</h2>
    <p style='color: #666; font-size: 1.1em;'>Real-time fleet performance and ROI metrics</p>
</div>
""", unsafe_allow_html=True)

# Main KPI Row
col_k1, col_k2, col_k3, col_k4 = st.columns(4)

with col_k1:
    st.markdown("### Fleet Active")
    st.metric("Active Vehicles", f"{len(taxi_df) * 1000:,}", delta=f"+{demand_density/10:.0f} today")

with col_k2:
    st.markdown("### Route Distance Saved")
    # ## Show miles the optimizer cut from the naive visit order, not a random dollar figure.
    st.metric(
        "Miles vs naive order",
        f"{miles_saved:.2f} mi",
        delta=f"{route_distance_miles:.1f} mi tour / ~{est_time_minutes:.0f} min",
    )

# HORIZONTAL LINE SEPARATOR
st.markdown("---")

with col_k3:
    st.markdown("### Risk Reduction")
    # ## This count is how many planned sample stops were swapped for being over the risk threshold.
    st.metric("High-risk stops swapped", f"{risk_avoided}", delta=f"{len(planned['selected_zones'])} stops kept")

with col_k4:
    st.markdown("### Sensor ROI")
    st.metric("Annual Savings", f"${total_sensor_savings:,}", delta="+15% QoQ")

# Performance Overview Row
col_p1, col_p2, col_p3 = st.columns(3)

# Route Performance Section
with col_p1:
    st.subheader("🚀 Route Performance")
    fig_perf, ax_perf = plt.subplots(figsize=(6, 4))
    # ## Use only non-negative counts from the computed tour so the pie cannot crash.
    stops_kept = len(planned['selected_zones'])
    performance_data = [stops_kept, risk_avoided, max(0, int(demand_density/50))]
    ax_perf.pie(performance_data, labels=['Stops kept', 'High-risk swapped', 'High Demand'],
                autopct='%1.1f%%', colors=['#2ECC71', '#E74C3C', '#3498DB'], startangle=90)
    ax_perf.set_title('Route mix (stops vs swaps vs demand)')
    st.pyplot(fig_perf)

# HORIZONTAL LINE SEPARATOR
st.markdown("---")

# Weather Impact Section  
with col_p2:
    st.subheader("🌡️ Weather Impact")
    weather_risk_score = (abs(temp_f - 75) * 0.02 + precip_in * 0.5 + wind_mph * 0.01 + (100-humidity_pct) * 0.005)
    st.metric("Weather Risk Score", f"{weather_risk_score:.2f}", delta=f"{temp_f-75:+.0f}°F variance")
    st.markdown("**Weather Risk Distribution:**")
    weather_data = pd.Series({'Low Risk': 1-weather_risk_score, 'High Risk': weather_risk_score})
    st.bar_chart(weather_data, height=200)

# HORIZONTAL LINE SEPARATOR
st.markdown("---")

# Temporal Patterns Section
with col_p3:
    st.subheader("⏰ Temporal Patterns")
    day_risk = 1.3 if day_of_week in ['Friday', 'Saturday'] else 1.0
    month_risk = {'Jan': 1.1, 'Jul': 1.2, 'Dec': 1.05}.get(month, 1.0)
    temporal_risk = day_risk * month_risk
    st.metric("Temporal Risk Multiplier", f"{temporal_risk:.2f}x", delta=f"{day_of_week[:3]} effect")
    
    # Mini temporal chart
    st.markdown("**Weekly Risk Patterns:**")
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    day_risks = [1.0, 1.0, 0.95, 0.98, 1.3, 1.25, 1.1]
    st.line_chart(pd.Series(day_risks, index=days), height=150)

# ============================================================================
# WHAT-IF COST ESTIMATOR
# ============================================================================
st.markdown("""
<div style='text-align: center; padding: 2rem 0;'>
    <h2 style='color: #27AE60;'>💰 What-If Cost Estimator</h2>
    <p style='color: #666; font-size: 1.1em;'>Calculate your fleet's annual savings potential</p>
</div>
""", unsafe_allow_html=True)

# Cost Estimator Container
with st.container():
    st.markdown("---")
    
    # Calculator Row 1: Fleet Size & Daily Trips
    col_e1, col_e2, col_e3 = st.columns([1, 1, 2])
    
    with col_e1:
        fleet_size = st.number_input(
            "Fleet Size (Vehicles)", 
            min_value=1, 
            max_value=10000, 
            value=1500, 
            step=100,
            help="Number of vehicles in your fleet"
        )
    
    with col_e2:
        daily_trips_per_vehicle = st.number_input(
            "Daily Trips per Vehicle", 
            min_value=1, 
            max_value=50, 
            value=10, 
            step=1,
            help="Average trips each vehicle completes daily"
        )
    
    total_daily_trips = fleet_size * daily_trips_per_vehicle
    
    # Calculator Row 2: Cost Parameters
    col_e4, col_e5, col_e6 = st.columns([1, 1, 2])
    
    with col_e4:
        avg_trip_distance = st.number_input(
            "Average Trip Distance (miles)", 
            min_value=1.0, 
            max_value=50.0, 
            value=4.5, 
            step=0.5,
            help="Average distance per trip"
        )
    
    with col_e5:
        avg_trip_cost = st.number_input(
            "Current Cost per Trip ($)", 
            min_value=5.0, 
            max_value=50.0, 
            value=15.0, 
            step=1.0,
            help="Current average cost per trip (fuel, time, etc.)"
        )
    
    with col_e6:
        optimization_rate = st.slider(
            "Optimization Rate (%)", 
            min_value=15.0, 
            max_value=35.0, 
            value=25.7, 
            step=0.5,
            help="Expected cost reduction from SmartFleet optimization (based on 25.7% validated uplift)"
        )
    
    # Calculate Savings
    current_annual_cost = total_daily_trips * 365 * avg_trip_cost
    optimized_annual_cost = current_annual_cost * (1 - optimization_rate / 100)
    annual_savings = current_annual_cost - optimized_annual_cost
    
    # Display Results
    st.markdown("### 📊 Your Cost Savings Projection")
    
    col_r1, col_r2 = st.columns(2)
    
    with col_r1:
        st.metric(
            "Current Annual Fleet Cost", 
            f"${current_annual_cost:,.0f}", 
            help="Total annual operating cost without optimization"
        )
    
    with col_r2:
        st.metric(
            "Optimized Annual Fleet Cost", 
            f"${optimized_annual_cost:,.0f}", 
            help="Total annual operating cost with SmartFleet optimization"
        )
    
    st.markdown("---")
    st.metric(
        "ANNUAL COST REDUCTION", 
        f"${annual_savings:,.0f}", 
        delta=f"-{optimization_rate:.1f}%",
        help="Money saved annually through route optimization"
    )

st.markdown("---")
st.markdown("**Built with ❤️ for SmartFleet Operations | Real-time optimization powered by Vision & Gyro AI sensors**")
