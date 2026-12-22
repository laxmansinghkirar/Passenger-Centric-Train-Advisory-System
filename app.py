import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import datetime
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Passenger-Centric Train Advisory",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #e0e0e0;
    }
    .header-box {
        background-color: #FFFFFF;
        padding: 30px;
        border-radius: 12px;
        text-align: center;
        border: 2px solid #e0e0e0;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    }
    .header-box h1 {
        color: #4A148C;
        margin: 0;
        font-family: 'Arial', sans-serif;
        font-weight: 800;
        font-size: 38px;
        letter-spacing: -0.5px;
    }
    .header-box h3 {
        color: #555555;
        margin: 10px 0 0 0;
        font-weight: 500;
        font-size: 20px;
    }
    h3 {
        color: #1565C0 !important;
        font-weight: 700 !important;
    }
    .stSelectbox label, .stDateInput label {
        color: #333333 !important;
        font-size: 15px !important;
        font-weight: 700 !important;
    }
    .config-box {
        background-color: #F8F9FA;
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #d1d5db;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    button[data-baseweb="tab"] {
        color: #1565C0 !important;
        font-weight: 700 !important;
        font-size: 18px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #E3F2FD !important;
        border-bottom: 3px solid #1565C0 !important;
    }
    .kpi-card {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 4px 10px rgba(0,0,0,0.08);
        text-align: center;
        margin-bottom: 10px;
        transition: transform 0.2s;
    }
    .kpi-card:hover { transform: translateY(-3px); }
    .kpi-value { font-size: 28px; font-weight: 900; color: #000000; }
    .kpi-label { font-size: 13px; color: #555555; text-transform: uppercase; font-weight: 700; }
    .live-alert {
        background-color: #FFF3E0;
        border-left: 5px solid #FF9800;
        color: #E65100;
        padding: 15px;
        border-radius: 6px;
        margin-bottom: 15px;
        display: flex;
        align-items: center;
        font-weight: 600;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .alert-icon { font-size: 22px; margin-right: 15px; }
    .stButton>button {
        width: 100%;
        background-color: #1565C0;
        color: #FFFFFF;
        font-weight: bold;
        border-radius: 8px;
        height: 50px;
        font-size: 18px;
        border: none;
        box-shadow: 0 4px 10px rgba(21, 101, 192, 0.3);
    }
    .stButton>button:hover { background-color: #0D47A1; }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. SYSTEM LOGIC (CLOUD READY & LOW-RAM OPTIMIZED)
# -----------------------------------------------------------------------------
FEATURE_COLS = [
    'Source_Encoded', 'Destination_Encoded', 'Train_ID_Encoded',
    'Weather_Encoded', 'Season_Encoded', 'Festival_Encoded', 'Distance'
]

@st.cache_resource
def load_system():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, 'railway_data.csv')
    zip_path = os.path.join(current_dir, 'railway_data.csv.zip')
    model_path = os.path.join(current_dir, 'railway_brain.pkl')

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    elif os.path.exists(zip_path):
        df = pd.read_csv(zip_path)
    else:
        st.error("🚨 CRITICAL ERROR: Dataset not found (checked .csv and .csv.zip).")
        st.stop()

    rename_map = {
        'Source_Station': 'Source',
        'Destination_Station': 'Destination',
        'Time_Delay_Min': 'Delay',
        'Train_Name': 'Train_Name',
        'Train_No': 'Train_No',
        'Delay_Reason': 'Reason',
        'Distance_Travelled': 'Distance',
        'Festival_Status': 'Festival',
        'Is_Cancelled': 'Cancelled',
        'Chances_of_Special_Train': 'Special_Train'
    }
    df = df.rename(columns=rename_map)
    df['Train_ID'] = df['Train_No'].astype(str) + " - " + df['Train_Name'].astype(str)

    if 'Reason' not in df.columns: df['Reason'] = 'Operational Issue'
    if 'Cancelled' not in df.columns: df['Cancelled'] = 'No'
    if 'Special_Train' not in df.columns: df['Special_Train'] = 'Low'

    required_cols = ['Source', 'Destination', 'Train_ID', 'Delay', 'Reason', 'Distance', 'Festival', 'Weather', 'Season']
    df = df.dropna(subset=required_cols).copy()

    for col in ['Source', 'Destination', 'Train_ID', 'Weather', 'Season', 'Festival']:
        df[col] = df[col].astype(str).str.strip()

    model, encoders, model_mae, model_conf = None, {}, None, None
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                artifacts = pickle.load(f)
                model = artifacts['model']
                encoders = artifacts['encoders']
                model_mae = artifacts.get('mae', None)
                model_conf = artifacts.get('confidence', None)
        except Exception:
            pass

    if model is None:
        for col in ['Source', 'Destination', 'Train_ID', 'Weather', 'Season', 'Festival']:
            le = LabelEncoder()
            df[f'{col}_Encoded'] = le.fit_transform(df[col])
            encoders[col] = le
        model = RandomForestRegressor(n_estimators=30, max_depth=12, random_state=42, n_jobs=1)
        model.fit(df[FEATURE_COLS], df['Delay'])
        preds = np.clip(model.predict(df[FEATURE_COLS]), 0, None)
        model_mae = round(mean_absolute_error(df['Delay'], preds), 2)
        model_conf = round(max(0.0, r2_score(df['Delay'], preds)) * 100, 1)

    valid_stations = sorted(list(set(df['Source'].unique()).union(set(df['Destination'].unique()))))
    options = {
        'Weather': sorted(list(df['Weather'].unique())),
        'Season': sorted(list(df['Season'].unique())),
        'Festival': sorted(list(df['Festival'].unique()))
    }
    return model, df, valid_stations, encoders, options, current_dir, model_mae, model_conf

model, df, valid_stations, encoders, options, current_dir, model_mae, model_conf = load_system()

# -----------------------------------------------------------------------------
# 3. DASHBOARD UI (Original Features + Validation Test Cases)
# -----------------------------------------------------------------------------
logo_path = os.path.join(current_dir, 'logo.png')
col_h1, col_h2 = st.columns([2, 6])

with col_h1:
    if os.path.exists(logo_path):
        st.image(logo_path, width=200)
    else:
        st.write("🚆")

with col_h2:
    st.markdown("""
        <div class="header-box">
            <h1>Passenger-Centric Train Advisory System</h1>
            <h3>For Indian Railways</h3>
        </div>
    """, unsafe_allow_html=True)

if valid_stations:
    st.markdown("### 🛠️ Trip Configuration")
    with st.container():
        st.markdown('<div class="config-box">', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        extra_stations = ["Jaipur Jn", "Ahmedabad Jn", "Pune Jn", "Lucknow Charbagh", "Patna Jn", "Bhopal Jn", "Chandigarh", "Thiruvananthapuram"]
        combined_stations = sorted(list(set(valid_stations + extra_stations)))

        with c1: source = st.selectbox("Source Station", combined_stations)
        with c2: destination = st.selectbox("Destination Station", combined_stations)
        with c3: selected_train_id = st.selectbox("Select Train (No. - Name)", sorted(list(df['Train_ID'].unique())))
        with c4: travel_date = st.date_input("Date", datetime.date.today())

        st.markdown("---")
        c5, c6, c7 = st.columns(3)
        with c5: selected_weather = st.selectbox("Weather", options['Weather'])
        with c6: selected_season = st.selectbox("Season", options['Season'])
        with c7: selected_festival = st.selectbox("Festival / Rush", options['Festival'])
        st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("🚀 Analyze Trip Risk")
    st.divider()

    # -------------------------------------------------------------------------
    # 4. RESULTS SECTION
    # -------------------------------------------------------------------------
    if predict_btn:
        if travel_date < datetime.date.today():
            st.error("⚠️ **Invalid Date**: Please select an upcoming journey.")
            st.stop()

        if source == destination:
            st.error("⚠️ **Invalid Route**: Source and Destination cannot be the same.")
            st.stop()

        is_source_real = source in valid_stations
        is_dest_real = destination in valid_stations

        if not is_source_real or not is_dest_real:
            st.error("⚠️ **Prediction Unavailable**")
            st.warning(f"Route **{source} ➡ {destination}** is not in the training database.")
            st.stop()

        route_info = df[(df['Source'] == source) & (df['Destination'] == destination) & (df['Train_ID'] == selected_train_id)]
        if route_info.empty:
            route_info = df[(df['Source'] == source) & (df['Destination'] == destination)]
        dist_val = route_info['Distance'].median() if not route_info.empty else df['Distance'].median()

        try:
            input_df = pd.DataFrame([[
                encoders['Source'].transform([source])[0],
                encoders['Destination'].transform([destination])[0],
                encoders['Train_ID'].transform([selected_train_id])[0],
                encoders['Weather'].transform([selected_weather])[0],
                encoders['Season'].transform([selected_season])[0],
                encoders['Festival'].transform([selected_festival])[0],
                dist_val
            ]], columns=FEATURE_COLS)
            predicted_delay = round(max(0.0, float(model.predict(input_df)[0])), 1)

            train_history = df[df['Train_ID'] == selected_train_id]
            cancel_prob, ontime_prob = 0.0, 0.0
            if not train_history.empty:
                cancelled_count = train_history[train_history['Cancelled'].astype(str).isin(['Yes', '1', 'True'])].shape[0]
                cancel_prob = round((cancelled_count / train_history.shape[0]) * 100, 1)
                ontime_count = train_history[train_history['Delay'] <= 10].shape[0]
                ontime_prob = round((ontime_count / train_history.shape[0]) * 100, 1)

            special_status = train_history['Special_Train'].mode()[0] if not train_history.empty else "Low"
            special_prob = 85 if str(special_status).lower() == 'high' else 50 if str(special_status).lower() == 'medium' else 15

            if predicted_delay <= 10:
                status, color = "On Time", "#2e7d32"
            elif predicted_delay <= 30:
                status, color = "Moderate Delay", "#ef6c00"
            else:
                status, color = "High Risk", "#c62828"

            alerts = []
            if predicted_delay > 45: alerts.append(f"🔴 **High Delay Alert:** Expected delay {predicted_delay} min.")
            if selected_weather in ['Storm', 'Heavy Rain', 'Fog']: alerts.append(f"🌩️ **Weather Warning:** {selected_weather} detected.")
            if cancel_prob > 10: alerts.append(f"⚠️ **Cancellation Risk:** {cancel_prob}% historical rate.")
            if special_prob > 70: alerts.append("ℹ️ **Special Train:** Likely on this route.")
            if not alerts: alerts.append("✅ **No active alerts.** Journey looks smooth.")

            st.markdown("### 🔔 Live Alerts")
            for alert in alerts:
                st.markdown(f"""<div class="live-alert"><span class="alert-icon">📢</span><div>{alert}</div></div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### 📊 Journey Metrics")
            k1, k2, k3 = st.columns(3)
            with k1: st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid {color}"><div class="kpi-label">Predicted Delay</div><div class="kpi-value" style="color: {color}">{predicted_delay} <small>min</small></div></div>""", unsafe_allow_html=True)
            with k2: st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid {color}"><div class="kpi-label">Status</div><div class="kpi-value" style="color: {color}">{status}</div></div>""", unsafe_allow_html=True)
            with k3:
                mae_text = f"±{model_mae} min" if model_mae is not None else "N/A"
                conf_text = f"{model_conf}%" if model_conf is not None else mae_text
                st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid #1565C0"><div class="kpi-label">Model R² ({mae_text})</div><div class="kpi-value" style="color: #1565C0">{conf_text}</div></div>""", unsafe_allow_html=True)

            k4, k5, k6 = st.columns(3)
            with k4:
                c_color = "#c62828" if cancel_prob > 10 else "#2e7d32"
                st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid {c_color}"><div class="kpi-label">Cancellation Risk</div><div class="kpi-value" style="color: {c_color}">{cancel_prob}%</div></div>""", unsafe_allow_html=True)
            with k5:
                s_color = "#6a1b9a" if special_prob > 50 else "#757575"
                st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid {s_color}"><div class="kpi-label">Special Train Prob.</div><div class="kpi-value" style="color: {s_color}">{special_prob}%</div></div>""", unsafe_allow_html=True)
            with k6: st.markdown(f"""<div class="kpi-card" style="border-left: 5px solid #455a64"><div class="kpi-label">Distance</div><div class="kpi-value" style="color: #455a64">{int(dist_val)} km</div></div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            tab_main, tab_trends = st.tabs(["📊 Overview & Risks", "📈 Trend Analysis"])

            common_layout = dict(
                height=320,
                paper_bgcolor='white',
                plot_bgcolor='white',
                font=dict(color='#000000', size=12),
                margin=dict(t=50, b=30, l=20, r=20)
            )

            with tab_main:
                g1, g2 = st.columns(2)
                with g1:
                    delay_prob = round(max(0.0, 100.0 - ontime_prob), 1)
                    fig_donut = go.Figure(data=[go.Pie(
                        labels=['Historical On-Time', 'Delayed'],
                        values=[ontime_prob, delay_prob],
                        hole=.6,
                        marker_colors=['#2e7d32', color],
                        textinfo='none'
                    )])
                    fig_donut.update_layout(
                        **common_layout,
                        title=dict(text="<b>Historical On-Time Probability</b>", font=dict(color='#000000', size=16)),
                        legend=dict(font=dict(color='#000000', size=12)),
                        annotations=[dict(text=f'{int(ontime_prob)}%', x=0.5, y=0.5, font_size=30, font_color='#000000', showarrow=False)]
                    )
                    st.plotly_chart(fig_donut, width='stretch')

                with g2:
                    train_reasons = train_history['Reason'].value_counts().reset_index()
                    train_reasons.columns = ['Reason', 'Count']
                    if train_reasons.empty:
                        train_reasons = df['Reason'].value_counts().reset_index()
                        train_reasons.columns = ['Reason', 'Count']
                    fig_pie = px.pie(train_reasons, values='Count', names='Reason', color_discrete_sequence=px.colors.qualitative.Pastel)
                    fig_pie.update_traces(textposition='inside', textinfo='percent+label', textfont_color='#000000')
                    fig_pie.update_layout(
                        **common_layout,
                        title=dict(text="<b>Delay Factors</b>", font=dict(color='#000000', size=16)),
                        showlegend=False
                    )
                    st.plotly_chart(fig_pie, width='stretch')

            with tab_trends:
                t1, t2 = st.columns(2)
                with t1:
                    weather_impact = df.groupby('Weather')['Delay'].mean().reset_index().sort_values(by='Delay')
                    weather_colors = ['#2e7d32' if v < 15 else '#ef6c00' if v < 30 else '#c62828' for v in weather_impact['Delay']]
                    fig_bar = go.Figure(go.Bar(
                        x=weather_impact['Weather'],
                        y=weather_impact['Delay'],
                        marker_color=weather_colors,
                        text=[f"{v:.0f}m" for v in weather_impact['Delay']],
                        textposition='auto',
                        textfont=dict(color='#000000')
                    ))
                    fig_bar.update_layout(
                        **common_layout,
                        title=dict(text="<b>Average Delay by Weather</b>", font=dict(color='#000000', size=16)),
                        xaxis=dict(tickfont=dict(color='#000000'), title_font=dict(color='#000000')),
                        yaxis=dict(tickfont=dict(color='#000000'), title_font=dict(color='#000000'), gridcolor='#e0e0e0')
                    )
                    st.plotly_chart(fig_bar, width='stretch')

                with t2:
                    season_impact = df.groupby('Season')['Delay'].mean().reset_index().sort_values(by='Delay')
                    fig_season = go.Figure(go.Bar(
                        x=season_impact['Season'],
                        y=season_impact['Delay'],
                        marker_color='#1565C0',
                        text=[f"{v:.0f}m" for v in season_impact['Delay']],
                        textposition='auto',
                        textfont=dict(color='#000000')
                    ))
                    fig_season.update_layout(
                        **common_layout,
                        title=dict(text="<b>Average Delay by Season</b>", font=dict(color='#000000', size=16)),
                        xaxis=dict(tickfont=dict(color='#000000'), title_font=dict(color='#000000')),
                        yaxis=dict(tickfont=dict(color='#000000'), title_font=dict(color='#000000'), gridcolor='#e0e0e0')
                    )
                    st.plotly_chart(fig_season, width='stretch')

        except Exception as e:
            st.error("Error in Calculation")
            st.code(str(e))
else:
    st.info("System Ready. Please configure trip details above.")