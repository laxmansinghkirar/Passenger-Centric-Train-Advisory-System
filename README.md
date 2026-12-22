# 🚆 Passenger-Centric Train Advisory System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://railway-advisory-system-j4jbvdvgdyzyzatgkm2pt2.streamlit.app/)

An interactive, machine-learning-powered web application designed to help Indian Railways passengers predict train delays, assess cancellation risks, and explore weather and seasonal delay trends before they travel.

---

## 🌐 Live Demo
**Live App:** [https://railway-advisory-system-j4jbvdvgdyzyzatgkm2pt2.streamlit.app/](https://railway-advisory-system-j4jbvdvgdyzyzatgkm2pt2.streamlit.app/)

---

## 📸 Dashboard Preview

### Trip Configuration & Input Panel
![Dashboard Page 1](dashboard_screenshots/page1.png)

### Live Alerts & Journey Metrics (KPIs)
![Dashboard Page 2](dashboard_screenshots/page2.png)

### Overview & Risk Analysis Charts
![Dashboard Page 3](dashboard_screenshots/page3.png)

### Weather & Seasonal Trend Analysis
![Dashboard Page 4](dashboard_screenshots/page4.png)

---

## ✨ Key Features
- **Delay Prediction (ML):** Uses a `RandomForestRegressor` trained on route, train, weather, season, festival rush, and distance features to predict expected delays in minutes.
- **Dynamic Model Evaluation:** Displays the model's real **R² Score** and **Mean Absolute Error (MAE)** calculated directly from the dataset.
- **Risk & Cancellation Insights:** Estimates historical **Cancellation Risk**, **On-Time Probability** (≤ 10 min delay), and **Special Train Probability**.
- **Live Alerts Panel:** Automatically highlights high-delay warnings (> 45 min), severe weather alerts (Storm, Heavy Rain, Fog), and elevated cancellation risks.
- **Interactive Analytics (Plotly):**
  - Historical On-Time Probability donut chart
  - Delay Factors breakdown pie chart
  - Average Delay by Weather bar chart
  - Average Delay by Season bar chart
- **Input Validation:** Gracefully handles past dates, identical source/destination stations, and out-of-database routes.

---

## ⚙️ How It Works
1. **Input:** Users select their source station, destination station, train number/name, travel date, weather, season, and festival/rush status.
2. **Preprocessing:** Categorical features are encoded using `LabelEncoder`, and the route distance is looked up from historical records.
3. **Prediction:** A cached, lightweight `RandomForestRegressor` (`n_estimators=30`, `max_depth=12`) predicts the expected delay in minutes using `@st.cache_resource` for fast, low-memory cloud execution.
4. **Visualization:** The dashboard computes historical probabilities and renders real-time alerts, KPI cards, and interactive Plotly charts.

---

## 🛠️ Tech Stack
- **Frontend / Deployment:** Streamlit & Streamlit Cloud
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `LabelEncoder`)
- **Visualization:** Plotly Express & Plotly Graph Objects

---

## 📂 Project Structure
- `app.py` — Main Streamlit dashboard & prediction interface
- `train_model.py` — Offline model training & evaluation script
- `railway_data.csv.zip` — Compressed synthetic railway dataset
- `requirements.txt` — Python dependencies
- `logo.png` — Project logo
- `dashboard_screenshots/` — Live dashboard preview images (`page1.png`–`page4.png`)
- `README.md` — Project documentation

*(Note: The pre-trained `railway_brain.pkl` model file is excluded from GitHub due to the 100 MB file limit. On Streamlit Cloud, `app.py` trains and caches a lightweight model directly from `railway_data.csv.zip`.)*

---

## 🚀 Run Locally
    git clone https://github.com/laxmansinghkirar/Railway-Advisory-System.git
    cd Railway-Advisory-System
    pip install -r requirements.txt
    streamlit run app.py

---

## ⚠️ Note on Dataset
This prototype uses a **synthetic railway dataset** (`railway_data.csv.zip`) created for academic demonstration and 5th-semester mini-project evaluation. Predictions and historical probabilities reflect patterns within this dataset rather than live Indian Railways operational feeds.

---

## 👨‍💻 Author
**Laxman Singh Kirar**  
B.Tech Computer Science & Engineering  
Shri Mata Vaishno Devi University (SMVDU), Katra  
GitHub: [@laxmansinghkirar](https://github.com/laxmansinghkirar)
