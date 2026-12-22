import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def train_and_save_model():
    print("🚀 STARTING MASTER TRAINING SYSTEM...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'railway_data.csv')
    zip_path = os.path.join(current_dir, 'railway_data.csv.zip')

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    elif os.path.exists(zip_path):
        df = pd.read_csv(zip_path)
    else:
        print(f"❌ ERROR: Dataset not found in {current_dir}")
        return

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

    required_cols = ['Source', 'Destination', 'Train_ID', 'Delay', 'Distance', 'Festival', 'Weather', 'Season']
    df = df.dropna(subset=required_cols).copy()

    for col in ['Source', 'Destination', 'Train_ID', 'Weather', 'Season', 'Festival']:
        df[col] = df[col].astype(str).str.strip()

    encoders = {}
    for col in ['Source', 'Destination', 'Train_ID', 'Weather', 'Season', 'Festival']:
        le = LabelEncoder()
        df[f'{col}_Encoded'] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = ['Source_Encoded', 'Destination_Encoded', 'Train_ID_Encoded',
                    'Weather_Encoded', 'Season_Encoded', 'Festival_Encoded', 'Distance']
    X = df[feature_cols]
    y = df['Delay']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42)
    }

    best_model, best_mae, best_r2, best_name = None, float('inf'), 0.0, ""
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = np.clip(model.predict(X_test), 0, None)
        mae = mean_absolute_error(y_test, predictions)
        r2 = max(0.0, r2_score(y_test, predictions))
        print(f"   -> {name}: MAE = {round(mae, 2)} min | R² = {round(r2 * 100, 1)}%")
        if mae < best_mae:
            best_mae, best_r2, best_model, best_name = mae, r2, model, name

    print(f"\n🏆 WINNER: {best_name} (MAE: {round(best_mae, 2)} min, R²: {round(best_r2 * 100, 1)}%)")

    all_stations = sorted(list(set(df['Source'].unique()).union(set(df['Destination'].unique()))))
    artifacts = {
        'model': best_model,
        'model_name': best_name,
        'mae': round(best_mae, 2),
        'confidence': round(best_r2 * 100, 1),
        'encoders': encoders,
        'valid_stations': all_stations
    }

    save_path = os.path.join(current_dir, 'railway_brain.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(artifacts, f)
    print(f"✅ Saved to: {save_path}")

if __name__ == "__main__":
    train_and_save_model()