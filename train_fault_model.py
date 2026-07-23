"""
train_fault_model.py
Trains a fault detection model on the simulated appliance sensor data.
Adds rolling-window features (so the model can see trends, not just single readings),
trains a Random Forest classifier, evaluates it, and saves the trained model to disk.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# 1. Load the data we generated earlier
df = pd.read_csv("appliance_sensor_data.csv", parse_dates=["timestamp"])

# 2. Feature engineering: add rolling averages per appliance
#    Why: a single reading (e.g. one high temperature) could just be noise.
#    A rising TREND over the last few hours is a much stronger fault signal.
feature_rows = []

for appliance, group in df.groupby("appliance"):
    group = group.sort_values("timestamp").copy()

    # Rolling mean over the last 6 hours for each sensor value
    group["power_roll_mean"] = group["power_watts"].rolling(window=6, min_periods=1).mean()
    group["vibration_roll_mean"] = group["vibration_mm_s"].rolling(window=6, min_periods=1).mean()
    group["temp_roll_mean"] = group["temperature_c"].rolling(window=6, min_periods=1).mean()

    # Rate of change over the last 6 hours (is it trending up?)
    group["power_trend"] = group["power_watts"] - group["power_watts"].shift(6)
    group["vibration_trend"] = group["vibration_mm_s"] - group["vibration_mm_s"].shift(6)
    group["temp_trend"] = group["temperature_c"] - group["temperature_c"].shift(6)

    feature_rows.append(group)

df_features = pd.concat(feature_rows, ignore_index=True)

# Fill the NaNs created by shift() at the start of each appliance's data with 0 (no trend yet)
df_features = df_features.fillna(0)

# 3. Define which columns the model will learn from (X) and what it's predicting (y)
feature_columns = [
    "power_watts", "vibration_mm_s", "temperature_c", "runtime_minutes",
    "power_roll_mean", "vibration_roll_mean", "temp_roll_mean",
    "power_trend", "vibration_trend", "temp_trend"
]

X = df_features[feature_columns]
y = df_features["is_fault"]

# 4. Split into training data (model learns from this) and test data (we check accuracy on this)
#    stratify=y keeps the same fault/no-fault ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train the Random Forest model
#    class_weight="balanced" matters here: faults are rare (~5% of data), without this
#    the model could just predict "no fault" every time and still look accurate.
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

# 6. Evaluate performance on the test set (data the model has never seen)
y_pred = model.predict(X_test)

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Normal", "Fault"]))

print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

# 7. Feature importance: which sensor signals matter most to the model
importances = pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=False)
print("\n=== Feature Importance ===")
print(importances)

# 8. Save the trained model so the dashboard can load it later without retraining
joblib.dump(model, "fault_detection_model.pkl")
print("\nModel saved to fault_detection_model.pkl")