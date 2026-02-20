import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

DATA_PATH = "data/quantum_materials.csv"

def train_models():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ Dataset not found. Run generate_dataset.py first.")

    df = pd.read_csv(DATA_PATH)

    feature_columns = [
        "atomic_mass_avg",
        "electronegativity_avg",
        "density",
        "band_gap",
        "lattice_constant",
        "electron_mobility",
        "phonon_frequency"
    ]

    X = df[feature_columns]
    y_class = df["is_superconductor"]
    y_reg = df["stability_score"]

    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    superconductor_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=42
    )

    stability_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        random_state=42
    )

    superconductor_model.fit(X_train_scaled, y_class_train)
    stability_model.fit(X_train_scaled, y_reg_train)

    y_class_pred = superconductor_model.predict(X_test_scaled)
    y_reg_pred = stability_model.predict(X_test_scaled)

    acc = accuracy_score(y_class_test, y_class_pred)
    mae = mean_absolute_error(y_reg_test, y_reg_pred)
    r2 = r2_score(y_reg_test, y_reg_pred)

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(superconductor_model, "models/superconductor_model.pkl")
    joblib.dump(stability_model, "models/stability_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_columns, "models/feature_columns.pkl")

    metrics = {
        "superconductor_accuracy": acc,
        "stability_mae": mae,
        "stability_r2": r2
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("✅ Models trained successfully!")
    print(f"📌 Superconductor Accuracy: {acc:.4f}")
    print(f"📌 Stability MAE: {mae:.4f}")
    print(f"📌 Stability R2: {r2:.4f}")

if __name__ == "__main__":
    train_models()
