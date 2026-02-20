import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

def plot_graphs():
    df = pd.read_csv("data/quantum_materials.csv")

    super_model = joblib.load("models/superconductor_model.pkl")
    stability_model = joblib.load("models/stability_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    os.makedirs("plots", exist_ok=True)

    # Superconductor distribution
    plt.figure(figsize=(7, 5))
    plt.hist(df["is_superconductor"], bins=2)
    plt.title("Superconductor Candidate Distribution")
    plt.xlabel("Is Superconductor (0/1)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("plots/superconductors_distribution.png", dpi=300)
    plt.close()

    # Stability distribution
    plt.figure(figsize=(7, 5))
    plt.hist(df["stability_score"], bins=20)
    plt.title("Thermal Stability Score Distribution")
    plt.xlabel("Stability Score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("plots/stability_distribution.png", dpi=300)
    plt.close()

    # Feature importance (Superconductor)
    importances_class = super_model.feature_importances_
    plt.figure(figsize=(10, 6))
    plt.bar(feature_columns, importances_class)
    plt.xticks(rotation=90)
    plt.title("Feature Importance - Superconductor Prediction")
    plt.tight_layout()
    plt.savefig("plots/feature_importance_superconductor.png", dpi=300)
    plt.close()

    # Feature importance (Stability)
    importances_reg = stability_model.feature_importances_
    plt.figure(figsize=(10, 6))
    plt.bar(feature_columns, importances_reg)
    plt.xticks(rotation=90)
    plt.title("Feature Importance - Stability Prediction")
    plt.tight_layout()
    plt.savefig("plots/feature_importance_stability.png", dpi=300)
    plt.close()

    print("✅ Plots generated successfully in plots/ folder")

if __name__ == "__main__":
    plot_graphs()
