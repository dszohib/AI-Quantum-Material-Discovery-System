import joblib
import pandas as pd

def predict_material():
    superconductor_model = joblib.load("models/superconductor_model.pkl")
    stability_model = joblib.load("models/stability_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    print("\n⚛️ Quantum Material Prediction System\n")

    atomic_mass_avg = float(input("Atomic Mass Avg: "))
    electronegativity_avg = float(input("Electronegativity Avg: "))
    density = float(input("Density: "))
    band_gap = float(input("Band Gap: "))
    lattice_constant = float(input("Lattice Constant: "))
    electron_mobility = float(input("Electron Mobility: "))
    phonon_frequency = float(input("Phonon Frequency: "))

    X = pd.DataFrame([{
        "atomic_mass_avg": atomic_mass_avg,
        "electronegativity_avg": electronegativity_avg,
        "density": density,
        "band_gap": band_gap,
        "lattice_constant": lattice_constant,
        "electron_mobility": electron_mobility,
        "phonon_frequency": phonon_frequency
    }])

    X = X[feature_columns]
    X_scaled = scaler.transform(X)

    super_pred = superconductor_model.predict(X_scaled)[0]
    super_prob = superconductor_model.predict_proba(X_scaled)[0][1] * 100

    stability_pred = stability_model.predict(X_scaled)[0]

    print("\n===================================")
    print("⚛️ QUANTUM MATERIAL ANALYSIS REPORT")
    print("===================================")
    print(f"Superconductor Candidate: {'YES' if super_pred == 1 else 'NO'}")
    print(f"Superconductor Probability: {super_prob:.2f}%")
    print("-----------------------------------")
    print(f"Thermal Stability Score: {stability_pred:.2f}/100")
    print("===================================\n")

if __name__ == "__main__":
    predict_material()
