import os
import json

def generate_report():
    metrics_path = "reports/metrics.json"
    report_path = "reports/quantum_material_report.txt"

    if not os.path.exists(metrics_path):
        raise FileNotFoundError("❌ metrics.json not found. Run train_model.py first.")

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    os.makedirs("reports", exist_ok=True)

    with open(report_path, "w") as f:
        f.write("AI Quantum Material Discovery System Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Superconductor Prediction Accuracy: {metrics['superconductor_accuracy']:.4f}\n")
        f.write(f"Stability Prediction MAE: {metrics['stability_mae']:.4f}\n")
        f.write(f"Stability Prediction R2 Score: {metrics['stability_r2']:.4f}\n")
        f.write("\n" + "=" * 60 + "\n")
        f.write("Generated using AI Quantum Material Discovery System\n")

    print(f"✅ Report generated: {report_path}")

if __name__ == "__main__":
    generate_report()
