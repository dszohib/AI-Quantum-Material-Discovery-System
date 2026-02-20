import os
from generate_dataset import generate_quantum_material_dataset
from train_model import train_models
from generate_report import generate_report
from plot_graphs import plot_graphs

def run_pipeline():
    print("\n🚀 Running Quantum Material Discovery Pipeline...\n")

    if not os.path.exists("data/quantum_materials.csv"):
        generate_quantum_material_dataset()

    train_models()
    generate_report()
    plot_graphs()

    print("\n✅ Pipeline Completed Successfully!\n")

if __name__ == "__main__":
    run_pipeline()
