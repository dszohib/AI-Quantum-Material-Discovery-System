import os
import random
import numpy as np
import pandas as pd

DATA_PATH = "data/quantum_materials.csv"

ELEMENTS = ["Li", "Na", "K", "Mg", "Ca", "Al", "Si", "Fe", "Ni", "Cu", "Zn", "Ag", "Au", "Ti", "V", "Cr"]

def random_material_formula():
    e1 = random.choice(ELEMENTS)
    e2 = random.choice(ELEMENTS)
    e3 = random.choice(ELEMENTS)

    return f"{e1}{random.randint(1,3)}{e2}{random.randint(1,3)}{e3}{random.randint(1,3)}"

def generate_quantum_material_dataset(n_samples=5000):
    random.seed(42)
    np.random.seed(42)

    rows = []

    for _ in range(n_samples):
        formula = random_material_formula()

        atomic_mass_avg = np.random.normal(60, 20)
        electronegativity_avg = np.random.normal(1.8, 0.4)
        density = np.random.normal(7, 2)
        band_gap = np.random.normal(1.5, 1.0)
        lattice_constant = np.random.normal(4.0, 0.8)
        electron_mobility = np.random.normal(1500, 500)
        phonon_frequency = np.random.normal(8, 3)

        atomic_mass_avg = float(np.clip(atomic_mass_avg, 5, 200))
        electronegativity_avg = float(np.clip(electronegativity_avg, 0.5, 4.0))
        density = float(np.clip(density, 0.5, 20))
        band_gap = float(np.clip(band_gap, 0.0, 8.0))
        lattice_constant = float(np.clip(lattice_constant, 2.0, 10.0))
        electron_mobility = float(np.clip(electron_mobility, 100, 5000))
        phonon_frequency = float(np.clip(phonon_frequency, 1, 20))

        superconduct_score = (
            (electron_mobility * 0.002) +
            (phonon_frequency * 1.5) -
            (band_gap * 2.0) -
            (atomic_mass_avg * 0.01) +
            np.random.normal(0, 2)
        )

        if superconduct_score > 12:
            is_superconductor = 1
        else:
            is_superconductor = 0

        stability_score = (
            (density * 5) +
            (lattice_constant * 3) +
            (electronegativity_avg * 10) -
            (band_gap * 2) +
            np.random.normal(0, 5)
        )

        stability_score = float(np.clip(stability_score, 0, 100))

        rows.append({
            "formula": formula,
            "atomic_mass_avg": atomic_mass_avg,
            "electronegativity_avg": electronegativity_avg,
            "density": density,
            "band_gap": band_gap,
            "lattice_constant": lattice_constant,
            "electron_mobility": electron_mobility,
            "phonon_frequency": phonon_frequency,
            "is_superconductor": is_superconductor,
            "stability_score": stability_score
        })

    df = pd.DataFrame(rows)

    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"✅ Dataset generated: {DATA_PATH}")
    print(df.head())

if __name__ == "__main__":
    generate_quantum_material_dataset()
