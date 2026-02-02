import numpy as np
import pandas as pd
import os

#Per usare Materials project
from mp_api.client import MPRester

api_key = "eJ2u2GqS3E4fePEZRteeDHtWbwCJ9Qyl"
mpr = MPRester(api_key)

#Creiamo il dataset

fields = [
    "material_id",
    "formula_pretty",
    "formation_energy_per_atom",
    "energy_above_hull",
    "density",
    "volume",
    "nsites",
    "symmetry",
    "efermi",
    "total_magnetization",
    "total_magnetization_normalized_vol",
    "num_magnetic_sites",
    "band_gap"
]

docs = mpr.materials.summary.search(
    num_elements = 2,
    fields = fields,
    chunk_size = 1000,
    num_chunks=1
)

#symmetry.number nei fields dava problemi, questo è il modo per risolvere
symmetry_number = []
for entry in docs:
    if entry.symmetry:
        symmetry_number.append(entry.symmetry.number)
    else:
        # Altrimenti, metti NaN per mantenere la stessa lunghezza
        symmetry_number.append(np.nan)

data = [r.model_dump() for r in docs]
df = pd.DataFrame(data)
print("Dataframe creato.")

df["symmetry"] = symmetry_number
print("Colonna 'symmetry' aggiornata.")

#Salvataggio
save_path = os.path.join(r"C:\Users\gaeva\OneDrive\Desktop\Uni\III anno\Data Science\Python\lab_3\es_1", "materials_data.pkl")
df.to_pickle(save_path)
print("Salvato pickle:", save_path)