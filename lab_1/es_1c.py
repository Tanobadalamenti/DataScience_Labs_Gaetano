import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms
from ase.io import write, read
from pathlib import Path
import pandas as pd

DataSet = read("lab_1/dataset.xyz",index=':')  #leggo tutte le molecole dal file xyz
masses = [atom.get_masses() for atom in DataSet] #lista delle masse di ogni molecola
positions = [atom.get_positions() for atom in DataSet] #lista delle posizioni di ogni molecola

def center_of_mass(positions, masses):

    masses = np.asarray(masses, dtype=float)
    positions = np.asarray(positions, dtype=float)

    M = masses.sum()
    com = (positions * masses[:, None]).sum(axis=0) / M

    return com

centers = np.array([center_of_mass(pos, mass) for pos, mass in zip(positions, masses)])

def inertia_tensor(positions, masses):

    masses = np.asarray(masses, dtype=float)
    positions = np.asarray(positions, dtype=float)

    com = center_of_mass(positions, masses)
    pos_rel = positions - com
    x, y, z = pos_rel[:, 0], pos_rel[:, 1], pos_rel[:, 2]
    I = np.zeros((3, 3), dtype=float)

    I[0, 0] = np.sum(masses * (y**2 + z**2))
    I[1, 1] = np.sum(masses * (x**2 + z**2))
    I[2, 2] = np.sum(masses * (x**2 + y**2))
    I[0, 1] = I[1, 0] = -np.sum(masses * x * y)
    I[0, 2] = I[2, 0] = -np.sum(masses * x * z)
    I[1, 2] = I[2, 1] = -np.sum(masses * y * z)

    return I

def inertia_eigenvalues(positions, masses):

    masses = np.asarray(masses, dtype=float)
    positions = np.asarray(positions, dtype=float)

    I = inertia_tensor(positions, masses)
    eigenvalues = np.linalg.eigvals(I)
    return np.sort(eigenvalues) # ordinati in modo crescente, in modo da avere Ia <= Ib <= Ic

# calcolo dei tensori di inerzia per tutte le molecole
tensors = np.array([inertia_eigenvalues(pos, mass) for pos, mass in zip(positions, masses)])

def classifing_molecules(I, tol=1e-2):

    Ia, Ib, Ic = I  #unpackaging di python

    if np.isclose(Ia, Ib, atol=tol) and np.isclose(Ib, Ic, atol=tol):
        return "sferica"
    
    elif np.isclose(Ia, Ib, atol=tol) and Ib < Ic:
        return "oblata"
    
    elif np.isclose(Ib, Ic, atol=tol) and Ia < Ib:
        return "prolatta"
    
    else:
        return "asimmetrica"

# classificazione delle molecole
classes = np.array([classifing_molecules(I) for I in tensors])

# metodo che conta quante molecole di ogni tipo sono presenti
unique, counts = np.unique(classes, return_counts=True)
for u, c in zip(unique, counts):
    print(f"{u}: {c}")

# salva i tensori (shape: (n_frames, 3)) in formato testo leggibile
out_dir = Path(__file__).resolve().parent

# 1) testo semplice (tre colonne numeriche)
np.savetxt(out_dir / "tensors.txt", tensors, header="Ia Ib Ic", fmt="%.6e")

print (tensors)