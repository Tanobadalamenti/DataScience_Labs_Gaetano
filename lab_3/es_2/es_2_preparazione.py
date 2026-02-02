import pandas as pd
import os
from sklearn.datasets import fetch_openml

#Creiamo il path per salvare i dati
script_dir = os.path.dirname(os.path.abspath(__file__)) #Prende il nome della cartella in cui si trova il file
data_dir = os.path.join(script_dir, 'data') #crea un path con alla fine data
os.makedirs(data_dir, exist_ok=True) # crea cartella con il path precedente
path_X = os.path.join(data_dir, "mnist_X.pkl")
path_y = os.path.join(data_dir, "mnist_y.pkl")

print(f"Eseguo da: {os.getcwd()}")
print(f"Salvo i dati in: {data_dir}")

print('Inizio salvataggio...')
X, y = fetch_openml('mnist_784', version=1, return_X_y=True) #sono già dataframe pandas
y.name = 'number'

#Salvataggio
X.to_pickle(path_X)
y.to_pickle(path_y)
print('File Savati correttamente.')