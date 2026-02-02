print("Caricamento Librerie...")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm

import pandas as pd
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import scipy.io #per caricare il Dataset
import os
import joblib #per salvare in un file il modello trainato
from PIL import Image #per leggere la foto e comprimerlas

plt.rcParams['figure.figsize'] = [10, 11] #dim standard figure

#Creiamo i path per salvare i dati
#Cartelle
script_dir = os.path.dirname(os.path.abspath(__file__)) #Prende il nome della cartella in cui si trova il file
data_dir = os.path.join(script_dir, "data") #crea un path con alla fine data
img_dir = os.path.join(script_dir, "img")
os.makedirs(data_dir, exist_ok=True) # crea cartella con il path precedente
os.makedirs(img_dir, exist_ok=True) # crea cartella con il path precedente

#File
path_pca = os.path.join(data_dir, "pca.pkl")

#Caricamento file
print("Caricamento File...")
mat_contents = scipy.io.loadmat(os.path.join(data_dir,'allFaces.mat'))

# --- INIZIO ESERCIZIO ---

##PUNTO B
faces = mat_contents['faces']
m = mat_contents['m'].item()
n = mat_contents['n'].item()
nfaces = np.ndarray.flatten(mat_contents['nfaces']).astype(int)

##PUNTO C
#Prendiamo le prime 36 persone
trainingFaces = faces[:,:np.sum(nfaces[:36])]

X_train = trainingFaces.T

#Modello PCA
#Visto che il training è molto lungo, lo eseguiamo una volta sola e lo carichiamo ogni volta

if os.path.exists(path_pca):
    print(f"Caricamento modello PCA...\n")
    pca = joblib.load(path_pca)

else:
    pca = PCA(random_state=42)

    print("Addestramento PCA...")
    pca.fit(X_train)
    print("Addestramento completato.\n")

    #Salvataggio modello
    joblib.dump(pca, path_pca)
    print(f"Modello salvato in '{path_pca}'.")

mean_face = pca.mean_.reshape(m, n).T #sklearn salva cosi la faccia media
eigenfaces = pca.components_ #lista con tutte le autofacce

#Grafichiamo la faccia media e le prime 8 autofacce
fig, axes = plt.subplots(3, 3, figsize=(10,11), constrained_layout=True)
fig.suptitle("Faccia media e prime 8 Autofacce", fontsize=14)

#Faccia media
axes[0, 0].imshow(mean_face, cmap='gray')
axes[0, 0].set_title("Faccia Media")
axes[0, 0].axis('off')

#Autofacce
for i in range(8):
    ax = axes.ravel()[i+1]

    eigenface_img = eigenfaces[i].reshape(m, n).T
    ax.imshow(eigenface_img, cmap='gray')
    ax.set_title(f"Autofaccia n.{i+1}")
    ax.axis('off')

#Salvataggio
path_first_eigenfaces = os.path.join(img_dir, "first_eigenfaces.png")
fig.savefig(path_first_eigenfaces, dpi=300, bbox_inches='tight')
print(f"Figura eigenfaces salvata in {path_first_eigenfaces}")
    
##PUNTO E

# -- Ricicliamo il codice vecchio per l'energia cum (non mettere in relazione) --
n_components = [1, 2, 5, 7, 10, 50, 100, 150, 170, 200, 300, 500] #Scegliamo il numero di componenti con cui lavorare

#Per valutare il numero di componenti da scegliere plottiamo il grafico dell'energia cumulativa
X_train_centered = X_train - X_train.mean(axis=0) #i dati vanno scalati
S = np.linalg.svd(X_train_centered, compute_uv=False)
variance = S**2
cum_variance = np.cumsum(variance) / np.sum(variance)
plt.figure(figsize=(10,6), constrained_layout=True)
plt.plot(cum_variance,'-',color='k', label='Varianza spiegata cumulativa')

#Ciclo per aggiungere le linee di ogni k
# Usiamo una colormap per avere colori diversi per ogni linea
colors = cm.jet(np.linspace(0, 1, len(n_components)))

for k, color in zip(n_components, colors):

    valore_varianza = cum_variance[k - 1] #lista parte da 0
    
    label_text = f"k={k}: $E_k$={valore_varianza:.2%}"
    # Linea Verticale
    plt.axvline(x=k, color=color, linestyle='--', alpha=0.8, label=label_text)
    #Linea orizzontale
    #plt.axhline(y=valore_varianza, color=color, linestyle='--', alpha=0.8, label=label_text)
    

#Assi e Legenda
plt.gca().xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
plt.gca().yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
plt.grid(True, which='major', linestyle='--', alpha=0.8, color='gray')
plt.grid(True, which='minor', linestyle=':', alpha=0.6, color='gray')
plt.xlabel("$k$")
plt.ylabel(r"$E_k$")
plt.title("Varianza spiegata cumulativa")
plt.legend()

#Salvataggio
path_img_cumenergy = os.path.join(img_dir, "cumenergy.png")
plt.savefig(path_img_cumenergy, dpi=300, bbox_inches='tight')
print(f"Figura var spiegata salvata in '{path_img_cumenergy}'.")

# -- Fine Parte Riciclata --

##PUNTO D

# testFace_score = pca.transform(testFace_array)
# testFace_img = pca.inverse_transform(testFace_score).reshape(m, n).T

#Carichiamo la foto
#nome_foto = input("Inserire nome immagine (solo jpg)\t")
nome_foto = "riccardo"
path_img = os.path.join(img_dir, nome_foto + ".jpg")

#Trasformiamola in grigi, comprimiamola e trasformiamola in un array numpy 1-D
img_original = Image.open(path_img)
img_original = img_original.convert('L').resize((m, n))
img_original = np.array(img_original)
img_array = img_original.flatten().reshape(1, -1) #img_original ci serve


def ricostruisci_immagine(nome_foto):


    if nome_foto == "testFace":
        #Immagine test dal dataset
        img_array = faces[:,np.sum(nfaces[:36]) + 10].reshape(1, -1)   #Prendo una foto di una persona non inclusa nel train
        img_original = img_array.reshape(m, n).T
    
    else:
        #Carichiamo la foto
        path_img = os.path.join(img_dir, nome_foto + ".jpg")
        img_original = Image.open(path_img)

        #Trasformiamola in grigi, comprimiamola e trasformiamola in un array numpy 1-D
        img_original = img_original.convert('L').resize((m, n))
        img_original = np.array(img_original)
        img_array = img_original.flatten().reshape(1, -1) #img_original ci serve

    #I coefficienti di espansione lineare sono quelli che ci da la pca allenata quando
    #le diamo in pasto un vettore di test
    scores = pca.transform(img_array)

    #Scegliamo i k valori
    k_values = [1, 2, 5, 10, 50, 100, 500, 1000]

    fig, axes = plt.subplots(3, 3, figsize=(10,11), constrained_layout=True)
    fig.suptitle(f"{nome_foto.capitalize()}: Originale vs Ricostruito con $k$ componenti", fontsize=14)

    #Foto originale
    axes[0, 0].imshow(img_original, cmap='gray')
    axes[0, 0].set_title("Originale")
    axes[0, 0].axis('off')

    #Foto Ricreata
    for i, k in enumerate(k_values):
        ax = axes.ravel()[i+1]

        #Dobbiamo azzerare le componenti da k in poi
        scores_k = scores.copy()
        scores_k[:, k:] = 0
        
        reconstructed_array = pca.inverse_transform(scores_k)
        reconstructed_img = reconstructed_array.reshape(m, n).T
        
        ax.imshow(reconstructed_img, cmap='gray')
        ax.set_title(f"Ricostruita (k={k})")
        ax.axis('off')

    #Salvataggio
    path_reconstructed_img = os.path.join(img_dir, nome_foto + "_reconstructed.jpg")
    fig.savefig(path_reconstructed_img, dpi=300, bbox_inches='tight')
    print(f"Foto {nome_foto.capitalize()} ricostruita salvata in {path_reconstructed_img}")


ricostruisci_immagine("testFace")
ricostruisci_immagine("riccardo")
ricostruisci_immagine("alice")
ricostruisci_immagine("pianta")
ricostruisci_immagine("charlie")
