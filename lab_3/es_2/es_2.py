print("Caricamento Librerie...")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm

import pandas as pd
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split

import os #per caricare il dataset
import joblib #per salvare in un file il modello trainato

#Creiamo i path per salvare i dati
#Cartelle
script_dir = os.path.dirname(os.path.abspath(__file__)) #Prende il nome della cartella in cui si trova il file
data_dir = os.path.join(script_dir, "data") #crea un path con alla fine data
img_dir = os.path.join(script_dir, "img")
os.makedirs(data_dir, exist_ok=True) # crea cartella con il path precedente
os.makedirs(img_dir, exist_ok=True) # crea cartella con il path precedente

#File
path_X = os.path.join(data_dir, "mnist_X.pkl")
path_y = os.path.join(data_dir, "mnist_y.pkl")
path_df = os.path.join(data_dir, "mnist_df.csv")
path_model = os.path.join(data_dir, "mnist_logistic_reg.pkl")
path_img_weights = os.path.join(img_dir, "pesi_vis.png")
path_img_confmatrix = os.path.join(img_dir, "confusion_matrix.png")
path_img_cumenergy = os.path.join(img_dir, "cum_energy.png")


#Carichiamo i dati
print("Caricamento Dataset...")
X = pd.read_pickle(path_X)
y = pd.read_pickle(path_y)

##INIZIO ESERCIZIO

##PUNTO A

#creiamo unico DataFrame per esplorazione dati
df=pd.concat([X, y], axis=1)

##PUNTO B
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, train_size=50000, stratify=y, random_state=42) # type: ignore

##PUNTO C e D 
#Visto che il training è molto lungo, lo eseguiamo una volta sola e lo carichiamo ogni volta

if os.path.exists(path_model):
    print(f"Caricamento modello...\n")
    clf = joblib.load(path_model)

else:
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('log_reg', LogisticRegression(
            solver='sag',
            max_iter=1000,
            tol=0.001,
            n_jobs=-1,
            random_state=42
        ))
    ])

    print("Inizio addestramento...")
    clf.fit(X_train, y_train)
    print("Addestramento completato.\n")

    #Salvataggio modello
    joblib.dump(clf, path_model)
    print(f"Modello salvato in '{path_model}'.")

##PUNTO E

y_pred = clf.predict(X_test)

#Print Metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Score: {accuracy:.4f}")

#Salvataggio come csv
report_dict = classification_report(y_test, y_pred, output_dict=True) #output_dict lo crea come dizionario
df_report = pd.DataFrame(report_dict).transpose()
path_report_csv = os.path.join(data_dir, "classification_report.csv")
df_report.to_csv(path_report_csv)
print(f"Report salvato in CSV: {path_report_csv}")
print(classification_report(y_test, y_pred))

#Calcoliamo la sparsità
weights = clf.named_steps['log_reg'].coef_.copy() #lo "estraggo" dalla Pipeline e ne faccio una copia

tol = 1e-4
sparsity = np.mean(weights == 0)
sparsity_tol = np.mean(np.isclose(weights, 0, atol=tol))
print(f"Sparsity:   {sparsity:.2%}")
print(f"Sparsity (with tolerance):   {sparsity_tol:.2%}")


##PUNTO F

#visualizzazione pesi
scale = np.abs(weights).max()
fig, axes = plt.subplots(2, 5, figsize=(12, 5), constrained_layout=True)

fig.suptitle(f"Visualizzazione dei pesi come intensità di pixel    |   Sparsity = {sparsity:.2%}")

for i, ax in enumerate(axes.flatten()):

    weights_img = weights[i].reshape(28, 28)
    im = ax.imshow(weights_img, cmap='seismic', vmin=-scale, vmax=scale)

    ax.set_title(f"Cifra {i}")
    ax.axis("off")

fig.colorbar(im, ax=axes.ravel().tolist(), orientation='vertical', shrink=0.9, label='Valore del Peso')

#Salvataggio
fig.savefig(path_img_weights, dpi=300, bbox_inches='tight')
print(f"Figura Pesi Salvata in '{path_img_weights}'.")

#matrice di confusione
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5), constrained_layout=True)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Matrice di Confusione')

#Salvataggio
plt.savefig(path_img_confmatrix, dpi=300, bbox_inches='tight')
print(f"Figura Salvata in '{path_img_confmatrix}'.")


##PUNTO G

n_components = [10, 50, 100, 150, 170, 200, 300, 500] #Scegliamo il numero di componenti con cui lavorare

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
plt.savefig(path_img_cumenergy, dpi=300, bbox_inches='tight')
print(f"Figura var spiegata salvata in '{path_img_cumenergy}'.")


#--- Creazione Immagini Ricostruite ---
#Selezioniamo da X_test 5 immagini "sample" che confrontiamo con la ricostruzione PCA
indices = np.random.choice(len(X_test), 5, replace=False)
X_sample = X_test.iloc[indices]
y_sample = y_test.iloc[indices]

# Visualizzazione
comps_to_show = n_components[:4]
rows = len(comps_to_show) + 1 #perché la prima riga è original

fig, axes = plt.subplots(rows, 5, figsize=(10, 8), constrained_layout=True)
fig.suptitle(f"Originale vs Ricostruzione", fontsize=12)

# Prima riga: Originali
for i in range(5):
    ax_orig = axes[0, i]
    img_orig = X_sample.iloc[i].values.reshape(28, 28)
    ax_orig.imshow(img_orig, cmap='gray')
    ax_orig.set_title(f"Originale: {y_sample.iloc[i]}")
    ax_orig.axis('off')
    
# Riga n: Ricostruite con n componenti
for j, n in enumerate(comps_to_show):

    #Creiamo PCA e addestriamola
    pca = PCA(n_components=n, random_state=42)
    pca.fit(X_train)

    X_pca_sample = pca.transform(X_sample) 
    X_reconstructed = pca.inverse_transform(X_pca_sample)

    #Disegnamo le 5 immagini per la riga j+1
    for i in range(5):
        ax_recon = axes[j+1, i] #la riga 0 sono le originali
        img_recon = X_reconstructed[i].reshape(28, 28)
        ax_recon.imshow(img_recon, cmap='gray')
        
        if i == 2:
            ax_recon.set_title(f"Ricostruzione (k={n})")
        ax_recon.axis('off')

#Salvataggio
path_img_reconstruction = os.path.join(img_dir, "pca_reconstruction.png")
plt.savefig(path_img_reconstruction, dpi=300, bbox_inches='tight')
print(f"Figura Ricostruzione salvata in '{path_img_reconstruction}'.")


##PUNTO I
#Selezioniamo le prime 2 componenti
pca_2d = PCA(n_components=2, random_state=42)
X_pca_2d = pca_2d.fit_transform(X_train)
var_spiegata=np.sum(pca_2d.explained_variance_ratio_)

#Grafico
#Creiamo un Dataframe e usiamo sns.scatterplot per vedere i numeri
df_scatter = pd.DataFrame(X_pca_2d, columns=['PC1', 'PC2'])
df_scatter['Target'] = y_train.values #Per colorare i punti

plt.figure(figsize=(6, 5), constrained_layout=True)
sns.scatterplot(
    data=df_scatter,
    x='PC1',
    y='PC2',
    hue='Target',
    palette='bright',
    alpha=0.6,
    s=10
)
sns.despine(left=False, bottom=False) # Mantiene le linee L (sinistra e sotto)

plt.title(f"Proiezione dati in 2 dimensioni con PCA (Varianza spiegata = {var_spiegata:.2%})")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Cifra") # Legenda fuori dal grafico
plt.xlabel("PC1")
plt.ylabel("PC2")

#Salvataggio
path_pca_2d = os.path.join(img_dir, "pca_2d.png")
plt.savefig(path_pca_2d, dpi=300, bbox_inches='tight')
print(f"Figura PCA 2d salvata in '{path_pca_2d}'.")

#Per la relazione: il punto (0,0) è la cifra "media", più un punto si discosta più sta acquisendo sue specifiche caratteristiche