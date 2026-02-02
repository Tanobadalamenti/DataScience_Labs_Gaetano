import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import os #per caricare il dataset

#Creiamo i path per salvare i dati
#Cartelle
script_dir = os.path.dirname(os.path.abspath(__file__)) #Prende il nome della cartella in cui si trova il file
data_dir = os.path.join(script_dir, "data") #crea un path con alla fine data
img_dir = os.path.join(script_dir, "img")
os.makedirs(data_dir, exist_ok=True) # crea cartella con il path precedente
os.makedirs(img_dir, exist_ok=True) # crea cartella con il path precedente

df = pd.read_pickle(os.path.join(script_dir, "materials_data.pkl"))
df.rename(columns={"symmetry": "symmetry_number"}, inplace=True)
df = df.drop(columns=["fields_not_requested"])

y = df["band_gap"]
X = df.drop(columns=["band_gap", "material_id", "formula_pretty"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# sns.pairplot(df, vars= ["band_gap"] + list(X.columns[:2]), diag_kind="kde", plot_kws={'alpha':1.0, 's':10})

# Esplorazione dati
# Scatter plot di ogni feature rispetto a y (band gap)
fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(14, 6), constrained_layout=True)
axes_flat = axes.flatten()

for i, col_name in enumerate(X.columns):
    sns.scatterplot(
        x=X[col_name],
        y=y,
        ax=axes_flat[i],
        alpha=0.6,
        s=15,
        edgecolor=None
    )
    axes_flat[i].set_xlabel(col_name)
    axes_flat[i].set_ylabel("Band Gap (eV)")

fig.suptitle("Scatter plot delle features rispetto al band gap", fontsize=16)

#Salvataggio
plt.savefig(os.path.join(img_dir, 'Features_vs_BandGap.png'), dpi=300, bbox_inches='tight')
print(f"Figura Salvata.")

#Matrice di correlazione
df_temp = pd.concat([X, y], axis=1)
corr_matrix = df_temp.corr()
#corr_matrix.to_csv(r"C:\Users\gaeva\OneDrive\Desktop\Uni\III anno\Data Science\Python\lab_3\correlation_matrix.csv", float_format='%.3f')

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    square=True,
    cmap='coolwarm',
    fmt=".2f",
    linewidths=0.5
    )
plt.title("Matrice di correlazione", fontsize=16)
plt.tight_layout()

#Salvataggio
plt.savefig(os.path.join(img_dir, 'CorrelationMatrix.png'), dpi=300, bbox_inches='tight')
print(f"Figura Salvata.")

def print_metrics(y_true, y_pred, model="", label="Test"):

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model} metrics: {label} ---")
    print(f"{'Mean Square Error:':23s}  {mse:10.4f}")
    print(f"{'Root Mean Square Error:':23s}  {rmse:10.4f} eV")
    print(f"{'R^2 Score:':23s}  {r2:10.4f}\n")

#usiamo pipeline per semplificare il codice
linregr = Pipeline([
    ('scaler', StandardScaler()),
    ('Linear regression', LinearRegression())
])

ridge = Pipeline([
    ('scaler', StandardScaler()),
    ('Ridge', Ridge(alpha=1.0))
])

lasso = Pipeline([
    ('scaler', StandardScaler()),
    ('Lasso', Lasso(alpha=0.05))
])

polregr = Pipeline([
    ('Polinomial regression', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('Ridge', Ridge(alpha=1.0))
])

model_types = [
    ("Linear regression", linregr),
    ("Ridge", ridge),
    ("Lasso", lasso),
    ("Polinomial regression", polregr)
]

for name, model in model_types:

    model.fit(X_train, y_train)
    print(f"-------{name} Pipeline addestrata.-------\n")

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    #Otteniamo l'intercetta del fit
    regression_model = model[-1] #ultimo passo della Pipeline
    intercept = regression_model.intercept_

    #Otteniamo le features
    if name == "Polinomial regression":
        # Recuperiamo lo step di trasformazione polinomiale
        poly_step = model.named_steps['Polinomial regression']
        # Generiamo i nomi delle nuove feature (es. "x0^2", "x0 x1")
        feature_names = poly_step.get_feature_names_out(X.columns)
    else:
        feature_names = X.columns

    #Creiamo il dataframe dei coefficienti
    coeff = pd.DataFrame({
        "Feature": feature_names,
        "Coeff": regression_model.coef_,
        "Abs_Coeff": np.abs(regression_model.coef_)
    }).sort_values(by="Abs_Coeff", ascending=False).head(10) #cosi ci appaiono in ordine di importanza

    print_metrics(y_train, y_train_pred, name, 'Train')
    print_metrics(y_test, y_test_pred, name, 'Test')
    print(f"Intercetta: {intercept:.4f}")
    print("Top 10 feature in base ai coefficienti (val. assoluto):\n")
    coeff_rounded = coeff.copy()
    coeff_rounded["Coeff"] = coeff_rounded["Coeff"].round(4)
    print(f"{coeff_rounded}\n")

fig, ax = plt.subplots(2, 4, figsize=(16, 5), constrained_layout=True)
y_min = y_test.min()
y_max = y_test.max()

for i, (name, model) in enumerate (model_types):

    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    #Actual vs Predicted
    ax_pred = ax[0, i]
    sns.scatterplot(x=y_test, y=y_pred, ax=ax_pred, alpha=0.6, color='steelblue')
    ax_pred.plot([y_min, y_max], [y_min, y_max], '--', lw=2, label='Ideale')

    ax_pred.set_title(f"{name}: Reale vs Predetto", fontsize=11)
    ax_pred.set_xlabel("Reale")
    ax_pred.set_ylabel("Predetto")
    ax_pred.grid(True, linestyle='--', alpha=0.3)

    #Residuals
    ax_res = ax[1, i] # Riga i, Colonna 1
    sns.scatterplot(x=y_pred, y=residuals, ax=ax_res, alpha=0.6, color='darkorange')
    
    # Linea dello zero
    ax_res.axhline(y=0, color='r', linestyle='--', lw=2, label='Zero Errore')
    
    ax_res.set_title(f"{name}: Analisi dei Residui", fontsize=8)
    ax_res.set_xlabel("Valori Predetti")
    ax_res.set_ylabel("Residui (Errore)")
    ax_res.grid(True, linestyle='--', alpha=0.3)

plt.suptitle("Confronto Completo dei Modelli", fontsize=20)

#Salvataggio
plt.savefig(os.path.join(img_dir, 'Confronto_Modelli.png'), dpi=300, bbox_inches='tight')
print(f"Figura Salvata.")