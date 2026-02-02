import numpy as np
import matplotlib.pyplot as plt
import sys

# Impostiamo il seed per riproducibilità
rng = np.random.default_rng(42)

# --- GENERAZIONE DATASET ---
N = 1000 
dataset = np.zeros((N, 2), dtype=float) 

for i in range(N):
    x_i = rng.uniform(0, 1)
    x_i_scaled = 2 * x_i - 1
    e = rng.uniform(-0.2, 0.2)
    y_i = np.sin(np.pi * x_i_scaled) + e
    dataset[i, 0] = x_i_scaled
    dataset[i, 1] = y_i

# Estraiamo X e y per comodità
X_raw = dataset[:, 0]
y_raw = dataset[:, 1]

# --- FUNZIONI DI SUPPORTO ---

def get_design_matrix(x, degree):
    """Crea la matrice di Vandermonde per il grado specificato"""
    return np.vander(x, degree + 1, increasing=True)

def predict(X_design, weights):
    return X_design @ weights

def cost(weights, X_design, y):
    y_pred = X_design @ weights
    residuals = y - y_pred
    N = y.size
    mse = (1/(2*N)) * np.sum(residuals**2)
    return mse

def gradient_of_cost(weights, X_design, y):
    y_pred = X_design @ weights
    residuals = y - y_pred
    N = y.size
    gradient = - (1/N) * X_design.T @ residuals
    return gradient

def train_gradient_descent(X_design, y, learning_rate, max_iter=5000, tolerance=1e-4):
    """
    Esegue il Gradient Descent standard.
    Restituisce: weights finali, lista della storia dei costi
    """
    # Inizializzazione pesi casuale basata sulla dimensione delle feature
    n_features = X_design.shape[1]
    weights = rng.uniform(-0.5, 0.5, size=n_features)
    
    cost_history = []
    
    for n_iter in range(max_iter):
        # Calcolo costo e gradiente
        curr_cost = cost(weights, X_design, y)
        grad = gradient_of_cost(weights, X_design, y)
        
        # Salvataggio storia
        cost_history.append(curr_cost)
        
        # Aggiornamento pesi
        delta_w = learning_rate * grad
        weights -= delta_w
        
        # Controllo convergenza
        if np.linalg.norm(delta_w) < tolerance:
            break
            
        # Controllo divergenza (utile se il LR è troppo alto)
        if curr_cost > 1e10 or np.isnan(curr_cost):
            print(f"Warning: Divergence detected for LR={learning_rate}")
            break
            
    return weights, np.array(cost_history)

# --- 1. GRAFICO DEI DATI E DEL FIT (Base) ---
fig, ax = plt.subplots(figsize=(8, 6))
x_plot = np.linspace(-1, 1, 500)
ax.scatter(X_raw, y_raw, s=3, label='DataSet', color='blue', alpha=0.5)
ax.plot(x_plot, np.sin(np.pi * x_plot), ls='-', c='k', label='True function')
ax.set_title("Data vs True Function")
ax.legend()
ax.grid(True, ls='dotted')


# --- 2. ANALISI LEARNING RATE (Confronto) ---
# Fissiamo un grado per questo esperimento
D_fixed = 3 
X_design_D3 = get_design_matrix(X_raw, D_fixed)

# Lista dei learning rate da testare
learning_rates_list = [0.01, 0.1, 0.5, 1.0, 1.6, 2.0]

fig_lr, ax_lr = plt.subplots(figsize=(8, 6))
print("\n--- Confronto Learning Rates ---")

for lr in learning_rates_list:
    # Addestriamo il modello
    final_w, cost_hist = train_gradient_descent(X_design_D3, y_raw, learning_rate=lr)
    
    # Plottiamo la curva
    # Usiamo semilogy per vedere meglio le differenze di magnitudine
    ax_lr.semilogy(cost_hist, lw=2, label=f'LR = {lr}')
    print(f"LR {lr}: Final Cost = {cost_hist[-1]:.5f} (Iterations: {len(cost_hist)})")

ax_lr.set_title(f'Cost Function vs Iterations (Degree {D_fixed})')
ax_lr.set_xlabel('Iteration')
ax_lr.set_ylabel('MSE Cost (Log Scale)')
ax_lr.grid(True, ls='dotted')
ax_lr.legend()


# --- 3. ANALISI GRADI DEL POLINOMIO (Confronto) ---
# Fissiamo un learning rate stabile per questo esperimento
LR_fixed = 0.5
degrees_list = [1, 3, 5, 9]

fig_deg, ax_deg = plt.subplots(figsize=(8, 6))
print("\n--- Confronto Gradi Polinomio ---")

# Setup grafico per visualizzare i fit risultanti (opzionale ma utile)
fig_fits, ax_fits = plt.subplots(figsize=(8, 6))
ax_fits.scatter(X_raw, y_raw, s=3, color='gray', alpha=0.3)
ax_fits.plot(x_plot, np.sin(np.pi * x_plot), 'k--', label='True')

for deg in degrees_list:
    # Creiamo la matrice specifica per questo grado
    X_design_deg = get_design_matrix(X_raw, deg)
    
    # Addestriamo
    # Nota: aumentiamo max_iter o riduciamo LR per gradi alti se necessario
    final_w, cost_hist = train_gradient_descent(X_design_deg, y_raw, learning_rate=LR_fixed, max_iter=10000)
    
    # Plot Costo
    ax_deg.semilogy(cost_hist, lw=2, label=f'Degree = {deg}')
    print(f"Degree {deg}: Final Cost = {cost_hist[-1]:.5f}")
    
    # Plot Fit Risultante
    X_plot_design = get_design_matrix(x_plot, deg)
    y_plot_pred = predict(X_plot_design, final_w)
    ax_fits.plot(x_plot, y_plot_pred, label=f'Degree {deg}')

ax_deg.set_title(f'Cost Function vs Iterations (LR {LR_fixed})')
ax_deg.set_xlabel('Iteration')
ax_deg.set_ylabel('MSE Cost (Log Scale)')
ax_deg.grid(True, ls='dotted')
ax_deg.legend()

ax_fits.set_title("Visualizzazione dei Fit per vari gradi")
ax_fits.legend()
ax_fits.set_ylim(-1.5, 1.5)

plt.show()