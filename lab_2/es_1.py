#aggiungere i commenti nella relazione
#provare vari learning rate, plottarli tutti e mostrare così qual è il migliore
#stessa cosa per i gradi del polinomio

import numpy as np
import matplotlib.pyplot as plt
import sys

rng = np.random.default_rng(42)

N = 1000 #numero dei dati
#creo un dataset di N dati a una feature
dataset = np.zeros((N, 2), dtype=float) 

for i in range(N):

    x_i = rng.uniform(0, 1)
    x_i_scaled = 2 * x_i - 1
    e = rng.uniform(-0.2, 0.2)
    y_i = np.sin(np.pi * x_i_scaled) + e

    dataset[i, 0] = x_i_scaled
    dataset[i, 1] = y_i

#generazione grafico
fig, ax = plt.subplots()

x = np.linspace(-1, 1, 500)
y = np.sin(np.pi * x)

ax.scatter(dataset[:, 0], dataset[:, 1], s = 3, label = 'DataSet')
ax.plot(x, y, ls='-', c='k', label='true function')
ax.set(xlabel="feature $X$", ylabel="target $y$")
ax.grid(True, ls='dotted')
ax.axhline(0, color='0.2', linewidth=1)
ax.axvline(0, color='0.2', linewidth=1)





#esercizio 2
D = 3 #grado del polinomio
initial_weights = rng.uniform(-0.5, 0.5, size=D+1)

def polinomial_regression(x, weights): #restituisce array dei valori predetti dal modello

    dim = len(weights) - 1
    X = np.vander(x, dim+1, increasing=True)
    y_hat = X @ weights
    
    return y_hat, X


#esercizio 3

def cost(weights, x, y):

    y_pred, _ = polinomial_regression(x, weights)
    residuals = y - y_pred
    N = y_pred.size

    mse = (1/(2*N)) * np.sum(residuals**2)

    return mse

def gradient_of_cost(weights, x, y):

    y_pred, X = polinomial_regression(x, weights)
    residuals = y - y_pred
    N = y_pred.size

    gradient = - (1/N) * X.T @ residuals

    return gradient



#definiamo i parametri per l'ottimizzazione
max_iter = 5000
learning_rate = 1.6
tolerance = 1e-4
weights = initial_weights.copy()

#definiamo parametri per monitorarlo
all_weights_values = [initial_weights.copy()]
all_cost_values = [cost(weights, dataset[:, 0], dataset[:, 1])]
all_gradient_values = []


# --- CONFRONTO TRA DIVERSI GRADI DEL POLINOMIO ---
# Obiettivo: Vedere se gradi più alti riducono l'errore (o fanno overfitting)
# Nota: Dobbiamo cambiare la dimensione dei pesi per ogni grado!

degrees_list = [1, 3, 5, 9] # Proviamo grado 1 (retta), 3 (cubica), ecc.
fixed_lr = 0.5 # Usiamo un LR fisso e stabile per questo test
fig4, ax4 = plt.subplots() # Altra figura nuova

print("\n--- Inizio confronto Gradi Polinomio ---")

for deg in degrees_list:
    # Generiamo nuovi pesi iniziali della dimensione giusta per questo grado
    # Se deg=3, servono 4 pesi (w0, w1, w2, w3)
    w_temp = rng.uniform(-0.5, 0.5, size=deg+1)
    cost_history = []
    
    # Ciclo di ottimizzazione
    for _ in range(max_iter):
        # Le tue funzioni 'cost' e 'gradient_of_cost' sono intelligenti!
        # Si adattano automaticamente alla dimensione di 'w_temp', 
        # quindi calcoleranno il polinomio del grado giusto da sole.
        grad = gradient_of_cost(w_temp, dataset[:, 0], dataset[:, 1])
        
        # Nota: per gradi molto alti (es. 9) potrebbe servire un LR molto piccolo
        # per non divergere, qui usiamo quello fisso per semplicità.
        delta_w = fixed_lr * grad
        w_temp -= delta_w
        
        cost_history.append(cost(w_temp, dataset[:, 0], dataset[:, 1]))
        
        if np.linalg.norm(delta_w) < tolerance:
            break
            
    ax4.semilogy(cost_history, lw=2, label=f'Degree = {deg}')

ax4.set_xlabel('Iteration')
ax4.set_ylabel('Cost (MSE)')
ax4.set_title(f'Confronto Gradi Polinomio (LR fisso={fixed_lr})')
ax4.legend()
ax4.grid(True, ls='dotted')

# Mostriamo tutti i grafici (compresi quelli vecchi del tuo codice)
plt.show()

#generiamo il ciclo di ottimizzazione
for n_iter in range(max_iter):

    delta_w = learning_rate * gradient_of_cost(weights, dataset[:, 0], dataset[:, 1])
    weights -= delta_w

    #store changes
    all_weights_values.append(weights.copy())
    all_cost_values.append(cost(weights, dataset[:, 0], dataset[:, 1]))
    all_gradient_values.append(gradient_of_cost(weights, dataset[:, 0], dataset[:, 1]).copy())

    if np.linalg.norm(delta_w) < tolerance:
        print(f"Converged in {n_iter} iterations.")
        break
else:
    print("ERROR: maximum number of iteractions exceeded.")
    sys.exit(1)

all_weights_values = np.array(all_weights_values)
all_gradient_values =  np.array(all_gradient_values)
all_cost_values = np.array(all_cost_values)

print(f"Final weights: {weights.round(3)}\n")
print(f"Final Cost: {cost(weights, dataset[:, 0], dataset[:, 1]).round(3)}\n")
print(f"Final Gradient: {gradient_of_cost(weights, dataset[:, 0], dataset[:, 1]).round(4)}\n")
#print(f" All weights during training:\n {all_weights_values}\n")
#print(f" All grads during training:\n {all_gradient_values}\n")


#esercizio 4
x_sorted = np.sort(dataset[:, 0])
y_pred_sorted, _ = polinomial_regression(x_sorted, weights)
ax.plot(x_sorted, y_pred_sorted, ls='-', c='r', label='model prediction')

# Vediamo il valore con la formula analitica chiusa
X = np.vander(dataset[:, 0], D+1, increasing=True)
weights_analytical = np.linalg.inv(X.T @ X) @ X.T @ dataset[:, 1]
y_pred_analytical_sorted, _ = polinomial_regression(x_sorted, weights_analytical)
ax.plot(x_sorted, y_pred_analytical_sorted, ls='--', c='g', label='analytical prediction')

#graficiamo l'andamento dei pesi durante l'addestramento
fig1, ax1 = plt.subplots()
plot_steps = [n * n_iter // 4 for n in range(5)]

for n in plot_steps:
    step_weights = all_weights_values[n]
    step_y, _ = polinomial_regression(x_sorted, step_weights)
    ax1.plot(x_sorted, step_y, ls='-', label=f'step {n}')

ax1.scatter(dataset[:, 0], dataset[:, 1], s = 3, label = 'DataSet')
ax1.set(xlabel="feature $X$", ylabel="target $y$")
ax1.grid(True, ls='dotted')
ax1.axhline(0, color='0.2', linewidth=1)
ax1.axvline(0, color='0.2', linewidth=1)

#grafichiamo l'andamento della funzione costo durante l'addestramento
fig2, ax2 = plt.subplots()
ax2.semilogy(all_cost_values, lw=2, ls='-', label='cost function')
ax2.set(xlabel='iteration', ylabel='cost value')
ax2.grid(True, ls='dotted')

#esercizio 5
def mini_batch_sgd(initial_weights, X, y, batch_size, max_iter=max_iter, learning_rate=learning_rate, tolerance=tolerance):
    sgd_cost_values = []
    weights = initial_weights.copy()

    #creiamo il ciclo che lavora sui mini-batch
    for n_iter in range(max_iter):

        #creiamo il mini-batch casuale con rng.choice
        indices = rng.choice(len(X), size=batch_size, replace=False)
        X_batch = X[indices]
        y_batch = y[indices]

        #aggiornamento pesi
        delta_w = learning_rate * gradient_of_cost(weights, X_batch, y_batch)
        weights -= delta_w

        #store changes
        sgd_cost_values.append(cost(weights, X, y)) 

        if np.linalg.norm(delta_w) < tolerance:
            print(f"Converged in {n_iter} iterations.")
            break
    else:
        print("ERROR: maximum number of iteractions exceeded.")
        sys.exit(1)

    return weights, np.array(sgd_cost_values)

batch_size = [5, 10, int(0.1 * N)]
results = {}

for B in batch_size:
    _, sgd_cost_vals = mini_batch_sgd(initial_weights, dataset[:, 0], dataset[:, 1], B, learning_rate=0.2, tolerance=1e-3)
    print(f"Batch size {B}: final cost = {sgd_cost_vals[-1]:.4f}, iterations = {len(sgd_cost_vals)}")
    results[B] = sgd_cost_vals

for B, sgd_cost_vals in results.items():
    ax2.semilogy(sgd_cost_vals, lw=2, label=f'batch size = {B}')

ax.set_title('Polynomial Regression Fit')
ax1.set_title('Weights Evolution During Training')
ax2.set_title('SGD Cost Function Convergence')

ax.legend()
ax1.legend()
ax2.legend()
plt.show()


# ==========================================
# NUOVE AGGIUNTE PER LA RELAZIONE
# ==========================================

# --- CONFRONTO TRA DIVERSI LEARNING RATE ---
# Obiettivo: Vedere come cambia la velocità di discesa variando il learning rate
# Usiamo il Gradient Descent standard (non SGD) per avere curve pulite.

learning_rates_list = [0.01, 0.1, 0.5, 1.0, 1.6] # Lista dei valori da provare
fig3, ax3 = plt.subplots() # Creiamo una nuova figura separata

print("\n--- Inizio confronto Learning Rates ---")

for lr in learning_rates_list:
    # IMPORTANTE: Resettiamo i pesi a quelli iniziali per ogni test
    # così partono tutti dallo stesso punto
    w_temp = initial_weights.copy()
    cost_history = []
    
    # Eseguiamo il ciclo di ottimizzazione per questo specifico LR
    for _ in range(max_iter):
        grad = gradient_of_cost(w_temp, dataset[:, 0], dataset[:, 1])
        delta_w = lr * grad
        w_temp -= delta_w
        
        cost_history.append(cost(w_temp, dataset[:, 0], dataset[:, 1]))
        
        if np.linalg.norm(delta_w) < tolerance:
            break
            
    # Plottiamo la curva per questo LR
    ax3.semilogy(cost_history, lw=2, label=f'LR = {lr}')

ax3.set_xlabel('Iteration')
ax3.set_ylabel('Cost (MSE)')
ax3.set_title('Confronto Learning Rates (GD Standard)')
ax3.legend()
ax3.grid(True, ls='dotted')


