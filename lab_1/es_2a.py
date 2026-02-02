import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
fig.suptitle(r"Autovalori e valori singolari di A in funzione di $\epsilon$")

for e in np.linspace(0, 1e-5, 100):
    A = np.array([[0, 1, 0, 0],
                [0, 0 ,2, 0],
                [0, 0, 0, 3],
                [e, 0, 0, 0]])
    
    eigvalues = np.linalg.eigvals(A)
    svdvalues = np.linalg.svdvals(A)

    print(f"e={e:.1e} | Eig: {eigvalues} | SVD: {svdvalues}")

    # moltiplichiamo e per len(eigvalues) per avere un array della stessa lunghezza di eigvalues
    ax[0].plot([e]*len(eigvalues), eigvalues.real, 'g.')
    ax[0].plot([e]*len(eigvalues), eigvalues.imag, 'b.')
    ax[1].plot(e, svdvalues[3], 'r.')
for axis in ax:
    axis.grid(True, ls='dotted')
    axis.set_xlabel(r"$\epsilon$");
ax[0].set_ylabel('Autovalori');
ax[1].set_ylabel(r"$\sigma_4$"); 

plt.show()