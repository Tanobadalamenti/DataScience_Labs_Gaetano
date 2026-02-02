import numpy as np
import matplotlib.pyplot as plt

#creo un tensore nxnxN, con N matrici nxn
#trovare gli autovalori di queste matrici e metterle in due array, uno reale e uno immaginario
#faccio il plot di questi elementi in un istogramma 1-dimensionale con n piccolo
#faccio il plot del programma in istogramma 2-dimensionale con n grande

fig, ax = plt.subplots(3, 3, figsize=(10, 8), constrained_layout=True)
matrix_dim = np.array([2, 3, 5, 8, 15, 20, 50, 70, 100]) #dimensioni delle matrici nxn
N = 100 #numero di matrici nxn
fig.suptitle("Distribuzione degli autovalori di matrici n x n")

for (i, j), axis in np.ndenumerate(ax):

    #calcolo indici per accedere a n
    idx = i * ax.shape[1] + j
    n = int(matrix_dim[idx])  #dimensione delle matrici nxn

    #costruzione tensore di matrici nxn
 
    rng = np.random.default_rng(42)
    A = rng.standard_normal((N, n, n))  #creo un tensore nxnxN, con N matrici nxn

    #costruzione array di autovalori

    eigvals_list = []

    for k in range(N):
        eigvals_list.extend(np.linalg.eigvals(A[k, :, :]))

    eigvals = np.array(eigvals_list)

    #costruzione plot 2d

    xs = eigvals.real / np.sqrt(n)
    ys = eigvals.imag / np.sqrt(n)

    axis.plot(xs, ys, 'b.', label=f"Matrice {n} x {n}")


    #specifiche grafico
    axis.grid(True, ls='dotted')
    axis.set_title("%d x %d" % (int(n), int(n)))
    axis.set_aspect('equal')
    axis.set_xlabel('Re');
    axis.set_ylabel('Im');

plt.show()







