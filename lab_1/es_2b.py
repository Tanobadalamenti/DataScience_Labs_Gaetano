import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def rgb2gray(rgb):
    return np.dot(rgb[...,:3], [0.2989, 0.5870, 0.1140])

img = mpimg.imread('lab_1/img/doremi.jpg')

X = rgb2gray(img/255.)

U, S, Vh = np.linalg.svd(X, full_matrices=True)

fig1, ax1 = plt.subplots(1, 2, figsize=(10, 5))

ax1[0].set_title('Singular Values (in log scale)')
ax1[0].set_xlabel('index')
ax1[0].set_ylabel('singular values')
ax1[0].semilogy()
ax1[0].plot(S,lw=3)

CumEn = np.cumsum(S)/np.sum(S)

ax1[1].set_title('Cumulative Energy')
ax1[1].set_xlabel('index')
ax1[1].set_ylabel('Cumulative Energy')
ax1[1].set_ylim([0,1.1])
ax1[1].plot(CumEn,lw=3)

r = np.array([10, 50, 700])
fig, ax = plt.subplots(2, 2, figsize=(8, 5), constrained_layout=True)
#trasformo ax in array monodimensionale
ax = ax.ravel()

#plot dell'immagine originale
ax[0].imshow(X, cmap=plt.get_cmap('gray'), vmin=0, vmax=1)
ax[0].set_title('Original Image')

#plot delle immagini ricostruite
for axis, i in zip(ax[1:], r):
    U_tilde = U[:, :i]
    S_tilde = S[:i]
    Vh_tilde = Vh[:i, :]

    X_tilde = U_tilde @ np.diag(S_tilde) @ Vh_tilde

    axis.imshow(X_tilde, cmap=plt.get_cmap('gray'), vmin=0, vmax=1)
    axis.set_title(f'Reconstructed Image with r={i}')


plt.show()