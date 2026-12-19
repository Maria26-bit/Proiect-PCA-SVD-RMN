
import numpy as np
import matplotlib.pyplot as plt

# 1. Generarea imaginilor RMN sintetice

def genereaza_imagine(tip, rng):
    x = np.linspace(-1, 1, 32)
    y = np.linspace(-1, 1, 32)
    X, Y = np.meshgrid(x, y)

    baza = np.exp(-(X**2 + Y**2) * 3)

    if tip == "benign":
        zona = np.exp(-((X - 0.2)**2 + (Y + 0.1)**2) * 12)
    else:
        zona = np.exp(-((X + 0.25)**2 + (Y - 0.2)**2) * 18)

    imagine = baza + 0.5 * zona
    imagine += rng.normal(0, 0.04, imagine.shape)

    return np.clip(imagine, 0, 1)


# 2. Crearea setului de date

rng = np.random.default_rng(42)

imagini = []
etichete = []

for tip in ["benign", "malign"]:
    for _ in range(20):
        imagini.append(genereaza_imagine(tip, rng))
        etichete.append(tip)

imagini = np.array(imagini)

# Transformarea imaginilor in vectori
X = imagini.reshape(len(imagini), -1)

# 3. Aplicarea SVD

media = np.mean(X, axis=0)
X_centrat = X - media

U, S, VT = np.linalg.svd(X_centrat, full_matrices=False)

# 4. Reducerea dimensionalitatii prin PCA

componente = 5
baza = VT[:componente]

date_reduse = X_centrat @ baza.T

# 5. Clasificarea imaginilor

antrenare = 30
X_train = date_reduse[:antrenare]
X_test = date_reduse[antrenare:]

y_train = etichete[:antrenare]
y_test = etichete[antrenare:]

centru_benign = np.mean(
    X_train[:20], axis=0
)

centru_malign = np.mean(
    X_train[20:], axis=0
)

predictii = []

for imagine in X_test:
    d_benign = np.linalg.norm(imagine - centru_benign)
    d_malign = np.linalg.norm(imagine - centru_malign)

    if d_benign < d_malign:
        predictii.append("benign")
    else:
        predictii.append("malign")

# 6. Afisarea rezultatelor

corecte = sum(
    predictii[i] == y_test[i]
    for i in range(len(y_test))
)

acuratete = corecte / len(y_test) * 100

print("CLASIFICAREA IMAGINILOR RMN SINTETICE")
print("------------------------------------")
print("Numar imagini:", len(imagini))
print("Componente PCA:", componente)
print("Imagini testate:", len(y_test))
print("Clasificari corecte:", corecte)
print("Acuratete:", round(acuratete, 2), "%")

# 7. Reprezentarea grafica

fig, axe = plt.subplots(1, 3, figsize=(12, 4))

axe[0].imshow(imagini[0], cmap="gray")
axe[0].set_title("Imagine sintetica benign")

axe[1].imshow(imagini[20], cmap="gray")
axe[1].set_title("Imagine sintetica malign")

axe[2].bar(
    ["Benign", "Malign"],
    [
        predictii.count("benign"),
        predictii.count("malign")
    ]
)
axe[2].set_title("Rezultatul clasificarii")

for ax in axe:
    ax.axis("off") if ax != axe[2] else None

plt.tight_layout()
plt.show()
