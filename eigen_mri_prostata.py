

import numpy as np
import matplotlib.pyplot as plt


# 1. Generarea imaginilor RMN sintetice

def genereaza_imagine(tip, rng):
    x = np.linspace(-1, 1, 32)
    y = np.linspace(-1, 1, 32)
    X, Y = np.meshgrid(x, y)

    baza = np.exp(-(X**2 + Y**2) * 3)

    if tip == "benign":
        zona = np.exp(
            -((X - 0.2)**2 + (Y + 0.1)**2) * 12
        )
    else:
        zona = np.exp(
            -((X + 0.25)**2 + (Y - 0.2)**2) * 18
        )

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
etichete = np.array(etichete)

# Transformarea imaginilor in vectori

X = imagini.reshape(len(imagini), -1)


# 3. Separarea datelor in antrenare si testare

indici_train = np.r_[0:15, 20:35]
indici_test = np.r_[15:20, 35:40]

X_train = X[indici_train]
X_test = X[indici_test]

y_train = etichete[indici_train]
y_test = etichete[indici_test]


# 4. Aplicarea SVD pe datele de antrenare

media = np.mean(X_train, axis=0)

X_centrat = X_train - media

U, S, VT = np.linalg.svd(
    X_centrat, full_matrices=False
)


# 5. Reducerea dimensionalitatii prin PCA

componente = 5

baza = VT[:componente]

date_train = X_centrat @ baza.T

date_test = (X_test - media) @ baza.T


# 6. Calcularea centrelor categoriilor

centru_benign = np.mean(
    date_train[y_train == "benign"], axis=0
)

centru_malign = np.mean(
    date_train[y_train == "malign"], axis=0
)


# 7. Clasificarea imaginilor de testare

predictii = []

for imagine in date_test:

    d_benign = np.linalg.norm(
        imagine - centru_benign
    )

    d_malign = np.linalg.norm(
        imagine - centru_malign
    )

    if d_benign < d_malign:
        predictii.append("benign")
    else:
        predictii.append("malign")

predictii = np.array(predictii)


# 8. Evaluarea rezultatelor

corecte = np.sum(predictii == y_test)

total = len(y_test)

acuratete = corecte / total * 100

print("CLASIFICAREA IMAGINILOR RMN SINTETICE")
print("------------------------------------")
print("Numar total de imagini:", len(imagini))
print("Imagini pentru antrenare:", len(X_train))
print("Imagini pentru testare:", total)
print("Componente PCA:", componente)
print("Clasificari corecte:", corecte)
print("Acuratete:", round(acuratete, 2), "%")


# 9. Reprezentarea grafica

fig, axe = plt.subplots(1, 3, figsize=(12, 4))

axe[0].imshow(imagini[0], cmap="gray")
axe[0].set_title("Imagine sintetica benign")

axe[1].imshow(imagini[20], cmap="gray")
axe[1].set_title("Imagine sintetica malign")

axe[2].bar(
    ["Benign", "Malign"],
    [
        np.sum(predictii == "benign"),
        np.sum(predictii == "malign")
    ]
)

axe[2].set_title("Rezultatul clasificarii")
axe[2].set_ylabel("Numar de imagini")

for ax in axe[:2]:
    ax.axis("off")

plt.tight_layout()
plt.show()
