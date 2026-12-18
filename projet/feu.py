"""Carte de forêt et probabilités de propagation entre cases voisines."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter

EAU, PRAIRIE, FEUILLUS, RESINEUX = 0, 1, 2, 3
# Facilité avec laquelle une case prend feu, selon sa végétation.
INFLAMMABILITE = np.array([0.0, 0.6, 0.8, 1.4])
VOISINS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def generer_carte(taille=60, graine=0):
    """Carte aléatoire avec des massifs (bruit lissé) et une rivière sinueuse."""
    rng = np.random.default_rng(graine)
    relief = gaussian_filter(rng.normal(size=(taille, taille)), sigma=4)
    carte = np.digitize(relief, np.quantile(relief, [0.35, 0.7])) + PRAIRIE
    colonne = taille // 2
    for ligne in range(taille):
        colonne = int(np.clip(colonne + rng.integers(-1, 2), 1, taille - 3))
        carte[ligne, colonne:colonne + 2] = EAU
    # Deux ponts : sans eux, la rivière coupe la forêt en deux.
    for ligne in (taille // 4, 3 * taille // 4):
        carte[ligne][carte[ligne] == EAU] = PRAIRIE
    return carte


def matrice_propagation(carte, p0=0.3, vent=(0.0, 1.0), force_vent=1.0):
    """Matrice creuse Q : Q[i, j] = probabilité que la case i en feu allume j.

    `vent` est la direction (ligne, colonne) vers laquelle souffle le vent.
    Les lignes de Q ne somment PAS à 1 : ce ne sont pas des lois de probabilité.
    """
    hauteur, largeur = carte.shape
    numeros = np.arange(carte.size).reshape(carte.shape)
    direction_vent = np.array(vent, dtype=float) / np.linalg.norm(vent)
    departs, arrivees, probas = [], [], []
    for dl, dc in VOISINS:
        source = numeros[max(0, -dl):hauteur - max(0, dl), max(0, -dc):largeur - max(0, dc)].ravel()
        cible = source + dl * largeur + dc
        distance = np.hypot(dl, dc)
        alignement = (dl * direction_vent[0] + dc * direction_vent[1]) / distance
        q = (p0 * INFLAMMABILITE[carte.ravel()[cible]]
             * np.exp(force_vent * (alignement - 1)) / distance)
        q[carte.ravel()[source] == EAU] = 0.0
        departs.append(source)
        arrivees.append(cible)
        probas.append(np.clip(q, 0.0, 1.0))
    Q = sparse.csr_matrix(
        (np.concatenate(probas), (np.concatenate(departs), np.concatenate(arrivees))),
        shape=(carte.size, carte.size))
    Q.eliminate_zeros()
    return Q


def loi_depart(carte):
    """Probabilité qu'un feu démarre sur chaque case (plus souvent près des deux routes)."""
    poids = INFLAMMABILITE[carte].copy()
    for route in (carte.shape[0] // 4, 3 * carte.shape[0] // 4):
        poids[route] *= 8
    return (poids / poids.sum()).ravel()
