"""Vérifications contre les bibliothèques et contre des cas calculables à la main."""
import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

from feu import generer_carte, loi_depart, matrice_propagation
from methodes import champ_moyen, pagerank, puissance_iteree, sans_retour, simuler, transition

carte = generer_carte(taille=20)
Q, s = matrice_propagation(carte), loi_depart(carte)
P = transition(Q)

sommes = np.asarray(P.sum(axis=1)).ravel()
assert np.all(np.isclose(sommes, 1) | (sommes == 0)), "P doit être stochastique par lignes"

r, _ = pagerank(P, s)
G = nx.from_scipy_sparse_array(P, create_using=nx.DiGraph)
perso = dict(enumerate(s))
reference = nx.pagerank(G, alpha=0.85, personalization=perso, dangling=perso, tol=1e-14, max_iter=1000)
ecart = max(abs(reference[i] - r[i]) for i in range(r.size))
assert ecart < 1e-9
print(f"PageRank : écart maximal avec networkx {ecart:.1e}")

rayon = puissance_iteree(Q)[0]
exact = abs(eigs(Q, k=1, which="LM", return_eigenvectors=False)[0])
assert abs(rayon - exact) / exact < 1e-5
print(f"Rayon spectral : {rayon:.6f} contre {exact:.6f} (scipy)")

# Chaîne 0 -> 1 -> 2 avec probabilité 0.5 : on doit brûler 1, 0.5, 0.25.
chaine = sparse.csr_matrix(([0.5, 0.5], ([0, 1], [1, 2])), shape=(3, 3))
depart = np.array([1.0, 0, 0])
assert np.allclose(champ_moyen(chaine, depart)[0], [1, 0.5, 0.25])
assert np.allclose(simuler(chaine, depart, essais=40000)[0], [1, 0.5, 0.25], atol=0.01)
print("Chaîne de 3 cases : champ moyen et Monte Carlo corrects")

# Sur un chemin (arbre), aucun cycle sans retour : le rayon de B est nul, pas celui de Q.
chemin = sparse.csr_matrix(([0.9] * 4, ([0, 1, 1, 2], [1, 0, 2, 1])), shape=(3, 3))
B = sans_retour(chemin).toarray()
assert max(abs(np.linalg.eigvals(B))) < 1e-6 < puissance_iteree(chemin)[0]
print("Matrice sans retour : rayon nul sur un arbre")
