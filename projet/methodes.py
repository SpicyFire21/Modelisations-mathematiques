"""Une vérité simulée (Monte Carlo) et trois façons de la prédire."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order


def simuler(Q, depart, essais=4000, graine=0, coupees=None):
    """Fréquence à laquelle chaque case brûle, et surface brûlée de chaque feu.

    Chaque case en feu a UNE chance d'allumer chaque voisine. Cela revient à tirer
    à l'avance les arêtes « ouvertes », puis à prendre les cases atteignables.
    """
    rng = np.random.default_rng(graine)
    aretes = Q.tocoo()
    n = Q.shape[0]
    foyers = rng.choice(n, size=essais, p=depart)
    compte = np.zeros(n)
    surfaces = np.zeros(essais, dtype=int)
    for k, foyer in enumerate(foyers):
        ouvertes = rng.random(aretes.nnz) < aretes.data
        graphe = sparse.csr_matrix(
            (np.ones(ouvertes.sum()), (aretes.row[ouvertes], aretes.col[ouvertes])), shape=Q.shape)
        brulees = breadth_first_order(graphe, foyer, return_predecessors=False)
        compte[brulees] += 1
        surfaces[k] = brulees.size
    if coupees is not None:
        surfaces[coupees[foyers]] = 0
    return compte / essais, surfaces


def transition(Q):
    """Normalise chaque ligne. Les lignes nulles (eau) restent nulles : ce sont des puits."""
    sommes = np.asarray(Q.sum(axis=1)).ravel()
    inverse = np.divide(1.0, sommes, out=np.zeros_like(sommes), where=sommes > 0)
    return sparse.diags(inverse) @ Q


def pagerank(P, depart, alpha=0.85, tolerance=1e-12, iterations_max=1000):
    """PageRank personnalisé. La masse perdue dans les puits repart des foyers."""
    puits = np.asarray(P.sum(axis=1)).ravel() == 0
    transposee = P.T.tocsr()
    r = depart.copy()
    for k in range(1, iterations_max + 1):
        suivant = alpha * (transposee @ r + r[puits].sum() * depart) + (1 - alpha) * depart
        if np.abs(suivant - r).sum() < tolerance:
            return suivant, k
        r = suivant
    raise RuntimeError("PageRank n'a pas convergé")


def champ_moyen(Q, depart, tolerance=1e-9, iterations_max=5000):
    """Point fixe p_j = 1 - (1 - s_j) * prod_i (1 - p_i Q_ij).

    Approximation : on suppose que les voisines brûlent indépendamment les unes
    des autres. C'est faux (elles s'allument entre elles), d'où une surestimation.
    """
    aretes = Q.tocoo()
    p = depart.copy()
    for k in range(1, iterations_max + 1):
        facteurs = np.log1p(-np.minimum(p[aretes.row] * aretes.data, 1 - 1e-12))
        epargne = np.exp(np.bincount(aretes.col, weights=facteurs, minlength=p.size))
        suivant = 1 - (1 - depart) * epargne
        if np.abs(suivant - p).max() < tolerance:
            return suivant, k
        p = suivant
    return p, iterations_max


def puissance_iteree(Q, iterations_max=5000, tolerance=1e-10):
    """Plus grande valeur propre de Q et vecteurs propres à droite et à gauche."""
    def dominante(M):
        v = np.ones(M.shape[0]) / np.sqrt(M.shape[0])
        valeur = 0.0
        for _ in range(iterations_max):
            w = M @ v + v          # décalage de 1 : évite les oscillations
            w /= np.linalg.norm(w)
            nouvelle = w @ (M @ w)
            if abs(nouvelle - valeur) < tolerance:
                break
            v, valeur = w, nouvelle
        return nouvelle, w
    rayon, droite = dominante(Q)
    _, gauche = dominante(Q.T.tocsr())
    return rayon, droite, gauche


def sans_retour(Q):
    """Matrice « sans retour en arrière » (Hashimoto), indexée par les arêtes.

    B[(i→j), (j→k)] = Q[j, k] si k != i : un feu venu de i ne peut pas y revenir.
    """
    aretes = Q.tocoo()
    Q = Q.tocsr()
    numero = {(i, j): e for e, (i, j) in enumerate(zip(aretes.row, aretes.col))}
    lignes, colonnes, valeurs = [], [], []
    for (i, j), e in numero.items():
        for pos in range(Q.indptr[j], Q.indptr[j + 1]):
            k = Q.indices[pos]
            if k != i:
                lignes.append(e)
                colonnes.append(numero[j, k])
                valeurs.append(Q.data[pos])
    return sparse.csr_matrix((valeurs, (lignes, colonnes)), shape=(len(numero),) * 2)
