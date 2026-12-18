"""Lance toutes les expériences, écrit les figures et les résultats."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from feu import EAU, PRAIRIE, generer_carte, loi_depart, matrice_propagation
from methodes import (champ_moyen, pagerank, puissance_iteree, sans_retour,
                      simuler, transition)

CARTES = range(5)
COULEURS = ListedColormap(["#3a7bd5", "#d9d27a", "#5fa055", "#1f5c3a"])


def scores(carte, Q, depart):
    """Les quatre prédictions comparées à la simulation."""
    return {
        "loi des foyers seule (naïf)": depart,
        "somme des probas entrantes": np.asarray(Q.sum(axis=0)).ravel(),
        "PageRank": pagerank(transition(Q), depart)[0],
        "champ moyen": champ_moyen(Q, depart)[0],
    }


def accord(prediction, verite, masque, part=0.1):
    """Corrélation de Spearman et recouvrement des 10 % de cases les plus exposées."""
    a, b = prediction[masque], verite[masque]
    k = int(part * a.size)
    commun = len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k]))
    return spearmanr(a, b)[0], commun / k


def experience_comparaison():
    print("\n## 1. Qui prédit le mieux la simulation ? (moyenne sur 5 cartes)")
    for p0 in (0.25, 0.5, 0.7, 0.9):
        resultats, surfaces = {}, []
        for graine in CARTES:
            carte = generer_carte(graine=graine)
            Q, s = matrice_propagation(carte, p0=p0), loi_depart(carte)
            verite, tailles = simuler(Q, s, essais=4000, graine=graine)
            surfaces.append(tailles.mean())
            for nom, score in scores(carte, Q, s).items():
                resultats.setdefault(nom, []).append(accord(score, verite, carte.ravel() != EAU))
        print(f"\np0={p0} (surface brûlée moyenne : {np.mean(surfaces):.0f} cases)")
        for nom, valeurs in resultats.items():
            v = np.array(valeurs)
            print(f"  {nom:28s} Spearman {v[:, 0].mean():.3f} ± {v[:, 0].std():.3f}"
                  f"   top 10 % commun {v[:, 1].mean():.2f} ± {v[:, 1].std():.2f}")


def experience_amortissement():
    print("\n## 2. Effet de l'amortissement de PageRank (p0=0.7)")
    for alpha in (0.5, 0.85, 0.95, 0.99):
        mesures = []
        for graine in CARTES:
            carte = generer_carte(graine=graine)
            Q, s = matrice_propagation(carte, p0=0.7), loi_depart(carte)
            verite = simuler(Q, s, essais=4000, graine=graine)[0]
            r, k = pagerank(transition(Q), s, alpha=alpha, iterations_max=10000)
            mesures.append((*accord(r, verite, carte.ravel() != EAU), k))
        m = np.mean(mesures, axis=0)
        print(f"  alpha={alpha:4}: Spearman {m[0]:.3f}, top 10 % {m[1]:.2f}, {m[2]:.0f} itérations")


def experience_seuil():
    print("\n## 3. Le rayon spectral annonce-t-il les grands feux ? (carte 0)")
    carte = generer_carte(graine=0)
    s = loi_depart(carte)
    valeurs_p0 = np.linspace(0.1, 1.2, 23)
    rayons, rayons_sr, parts = [], [], []
    combustible = (carte != EAU).sum()
    for p0 in valeurs_p0:
        Q = matrice_propagation(carte, p0=p0)
        rayons.append(puissance_iteree(Q)[0])
        rayons_sr.append(puissance_iteree(sans_retour(Q))[0])
        surfaces = simuler(Q, s, essais=1500)[1]
        parts.append(np.mean(surfaces > 0.1 * combustible))
        print(f"  p0={p0:.3f}  rayon={rayons[-1]:.3f}  sans retour={rayons_sr[-1]:.3f}  feux > 10 % de la forêt : {parts[-1]:.3f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rayons, parts, "o-", label="rayon de Q")
    ax.plot(rayons_sr, parts, "s-", label="rayon sans retour")
    ax.axvline(1, color="grey", ls="--", label="rayon = 1")
    ax.set_xlabel("rayon spectral de Q")
    ax.set_ylabel("part des feux brûlant plus de 10 %")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/seuil.png", dpi=130)


def experience_vent():
    print("\n## 5. Effet de la force du vent (p0=0.7, 5 cartes)")
    for force in (0.0, 1.0, 3.0):
        mesures = {"PageRank": [], "champ moyen": []}
        surfaces = []
        for graine in CARTES:
            carte = generer_carte(graine=graine)
            Q, s = matrice_propagation(carte, p0=0.7, force_vent=force), loi_depart(carte)
            verite, tailles = simuler(Q, s, essais=4000, graine=graine)
            surfaces.append(tailles.mean())
            for nom, score in scores(carte, Q, s).items():
                if nom in mesures:
                    mesures[nom].append(accord(score, verite, carte.ravel() != EAU)[0])
        print(f"  force {force}: surface {np.mean(surfaces):.0f} cases | "
              + " | ".join(f"{n} Spearman {np.mean(v):.3f}" for n, v in mesures.items()))


def couper(carte, cases):
    """Pare-feu : les cases choisies deviennent incombustibles (comme de l'eau)."""
    coupee = carte.copy()
    coupee.ravel()[cases] = EAU
    return coupee


def experience_pare_feu(budget=150):
    print(f"\n## 4. Où placer {budget} cases de pare-feu ? (p0=0.7, 5 cartes)")
    gains, confinement, supprimes = {}, {}, {}
    for graine in CARTES:
        carte = generer_carte(graine=graine)
        Q, s = matrice_propagation(carte, p0=0.7), loi_depart(carte)
        libres = np.flatnonzero(carte.ravel() != EAU)
        reference = simuler(Q, s, essais=4000, graine=100 + graine)[1].mean()

        def confinement_pur(cases):
            """Mêmes foyers avec et sans pare-feu, tous hors des cases coupées."""
            loi = s.copy()
            loi[cases] = 0
            loi /= loi.sum()
            avant = simuler(Q, loi, essais=4000, graine=100 + graine)[1].mean()
            apres = simuler(matrice_propagation(couper(carte, cases), p0=0.7), loi,
                            essais=4000, graine=100 + graine)[1].mean()
            return 1 - apres / avant

        def meilleurs(score):
            return libres[np.argsort(-score[libres])[:budget]]

        def glouton_spectral(lots=10):
            """Retire par lots les cases qui pèsent le plus dans le rayon spectral."""
            courante, choisies = carte, []
            for _ in range(lots):
                M = matrice_propagation(courante, p0=0.7)
                _, droite, gauche = puissance_iteree(M)
                score = np.abs(droite * gauche)
                score[courante.ravel() == EAU] = -1
                nouvelles = np.argsort(-score)[:budget // lots]
                choisies.extend(nouvelles)
                courante = couper(courante, nouvelles)
            return np.array(choisies)

        strategies = {
            "au hasard": np.random.default_rng(graine).choice(libres, budget, replace=False),
            "PageRank": meilleurs(pagerank(transition(Q), s)[0]),
            "Monte Carlo (cases les plus brûlées)": meilleurs(simuler(Q, s, 4000, graine)[0]),
            "glouton spectral": glouton_spectral(),
            "bande droite au milieu": libres[np.argsort(np.abs(libres // 60 - 30))[:budget]],
        }
        for nom, cases in strategies.items():
            nouvelle = couper(carte, cases)
            # On garde la même loi des foyers : un feu qui démarre sur une case
            # coupée ne brûle rien. La graine d'évaluation n'a pas servi à choisir.
            surface = simuler(matrice_propagation(nouvelle, p0=0.7), s, essais=4000,
                              graine=100 + graine, coupees=nouvelle.ravel() == EAU)[1].mean()
            gains.setdefault(nom, []).append(1 - surface / reference)
            confinement.setdefault(nom, []).append(confinement_pur(cases))
            supprimes.setdefault(nom, []).append(s[cases].sum())
    for nom, v in gains.items():
        print(f"  {nom:38s} surface sauvée {100 * np.mean(v):5.1f} % ± {100 * np.std(v):.1f}"
              f" | foyers supprimés {100 * np.mean(supprimes[nom]):4.1f} %"
              f" | confinement seul {100 * np.mean(confinement[nom]):5.1f} % ± {100 * np.std(confinement[nom]):.1f}")


def figure_cartes():
    carte = generer_carte(graine=0)
    Q, s = matrice_propagation(carte, p0=0.7), loi_depart(carte)
    verite = simuler(Q, s, essais=8000)[0]
    masque = carte.ravel() != EAU
    predictions = [("simulation (référence)", verite),
                   ("PageRank", pagerank(transition(Q), s)[0]),
                   ("champ moyen", champ_moyen(Q, s)[0])]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    axes[0].imshow(carte, cmap=COULEURS, vmin=0, vmax=3)
    axes[0].set_title("carte (vent vers l'est, 2 ponts)")
    axes[0].legend(handles=[Patch(color=COULEURS(k / 3), label=nom) for k, nom in
                            enumerate(["eau", "prairie", "feuillus", "résineux"])],
                   loc="lower left", fontsize=7)
    for ax, (titre, image) in zip(axes[1:], predictions):
        grille = np.ma.masked_where(~masque.reshape(carte.shape), image.reshape(carte.shape))
        cmap = plt.get_cmap("inferno").copy()
        cmap.set_bad("#9aa0a6")  # eau en gris : à ne pas confondre avec un risque nul
        rho = "" if image is verite else f" (Spearman {spearmanr(image[masque], verite[masque])[0]:.2f})"
        vignette = ax.imshow(grille, cmap=cmap)
        ax.set_title(titre + rho)
        fig.colorbar(vignette, ax=ax, fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("p0 = 0.7 : chaque panneau a sa propre échelle (PageRank somme à 1, "
                 "les autres sont des probabilités)", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/cartes.png", dpi=130)


if __name__ == "__main__":
    figure_cartes()
    experience_comparaison()
    experience_amortissement()
    experience_seuil()
    experience_pare_feu()
    experience_vent()
