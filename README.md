# Modélisations mathématiques (R5.Real.12)

KHNAGUI Adam - S5A2

- `tp/` : solutions des trois TP (carnets Jupyter, corrigés puis réexécutés).
- `projet/` : projet personnel, décrit ci-dessous.

## Projet : où un feu de forêt va-t-il brûler, et où couper ?

### Question

Une marche aléatoire de type PageRank, calculée sur une carte de forêt, repère-t-elle
les mêmes zones à risque qu'une simulation de feux ? Et peut-elle guider le placement
de pare-feu ?

Une marche aléatoire suit **un seul chemin**, alors qu'un feu **se propage dans
plusieurs directions à la fois**. La matrice de transition n'est donc qu'une
approximation, et le projet mesure l'écart avec une simulation de référence.

### Modèle

- `feu.py` : carte 60 × 60 (eau, prairie, feuillus, résineux), une rivière traversée par
  deux ponts, un vent. `Q[i, j]` est la probabilité que la case `i` en feu allume la case
  voisine `j` (8 voisins). Les lignes de `Q` ne somment pas à 1.
- `methodes.py` :
  - `simuler` : la **référence**. Monte Carlo, 4000 feux par carte, en tirant les arêtes
    ouvertes puis en cherchant les cases atteignables.
  - `transition` + `pagerank` : `Q` normalisée par lignes, PageRank personnalisé avec
    redémarrage sur les foyers possibles (les cases d'eau sont des puits, comme au TP2).
  - `champ_moyen` : point fixe `p_j = 1 - (1 - s_j) ∏ᵢ (1 - pᵢ Qᵢⱼ)`.
  - `puissance_iteree` : rayon spectral de `Q` (TP1), `sans_retour` : matrice « sans retour
    en arrière » pour tester un seuil.
- `tests.py` : PageRank contre networkx (écart 1.7e-12), rayon spectral contre scipy,
  chaîne de 3 cases dont le résultat se calcule à la main (1, 0.5, 0.25).
- `experiences.py` : toutes les expériences et les figures.

### Lancer

```
pip install -r projet/requirements.txt
cd projet
python tests.py          # quelques secondes
python experiences.py    # environ 1 min 30, écrit figures/ et affiche les résultats
```

Les graines sont fixées : les chiffres ci-dessous sont ceux de `resultats.txt`.

### Résultats (5 cartes, moyenne ± écart-type, détail dans `resultats.txt`)

**1. Qui prédit le mieux la simulation ?** Corrélation de Spearman entre prédiction et
fréquence de combustion simulée. `p0` règle la facilité de propagation.

| p0 | surface brûlée moyenne | foyers seuls | PageRank | champ moyen |
|---|---|---|---|---|
| 0.25 | 4 cases | 0.75 | 0.64 | **0.78** |
| 0.5 | 56 cases | 0.68 | 0.74 | **0.90** |
| 0.7 | 223 cases | 0.52 | 0.70 | **0.74** |
| 0.9 | 634 cases | 0.40 | **0.63** | 0.59 |

Le champ moyen est le meilleur jusqu'à `p0 = 0.7`. Quand les grands feux dominent
(`p0 = 0.9`), il le dépasse à peine en moyenne et PageRank passe devant, avec des
écarts-types (0.05 à 0.09) du même ordre que la différence : je ne peux pas affirmer
qu'il y a un vrai changement de classement. PageRank est battu aux feux faibles : il
suit des chemins uniques, alors que de petits feux s'étalent surtout autour de leur foyer.

**2. Amortissement (p0 = 0.7).** Le meilleur est 0.95 (Spearman 0.746), contre 0.704 à
0.85 et 0.603 à 0.5. À 0.99, la corrélation retombe à 0.683 et il faut 1770 itérations
au lieu de 35. Un amortissement élevé laisse la marche aller loin, mais trop loin elle
oublie les foyers.

**3. Le rayon spectral prédit-il les grands feux ?** Le rayon de `Q` vaut 1 pour
`p0 ≈ 0.29`, mais les feux de plus de 10 % de la forêt n'apparaissent que vers
`p0 ≈ 0.5` (rayon 1.74). Le critère « rayon > 1 », qui marche pour un arbre de
branchement, **ne donne pas le seuil** sur une grille : les voisines d'une case sont
voisines entre elles, donc `Q` compte les mêmes cases plusieurs fois. La matrice sans
retour en arrière corrige une partie de l'écart (rayon 1.5 au même point) mais pas tout.
Le test sur un arbre vérifie que cette matrice est correcte, pas qu'elle donne le seuil.

**4. Où placer 150 cases de pare-feu (4 % de la carte) ?** Part de la surface
brûlée évitée.

| stratégie | surface évitée | dont effet de barrière seul |
|---|---|---|
| au hasard | 29 % ± 4 | 26 % |
| PageRank | **48 % ± 6** | **39 %** |
| glouton spectral | 38 % ± 5 | 31 % |
| cases les plus brûlées (Monte Carlo) | 29 % ± 3 | 26 % |
| bande droite au milieu | 25 % ± 8 | 22 % |

PageRank place une partie des pare-feu **sur les foyers eux-mêmes** (14.6 % des
départs supprimés, contre 4 % au hasard) : c'est de la prévention, pas du confinement.
La colonne de droite retire cet effet en supprimant les mêmes foyers avant et après
coupe : PageRank reste premier (39 % contre 26 % au hasard).
Le résultat le plus surprenant est que couper les cases qui brûlent le plus
**n'aide pas plus que le hasard**. Mon hypothèse, que je n'ai pas testée, est que ces
cases forment un bloc dense au cœur des massifs, que le feu contourne, alors qu'un
pare-feu utile doit couper un passage.

**5. Vent.** Sans vent, les feux sont très grands (2848 cases) ; un vent fort les réduit
(24 cases) parce que la probabilité contre le vent est écrasée. Le champ moyen reste
meilleur que PageRank dans les trois cas, mais l'ordre 0.84, 0.74, 0.92 n'est pas
monotone et je ne l'explique pas.

### Limites

- Les données sont **simulées** : la carte, les probabilités et les foyers sont inventés.
  Rien ne prouve que ces conclusions valent pour une vraie forêt, et `p0` n'est pas calibré.
- Une seule taille de grille (60 × 60) et cinq cartes : les écarts-types sont donnés, mais
  certains classements (expérience 1, `p0 = 0.9`) sont dans le bruit.
- Le seuil de l'expérience 3 est lu sur une grille finie avec un critère arbitraire (10 %
  de la forêt) ; un autre critère décalerait le point.
- Le champ moyen suppose les voisines indépendantes et surestime donc : il classe bien mais
  ses valeurs absolues sont fausses (visible sur `figures/cartes.png`, où il sature).
- Sur la figure, PageRank dessine des traînées horizontales sur les deux lignes de routes :
  c'est l'effet du redémarrage sur les foyers, pas un phénomène physique.

### Usage de l'IA

J'ai utilisé Claude Code pour écrire le code, lancer les expériences et rédiger la
première version de ce README. Ce qui est vérifié par les tests : PageRank contre networkx,
rayon spectral contre scipy, une chaîne à résultat connu. Le reste (interprétations,
hypothèses de la section 4) vient des sorties de `experiences.py`, relues par moi.
