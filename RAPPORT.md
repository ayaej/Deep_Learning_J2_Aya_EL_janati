# RAPPORT.md — Bureau d'Analyse Terrestre, Partie 2 (Deep Learning)

Même transmission qu'en Partie 1 (`releves_klaxo3.csv`, 88 875 lignes, 88 679 exploitables —
le rappel des 196 lignes à part reste valable, je ne le refais pas ici). Ce rapport suit
`analyse.py`, phase par phase.

## Acte 1 : l'héritage

### Phase 0 : refaire les calculs du disparu

**Quelle date j'utilise, et pourquoi.** Deux dates existent : `datetime` (l'observation) et
`date_posted` (le traitement administratif par le Bureau, parfois des années plus tard — vu en
Partie 1, phase 8). Le dossier du disparu parle du comportement des témoins un jour donné
("la population regarde le ciel ce jour-là") : seule la date d'observation dit quel jour les
gens avaient les yeux au ciel. J'utilise donc `datetime`.

**Fenêtre retenue.** Le dossier annonce "8 894 jours, de 1990 à 2014". En cherchant quelle
date de fin donne exactement 8 894 jours depuis le 1er janvier 1990, je tombe sur le
**8 mai 2014** — qui est très exactement la dernière date d'observation présente dans tout le
fichier. Le disparu a donc borné son analyse à `[1990-01-01, 2014-05-08]`, en écartant
7 178 relevés antérieurs à 1990 (des souvenirs racontés des décennies plus tard, le même
phénomène de décalage `datetime` / `date_posted` qu'en Partie 1). Je reprends exactement cette
fenêtre pour retomber sur ses chiffres.

Les quatre affirmations du dossier, reproduites :

| Affirmation du dossier | Valeur reproduite | Question à laquelle ça répond |
|---|---|---|
| 8 894 jours, 1990-2014 | 8 894 jours (1990-01-01 → 2014-05-08) | Sur quelle période le calcul porte |
| 9,2 relevés/jour en moyenne | 81 501 relevés / 8 894 jours = **9,16** | Le volume moyen quotidien sur la fenêtre |
| Le 4 juillet : 51 | Moyenne sur 1990-2013 (24 années pleines, zéros compris) = 50,75 → **51** | Le volume moyen un 4 juillet précis |
| Samedi 17,7 %, lundi 12,6 % | Samedi **17,7 %**, lundi **12,6 %** | La part de chaque jour de semaine dans le total |
| Juillet 11,3 %, février 6,2 % | Juillet **11,3 %**, février **6,2 %** | La part de chaque mois dans le total |
| Croissance continue d'année en année | Tendance haussière nette (293 en 1990 → 7 924 en 2012), **mais pas strictement continue** : 8 années pleines reculent quand même par rapport à la précédente (1991, 1996, 2000, 2005, 2006, 2009, 2010, 2013) | La forme générale de la courbe |

Tous les chiffres du dossier tombent juste — y compris le "51" du 4 juillet, qui n'est pas une
moyenne sur les seules années où un 4 juillet a été signalé, mais sur les **24 années pleines**
de la fenêtre (1990 à 2013), zéros compris pour les années sans aucun signalement ce jour-là.
Une seule nuance : "croît continûment" décrit bien la tendance d'ensemble, mais pas un fait
vérifié année par année — la hausse marque le pas ou recule 8 fois sur 24 ans.

**Chiffres supplémentaires demandés :**

- Maximum de relevés en une seule journée sur toute la transmission : **206**, le
  **4 juillet 2010**. Le record absolu de tout le fichier est un 4 juillet.
- Rang du 4 juillet dans le classement des journées les plus chargées : **1er** (2010),
  puis 3ᵉ (2012, 191), 4ᵉ (2013, 180), 5ᵉ (2011, 155)...

Top 10 des journées les plus chargées :

| Rang | Date | Relevés |
|---|---|---|
| 1 | 2010-07-04 | 206 |
| 2 | 1999-11-16 | 195 |
| 3 | 2012-07-04 | 191 |
| 4 | 2013-07-04 | 180 |
| 5 | 2011-07-04 | 155 |
| 6 | 2009-09-19 | 129 |
| 7 | 2014-01-01 | 99 |
| 8 | 2013-12-31 | 96 |
| 9 | 2004-10-31 | 94 |
| 10 | 2009-07-04 | 88 |

La ligne 2 confirme très exactement l'objection du Conseil en phase 1 : "un certain soir de
novembre, 195 personnes ont signalé quelque chose" — c'est le 16 novembre 1999, juste derrière
le record du 4 juillet.

![Volume annuel de relevés](phase0_volume_annuel.png)

### Phase 1 : le chiffre était vrai, la flotte est perdue

**1. Ce que le chiffre du 4 juillet disait réellement, et ce qu'il n'a jamais dit.**

Le chiffre "51 relevés en moyenne un 4 juillet, contre 9,2 en moyenne le reste de l'année" dit
une seule chose, mesurée : ce jour-là, plus de gens qu'à l'ordinaire écrivent un témoignage
d'observation. Il ne dit strictement rien sur *pourquoi*. Le dossier du disparu choisit une
explication — "la population est habituée à voir des choses ce jour-là et n'y prêtera pas
attention" — mais ce même chiffre en autorise au moins deux ou trois autres, tout aussi
compatibles avec les données :

- **Explication feux d'artifice.** Le 4 juillet est le soir de feux d'artifice aux États-Unis
  (79 % des relevés du fichier), qui pèsent 4 relevés sur 5. Plus de gens sont dehors, dans le
  noir, le nez en l'air, *à cause* des feux d'artifice — pas malgré eux. Sur les 1 272 relevés
  du 4 juillet (tous les ans confondus), **126 (9,9 %) mentionnent explicitement le mot
  "firework"** dans leur témoignage. Cette explication dit l'inverse de celle du disparu : les
  témoins ne sont pas moins vigilants ce soir-là, ils sont *plus nombreux à regarder le ciel en
  cherchant justement quelque chose d'inhabituel dedans* — le pire soir possible pour se cacher,
  pas le meilleur.
- **Explication météo/saison.** Début juillet, soirée chaude, jour férié : plus de monde dehors
  tard le soir, tous phénomènes célestes confondus, sans lien avec une quelconque
  "accoutumance". Le pic de juin-août dans la courbe mensuelle (juillet 11,3 %, août 10,5 %,
  contre février 6,2 %) est cohérent avec un simple effet saisonnier — les gens sortent plus
  l'été, peu importe la date exacte.
- **Explication confusion active.** Le 4 juillet est justement le soir où les témoins sont
  *entraînés* à distinguer un feu d'artifice d'autre chose, et à l'écrire quand ce n'en est pas
  un (voir relevé n°1 ci-dessous) — ce qui suppose une vigilance accrue, pas une baisse de garde.

Le comptage ne permet de trancher entre aucune de ces histoires : il mesure un volume, pas une
cause.

**2. Trois relevés du 4 juillet, recopiés tels quels, choisis pour montrer ce qu'un comptage ne
verra jamais.**

> **1997-07-04, Elmwood (IL), forme *light*** — *"Unusual object descended from clouds. Not a
> firework, never came up from the ground."*
> → Ce témoin compare activement ce qu'il voit à un feu d'artifice et l'écarte explicitement.
> Un comptage voit "un relevé de plus le 4 juillet" ; il ne voit pas que ce témoin était en
> train de *distinguer*, pas de se laisser distraire.

> **2010-07-04, Lakewood (WA), forme *cylinder*** — *"4th of July Glowing objects floating among
> fireworks in Lakewood, WA ((NUFORC Note: Possible party lanterns? PD))"*
> → Un employé du Bureau (NUFORC) a lui-même ajouté une explication mondaine probable
> (lanternes de fête). Un comptage additionne ce relevé à tous les autres, sans savoir qu'il
> porte déjà, dans son propre texte, sa réfutation la plus probable.

> **2005-07-04, Fort Walton (FL), forme *fireball*** — *"((HOAX)) It looked like a slow-moving
> fireball."*
> → Marqué canular par le Bureau lui-même (voir Partie 1, phase 3). Un comptage brut de "51
> relevés le 4 juillet" inclut des canulars assumés au même titre que des observations sérieuses
> : le nombre ne fait aucune différence entre les deux.

**3. La commande à passer au Conseil.**

Un système qui **lit** chaque témoignage — plutôt que de se contenter de les compter — pourrait
trancher une question que le comptage ne tranchera jamais : *pour chaque relevé du 4 juillet,
le texte lui-même indique-t-il une explication mondaine (feu d'artifice, lanterne, canular
assumé) ou décrit-il une observation que le témoin dit avoir activement écartée de ces
explications ?*

Formulée comme une tâche :
- **Entrée** : le texte du témoignage (`comments`), un relevé à la fois.
- **Sortie** : une classe parmi {explication mondaine mentionnée dans le texte, observation
  activement distinguée d'une explication mondaine, ni l'un ni l'autre}.

C'est exactement le type de tâche que le reste de ce rapport va construire — en commençant,
plus modestement, par une tâche voisine où le fichier fournit déjà la bonne réponse pour
vérifier : retrouver la forme (`shape`) que le témoin a observée à partir de son seul texte.
