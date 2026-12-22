# Apprendre des avis de l'utilisateur (LearningAgent)

Après chaque analyse, l'interface demande si la réponse est correcte. Si elle ne l'est pas,
l'utilisateur donne la bonne classe. Un sixième agent étudie cet avis et décide s'il en apprend quelque
chose. Cet agent n'est pas demandé par le cahier des charges : il s'ajoute aux agents obligatoires sans
rien changer à leur rôle.

## Méthode : une mémoire des cas relus

Le CNN entraîné (EfficientNetB0) n'est **pas** modifié. Il transforme une image en 1 280 caractéristiques,
puis en 7 scores. La mémoire (`learning/memory.py`) ajoute à ces scores une correction :

    scores(image) = scores du CNN + somme sur les cas relus de  noyau(image, cas) × poids(cas)

- Le noyau `exp((cosinus − 1) / 0,2)` vaut 1 pour une image identique et tend vite vers 0. Seules les
  images qui ressemblent à un cas relu changent de réponse.
- Les poids sont appris par régression logistique à noyau, sur l'image relue et son image retournée.
- On réapprend tous les avis à chaque fois, à partir du modèle d'origine : l'ordre ne compte pas, et
  modifier un avis remplace le précédent.

La logique floue reçoit les probabilités corrigées et fonctionne comme avant.

Une autre méthode a été essayée : réentraîner la dernière couche du CNN sur les avis. Elle modifie la
réponse de toutes les images : le gain était plus faible, et le contrôle sur la validation refusait
presque toujours la correction.

## Deux protections

**Contrôle sur la validation.** Avant d'adopter une correction, l'agent la mesure sur les 1 532 images de
validation. Si l'exactitude, l'exactitude équilibrée, le macro F1 ou le rappel du mélanome baissent de plus
de 0,5 point (ou si l'entropie croisée augmente de plus de 2 %), la correction est atténuée, puis refusée.

**Images d'évaluation jamais apprises.** Les images de démonstration viennent du jeu de test : les apprendre
fausserait la note du modèle. L'agent les reconnaît à leur identifiant ISIC, ou à leur empreinte si le
fichier a été renommé. L'avis est noté, mais pas appris. Contrôle de l'empreinte (seuil : 16 bits sur 256) :
300 images sur 300 reconnues après une forte compression ou une réduction de moitié ; moins de 1 % des
images d'entraînement prises à tort pour des images d'évaluation.

Les scores officiels du CNN (`results/cnn/`) sont ceux du modèle **sans** avis.

## Est-ce utile ? Mesures

`python -m evaluation.feedback_check` simule des avis sur des images d'un autre hôpital (Barcelone,
ISIC 2019), que le CNN n'a jamais vues. Il s'y trompe beaucoup : 41 % d'exactitude. Les réglages ont été
choisis sur la validation et sur 760 de ces images ; les scores ci-dessous viennent de 317 autres images,
jamais relues, et du jeu de test HAM10000, mesurés une seule fois. Moyennes de 10 tirages.

| Avis donnés | Images relues bien classées | Autres images du même hôpital | Leurs mélanomes reconnus | Test HAM10000 | Rappel mélanome, test |
|---|---|---|---|---|---|
| aucun | environ 40 % | 41,0 % | 17,2 % | 82,6 % | 52,7 % |
| 10 | 100 % | 42,4 % | 19,8 % | 82,7 % | 53,2 % |
| 50 | 94 % | 44,3 % | 25,0 % | 82,2 % | 55,2 % |
| 200 | 93 % | **47,8 %** | 37,2 % | 81,2 % | 57,4 % |
| 700 | 77 % | 49,0 % | 36,2 % | 81,3 % | 58,0 % |

Avec 30 % d'avis volontairement faux, le gain est un peu plus faible (46,7 % au lieu de 47,8 % pour
200 avis) et le test HAM10000 ne baisse pas davantage (81,5 %).

Détails : `results/learning/feedback_check.json`.

## Limites

- Quelques avis corrigent les images relues et celles qui leur ressemblent beaucoup, pas le modèle entier.
  Il faut des dizaines d'avis pour un gain visible sur d'autres images.
- La ressemblance porte sur toute l'image, pas seulement sur la lésion. Une bonne partie du gain vient des
  images à bord noir, rares dans HAM10000 : avec 200 avis, 34 % à 44 % d'exactitude pour les 179 images à
  bord noir, 50 % à 52 % pour les 138 autres.
- Avec beaucoup d'avis venant d'un autre hôpital, l'exactitude sur HAM10000 baisse d'environ 1,4 point au
  test (l'exactitude équilibrée baisse aussi, le rappel du mélanome monte). Le contrôle sur la validation
  limite cette baisse sans l'empêcher tout à fait.
- Le système croit l'utilisateur : il ne sait pas si un avis est juste. Un avis ne vaut que si le vrai
  diagnostic est connu.
- La carte Grad-CAM explique le CNN d'origine, pas la correction apportée par la mémoire.
- Une image de test recadrée ou retouchée, et renommée, peut échapper au contrôle.

## Démonstration

Ces deux mélanomes, à la forme semblable, ne font pas partie de HAM10000. Le CNN les classe NV (naevus) :
[`ISIC_0055714`](https://isic-archive.s3.amazonaws.com/images/ISIC_0055714.jpg) et
[`ISIC_0062301`](https://isic-archive.s3.amazonaws.com/images/ISIC_0062301.jpg).

1. Analyser les deux images : NV, INCERTAIN.
2. Analyser de nouveau la première, puis « Non, corriger », MEL, « Enregistrer la correction ».
3. « Analyser de nouveau » : la première devient MEL, CLAIR (confiance 86).
4. Analyser la seconde, qui n'a pas été relue : elle devient MEL **aussi**, mais reste INCERTAIN (0,48 contre 0,46).
5. Onglet Apprentissage, « Revenir au modèle d'origine » pour recommencer.

Exemple choisi parce qu'il est parlant : le plus souvent, une seule correction ne change que l'image relue.

## Fichiers

| Fichier | Contenu | Versionné |
|---|---|---|
| `results/reviews/` | avis, copies 224 × 224 des images relues | non |
| `models/adaptation/` | mémoire des cas relus, dernier résultat | non |
| `results/cnn/val_features.npz` | caractéristiques des images de validation | oui |
| `results/eda/evaluation_fingerprints.csv` | empreintes des images de validation et de test | oui |

**Si le CNN est réentraîné**, refaire la référence avec
`python -m evaluation.build_reference --images data/images`. Sans elle, les avis sont enregistrés mais pas
appris, et l'interface l'indique. Une fois la référence refaite, les anciens avis sont réappris au prochain avis.
