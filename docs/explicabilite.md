# Explicabilité : carte de chaleur Grad-CAM (ExplainabilityAgent)

L'agent répond à la question : **quelles zones de l'image ont compté pour la classe prédite ?**
Il couvre l'exigence optionnelle F11 du cahier des charges.

## Méthode

Grad-CAM (Selvaraju et al., 2017), dans `explainability/gradcam.py` :

1. on récupère les cartes de la dernière couche convolutive d'EfficientNetB0 (7 × 7 × 1280) ;
2. on calcule le gradient du score de la classe (avant softmax) par rapport à ces cartes ;
3. la moyenne du gradient donne le poids de chaque carte ; on garde la partie positive de la somme ;
4. la carte est agrandie en 224 × 224, ramenée dans [0, 1], puis superposée à l'image par l'interface.

La couche est trouvée automatiquement : un modèle réentraîné fonctionne sans rien changer.

## Place dans le système multi-agents

Le Coordinateur envoie `GENERATE_HEATMAP` juste après la classification, puis poursuit avec l'agent
Décision sans attendre. L'agent possède sa propre copie du modèle. Il est facultatif : s'il est arrêté
ou en erreur, le résultat est envoyé sans carte. Il ne modifie ni la classe, ni la confiance, ni le statut.

## Les cartes sont-elles fiables ?

Mesures faites avec `python -m evaluation.heatmap_check` (détails : `results/xai/heatmap_check.json`),
images de l'archive ISIC, CNN v2 avec température calibrée.

**Fidélité.** Sur 191 images de test (30 par classe au plus), on efface 15 % de l'image et on mesure la
chute moyenne de la probabilité de la classe prédite (0,73 au départ) :

| Zone effacée | Chute moyenne |
|---|---|
| zone la plus chaude de la carte | **0,42** |
| disque au centre, même surface | 0,39 |
| même forme, placée au hasard | 0,15 |

La zone chaude compte donc bien plus qu'une zone au hasard (vrai pour 90 % des images). L'écart avec le
disque central est faible (55 % des images) : les lésions de HAM10000 sont presque toujours centrées.

**Alerte « bord ».** L'agent signale les images dont le point le plus chaud est dans le cadre extérieur
(15 % par côté), donc probablement hors de la lésion :

| Taux d'erreur du CNN | Avec alerte | Sans alerte |
|---|---|---|
| Validation (1 532 images) | 41 % (24 / 58) | 17 % |
| Test (1 502 images) | **45 %** (32 / 71) | 16 % |
| Test, décisions CLAIR seulement | 28 % (9 / 32) | 12 % |

L'alerte est rare (5 % des images de test), mais le CNN s'y trompe presque trois fois plus souvent.

Exemple : `MEL_ambigu_ISIC_0028442` (démo) est un mélanome classé BKL ; la carte montre que le CNN
regarde surtout un pli de peau au bord de l'image.

## Limites

- La carte est grossière (7 × 7 à l'origine) : elle indique une région, pas un contour.
- Elle dit **où** le CNN regarde, pas **pourquoi**, et une carte bien centrée ne prouve pas que la classe est juste.
- L'alerte ne détecte que 32 des 262 erreurs du test, et ses taux parmi les cas CLAIR reposent sur peu d'images.
- Après une réanalyse, la carte explique l'image d'origine, pas l'image retournée.
- En mode `--mock-cnn`, la carte est simulée et l'interface l'indique.
