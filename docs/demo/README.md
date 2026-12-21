# Images de la démonstration

Liste : [`demo_images.csv`](demo_images.csv) (générée par `python -m evaluation.demo_images`).
Les images elles-mêmes ne sont pas versionnées (licence HAM10000 CC BY-NC 4.0, taille) :

```bash
# 1. Récupérer les images de test HAM10000 dans data/ham_subset/ (ISIC_xxxxxxx.jpg), au choix :
#    - HAM10000_images_part_1.zip (Harvard Dataverse, doi 10.7910/DVN/DBW86T, ou Kaggle) ;
#    - l'archive publique ISIC, mêmes identifiants :
#      https://isic-archive.s3.amazonaws.com/images/ISIC_0025780.jpg (copies recompressées,
#      probabilités très proches : même classe prédite pour 39 images sur 40 contrôlées)
# 2. Copier et préparer les images de la démo dans data/demo/ :
python -m evaluation.demo_images --images data/ham_subset
```

| Fichier (`data/demo/`) | Vraie classe | Rôle |
|---|---|---|
| `<CLASSE>_net_<id>.jpg` (7) | chaque classe | cas net : p1 le plus élevé parmi les images de test bien classées |
| `<CLASSE>_median_<id>.jpg` (7) | chaque classe | cas plus difficile : p1 médian |
| `MEL_ambigu_ISIC_0028442.jpg` | MEL | probabilités proches : INCERTAIN, réanalyse unique |
| `NV_filet_melanome_ISIC_0024608.jpg` | NV | CLAIR pour le flou, mais p(MEL) = 0,20 : filet de sécurité mélanome |
| `deforme_floue_…`, `deforme_sombre_…`, `deforme_surexposee_…` | NV | rejet par le QualityAgent |
| `pas_une_image.jpg` | | fichier texte renommé : rejet |

## Test complet avec le vrai CNN (18/12/2026)

`spade run`, puis `python -m evaluation.end_to_end` (les 4 agents réels, CNN v2) :
**20 réponses conformes sur 20** (`results/e2e/e2e_results.csv`).

| Image | Réponse | Classe | Confiance | Statut | Réanalyse | Remarque |
|---|---|---|---|---|---|---|
| AKIEC net / médian | FINAL_RESULT | AKIEC / AKIEC | 86,8 / 18,2 | CLAIR / INCERTAIN | non / oui | |
| BCC net / médian | FINAL_RESULT | BCC / BCC | 55,0 / 55,0 | CLAIR / CLAIR | non | qualité 0,56 pour l'image nette |
| BKL net / médian | FINAL_RESULT | BKL / **NV** | 86,8 / 43,5 | CLAIR / CLAIR | non / oui | le médian devient une erreur (voir plus bas) |
| DF net / médian | FINAL_RESULT | DF / DF | 86,8 / 55,0 | CLAIR / INCERTAIN | non | médian : filet mélanome (p(MEL) = 0,15) |
| MEL net / médian | FINAL_RESULT | MEL / MEL | 86,6 / 41,5 | CLAIR / CLAIR | non | |
| NV net / médian | FINAL_RESULT | NV / NV | 85,4 / 66,8 | CLAIR / CLAIR | non | |
| VASC net / médian | FINAL_RESULT | VASC / VASC | 86,8 / 64,3 | CLAIR / CLAIR | non | |
| MEL ambigu | FINAL_RESULT | BKL | 17,1 | INCERTAIN | oui | + filet mélanome (p(MEL) = 0,33) |
| NV filet mélanome | FINAL_RESULT | NV | 57,2 | INCERTAIN | non | filet mélanome (p(MEL) = 0,20) |
| floue / sombre / surexposée | IMAGE_REJECTED | | | | | netteté 2,8 / luminosité 20 / luminosité 242 |
| pas une image | IMAGE_REJECTED | | | | | « Fichier illisible ou non-image » |

Les images utilisées viennent de l'archive ISIC (recompressées) : leurs probabilités diffèrent un peu
de celles de `results/cnn/test_predictions.csv` (écart médian 0,01). C'est pourquoi le BKL « médian »
est classé NV ici alors qu'il était bien classé dans le fichier de prédictions.

**Temps d'analyse** (exigence : moins de 10 s par image), mesuré vu de l'interface, du message
ANALYZE_IMAGE à la réponse : **0,36 s en moyenne, 0,85 s au maximum** (0,71 s en moyenne avec
réanalyse, 0,15 s pour un rejet). Chargement du modèle : 5,5 s, une seule fois au démarrage des
agents. Mesuré sur le processeur (sans GPU) de la machine de test de Claude ; à refaire sur le
portable de démonstration avec la même commande.

## Déroulé proposé pour la démo (3 minutes)

1. `NV_net` : cas CLAIR, niveau High, journal des messages (≈ 30 s).
2. `MEL_ambigu` : INCERTAIN, l'agent Décision demande la réanalyse (2 CLASSIFY dans le journal).
3. `NV_filet_melanome` : CLAIR pour le flou mais signalé « mélanome possible » par le filet.
4. `deforme_floue` puis `pas_une_image` : rejets par le QualityAgent, avec le motif.
5. Agent éteint : `python -m agents.demo_scenarios` (agents simulés, arrêter d'abord `run_agents`) montre le scénario 5, ERROR explicite après le timeout.
6. Onglet « Explorateur flou » : montrer les règles activées pour le cas ambigu.
