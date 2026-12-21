# Analyse des erreurs du CNN v2 (test, 1 502 images)

Généré par `python -m evaluation.error_analysis`.

## Matrice de confusion (lignes : vraie classe, colonnes : classe prédite)

| vraie \ prédite | AKIEC | BCC | BKL | DF | MEL | NV | VASC | total |
|---|---|---|---|---|---|---|---|---|
| **AKIEC** | **37** | 3 | 6 | 3 | 2 | 1 | 0 | 52 |
| **BCC** | 6 | **56** | 4 | 2 | 0 | 2 | 1 | 71 |
| **BKL** | 5 | 7 | **114** | 1 | 13 | 26 | 1 | 167 |
| **DF** | 2 | 1 | 2 | **11** | 1 | 3 | 0 | 20 |
| **MEL** | 4 | 7 | 20 | 1 | **89** | 46 | 0 | 167 |
| **NV** | 1 | 10 | 44 | 2 | 30 | **915** | 2 | 1004 |
| **VASC** | 0 | 0 | 1 | 0 | 2 | 0 | **18** | 21 |

Erreurs : 262 sur 1502 (17.4%).

## Confusions principales

| Vraie | Prédite | Images | Part de la vraie classe |
|---|---|---|---|
| MEL | NV | 46 | 27.5% |
| NV | BKL | 44 | 4.4% |
| NV | MEL | 30 | 3.0% |
| BKL | NV | 26 | 15.6% |
| MEL | BKL | 20 | 12.0% |
| BKL | MEL | 13 | 7.8% |
| NV | BCC | 10 | 1.0% |
| BKL | BCC | 7 | 4.2% |

Les 5 premières confusions regroupent 63% des erreurs ; elles opposent toutes des
lésions pigmentées proches en dermatoscopie (MEL, NV, BKL).

## Que devient un mélanome classé NV ? (46 images)

- 18 sont déjà signalés INCERTAIN par la logique floue (confiance < 40) ;
- 7 de plus sont signalés par le filet de sécurité mélanome (p(MEL) >= 0.15) ;
- 21 restent rendus CLAIR avec la classe NV : ce sont les erreurs dangereuses.

## Erreurs les plus « sûres » (p1 élevé)

| Image | Vraie | Prédite | p1 | Marge | p(MEL) | Confiance floue |
|---|---|---|---|---|---|---|
| ISIC_0025783 | MEL | NV | 0.94 | 0.92 | 0.02 | 87 |
| ISIC_0033216 | MEL | NV | 0.90 | 0.85 | 0.05 | 87 |
| ISIC_0033804 | MEL | NV | 0.90 | 0.84 | 0.06 | 87 |
| ISIC_0028098 | NV | BKL | 0.96 | 0.94 | 0.01 | 87 |
| ISIC_0029026 | NV | BKL | 0.87 | 0.82 | 0.05 | 86 |
| ISIC_0024340 | NV | BKL | 0.73 | 0.55 | 0.01 | 60 |
| ISIC_0029986 | NV | MEL | 0.81 | 0.75 | 0.81 | 77 |
| ISIC_0028010 | NV | MEL | 0.77 | 0.64 | 0.77 | 68 |
| ISIC_0033016 | NV | MEL | 0.75 | 0.55 | 0.75 | 61 |
| ISIC_0030067 | BKL | NV | 0.87 | 0.79 | 0.00 | 86 |
| ISIC_0029289 | BKL | NV | 0.86 | 0.80 | 0.06 | 86 |
| ISIC_0025040 | BKL | NV | 0.82 | 0.72 | 0.10 | 79 |
| ISIC_0031303 | MEL | BKL | 0.77 | 0.64 | 0.13 | 68 |
| ISIC_0033238 | MEL | BKL | 0.68 | 0.51 | 0.17 | 55 |
| ISIC_0033878 | MEL | BKL | 0.67 | 0.39 | 0.28 | 55 |

*Figure : `results/cnn/error_examples.png` (10 images).*
