# Bureau d'Analyse Terrestre — la salle de lecture (Deep Learning, PyTorch)

Suite de l'analyse des relevés de la sonde Klaxo-3 : construction d'un détecteur de forme à
partir du texte des témoignages (`comments`), du perceptron multicouche jusqu'à l'attention
codée à la main, puis réutilisation d'un modèle de langue pré-entraîné.

## Lancer l'analyse

```bash
pip install pandas numpy matplotlib torch
python3 analyse.py
```

Le script télécharge `releves_klaxo3.csv` (~15 Mo, non versionné) s'il est absent, puis rejoue
toute l'analyse phase par phase. Voir `RAPPORT.md` pour le détail de chaque décision.
