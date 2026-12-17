# K-means : grains de blé

`main.py` contient notre K-means. `test.py` l'applique au fichier local `seeds.csv`.
Ce parcours utilise uniquement la bibliothèque standard de Python.
`kaggle.py` et ses dépendances restent disponibles pour l'ancien dataset d'images.

```powershell
python test.py
python test.py --seed 42
```

Les sept mesures numériques sont utilisées pour former trois clusters.
La colonne `grain_variety` est exclue des variables d'apprentissage.
20 % de chaque variété sont réservés à la validation. Les mesures sont
standardisées avec la moyenne et l'écart-type de l'entraînement uniquement,
pour que leurs différentes échelles ne dominent pas les distances.

Après l'apprentissage, chaque cluster reçoit la variété majoritaire de ses
grains d'entraînement. Cette correspondance est conservée pour évaluer la
validation. Les numéros des clusters sont arbitraires et peuvent changer.

`resultats.csv` contient les grains de validation : numéro de ligne dans le CSV
source (en-tête en ligne 1), mesures originales, variété réelle, cluster et
variété prédite. Le fichier est remplacé à chaque exécution.

Par défaut, la graine est aléatoire. `--seed 42` permet de reproduire à la fois
le découpage et l'initialisation. Options supplémentaires : `--dataset chemin.csv`,
`--output resultats.csv` et `--validation-ratio 0.2`.
