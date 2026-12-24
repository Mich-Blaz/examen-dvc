# Examen pour DVC - Formation Techlead MLOPS

=> L'objectif de ce markdown est de justifier certains choix ! 

## Preprocessing et split train test 


Nous faisons face à des données tabulaires mais avec une composante temporelle. L'idée de faire un train test en mélangeant tout sans prendre en compte la date peut amener à des surprises concernant les performances du modèles biaisés par un drift au court du temps. 
```
DESCRIBE DE LA COLONNE DATE:
count                          1817
mean     2017-06-11 10:51:40.715465
min             2017-04-24 00:00:00
25%             2017-05-19 20:00:00
50%             2017-06-10 09:00:00
75%             2017-07-03 12:00:00
max             2017-09-08 15:00:00
``` 

On voit que cela s'étale sur 5 mois à peu près mais l'intérêt ici est surtout de voir la distribution pour garder un ratio entre 70 et 80% 

![Image du cumsum par jour](assets/imgs/cumsum_per_day.png)

ceci est configurable dans le config.yaml mais on pourrait changer par la suite (ce n'est pas vraiment ce qui semble être évalué dans cet examen)

==> Choix de ne pas prendre la date comme une feature

## Remarque

 - Je suis l'énoncé scupuleusement donc je fais seulement processing sclaing sur les features inputs, on pourrait imaginer le faire également sur la sortie pour centréer et mise à l'échelle de l'output y 
 - Je pourrais nettement améliorer le code car je ne gère pas les types d'erreurs. 
 - Il pourrait y avoir de la déduplication de fonctions en les normalisant notamment pour enregistrer des fichiers type joblib ou dataframe
 - Data leakage avec cette approche de construire le data set scalé avant de faire le grid search. On devrait construire plutot une pipeline avec Scaler dedans pour qu'à chaque fold, on prenne pas le elakage entre le fold gardé pour évaluer dans la boucle. 

 On pourrait également voir pour utiliser une métric d'éval précise dans le grid searhc:

 scoring="neg_mean_squared_error"

  - j'aurais pas fait comme ça car la on écrit en dure le modele qu"on selectionne. A la limite un gridsearch qui refit après et engistrer seulement le best estimator

  