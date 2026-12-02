# Projet de scoring télécom

Application locale en français pour comprendre les analyses, comparer les règles
de ciblage et produire une liste de 2 000 clients.

## Lancer l'application

Depuis la racine du projet, dans PowerShell :

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Les fichiers suivants sont chargés par défaut :

- `Ciblage_Aleatoire\base_telecom_2025_12.txt` : historique avec `flag_resiliation`.
- `Ciblage_Aleatoire\base_telecom_2026_03.txt` : clients à cibler, sans cible connue.

Ils peuvent être remplacés dans la barre latérale par des fichiers texte séparés
par des points-virgules, encodés en Windows-1252, de structure compatible.

## Contenu

- **Analyse des profils** : graphiques interactifs des taux, effectifs et poids
  des modalités ; boîtes à moustaches, histogrammes de densité, courbes
  cumulées et moyennes avec intervalle de confiance pour les variables
  quantitatives.
- **Comparer les règles** : validation croisée de 14 critères simples et de huit
  combinaisons exploratoires sur une cible de 2 000 clients.
- **Comprendre les pipelines** : la page de comparaison explique la fuite de
  données, la validation croisée, l'organisation d'un pipeline par modèle et
  fournit un exemple complet avec `GridSearchCV`.
- **Construire les ciblages** : exports C1 aléatoire, C2 métier, C3 profilé, et
  C4 supervisé facultatif.
- **Rapport de projet** : téléchargement du PDF et de la source LaTeX.

Le C3 respecte la consigne du TD : les critères sont comparés séparément et la
meilleure règle simple est appliquée à 2026. Les combinaisons et le modèle C4
sont distincts et exploratoires.

## Rapport LaTeX

Le rapport est fourni sous `Rapport_Scoring_Telecom_Nguessan.tex`. Avec MiKTeX
et XeLaTeX installés :

```powershell
xelatex -interaction=nonstopmode -halt-on-error Rapport_Scoring_Telecom_Nguessan.tex
xelatex -interaction=nonstopmode -halt-on-error Rapport_Scoring_Telecom_Nguessan.tex
```

La seconde compilation met à jour la table des matières et les références.

## Vérification

Les fonctions de calcul sont testées avec `pytest`. Le rendu de l'application
utilise les tests headless `AppTest` de Streamlit :

```powershell
python -m pytest
```

Les résultats historiques sont des estimations, pas une garantie de performance
future. Les associations statistiques ne démontrent pas de causalité.

## Déployer sur Streamlit Community Cloud

1. Publiez le code dans un dépôt GitHub privé et créez une application sur
   [Streamlit Community Cloud](https://share.streamlit.io/), avec `app.py` comme
   fichier principal.
2. Gardez les fichiers `base_telecom_*.txt` hors du dépôt. Une fois l’application
   ouverte, téléversez les deux bases dans la barre latérale. Elles sont alors
   transmises au serveur de l’application pour les analyses.
3. La base historique doit contenir `flag_resiliation`; la base 2026 ne doit pas
   contenir cette variable et doit avoir les mêmes colonnes explicatives.

Ne téléversez pas de données réelles ou confidentielles vers un service public
sans autorisation. Pour une démonstration publique, utilisez des données
synthétiques.
