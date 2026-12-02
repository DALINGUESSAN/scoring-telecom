# Scoree — scoring de résiliation Telecom

Application Streamlit construite à partir du notebook
`Ciblage_Aleatoire/Scoree_final.ipynb`. Elle reprend son nettoyage,
son exploration, la comparaison de modèles, l’interprétation du score et
le pilotage économique d’une campagne.

## Utiliser l’application

Application en ligne : <https://scoring-telecom-dalinguessan.streamlit.app/>

Les fichiers par défaut sont intégrés dans `data/` et chargés automatiquement.
Pour essayer d’autres versions, téléversez les deux fichiers texte/CSV dans la
barre latérale :

- **Historique 2025-12** : contient `flag_resiliation` codé 0/1.
- **Base à scorer 2026-03** : mêmes variables explicatives, sans
  `flag_resiliation`.

L’application valide le format avant l’analyse. Les fichiers téléversés
remplacent les versions intégrées pour la session en cours. Pour mettre à jour
les bases par défaut durablement, remplacez les deux fichiers dans `data/` et
redéployez l’application.

## Parcours

- **Tableau de bord** : aperçu, qualité des données et lancement de l’analyse.
- **Profils & qualité** : associations qualitatives, KS, η², Cohen d et
  corrélations sur le train.
- **Comparer les modèles** : AUC test/CV, test exact de McNemar, matrice de
  confusion, courbes ROC, déciles, lift et Gini.
- **Scoring & décision** : scores 2026, PSI, taille de campagne, export CSV et
  gain net selon le coût, la valeur de rétention et l’efficacité supposés.
- **Interprétation** : importance des variables, odds-ratios logistiques,
  arbre lisible et limites de l’analyse.

Les cinq modèles du notebook sont évalués : régression logistique, arbre de
décision, forêt aléatoire, Gradient Boosting et HistGradientBoosting.
Les transformations apprises (imputation, winsorisation et WOE) utilisent
uniquement l’échantillon d’apprentissage avant d’être appliquées au test et à
la base 2026.

## Lancement local

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Tests :

```powershell
python -m pytest
```

## Déploiement

L’application est déployée sur Streamlit Community Cloud depuis le dépôt
GitHub public `DALINGUESSAN/scoring-telecom`. Les fichiers de `data/` sont donc
téléchargeables par toute personne ayant accès au dépôt. N’y placez que des
données dont la publication est autorisée. Les fichiers téléversés sont traités
par le serveur de l’application et ne remplacent pas les valeurs par défaut de
façon persistante.

## Limites

La sélection du meilleur modèle sur le test peut surestimer son AUC. Le WOE et
les imputations sont réutilisés tels quels à l’intérieur des plis de validation
croisée, comme dans le notebook. Les scores ne sont pas nécessairement
calibrés; les gains de campagne restent des estimations dépendantes des
hypothèses métier.
