# Scoree — scoring de résiliation Telecom

Application Streamlit construite à partir du notebook
`Ciblage_Aleatoire/Scoree_final.ipynb`. Elle reprend son nettoyage,
son exploration, la comparaison de modèles, l’interprétation du score et
le pilotage économique d’une campagne.

## Utiliser l’application

Application en ligne : <https://scoring-telecom-dalinguessan.streamlit.app/>

Dans la barre latérale, fournissez les deux fichiers texte/CSV séparés par des
points-virgules :

- **Historique 2025-12** : contient `flag_resiliation` codé 0/1.
- **Base à scorer 2026-03** : mêmes variables explicatives, sans
  `flag_resiliation`.

L’application valide le format avant de permettre l’analyse. Les bases locales
`Ciblage_Aleatoire/base_telecom_2025_12.txt` et
`Ciblage_Aleatoire/base_telecom_2026_03.txt` sont utilisées par défaut si elles
sont présentes; sur l’instance hébergée, téléversez vos fichiers.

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
GitHub `DALINGUESSAN/scoring-telecom`. Le dépôt exclut les bases télécom et les
notebooks locaux. Les données téléversées sont traitées par le serveur de
l’application; n’utilisez pas de données confidentielles sur une app publique
sans autorisation.

## Limites

La sélection du meilleur modèle sur le test peut surestimer son AUC. Le WOE et
les imputations sont réutilisés tels quels à l’intérieur des plis de validation
croisée, comme dans le notebook. Les scores ne sont pas nécessairement
calibrés; les gains de campagne restent des estimations dépendantes des
hypothèses métier.
