# Hackathon Grippe - Dashboard Streamlit

Tableau de bord interactif pour explorer la couverture vaccinale grippe, croiser les tensions sanitaires (urgences / SOS Medecins) et identifier les territoires a prioriser. L'application Streamlit agrege plusieurs fichiers CSV fournis pendant le hackathon et propose des visualisations, exports CSV et une projection lineaire de la couverture.

## Fonctionnalites principales
- Vue France: indicateurs nationaux, evolution annuelle, objectifs parametres, top 10 des departements en retard et carte choropleth.
- Vue territoires: courbes detaillees par departement et segment vaccinal, avec telechargement de la serie.
- Ciblage prioritaire: ranking des departements croisant taux de couverture et passages aux urgences.
- Impact & scenarios: comparaison couverture vs tensions sanitaires par departement et annee commune.
- Donnees brutes: consultation et export des tables chargees.
- Previsions: projection lineaire (sklearn) configurable par horizon et granularite (France ou departement).

## Structure du projet
- `app/` : code Streamlit (pages, chargement des donnees, calculs KPI, projection).
- `data_raw/` : fichiers sources CSV/GeoJSON fournis (non commits publics).
- `data_clean/` : dossier de sortie pour eventuels jeux transformes.
- `notebooks/` : analyses exploratoires et scripts ponctuels.
- `requirements.txt` : dependances Python du dashboard.

## Jeux de donnees utilises
- Couvertures vaccinales (France, regions, departements) : `couvertures-*.csv`.
- Tensions sanitaires (urgences, SOS Medecins) : `grippe-passages-*.csv`.
- Donnees IQVIA actes/doses : `doses-actes-2023.csv`, `doses-actes-2024.csv`.
- GeoJSON des departements pour la carte : `departements.geojson`.
- Autres sources brutes eventuelles : `Openhealth_S-Grippal.csv`, `ensemble.xls`.
Placer ces fichiers dans `data_raw/` avant de lancer l'application.

## Prerequis
- Python 3.10 ou plus recent.
- Acces aux fichiers CSV/GeoJSON cites ci-dessus.
- (Optionnel) make ou hatch pour automatiser l'environnement virtuel, sinon instructions ci-dessous.

## Installation locale
Depuis la racine du projet :

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sous Windows PowerShell, activer l'environnement virtuel avec :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

## Lancer le dashboard
```bash
streamlit run app/streamlit_app.py
```
La commande affiche une URL locale (par defaut http://localhost:8501) a ouvrir dans un navigateur recent.

## Navigation rapide
- **France** : objectifs, evolution annuelle, export CSV, carte choropleth (necessite `departements.geojson`).
- **Regions / Departements** : selection d'un segment vaccinal et d'un territoire, courbe annuelle + export CSV.
- **Ciblage prioritaire** : top 10 des departements a renforcer base sur la fonction `rank_departements`.
- **Impact & Scenarios** : correlation couverture vs urgences/SOS, selection de l'annee et de l'indicateur de tension.
- **Donnees brutes** : tables mises a disposition en mode exploration rapide.
- **Previsions** : projection lineaire via `forecast_coverage`, avec horizon (1-5 ans) et R2 affiche si disponible.

## Developpement
- Adapter/ajouter des donnees : completer `data_raw/` ou utiliser les notebooks pour nettoyer puis export vers `data_clean/`.
- Personnalisation des graphiques : modifier `app/charts.py` ou la configuration Plotly directement dans `streamlit_app.py`.
- Modeles de projection : `app/prediction.py` contient la logique de tendance lineaire (facilement extensible).

Pour toute modification, relancer `streamlit run app/streamlit_app.py` ou utiliser `streamlit run --server.runOnSave true` pour le rechargement automatique.
