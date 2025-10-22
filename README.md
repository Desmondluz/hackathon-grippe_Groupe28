# Hackathon Grippe – Dashboard (Streamlit)

## Lancer en local
```bash
cd /mnt/data/hackathon-grippe
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip -r requirements.txt
streamlit run app/streamlit_app.py
```

Les données brutes sont dans `data_raw/` (copiées depuis tes fichiers). Les tables nettoyées iront dans `data_clean/` si besoin.
