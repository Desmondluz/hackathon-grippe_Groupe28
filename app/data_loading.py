import pandas as pd
from pathlib import Path
import re

# --- helpers --------------------------------------------------------------

def find_first(colnames, patterns):
    """Retourne la première colonne dont le nom (minuscule) matche un des regex."""
    low = {c: c.lower() for c in colnames}
    for pat in patterns:
        rx = re.compile(pat)
        for c, lc in low.items():
            if rx.search(lc):
                return c
    return None

def find_any(colnames, patterns):
    out = []
    low = {c: c.lower() for c in colnames}
    for pat in patterns:
        rx = re.compile(pat)
        for c, lc in low.items():
            if rx.search(lc) and c not in out:
                out.append(c)
    return out

DATA_DIR = Path(__file__).resolve().parent.parent / "data_raw"

def _read_csv_smart(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    except Exception:
        try:
            return pd.read_csv(path, sep=";", encoding="utf-8")
        except Exception:
            try:
                return pd.read_csv(path, sep=";", encoding="latin-1")
            except Exception:
                return pd.read_csv(path, sep=",", encoding="latin-1")

def _standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def _coerce_date(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1) Colonne 'date' directe ?
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        return df

    # 2) 'periode' ou similaire (ex: '2024-S41', 'S41-2024', '2024W41', '41/2024', etc.)
    per = find_first(df.columns, [r"^periode|^période|^period"])
    if per:
        s = df[per].astype(str).str.upper().str.replace("W", "S", regex=False).str.replace(" ", "", regex=False)
        # Cas '2024-S41'
        m1 = s.str.contains(r"^\d{4}-?S\d{1,2}$")
        df.loc[m1, "date"] = pd.to_datetime(s[m1].str.replace("-", "", regex=False), format="%Y%SZ", errors="coerce")
        # Cas 'S41-2024'
        m2 = s.str.contains(r"^S\d{1,2}-?\d{4}$")
        df.loc[m2, "date"] = pd.to_datetime(s[m2].str.replace("S", "", regex=False).str.replace("-", "", regex=False).str[::-1], errors="coerce")
        # Fallback parse libre
        if "date" not in df.columns or df["date"].isna().all():
            df["date"] = pd.to_datetime(s, errors="coerce")
        return df

    # 3) année + semaine
    y = find_first(df.columns, [r"annee|année|an|year"])
    w = find_first(df.columns, [r"semaine|week|sem"])
    m = find_first(df.columns, [r"mois|month"])
    if y is not None and w is not None:
        tmp = df[y].astype(str) + "-W" + df[w].astype(str).str.zfill(2) + "-1"
        df["date"] = pd.to_datetime(tmp, errors="coerce")
        return df
    # 4) année + mois
    if y is not None and m is not None:
        tmp = df[y].astype(str) + "-" + df[m].astype(str).str.zfill(2) + "-01"
        df["date"] = pd.to_datetime(tmp, errors="coerce")
        return df

    # 5) rien trouvé → colonne vide pour ne pas crasher
    df["date"] = pd.NaT
    return df


def load_couverture():
    dep = _read_csv_smart(DATA_DIR / "couvertures-vaccinales-des-adolescent-et-adultes-departement.csv")
    reg = _read_csv_smart(DATA_DIR / "couvertures-vaccinales-des-adolescents-et-adultes-depuis-2011-region.csv")
    fr  = _read_csv_smart(DATA_DIR / "couvertures-vaccinales-des-adolescents-et-adultes-depuis-2011-france.csv")

    frames = []
    for df, level in [(dep, "departement"), (reg, "region"), (fr, "france")]:
        # standardise
        df = _standardize_cols(df)
        df = _coerce_date(df)
        df["niveau_geo"] = level

        # --- géo -> noms standard (d’après tes colonnes vues dans le debug)
        if "département_code" in df.columns:
            df.rename(columns={"département_code": "code_departement"}, inplace=True)
        if "département" in df.columns:
            df.rename(columns={"département": "nom_departement"}, inplace=True)
        if "région_code" in df.columns:
            df.rename(columns={"région_code": "code_region"}, inplace=True)
        if "région" in df.columns:
            df.rename(columns={"région": "nom_region"}, inplace=True)

        # --- date -> construire depuis 'année' si pas déjà présent
        if "date" not in df.columns:
            ycol = find_first(df.columns, [r"^annee$|^année$|^year$"])
            if ycol:
                df["date"] = pd.to_datetime(df[ycol].astype(str) + "-01-01", errors="coerce")

        # --- mesurer la couverture grippe : choisir une colonne cible claire
        prefs = [
            "grippe_65_ans_et_plus",
            "grippe_65-74_ans",
            "grippe_75_ans_et_plus",
            "grippe_moins_de_65_ans_à_risque",
            "grippe_résidents_en_ehpad",
            "grippe_professionnels_en_ehpad",
        ]
        chosen = None
        for c in prefs:
            if c in df.columns:
                chosen = c
                break

        if chosen is not None:
            df["taux_couverture"] = pd.to_numeric(
                df[chosen].astype(str).str.replace(",", ".", regex=False),
                errors="coerce"
            )
        # sinon on laisse sans 'taux_couverture' pour ce niveau

        frames.append(df)

    # >>> bien à l’intérieur de la fonction (même indentation que 'frames.append')
    return pd.concat(frames, ignore_index=True, sort=False)


def load_iqvia():
    d23 = _read_csv_smart(DATA_DIR / "doses-actes-2023.csv")
    d24 = _read_csv_smart(DATA_DIR / "doses-actes-2024.csv")
    frames = []
    for df in (d23, d24):
        df = _standardize_cols(df)
        df = _coerce_date(df)

        c_doses = find_first(df.columns, [r"^doses?$", r"nb.*doses?", r"volume.*doses?"])
        c_actes = find_first(df.columns, [r"^actes?$", r"nb.*actes?"])
        if c_doses and c_doses != "doses": df.rename(columns={c_doses: "doses"}, inplace=True)
        if c_actes and c_actes != "actes": df.rename(columns={c_actes: "actes"}, inplace=True)
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)

def load_urgences_sos():
    dep = _read_csv_smart(DATA_DIR / "grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv")
    reg = _read_csv_smart(DATA_DIR / "grippe-passages-urgences-et-actes-sos-medecin_reg.csv")
    fr  = _read_csv_smart(DATA_DIR / "grippe-passages-aux-urgences-et-actes-sos-medecins-france.csv")
    frames = []
    for df, level in [(dep, "departement"), (reg, "region"), (fr, "france")]:
        df = _standardize_cols(df)
        df = _coerce_date(df)
        df["niveau_geo"] = level

        c_dep_code = find_first(df.columns, [r"^code.*dep", r"^dep(code)?$", r"^code_departement$"])
        c_dep_name = find_first(df.columns, [r"^nom.*dep", r"^departement$"])
        c_reg_code = find_first(df.columns, [r"^code.*reg", r"^reg(code)?$", r"^code_region$"])
        c_reg_name = find_first(df.columns, [r"^nom.*reg", r"^region$"])

        if c_dep_code: df.rename(columns={c_dep_code: "code_departement"}, inplace=True)
        if c_dep_name: df.rename(columns={c_dep_name: "nom_departement"}, inplace=True)
        if c_reg_code: df.rename(columns={c_reg_code: "code_region"}, inplace=True)
        if c_reg_name: df.rename(columns={c_reg_name: "nom_region"}, inplace=True)

        c_pass = find_first(df.columns, [r"passage.*urgence|urgences|passages"])
        c_sos  = find_first(df.columns, [r"sos.*medecin|actes.*sos"])
        if c_pass and c_pass != "passages_urgences": df.rename(columns={c_pass: "passages_urgences"}, inplace=True)
        if c_sos and c_sos != "actes_sos": df.rename(columns={c_sos: "actes_sos"}, inplace=True)

        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)

