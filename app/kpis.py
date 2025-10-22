import pandas as pd

def _last_value(series: pd.Series):
    s = series.dropna()
    return float(s.iloc[-1]) if len(s) else None

def kpi_couverture(couv: pd.DataFrame, niveau="france"):
    scope = couv[couv.get("niveau_geo", "france") == niveau].copy()
    kpi = {"taux_couverture_recent": None, "variation_points": None}

    if "taux_couverture" not in scope.columns or scope["taux_couverture"].dropna().empty:
        return kpi

    if "date" in scope.columns and scope["date"].notna().any():
        scope = scope.sort_values("date")
        vals = scope["taux_couverture"].dropna()
        kpi["taux_couverture_recent"] = _last_value(vals)
        if len(vals) >= 5:
            kpi["variation_points"] = round(vals.iloc[-1] - vals.iloc[-5], 2)
    else:
        # Pas de date: on prend juste la dernière valeur non nulle
        kpi["taux_couverture_recent"] = _last_value(scope["taux_couverture"])

    return kpi

def rank_departements(couv: pd.DataFrame, urg: pd.DataFrame, top_n=10):
    # Prendre uniquement le niveau 'departement'
    dep_couv = couv[couv.get("niveau_geo","")== "departement"].copy()
    dep_urg  = urg[urg.get("niveau_geo","")== "departement"].copy()

    if dep_couv.empty or dep_urg.empty:
        return None

    # Détecter des clés possibles, puis garder l'INTERSECTION présente dans les deux jeux
    candidate_keys = [
        "code_departement", "nom_departement",
        "département_code", "département",  # au cas où le renommage n’a pas eu lieu
        "departement_code", "departement",  # versions sans accents
        "code_dep", "dep_code", "dep"
    ]
    keys_couv = [k for k in candidate_keys if k in dep_couv.columns]
    keys_urg  = [k for k in candidate_keys if k in dep_urg.columns]
    common = [k for k in keys_couv if k in keys_urg]

    # Si plusieurs clés communes, on en garde une (priorité code puis nom)
    priority = ["code_departement","département_code","departement_code",
                "nom_departement","département","departement"]
    key = next((k for k in priority if k in common), None)
    if key is None:
        # Dernier recours : aucune clé commune -> on abandonne proprement
        return None

    def last_by(df, val_col):
        """Récupère la dernière ligne par département.
        Ordre de priorité: date -> année -> dernière ligne du groupe."""
        if val_col not in df.columns:
            return None
        tmp = df.copy()

        if "date" in tmp.columns and tmp["date"].notna().any():
            srt = tmp.sort_values("date")
            idx = srt.groupby(key)["date"].idxmax()
        else:
            ycol = next((c for c in ["annee","année","year"] if c in tmp.columns), None)
            if ycol:
                tmp[ycol] = pd.to_numeric(tmp[ycol], errors="coerce")
                srt = tmp.sort_values(ycol)
                idx = srt.groupby(key)[ycol].idxmax()
            else:
                idx = tmp.groupby(key).tail(1).index

        idx = [i for i in idx if pd.notna(i)]
        if not len(idx):
            return None
        return tmp.loc[idx, [key, val_col]]

    last_couv = last_by(dep_couv, "taux_couverture") if "taux_couverture" in dep_couv.columns else None
    last_urg  = last_by(dep_urg,  "passages_urgences") if "passages_urgences" in dep_urg.columns else None
    if last_couv is None or last_urg is None:
        return None

    merged = last_couv.merge(last_urg, on=key, how="inner")
    if merged.empty:
        return None

    u = merged["passages_urgences"].fillna(0)
    merged["score_priorite"] = (-merged["taux_couverture"].fillna(0)) + (u / (u.max() if u.max() else 1))
    # Renommer la clé en plus lisible si besoin
    pretty_key = "Département"
    if key in ["nom_departement","département","departement"]:
        merged.rename(columns={key: pretty_key}, inplace=True)
    elif key in ["code_departement","département_code","departement_code","code_dep"]:
        merged.rename(columns={key: pretty_key}, inplace=True)

    return merged.sort_values("score_priorite", ascending=False).head(top_n)
