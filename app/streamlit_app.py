import re
import json
import unicodedata
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from data_loading import load_couverture, load_iqvia, load_urgences_sos
from kpis import rank_departements
from prediction import forecast_coverage
from sklearn.linear_model import LinearRegression


# ==================== Config & Thème ====================
st.set_page_config(page_title="Hackathon Grippe", layout="wide")
st.title("Optimisation de la stratégie vaccinale – Dashboard 🛡️")
st.caption("Source: jeux fournis – agrégations/analytiques locales (moyennes annuelles).")

# Thème Plotly + petit vernis CSS
px.defaults.template = "plotly_dark"
COLORWAY = ["#7cc5ff", "#ffd166", "#ef476f", "#06d6a0", "#118ab2"]

# Labels lisibles pour les segments + helper
SEGMENT_LABELS = {
    "grippe_65_ans_et_plus": "65 ans et +",
    "grippe_75_ans_et_plus": "75 ans et +",
    "grippe_65_74_ans": "65–74 ans",
    "grippe_moins_de_65_ans_à_risque": "<65 ans à risque",
    "grippe_résidents_en_ehpad": "Résidents EHPAD",
    "grippe_professionnels_en_ehpad": "Professionnels EHPAD",
    "taux_couverture": "Taux de couverture (brut)"
}
def pretty(seg: str) -> str:
    return SEGMENT_LABELS.get(seg, seg)

st.markdown("""
<style>
h1, h2, h3 { letter-spacing: 0.2px; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
.stDataFrame { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

DATA_DIR = Path(__file__).resolve().parents[1] / "data_raw"


# ==================== Utils ====================
def _slug(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def normalise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    slug_to_original, new_cols = {}, []
    for c in df.columns:
        sl = _slug(c) or "col"
        base = sl
        i = 1
        while sl in slug_to_original and slug_to_original[sl] != c:
            i += 1
            sl = f"{base}_{i}"
        slug_to_original[sl] = c
        new_cols.append(sl)
    df.columns = new_cols
    return df, slug_to_original


def pick(mapping: dict, candidates: list[str]) -> str | None:
    for cand in candidates:
        sl = _slug(cand)
        if sl in mapping:
            return mapping[sl]
    for cand in candidates:
        pref = _slug(cand)
        for sl, orig in mapping.items():
            if sl.startswith(pref):
                return orig
    return None


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def available_segments(df: pd.DataFrame) -> list[str]:
    segs = []
    for c in df.columns:
        if _slug(c).startswith("grippe_") or _slug(c) == "taux_couverture":
            segs.append(c)
    pref = [
        "grippe_65_ans_et_plus", "grippe_75_ans_et_plus", "grippe_65_74_ans",
        "grippe_moins_de_65_ans_à_risque", "grippe_résidents_en_ehpad",
        "grippe_professionnels_en_ehpad", "taux_couverture"
    ]
    segs_sorted = [c for p in pref for c in segs if _slug(c) == _slug(p)]
    segs_rest = [c for c in segs if c not in segs_sorted]
    return segs_sorted + segs_rest


def find_matching_column(df: pd.DataFrame, reference: str | None) -> str | None:
    if reference is None:
        return None
    target = _slug(reference)
    for col in df.columns:
        if _slug(col) == target:
            return col
    return None


def year_series(df: pd.DataFrame, preferred: str | None = None) -> pd.Series | None:
    if preferred and preferred in df.columns:
        return to_num(df[preferred])
    if "date" in df.columns:
        return pd.to_datetime(df["date"], errors="coerce").dt.year
    for cand in df.columns:
        if _slug(cand) in {"annee", "année", "year"}:
            return to_num(df[cand])
    return None


def find_dep_code_col(df: pd.DataFrame) -> str | None:
    candidates = {
        "code_departement", "departement_code", "département_code",
        "code_dep", "dep_code", "code_dept"
    }
    for col in df.columns:
        if _slug(col) in candidates:
            return col
    for col in df.columns:
        slug = _slug(col)
        if "code" in slug and "dep" in slug:
            return col
    return None


def find_dep_name_col(df: pd.DataFrame) -> str | None:
    candidates = {"nom_departement", "departement", "département"}
    for col in df.columns:
        if _slug(col) in candidates:
            return col
    for col in df.columns:
        slug = _slug(col)
        if "dep" in slug and "code" not in slug:
            return col
    return None


# ==================== Load data ====================
@st.cache_data(show_spinner=False)
def load_all():
    couv = load_couverture()
    iqvia = load_iqvia()
    urg = load_urgences_sos()
    return couv, iqvia, urg


couv_raw, iqvia, urg = load_all()
couv, couv_map = normalise_columns(couv_raw)

YEAR_COL = pick(couv_map, ["année", "annee", "year", "date"])
DEP_COL = pick(couv_map, ["nom_departement", "département", "departement"])
SEGMENTS = available_segments(couv_raw)

tabs = st.tabs([
    "France",
    "Régions / Départements",
    "Ciblage prioritaire",
    "Impact & Scénarios",
    "Données brutes",
    "Prévisions"
])


# ==================== Onglet 1 : France ====================
with tabs[0]:
    st.subheader("Vue France")

    if not SEGMENTS:
        st.error("Aucune métrique de grippe détectée dans le dataset.")
        st.stop()

    colA, colB, colC = st.columns([3, 1, 1])

    # Seg par défaut = 65+ si dispo
    default_seg = "grippe_65_ans_et_plus" if "grippe_65_ans_et_plus" in SEGMENTS else SEGMENTS[0]
    segment = colA.selectbox(
        "Segment suivi",
        SEGMENTS,
        index=SEGMENTS.index(default_seg),
        format_func=pretty  # affiche "65 ans et +" au lieu de "grippe_65_ans_et_plus"
    )

    # Objectif par segment (petit confort)
    default_targets = {
        "grippe_65_ans_et_plus": 75.0,
        "grippe_75_ans_et_plus": 70.0,
        "grippe_65_74_ans": 72.0
    }
    default_target = default_targets.get(segment, 75.0)
    target = colB.number_input("Objectif (%)", min_value=0.0, max_value=100.0,
                               value=float(default_target), step=1.0)

    palette = colC.selectbox("Palette carte", ["Blues", "Viridis", "Cividis", "Plasma", "YlGnBu"], index=0)

    df = couv_raw.copy()
    df[segment] = to_num(df[segment])

    if YEAR_COL is None and "date" in df.columns:
        df["__annee_auto__"] = pd.to_datetime(df["date"], errors="coerce").dt.year
        year_col = "__annee_auto__"
    else:
        year_col = YEAR_COL

    if year_col is not None and year_col in df.columns and df[year_col].notna().any():
        df[year_col] = to_num(df[year_col])
        last_year = df[year_col].max()
        last_val = df.loc[df[year_col] == last_year, segment].mean()

        c1, c2 = st.columns(2)
        c1.metric("Taux de couverture (moyenne dernière année)", f"{last_val:.1f}%" if pd.notna(last_val) else "NA")
        c2.metric("Année", int(last_year) if pd.notna(last_year) else "—")

        serie = (
            df[[year_col, segment]].dropna(subset=[segment])
            .groupby(year_col)[segment].mean().reset_index()
            .rename(columns={year_col: "Année", segment: "Taux (%)"})
            .sort_values("Année")
        )

        if not serie.empty:
            fig = px.line(
                serie, x="Année", y="Taux (%)", markers=True,
                title=f"Couverture vaccinale – France ({pretty(segment)})",
                color_discrete_sequence=COLORWAY
            )
            fig.update_traces(mode="lines+markers", hovertemplate="<b>Année %{x}</b><br>Taux: %{y:.1f} %<extra></extra>")
            fig.update_layout(yaxis_tickformat=".0f", yaxis_title="Taux (%)", title_x=0.0)
            fig.add_hline(
                y=target, line_dash="dash", line_width=2.2,
                line_color="#ffd166", annotation_text=f"Objectif {target:.0f} %",
                annotation_position="top left", annotation_bgcolor="rgba(0,0,0,.5)"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Export de la série France
            st.download_button(
                "Télécharger la série France (CSV)",
                data=serie.to_csv(index=False).encode("utf-8"),
                file_name=f"france_{_slug(segment)}.csv",
                mime="text/csv"
            )
        else:
            st.info("Aucune série exploitable pour la France.")
    else:
        last_val = df[segment].mean()
        c1, c2 = st.columns(2)
        c1.metric("Taux de couverture (moyenne globale)", f"{last_val:.1f}%" if pd.notna(last_val) else "NA")
        c2.metric("Année", "—")
        st.info("Aucune colonne année exploitable — série non affichée.")

    st.markdown("---")
    st.subheader("Départements à renforcer (Top 10 dernière année)")

    if DEP_COL and year_col and DEP_COL in df.columns and year_col in df.columns and df[year_col].notna().any():
        ly = df[year_col].max()
        last_df = df[df[year_col] == ly][[DEP_COL, segment]].dropna()
        if not last_df.empty:
            top10 = (
                last_df.rename(columns={DEP_COL: "Département", segment: "Taux (%)"})
                .sort_values("Taux (%)").head(10)
            )
            top10["Taux (%)"] = top10["Taux (%)"].round(1)
            top10 = top10.reset_index(drop=True)
            top10["Écart à obj (pts)"] = (top10["Taux (%)"] - target).round(1)

            st.dataframe(top10, use_container_width=True, hide_index=True)
            st.download_button(
                "Télécharger le Top 10 (CSV)",
                data=top10.to_csv(index=False).encode("utf-8"),
                file_name=f"top10_departements_{int(ly)}_{_slug(segment)}.csv",
                mime="text/csv"
            )
        else:
            st.caption("Pas de données pour la dernière année.")
    else:
        st.caption("Colonnes 'année' et/ou libellé département manquantes — classement non affiché.")

    st.markdown("### Carte des départements (année sélectionnée)")
    st.caption("🗺️ Plus la teinte est foncée, plus la couverture vaccinale est élevée.")

    geo_path = DATA_DIR / "departements.geojson"
    if not geo_path.exists():
        st.info("Place un GeoJSON des départements dans `data_raw/departements.geojson` (clé 'code' ou 'code_insee').")
    else:
        with open(geo_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        possible_keys = ["code", "code_insee", "code_dept", "id"]
        gj_key = None
        if "features" in gj and gj["features"]:
            props = gj["features"][0].get("properties", {})
            for k in possible_keys:
                if k in props:
                    gj_key = k
                    break

        if gj_key:
            # Choix d'année pour la carte
            years_avail = sorted(df[year_col].dropna().unique()) if year_col in df.columns else []
            year_for_map = st.selectbox("Année carte", years_avail, index=(len(years_avail)-1) if years_avail else 0)

            work = df[df[year_col] == year_for_map].copy()
            code_col = next((c for c in df.columns if "code" in c and "dep" in c), None)
            if code_col:
                work[code_col] = work[code_col].astype(str)
                figm = px.choropleth_mapbox(
                    work, geojson=gj, color=segment,
                    locations=code_col, featureidkey=f"properties.{gj_key}",
                    mapbox_style="carto-positron", zoom=4.7, center={"lat": 46.6, "lon": 2.5},
                    opacity=0.85, color_continuous_scale=palette,
                    labels={segment: "Taux (%)"}, hover_name=DEP_COL
                )
                figm.update_layout(margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(figm, use_container_width=True)


# ==================== Onglet 2 : Régions / Départements ====================
with tabs[1]:
    st.subheader("Analyse par département")

    if not DEP_COL:
        st.info("Colonne libellé département absente.")
    else:
        df = couv_raw.copy()
        if YEAR_COL is None and "date" in df.columns:
            df["__annee_auto__"] = pd.to_datetime(df["date"], errors="coerce").dt.year
            year_col = "__annee_auto__"
        else:
            year_col = YEAR_COL

        seg = st.selectbox("Segment", SEGMENTS, index=min(0, len(SEGMENTS) - 1), format_func=pretty)
        df[seg] = to_num(df[seg])

        deps = sorted(df[DEP_COL].dropna().astype(str).unique())
        dep_choice = st.selectbox("Département", deps)

        if year_col is None or year_col not in df.columns:
            st.info("Aucune colonne année exploitable.")
        else:
            df[year_col] = to_num(df[year_col])
            z = df[df[DEP_COL].astype(str) == dep_choice]
            serie = (
                z.groupby(year_col)[seg].mean()
                .reset_index().rename(columns={year_col: "Année", seg: "Taux (%)"})
                .sort_values("Année")
            )
            if not serie.empty:
                fig = px.line(
                    serie, x="Année", y="Taux (%)", markers=True,
                    title=f"Couverture vaccinale – {dep_choice} ({pretty(seg)})",
                    color_discrete_sequence=COLORWAY
                )
                fig.update_traces(mode="lines+markers", hovertemplate="<b>Année %{x}</b><br>Taux: %{y:.1f} %<extra></extra>")
                st.plotly_chart(fig, use_container_width=True)
                st.download_button(
                    "Télécharger la série (CSV)",
                    data=serie.to_csv(index=False).encode("utf-8"),
                    file_name=f"serie_{_slug(dep_choice)}_{_slug(seg)}.csv",
                    mime="text/csv"
                )


# ==================== Onglet 3 : Ciblage prioritaire ====================
with tabs[2]:
    st.subheader("Top zones à prioriser")
    try:
        ranking = rank_departements(couv_raw, urg, top_n=10)
        if ranking is not None and not ranking.empty:
            st.dataframe(ranking, use_container_width=True, hide_index=True)
            st.download_button(
                "Télécharger le ranking (CSV)",
                data=ranking.to_csv(index=False).encode("utf-8"),
                file_name="ranking_departements.csv",
                mime="text/csv"
            )
        else:
            st.info("Ranking indisponible (clés communes ou mesures manquantes).")
    except Exception:
        st.info("Ranking non applicable sur ce jeu de données.")


# ==================== Onglet 4 : Impact & Scénarios ====================
with tabs[3]:
    st.subheader("Impact couverture vs tensions sanitaires")

    if urg is None or urg.empty:
        st.info("Aucune donnée Urgences/SOS chargée.")
    elif not SEGMENTS:
        st.info("Aucune métrique de grippe détectée dans le dataset.")
    else:
        segment_impact = st.selectbox(
            "Segment de couverture",
            SEGMENTS,
            format_func=pretty,
            key="impact_segment"
        )

        dep_couv = couv_raw.copy()
        dep_couv[segment_impact] = to_num(dep_couv[segment_impact])

        if dep_couv[segment_impact].dropna().empty:
            st.info("Pas de données de couverture exploitables pour ce segment.")
        else:
            dep_urg = urg.copy()

            if "niveau_geo" in dep_couv.columns:
                dep_couv = dep_couv[dep_couv["niveau_geo"].astype(str).str.lower() == "departement"]
            if "niveau_geo" in dep_urg.columns:
                dep_urg = dep_urg[dep_urg["niveau_geo"].astype(str).str.lower() == "departement"]

            if dep_couv.empty or dep_urg.empty:
                st.info("Impossible d'analyser sans données départementales.")
            else:
                year_cov = year_series(dep_couv, YEAR_COL)
                year_urg = year_series(dep_urg, None)

                if year_cov is None or year_urg is None:
                    st.info("Aucune colonne année exploitable pour corréler couverture et tensions.")
                else:
                    dep_couv = dep_couv.assign(_year=pd.to_numeric(year_cov, errors="coerce"))
                    dep_urg = dep_urg.assign(_year=pd.to_numeric(year_urg, errors="coerce"))

                    common_years = sorted(
                        set(dep_couv["_year"].dropna().astype(int).unique())
                        & set(dep_urg["_year"].dropna().astype(int).unique())
                    )

                    if not common_years:
                        st.info("Pas d'année commune entre couverture et urgences.")
                    else:
                        year_choice = st.selectbox(
                            "Année de référence",
                            options=common_years,
                            index=len(common_years) - 1,
                            key="impact_year"
                        )

                        dep_couv_year = dep_couv[dep_couv["_year"] == year_choice]
                        dep_urg_year = dep_urg[dep_urg["_year"] == year_choice]

                        code_col_couv = find_dep_code_col(dep_couv_year)
                        code_col_urg = find_dep_code_col(dep_urg_year)
                        name_col_couv = find_matching_column(dep_couv_year, DEP_COL) or find_dep_name_col(dep_couv_year)
                        name_col_urg = find_matching_column(dep_urg_year, DEP_COL) or find_dep_name_col(dep_urg_year)

                        join_cols: list[str] = []
                        if code_col_couv and code_col_urg:
                            dep_couv_year = dep_couv_year.assign(_dep_code=dep_couv_year[code_col_couv].astype(str))
                            dep_urg_year = dep_urg_year.assign(_dep_code=dep_urg_year[code_col_urg].astype(str))
                            join_cols.append("_dep_code")
                        if name_col_couv and name_col_urg:
                            dep_couv_year = dep_couv_year.assign(_dep_name=dep_couv_year[name_col_couv].astype(str))
                            dep_urg_year = dep_urg_year.assign(_dep_name=dep_urg_year[name_col_urg].astype(str))
                            if "_dep_name" not in join_cols:
                                join_cols.append("_dep_name")

                        if not join_cols:
                            st.info("Impossible de faire la jointure entre jeux départements.")
                        else:
                            impact_candidates: list[tuple[str, str]] = []
                            if "passages_urgences" in dep_urg_year.columns:
                                impact_candidates.append(("passages_urgences", "Taux passages urgences"))
                            if "actes_sos" in dep_urg_year.columns:
                                impact_candidates.append(("actes_sos", "Actes SOS Médecins"))

                            if not impact_candidates:
                                st.info("Aucun indicateur de tension détecté dans le jeu Urgences/SOS.")
                            else:
                                impact_choice = st.selectbox(
                                    "Indicateur de tension",
                                    options=impact_candidates,
                                    format_func=lambda x: x[1],
                                    key="impact_metric"
                                )
                                impact_col, impact_label = impact_choice

                                dep_couv_group = (
                                    dep_couv_year.groupby(join_cols, dropna=False)[segment_impact]
                                    .mean()
                                    .reset_index()
                                )
                                dep_urg_group = (
                                    dep_urg_year.groupby(join_cols, dropna=False)[impact_col]
                                    .mean()
                                    .reset_index()
                                )

                                merged = dep_couv_group.merge(dep_urg_group, on=join_cols, how="inner")
                                merged[segment_impact] = to_num(merged[segment_impact])
                                merged[impact_col] = to_num(merged[impact_col])
                                merged = merged.dropna(subset=[segment_impact, impact_col])

                                if merged.empty or len(merged) < 5:
                                    st.info("Pas assez de départements pour calibrer un modèle simple.")
                                else:
                                    current_mean = float(merged[segment_impact].mean())
                                    if not np.isfinite(current_mean):
                                        current_mean = 0.0
                                    default_target = int(
                                        min(100, max(0, round(current_mean + 5)))
                                    )

                                    target_objectif = st.slider(
                                        "Objectif de couverture (%)",
                                        min_value=0,
                                        max_value=100,
                                        value=default_target,
                                        step=1,
                                        key="impact_target"
                                    )

                                    model = LinearRegression()
                                    X = merged[[segment_impact]].to_numpy()
                                    y = merged[impact_col].to_numpy()
                                    model.fit(X, y)
                                    score_r2 = model.score(X, y)

                                    merged["pred_actuel"] = model.predict(X)

                                    target_cov = np.maximum(
                                        merged[segment_impact].to_numpy(),
                                        float(target_objectif)
                                    )
                                    target_cov = np.clip(target_cov, 0, 100)
                                    merged["pred_objectif"] = model.predict(target_cov.reshape(-1, 1))
                                    merged["gain_estime"] = merged["pred_objectif"] - merged["pred_actuel"]

                                    display_col = "_dep_name" if "_dep_name" in merged.columns else join_cols[0]
                                    cols = st.columns(3)
                                    cols[0].metric(
                                        "Coeff. (variation pour 1 pt de couverture)",
                                        f"{model.coef_[0]:.3f}"
                                    )
                                    cols[1].metric("R² du modèle", f"{score_r2:.2f}")
                                    cols[2].metric(
                                        "Gain moyen estimé",
                                        f"{merged['gain_estime'].mean():.1f}"
                                    )

                                    scatter = px.scatter(
                                        merged,
                                        x=segment_impact,
                                        y=impact_col,
                                        hover_data=[display_col],
                                        trendline=None,
                                        title=f"{impact_label} vs couverture ({year_choice})"
                                    )
                                    line_x = np.linspace(
                                        merged[segment_impact].min(),
                                        merged[segment_impact].max(),
                                        100
                                    )
                                    line_y = model.predict(line_x.reshape(-1, 1))
                                    scatter.add_trace(
                                        go.Scatter(
                                            x=line_x,
                                            y=line_y,
                                            mode="lines",
                                            name="Régression",
                                            line=dict(color="#ffd166")
                                        )
                                    )
                                    scatter.update_layout(
                                        xaxis_title="Couverture (%)",
                                        yaxis_title=impact_label,
                                        title_x=0.0
                                    )
                                    st.plotly_chart(scatter, use_container_width=True)

                                    table = merged[
                                        [display_col, segment_impact, impact_col, "pred_actuel", "pred_objectif", "gain_estime"]
                                    ].copy()
                                    table.rename(
                                        columns={
                                            display_col: "Département",
                                            segment_impact: "Couverture (%)",
                                            impact_col: f"{impact_label} (observé)",
                                            "pred_actuel": f"{impact_label} (régression)",
                                            "pred_objectif": f"{impact_label} (à objectif)",
                                            "gain_estime": "Gain estimé à objectif"
                                        },
                                        inplace=True
                                    )
                                    table["Couverture (%)"] = table["Couverture (%)"].round(1)
                                    table[f"{impact_label} (observé)"] = table[f"{impact_label} (observé)"].round(1)
                                    table[f"{impact_label} (régression)"] = table[f"{impact_label} (régression)"].round(1)
                                    table[f"{impact_label} (à objectif)"] = table[f"{impact_label} (à objectif)"].round(1)
                                    table["Gain estimé à objectif"] = table["Gain estimé à objectif"].round(1)
                                    table = table.sort_values("Gain estimé à objectif")
                                    st.dataframe(table, use_container_width=True, hide_index=True)

                                    st.download_button(
                                        "Télécharger l'analyse (CSV)",
                                        data=table.to_csv(index=False).encode("utf-8"),
                                        file_name=f"impact_{year_choice}_{_slug(segment_impact)}.csv",
                                        mime="text/csv",
                                        key="impact_download"
                                    )


# ==================== Onglet 5 : Données brutes ====================
with tabs[4]:
    st.subheader("Aperçu des jeux de données chargés")
    st.caption("Couverture – 200 premières lignes")
    st.dataframe(couv_raw.head(200), use_container_width=True)

    st.caption("IQVIA (doses/actes) – 200 premières lignes")
    if iqvia is not None and not iqvia.empty:
        st.dataframe(iqvia.head(200), use_container_width=True)
    else:
        st.write("Aucune donnée IQVIA chargée.")

    st.caption("Urgences & SOS Médecins – 200 premières lignes")
    if urg is not None and not urg.empty:
       st.dataframe(urg.head(200), use_container_width=True)
    else:
        st.write("Aucune donnée Urgences/SOS chargée.")


# ==================== Onglet 6 : Prévisions ====================
with tabs[5]:
    st.subheader("Prévisions de couverture vaccinale")

    if not SEGMENTS:
        st.info("Aucune métrique de grippe détectée dans le dataset.")
    else:
        df_pred = couv_raw.copy()
        segment_pred = st.selectbox(
            "Segment cible",
            SEGMENTS,
            format_func=pretty,
            key="segment_forecast"
        )
        df_pred[segment_pred] = to_num(df_pred[segment_pred])

        if YEAR_COL is None:
            if "date" in df_pred.columns:
                df_pred["__annee_auto__"] = pd.to_datetime(df_pred["date"], errors="coerce").dt.year
                year_col_pred = "__annee_auto__"
            else:
                year_col_pred = None
        else:
            year_col_pred = YEAR_COL

        if year_col_pred is None or year_col_pred not in df_pred.columns:
            st.info("Aucune colonne année exploitable pour calculer une prévision.")
        else:
            horizon = st.slider("Horizon de projection (années)", min_value=1, max_value=5, value=2, key="forecast_horizon")
            scope = st.radio("Granularité d'analyse", ["France", "Département"], horizontal=True, key="forecast_scope")

            subset = None
            label_scope = "France"
            if scope == "France":
                if "niveau_geo" in df_pred.columns:
                    mask_fr = df_pred["niveau_geo"].astype(str).str.lower() == "france"
                    subset = df_pred[mask_fr].copy() if mask_fr.any() else df_pred.copy()
                else:
                    subset = df_pred.copy()
            else:
                if not DEP_COL:
                    st.info("Colonne libellé département absente : impossible de générer une prévision par territoire.")
                else:
                    deps = sorted(df_pred[DEP_COL].dropna().astype(str).unique())
                    dep_choice = st.selectbox("Département", deps, key="forecast_dep")
                    subset = df_pred[df_pred[DEP_COL].astype(str) == dep_choice].copy()
                    label_scope = dep_choice

            if subset is not None and not subset.empty:
                subset = subset.dropna(subset=[segment_pred, year_col_pred])
                result = forecast_coverage(subset, segment_pred, year_col_pred, horizon=horizon, min_points=3)
                if result is None or result.history.empty or result.forecast.empty:
                    st.info("Pas assez de points historiques pour calculer une prévision fiable.")
                else:
                    hist = result.history.rename(columns={year_col_pred: "Année", segment_pred: "Taux (%)"})
                    forecast_df = result.forecast.rename(columns={year_col_pred: "Année", segment_pred: "Prévision (%)"})

                    hist["Année"] = hist["Année"].astype(int)
                    forecast_df["Année"] = forecast_df["Année"].astype(int)
                    hist["Taux (%)"] = hist["Taux (%)"].round(1)
                    forecast_df["Prévision (%)"] = forecast_df["Prévision (%)"].round(1)

                    plot_hist = hist.assign(Type="Historique", Valeur=hist["Taux (%)"])
                    plot_forecast = forecast_df.assign(Type="Prévision", Valeur=forecast_df["Prévision (%)"])
                    plot_df = pd.concat([plot_hist, plot_forecast], ignore_index=True)

                    fig = px.line(
                        plot_df,
                        x="Année",
                        y="Valeur",
                        color="Type",
                        markers=True,
                        color_discrete_map={"Historique": COLORWAY[0], "Prévision": "#ffd166"},
                        title=f"Projection linéaire – {label_scope} ({pretty(segment_pred)})"
                    )
                    for trace in fig.data:
                        if trace.name == "Prévision":
                            trace.update(line=dict(dash="dash"))
                    fig.update_layout(yaxis_title="Taux (%)", title_x=0.0)
                    st.plotly_chart(fig, use_container_width=True)

                    cols = st.columns(3)
                    next_pred = forecast_df.iloc[0]
                    cols[0].metric(
                        f"Prévision {int(next_pred['Année'])}",
                        f"{next_pred['Prévision (%)']:.1f}%"
                    )
                    cols[1].metric(
                        "Historique dernier point",
                        f"{hist.iloc[-1]['Taux (%)']:.1f}% ({int(hist.iloc[-1]['Année'])})"
                    )
                    if result.r2 is not None:
                        cols[2].metric("Score R² du modèle", f"{result.r2:.2f}")
                    else:
                        cols[2].metric("Points historiques", f"{len(hist)}")

                    combined = pd.concat([
                        hist.assign(Type="Historique"),
                        forecast_df.assign(Type="Prévision")
                    ], ignore_index=True)
                    st.dataframe(combined, use_container_width=True, hide_index=True)

                    file_stub = _slug(f"{label_scope}_{segment_pred}")
                    st.download_button(
                        "Télécharger les historiques et prévisions (CSV)",
                        data=combined.to_csv(index=False).encode("utf-8"),
                        file_name=f"projection_{file_stub}.csv",
                        mime="text/csv"
                    )
            elif subset is not None:
                st.info("Impossible de constituer une série temporelle pour cette sélection.")
