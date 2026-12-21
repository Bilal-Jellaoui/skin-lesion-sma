"""Interface de demonstration Streamlit (Membre 3).

Lancement (depuis la racine du depot) : streamlit run app/streamlit_app.py
"""
import json
import os
import sys
import tempfile

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import ui  # noqa: E402
from app.backend import CLASS_LABELS, SCENARIOS, analyze, sma_status  # noqa: E402
from fuzzy.fuzzy_system import RULES, compute_confidence, membership_curves  # noqa: E402

st.set_page_config(page_title="Lésions cutanées · SMA", page_icon="🔬", layout="wide")
ui.inject_css()

LEVEL_COLORS = {"Low": "#F87171", "Medium": "#FBBF24", "High": "#34D399"}


def show_image(image, **kwargs):
    """Affiche une image sur toute la largeur de la colonne (compatible plusieurs versions)."""
    try:
        st.image(image, width="stretch", **kwargs)
    except TypeError:
        st.image(image, use_container_width=True, **kwargs)


def primary_button(label: str) -> bool:
    """Bouton principal pleine largeur (compatible plusieurs versions de Streamlit)."""
    try:
        return st.button(label, type="primary", width="stretch")
    except TypeError:
        return st.button(label, type="primary", use_container_width=True)


def quality_label(score: float) -> str:
    return "Bonne" if score >= 0.6 else ("Acceptable" if score >= 0.35 else "Faible")


# ---------------------------------------------------------------------------
# En-tete
# ---------------------------------------------------------------------------
st.markdown(
    ui.hero("Classification des lésions cutanées",
            "Système multi-agents d'agents experts : qualité de l'image, classification CNN, "
            "décision par logique floue.",
            ["Systèmes Multi-Agents", "CNN · EfficientNetB0", "Logique floue", "Groupe 12"]),
    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Barre laterale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")
    real_sma, sma_reason = sma_status()
    if real_sma:
        demo = st.toggle("Mode démonstration (sans agents)", value=False)
    else:
        demo = True
        st.markdown('<div class="sma-badge">Mode démonstration<br>'
                    f'<span style="font-weight:400">{sma_reason}</span></div>',
                    unsafe_allow_html=True)
    scenario = "auto"
    if demo:
        scenario = st.selectbox("Scénario de démonstration", list(SCENARIOS.keys()),
                                format_func=lambda k: SCENARIOS[k])
        st.caption("Les probabilités sont simulées ; la logique floue, elle, est réelle.")
    st.divider()
    st.caption("Projet académique. Les résultats ne constituent pas un diagnostic médical. "
               "Le système est conçu pour des images dermatoscopiques (jeu HAM10000).")
    if st.button("Vider l'historique"):
        st.session_state["history"] = []

if "history" not in st.session_state:
    st.session_state["history"] = []

tab_analyse, tab_flou, tab_archi = st.tabs(["Analyse", "Explorateur flou", "Architecture"])

# ---------------------------------------------------------------------------
# Onglet 1 : analyse d'une image
# ---------------------------------------------------------------------------
with tab_analyse:
    col_left, col_right = st.columns([1, 1.7], gap="large")

    with col_left:
        st.markdown("#### 1. Image à analyser")
        uploaded = st.file_uploader("Image dermatoscopique", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
        if uploaded is not None:
            show_image(uploaded, caption=uploaded.name)
            run = primary_button("Analyser l'image")
        else:
            run = False
            st.caption("Formats acceptés : JPG, JPEG, PNG. Images dermatoscopiques de préférence.")

    file_key = (uploaded.name, uploaded.size) if uploaded is not None else None

    if run and uploaded is not None:
        suffix = os.path.splitext(uploaded.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            path = tmp.name
        try:
            with st.spinner("Les agents analysent l'image..."):
                result = analyze(path, demo=demo, scenario=scenario)
        finally:
            os.unlink(path)
        st.session_state["result"] = result
        st.session_state["result_key"] = file_key
        if result.get("valid"):
            st.session_state["history"].append({
                "Image": uploaded.name,
                "Classe": result["predicted_class"],
                "Confiance": result["confidence_score"],
                "Niveau": result["level"],
                "Statut": result["status"],
            })

    result = st.session_state.get("result")
    has_result = result is not None and st.session_state.get("result_key") == file_key

    with col_right:
        if not has_result:
            st.markdown('<div class="card placeholder"><b>Aucune analyse pour le moment</b><br>'
                        'Chargez une image puis cliquez sur « Analyser l\'image ».</div>',
                        unsafe_allow_html=True)
        else:
            if not result.get("error"):
                st.markdown(ui.pipeline(not result.get("valid"), result.get("reanalysed", False)),
                            unsafe_allow_html=True)
            if result.get("demo"):
                st.markdown(ui.banner("info", "Mode démonstration : probabilités simulées, "
                                              "logique floue réelle."), unsafe_allow_html=True)

            if result.get("error"):
                st.markdown(ui.banner("bad", f"Erreur du système multi-agents : {result.get('reason')}"),
                            unsafe_allow_html=True)
            elif not result.get("valid"):
                st.markdown(ui.banner("bad", f"Image rejetée par l'agent Qualité : {result.get('reason')}"),
                            unsafe_allow_html=True)
            else:
                if result["status"] == "CLAIR":
                    st.markdown(ui.banner("ok", "Décision CLAIRE : la confiance est suffisante."),
                                unsafe_allow_html=True)
                elif result.get("warning"):
                    st.markdown(ui.banner("warn", f"Décision INCERTAINE : {result['warning']}."),
                                unsafe_allow_html=True)
                else:
                    st.markdown(ui.banner("warn", "Décision INCERTAINE : une révision est conseillée."),
                                unsafe_allow_html=True)
                if result.get("reanalysed"):
                    st.caption("L'agent Décision a demandé une seconde analyse avant de conclure.")

                code = result["predicted_class"]
                k1, k2, k3 = st.columns(3)
                k1.markdown(ui.kpi("Classe prédite", code, CLASS_LABELS.get(code, "")),
                            unsafe_allow_html=True)
                k2.markdown(ui.kpi("Confiance floue", f"{result['confidence_score']:.0f} / 100",
                                   f"Niveau : {result['level']}", bar=result["confidence_score"],
                                   color=LEVEL_COLORS.get(result["level"], ui.TEAL)),
                            unsafe_allow_html=True)
                k3.markdown(ui.kpi("Qualité de l'image", f"{result['quality_score']:.2f}",
                                   quality_label(result["quality_score"]),
                                   bar=result["quality_score"] * 100),
                            unsafe_allow_html=True)
                st.write("")
                st.markdown(ui.prob_bars(result["probabilities"], CLASS_LABELS),
                            unsafe_allow_html=True)

                if result.get("fired_rules"):
                    with st.expander("Pourquoi cette confiance ? (règles floues déclenchées)"):
                        if result.get("p1") is not None:
                            st.write(f"Probabilité maximale : **{result['p1']:.2f}** · "
                                     f"marge avec la 2ᵉ classe : **{result['margin']:.2f}** · "
                                     f"qualité : **{result['quality_score']:.2f}**")
                        st.dataframe(pd.DataFrame(result["fired_rules"],
                                                  columns=["Règle", "Description", "Force"]),
                                     hide_index=True)

            with st.expander("Journal des messages entre agents"):
                if result.get("messages_log"):
                    log_df = pd.DataFrame(result["messages_log"])
                    log_df.index = range(1, len(log_df) + 1)
                    st.dataframe(log_df.rename(columns={
                        "sender": "Émetteur", "receiver": "Destinataire",
                        "performative": "Performative", "type": "Type"}))

            st.download_button("Télécharger le résultat (JSON)",
                               data=json.dumps(result, ensure_ascii=False, indent=2, default=str),
                               file_name="resultat_analyse.json", mime="application/json")

    if st.session_state["history"]:
        st.markdown("#### Historique de la session")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)

# ---------------------------------------------------------------------------
# Onglet 2 : explorateur du systeme flou
# ---------------------------------------------------------------------------
with tab_flou:
    st.markdown(ui.banner("info", "Modifiez les trois entrées pour voir comment le système flou "
                                  "calcule la confiance."), unsafe_allow_html=True)
    c_in, c_out = st.columns([1, 1.4], gap="large")
    with c_in:
        st.markdown("**Entrées**")
        p1 = st.slider("Probabilité maximale du CNN (p1)", 0.0, 1.0, 0.70, 0.01)
        margin_max = max(p1, 0.01)
        margin = st.slider("Marge entre la 1ʳᵉ et la 2ᵉ classe", 0.0, float(margin_max),
                           float(min(0.30, margin_max)), 0.01)
        quality = st.slider("Qualité de l'image", 0.0, 1.0, 0.80, 0.01)

    details = compute_confidence(p1, margin, quality, details=True)
    with c_out:
        st.markdown("**Sortie**")
        o1, o2 = st.columns(2)
        o1.markdown(ui.kpi("Confiance", f"{details['confidence_score']:.0f} / 100",
                           f"Niveau : {details['level']}", bar=details["confidence_score"],
                           color=LEVEL_COLORS.get(details["level"], ui.TEAL)),
                    unsafe_allow_html=True)
        o2.markdown(ui.kpi("Statut", "Clair" if details["status"] == "CLAIR" else "Incertain",
                           "Seuil d'incertitude : 40"), unsafe_allow_html=True)
        st.write("")
        agg = pd.DataFrame({"Sortie agrégée": details["aggregated"]},
                           index=membership_curves()["confidence"][0])
        st.caption("Ensemble flou de sortie (avant défuzzification par centroïde)")
        st.area_chart(agg, height=170)

    st.markdown("**Degrés d'appartenance des entrées**")
    names = {"p1": "Probabilité max (p1)", "margin": "Marge", "quality": "Qualité de l'image"}
    cols = st.columns(3)
    curves = membership_curves()
    for col, var in zip(cols, ["p1", "margin", "quality"]):
        x, sets = curves[var]
        col.caption(names[var])
        col.line_chart(pd.DataFrame({k: v for k, v in sets.items()}, index=x), height=190)
        col.write(" · ".join(f"{k} : {v:.2f}" for k, v in details["memberships"][var].items()))

    st.markdown("**Règles déclenchées**")
    st.dataframe(pd.DataFrame(details["fired_rules"], columns=["Règle", "Description", "Force"]),
                 hide_index=True)
    with st.expander("Toutes les règles du système"):
        st.dataframe(pd.DataFrame([(r[0], r[1]) for r in RULES], columns=["Règle", "Description"]),
                     hide_index=True)

# ---------------------------------------------------------------------------
# Onglet 3 : architecture
# ---------------------------------------------------------------------------
with tab_archi:
    st.markdown("### Les agents du système")
    st.markdown("""
| Agent | Rôle | Sortie principale |
| --- | --- | --- |
| **CoordinatorAgent** | Orchestre les échanges, gère les délais et la relance | Résultat final |
| **QualityAgent** | Contrôle la qualité de l'image et la prétraite ; peut la refuser | Score de qualité ou rejet |
| **ClassificationAgent** | Classe l'image avec un CNN (EfficientNetB0) | Probabilités des 7 classes |
| **DecisionAgent** | Évalue la confiance par logique floue ; peut demander une réanalyse | Confiance, niveau, statut |
""")
    st.markdown("### Déroulement")
    st.markdown(ui.pipeline(False, True), unsafe_allow_html=True)
    st.markdown("""
1. Le coordinateur reçoit l'image et demande un contrôle de qualité.
2. Si l'image est valide, il demande la classification au CNN.
3. Il transmet les probabilités et la qualité à l'agent Décision.
4. Si la décision est incertaine, une seconde analyse est lancée (une seule fois).
5. Le résultat final est renvoyé à l'interface.
""")
    st.markdown("### Les 7 classes (HAM10000)")
    st.dataframe(pd.DataFrame(list(CLASS_LABELS.items()), columns=["Code", "Classe"]),
                 hide_index=True)

st.markdown('<div class="disclaimer">Projet académique du module Systèmes Multi-Agents. '
            'Ne constitue pas un outil de diagnostic médical.</div>', unsafe_allow_html=True)
