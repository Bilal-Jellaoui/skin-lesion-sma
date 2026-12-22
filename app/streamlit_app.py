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
from app.backend import CLASS_LABELS, SCENARIOS, analyze, heatmap_overlay, sma_status  # noqa: E402
from fuzzy.fuzzy_system import RULES, compute_confidence, membership_curves  # noqa: E402

st.set_page_config(page_title="Lésions cutanées · SMA", page_icon="🔬", layout="wide")
ui.inject_css()

LEVEL_COLORS = ui.LEVEL_COLORS


def primary_button(label: str) -> bool:
    """Bouton principal pleine largeur (compatible plusieurs versions de Streamlit)."""
    try:
        return st.button(label, type="primary", width="stretch")
    except TypeError:
        return st.button(label, type="primary", use_container_width=True)


def quality_label(score: float) -> str:
    return "bonne" if score >= 0.6 else ("acceptable" if score >= 0.35 else "faible")


# ---------------------------------------------------------------------------
# Barre laterale
# ---------------------------------------------------------------------------
real_sma, sma_reason = sma_status()
with st.sidebar:
    st.header("Réglages")
    if real_sma:
        demo = st.toggle("Mode démonstration (sans agents)", value=False)
    else:
        demo = True
        st.markdown(ui.notice(f"Mode démonstration : {sma_reason}", ui.AMBER), unsafe_allow_html=True)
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

# ---------------------------------------------------------------------------
# En-tete
# ---------------------------------------------------------------------------
live = real_sma and not demo
st.markdown(
    ui.masthead("Classification des lésions cutanées",
                "Cinq agents examinent l'image : qualité, classification par CNN, décision par "
                "logique floue et explication visuelle.",
                live, "Agents connectés" if live else "Mode démonstration"),
    unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state["history"] = []

tab_analyse, tab_flou, tab_archi = st.tabs(["Analyse", "Explorateur flou", "Architecture"])

# ---------------------------------------------------------------------------
# Onglet 1 : analyse d'une image
# ---------------------------------------------------------------------------
with tab_analyse:
    col_left, col_right = st.columns([1, 1.55], gap="large")

    with col_left:
        lens_slot = st.empty()
        uploaded = st.file_uploader("Image dermatoscopique (JPG ou PNG)", type=["jpg", "jpeg", "png"])
        run = primary_button("Analyser l'image") if uploaded is not None else False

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
        heatmap = result.get("heatmap")
        st.session_state["overlay"] = (heatmap_overlay(uploaded.getvalue(), heatmap["heatmap_path"])
                                       if heatmap else None)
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

    ring = None
    if has_result:
        if result.get("error") or not result.get("valid"):
            ring = ui.DANGER
        else:
            ring = ui.LENS if result["status"] == "CLAIR" else ui.AMBER
    if uploaded is not None:
        lens_slot.markdown(ui.lens(uploaded.getvalue(), uploaded.type or "image/jpeg",
                                   uploaded.name, ring), unsafe_allow_html=True)
    else:
        lens_slot.markdown(ui.lens(), unsafe_allow_html=True)

    with col_right:
        if not has_result:
            st.markdown(ui.agents_track("idle"), unsafe_allow_html=True)
            st.markdown(ui.empty("Aucune analyse pour le moment",
                                 "Déposez une image à gauche, puis lancez l'analyse. Le parcours "
                                 "entre les agents s'affichera ici."), unsafe_allow_html=True)
        else:
            if result.get("error"):
                st.markdown(ui.agents_track("error"), unsafe_allow_html=True)
                st.markdown(ui.notice(f"Le système multi-agents n'a pas répondu : {result.get('reason')}. "
                                      "Vérifiez que « spade run » et les agents sont lancés.", ui.DANGER),
                            unsafe_allow_html=True)
            elif not result.get("valid"):
                st.markdown(ui.agents_track("rejected"), unsafe_allow_html=True)
                st.markdown(ui.notice(f"L'agent Qualité a refusé l'image : {result.get('reason')}. "
                                      "Essayez une image plus nette et bien éclairée.", ui.DANGER),
                            unsafe_allow_html=True)
            else:
                st.markdown(ui.agents_track("done", result.get("reanalysed", False),
                                            bool(result.get("heatmap"))),
                            unsafe_allow_html=True)
                if result.get("demo"):
                    st.markdown(ui.notice("Mode démonstration : probabilités simulées, logique floue réelle.",
                                          ui.AMBER), unsafe_allow_html=True)
                clair = result["status"] == "CLAIR"
                if clair:
                    note = "La confiance est suffisante pour présenter ce résultat."
                elif result.get("warning"):
                    note = f"{result['warning'][:1].upper()}{result['warning'][1:]}."
                else:
                    note = "La confiance est faible : une révision par un spécialiste est conseillée."
                if result.get("reanalysed"):
                    note += " L'agent Décision a demandé une seconde analyse avant de conclure."
                code = result["predicted_class"]
                facts = [("qualité de l'image, " + quality_label(result["quality_score"]),
                          f"{result['quality_score']:.2f}")]
                if result.get("p1") is not None:
                    facts += [("probabilité maximale", f"{result['p1']:.2f}"),
                              ("écart avec la 2ᵉ classe", f"{result['margin']:.2f}")]
                st.markdown(ui.verdict(code, CLASS_LABELS.get(code, ""),
                                       "Décision claire" if clair else "Décision incertaine",
                                       ui.LENS if clair else ui.AMBER, note,
                                       result["confidence_score"], result["level"], facts),
                            unsafe_allow_html=True)
                heatmap = result.get("heatmap")
                if heatmap and st.session_state.get("overlay"):
                    st.markdown(ui.heatmap_panel(
                        uploaded.getvalue(), uploaded.type or "image/jpeg",
                        st.session_state["overlay"], code, heatmap.get("edge_attention", False),
                        heatmap.get("simulated", False)), unsafe_allow_html=True)
                st.markdown(ui.prob_bars(result["probabilities"], CLASS_LABELS),
                            unsafe_allow_html=True)

                if result.get("fired_rules"):
                    with st.expander("Pourquoi cette confiance ? Règles floues déclenchées"):
                        st.dataframe(pd.DataFrame(result["fired_rules"],
                                                  columns=["Règle", "Description", "Force"]),
                                     hide_index=True)

            with st.expander("Messages échangés entre les agents"):
                if result.get("messages_log"):
                    log_df = pd.DataFrame(result["messages_log"])
                    log_df.index = range(1, len(log_df) + 1)
                    st.dataframe(log_df.rename(columns={
                        "sender": "Émetteur", "receiver": "Destinataire",
                        "performative": "Performative", "type": "Type"}))
                else:
                    st.caption("Aucun message enregistré.")

            st.download_button("Télécharger le résultat (JSON)",
                               data=json.dumps(result, ensure_ascii=False, indent=2, default=str),
                               file_name="resultat_analyse.json", mime="application/json")

    if st.session_state["history"]:
        st.markdown("#### Analyses de la session")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)

# ---------------------------------------------------------------------------
# Onglet 2 : explorateur du systeme flou
# ---------------------------------------------------------------------------
with tab_flou:
    st.markdown(ui.notice("Modifiez les trois entrées pour voir comment le système flou "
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
        st.markdown(
            '<div class="glass" style="display:flex;gap:28px;align-items:center;flex-wrap:wrap">'
            + ui.gauge(details["confidence_score"], LEVEL_COLORS.get(details["level"], ui.LENS),
                       f"Confiance, niveau {details['level']}")
            + f'<div><div class="code" style="font-family:var(--display);font-size:2rem;font-weight:700">'
            f'{"Clair" if details["status"] == "CLAIR" else "Incertain"}</div>'
            '<div style="color:var(--mist)">Statut de la décision. Sous 40, elle devient incertaine.</div></div></div>',
            unsafe_allow_html=True)
        st.write("")
        agg = pd.DataFrame({"Sortie agrégée": details["aggregated"]},
                           index=membership_curves()["confidence"][0])
        st.caption("Ensemble flou de sortie (avant défuzzification par centroïde)")
        st.area_chart(agg, height=170, color=ui.LENS)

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
| **ExplainabilityAgent** | Montre les zones de l'image qui ont compté pour le CNN (Grad-CAM) | Carte de chaleur, alerte si le CNN regarde le bord |
""")
    st.markdown("### Déroulement")
    st.markdown(ui.agents_track("done", True, True), unsafe_allow_html=True)
    st.markdown("""
1. Le coordinateur reçoit l'image et demande un contrôle de qualité.
2. Si l'image est valide, il demande la classification au CNN.
3. Il transmet les probabilités et la qualité à l'agent Décision et, en parallèle, demande
   une carte de chaleur à l'agent Explicabilité.
4. Si la décision est incertaine, une seconde analyse est lancée (une seule fois).
5. Le résultat final est renvoyé à l'interface, avec la carte si elle est disponible.
""")
    st.markdown("### Les 7 classes (HAM10000)")
    st.dataframe(pd.DataFrame(list(CLASS_LABELS.items()), columns=["Code", "Classe"]),
                 hide_index=True)

st.markdown('<div class="disclaimer">Projet académique du module Systèmes Multi-Agents. '
            'Ne constitue pas un outil de diagnostic médical.</div>', unsafe_allow_html=True)
