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
from app.backend import (CLASS_LABELS, SCENARIOS, analyze, heatmap_overlay,  # noqa: E402
                         learning_status, reset_model, send_review, sma_status)
from fuzzy.fuzzy_system import RULES, compute_confidence, membership_curves  # noqa: E402

st.set_page_config(page_title="Lésions cutanées · SMA", page_icon="🔬", layout="wide")
ui.inject_css()

LEVEL_COLORS = ui.LEVEL_COLORS


def wide_button(label: str, **kwargs) -> bool:
    """Bouton pleine largeur (compatible plusieurs versions de Streamlit)."""
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def quality_label(score: float) -> str:
    return "bonne" if score >= 0.6 else ("acceptable" if score >= 0.35 else "faible")


def percent(value: float) -> str:
    return f"{ui.number(value * 100)}\u00a0%"


def learning_rows(status: dict) -> list:
    """Lignes « avant / après » du dernier apprentissage, pour ui.compare."""
    if "validation_before" not in status:
        return []
    n = status["n_usable"]
    before, after = status["reviewed_right_before"], status["reviewed_right_after"]
    rows = [("Images relues bien classées", f"{before} sur {n}", f"{after} sur {n}", after - before)]
    for key, label in [("accuracy", "Exactitude sur la validation"),
                       ("balanced_accuracy", "Exactitude équilibrée entre les classes"),
                       ("mel_recall", "Mélanomes reconnus sur la validation")]:
        b, a = status["validation_before"][key], status["validation_after"][key]
        rows.append((label, percent(b), percent(a), round(a - b, 4)))
    return rows


def plural(n: int, text: str) -> str:
    """« 1 image relue », « 3 images relues » : un s à chaque mot au pluriel."""
    return f"{n} " + (" ".join(w + "s" for w in text.split()) if n > 1 else text)


def show(block: str) -> None:
    st.markdown(block, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# En-tete et reglages
# ---------------------------------------------------------------------------
st.session_state.setdefault("history", [])
real_sma, sma_reason = sma_status()
scenario = "auto"
with st.container(key="topbar"):
    col_title, col_tools = st.columns([2.4, 1], vertical_alignment="center")
    with col_tools, st.container(key="tools", horizontal=True):
        pill = st.empty()
        with st.popover("Réglages"):
            demo = st.toggle("Mode démonstration (sans agents)", value=not real_sma, disabled=not real_sma)
            if not real_sma:
                st.caption(f"Les agents ne répondent pas : {sma_reason}.")
            if demo:
                scenario = st.selectbox("Scénario de démonstration", list(SCENARIOS.keys()),
                                        format_func=lambda k: SCENARIOS[k])
                st.caption("Les probabilités sont simulées ; la logique floue, elle, est réelle.")
            if st.button("Vider l'historique de la session"):
                st.session_state["history"] = []
    live = real_sma and not demo
    pill.markdown(ui.live_pill(live, "Agents connectés" if live else "Mode démonstration"),
                  unsafe_allow_html=True)
    with col_title:
        show(ui.masthead("Classification des lésions cutanées",
                         "Six agents examinent une image dermatoscopique, expliquent leur réponse "
                         "et apprennent de vos avis."))

tab_analyse, tab_avis, tab_flou, tab_archi = st.tabs(
    ["Analyse", "Apprentissage", "Explorateur flou", "Architecture"])

# ---------------------------------------------------------------------------
# Onglet 1 : analyse d'une image
# ---------------------------------------------------------------------------
def show_verdict(result: dict) -> None:
    clair = result["status"] == "CLAIR"
    if clair:
        note = "La confiance est suffisante pour présenter ce résultat."
    elif result.get("warning"):
        note = (f"Mélanome possible (probabilité {percent(result['probabilities']['MEL'])}) : "
                "une révision par un spécialiste est conseillée.")
    else:
        note = "La confiance est faible : une révision par un spécialiste est conseillée."
    if result.get("reanalysed"):
        note += " L'agent Décision a demandé une seconde analyse avant de conclure."
    code = result["predicted_class"]
    facts = [("qualité de l'image, " + quality_label(result["quality_score"]),
              ui.number(result["quality_score"], 2))]
    if result.get("p1") is not None:
        facts += [("probabilité maximale", ui.number(result["p1"], 2)),
                  ("écart avec la 2ᵉ classe", ui.number(result["margin"], 2))]
    show(ui.verdict(code, CLASS_LABELS.get(code, ""),
                    "Décision claire" if clair else "Décision incertaine",
                    ui.LENS if clair else ui.AMBER, note,
                    result["confidence_score"], result["level"], facts))


def give_review(result: dict, correct_class: str, file_name: str) -> None:
    with st.spinner("L'agent Apprentissage étudie votre avis..."):
        answer = send_review(result["analysis_id"], correct_class, file_name)
    result["review"] = {**answer, "correct_class": correct_class}
    result["messages_log"] = result.get("messages_log", []) + answer.get("messages_log", [])
    st.session_state["correcting"] = False
    for row in st.session_state["history"]:
        if row["id"] == result["analysis_id"] and answer["ok"]:
            row["Votre avis"] = ("Correct" if correct_class == result["predicted_class"]
                                 else f"Corrigé en {correct_class}")
    st.rerun()


def show_review(result: dict, file_name: str) -> None:
    """Question « est-ce correct ? », puis ce que le système a fait de la réponse."""
    code, review = result["predicted_class"], result.get("review")
    if result.get("demo"):
        show(ui.ask("Donner votre avis",
                    "Lancez les agents pour dire si la réponse est correcte : en mode démonstration, "
                    "les probabilités sont simulées et il n'y a rien à apprendre."))
        return
    if review is None:
        show(ui.ask("Cette réponse est-elle correcte\u00a0?",
                    "Le modèle apprend de votre avis. Répondez seulement si vous connaissez "
                    "le vrai diagnostic."))
        yes, no = st.columns(2)
        with yes:
            if wide_button(f"Oui, c'est bien {code}", type="primary"):
                give_review(result, code, file_name)
        with no:
            if wide_button("Non, corriger"):
                st.session_state["correcting"] = not st.session_state.get("correcting", False)
        if st.session_state.get("correcting"):
            choice = st.selectbox("Quelle est la bonne classe\u00a0?", [c for c in CLASS_LABELS if c != code],
                                  index=None, placeholder="Choisir une classe",
                                  format_func=lambda c: f"{c} : {CLASS_LABELS[c]}")
            if st.button("Enregistrer la correction", type="primary", disabled=choice is None):
                give_review(result, choice, file_name)
        return

    reason = review.get("reason", "")
    if not review["ok"]:
        show(ui.ask("Avis non enregistré", f"{reason[:1].upper()}{reason[1:]}."))
    elif review["learning"] == "updated":
        show(ui.ask("Avis enregistré, le modèle a appris",
                    f"La correction s'appuie sur {plural(review['n_usable'], 'image relue')} et sert dès "
                    "la prochaine analyse. Seules les images ressemblantes changent de réponse."))
        show(ui.compare(learning_rows(review)))
    elif review["learning"] == "refused":
        show(ui.ask("Avis enregistré, correction refusée",
                    "L'agent a gardé le modèle d'origine : avec ces avis, il se tromperait davantage "
                    "sur les images de validation."))
    elif review["learning"] == "held_out":
        show(ui.ask("Avis enregistré, mais pas appris",
                    f"{reason[:1].upper()}{reason[1:]}. L'apprendre fausserait la note du modèle."))
    else:
        show(ui.ask("Avis enregistré, mais pas appris", f"L'agent ne peut pas apprendre : {reason}."))
    first, second = st.columns(2)
    learned = review["ok"] and review["learning"] == "updated"
    if learned:
        with first:
            if wide_button("Analyser de nouveau"):
                st.session_state["run_again"] = True
                st.rerun()
    with second if learned else first:
        if wide_button("Modifier mon avis"):
            result.pop("review")
            st.rerun()


def learning_state(result: dict):
    """Texte de l'agent Apprentissage dans la rangée des agents."""
    review = result.get("review")
    if not review:
        return None
    if not review["ok"]:
        return "bad", "Avis non enregistré"
    return {"updated": ("ok", "A appris de votre avis"),
            "refused": ("re", "Correction refusée")}.get(review["learning"], ("re", "Avis noté, pas appris"))


with tab_analyse:
    track_slot = st.empty()
    col_left, col_right = st.columns([1, 1.6], gap="medium")

    with col_left:
        lens_slot = st.empty()
        uploaded = st.file_uploader("Image dermatoscopique (JPG ou PNG)", type=["jpg", "jpeg", "png"])
        run = uploaded is not None and wide_button("Analyser l'image", type="primary")
        run = st.session_state.pop("run_again", False) or run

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
        st.session_state["correcting"] = False
        if result.get("valid"):
            st.session_state["history"].append({
                "id": result.get("analysis_id"),
                "Image": uploaded.name,
                "Classe": result["predicted_class"],
                "Confiance": round(result["confidence_score"], 1),
                "Niveau": result["level"],
                "Statut": result["status"],
                "Votre avis": "",
            })

    result = st.session_state.get("result")
    has_result = result is not None and st.session_state.get("result_key") == file_key
    valid = has_result and result.get("valid") and not result.get("error")

    ring = None
    if has_result:
        ring = ui.DANGER if not valid else ui.LENS if result["status"] == "CLAIR" else ui.AMBER
    lens_slot.markdown(ui.lens(uploaded.getvalue(), uploaded.type or "image/jpeg", uploaded.name, ring)
                       if uploaded is not None else ui.lens(), unsafe_allow_html=True)

    if not has_result:
        track = ui.agents_track("idle")
    elif valid:
        track = ui.agents_track("done", result.get("reanalysed", False), bool(result.get("heatmap")),
                                learning_state(result))
    else:
        track = ui.agents_track("error" if result.get("error") else "rejected")
    track_slot.markdown(track, unsafe_allow_html=True)

    if valid and result.get("heatmap") and st.session_state.get("overlay"):
        with col_left:
            show(ui.heatmap_panel(st.session_state["overlay"], result["predicted_class"],
                                  result["heatmap"].get("edge_attention", False),
                                  result["heatmap"].get("simulated", False)))

    with col_right:
        if not has_result:
            show(ui.empty("Prêt à analyser" if uploaded is not None else "Aucune image pour le moment",
                          "Lancez l'analyse pour voir la classe, la confiance et les zones regardées."
                          if uploaded is not None else
                          "Choisissez une image à gauche pour obtenir la classe, la confiance et les "
                          "zones regardées par le CNN."))
        elif result.get("error"):
            show(ui.notice(f"Le système multi-agents n'a pas répondu : {result.get('reason')}. "
                           "Vérifiez que « spade run » et les agents sont lancés.", ui.DANGER))
        elif not valid:
            show(ui.notice(f"L'agent Qualité a refusé l'image : {result.get('reason')}. "
                           "Essayez une image plus nette et bien éclairée.", ui.DANGER))
        else:
            if result.get("demo"):
                show(ui.notice("Mode démonstration : probabilités simulées, logique floue réelle.", ui.AMBER))
            show_verdict(result)
            with st.container(key="review"):
                show_review(result, uploaded.name)
            show(ui.prob_bars(result["probabilities"], CLASS_LABELS))

        if has_result:
            if result.get("fired_rules"):
                with st.expander("Pourquoi cette confiance ? Règles floues déclenchées"):
                    st.dataframe(pd.DataFrame(result["fired_rules"],
                                              columns=["Règle", "Description", "Force"]), hide_index=True)
            with st.expander("Journal des messages échangés entre les agents"):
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
        st.dataframe(pd.DataFrame(st.session_state["history"]).drop(columns="id"), hide_index=True)

# ---------------------------------------------------------------------------
# Onglet Apprentissage : ce que le modele a retenu des avis
# ---------------------------------------------------------------------------
with tab_avis:
    status = learning_status()
    c_state, c_how = st.columns([1.4, 1], gap="medium")
    with c_state:
        if not status:
            show(ui.empty("Aucun avis pour le moment",
                          "Analysez une image, puis dites si la réponse est correcte. Les progrès du "
                          "modèle s'afficheront ici."))
        else:
            with st.container(key="review_state"):
                show(ui.ask(plural(status["n_reviews"], "image relue"),
                            f"Réponse jugée correcte pour {status['n_correct']} ; "
                            f"{plural(status['n_usable'], 'utilisable')} pour apprendre."))
                rows = learning_rows(status)
                if rows:
                    show(ui.compare(rows))
                    st.caption("Avant : modèle d'origine. Après : modèle utilisé par les agents.")
                if live:
                    if st.button("Revenir au modèle d'origine"):
                        answer = reset_model()
                        if answer["ok"]:
                            st.rerun()
                        st.error(f"Remise à zéro impossible : {answer['reason']}")
                    st.caption("Les avis sont mis de côté dans results/reviews, pas supprimés.")
    with c_how:
        st.markdown("""
#### Comment le modèle apprend

Le CNN entraîné ne change pas. L'agent Apprentissage garde une **mémoire des cas relus** : quand une
nouvelle image ressemble à l'un d'eux, il corrige les probabilités. Les autres images gardent la même réponse.

Deux protections :

- une correction qui ferait baisser les scores de validation de plus de 0,5 point est réduite ou refusée ;
- les images de validation et de test ne sont jamais apprises, sinon la note du modèle serait faussée.
""")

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
                       f"Confiance, niveau {details['level']} ({ui.LEVEL_NAMES.get(details['level'], '')})")
            + f'<div style="flex:1 1 240px"><div class="code" style="font-family:var(--display);font-size:2rem;font-weight:700">'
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
        col.line_chart(pd.DataFrame({k: v for k, v in sets.items()}, index=x), height=190,
                       color=[ui.SKIN, ui.AMBER, ui.LENS])  # du plus faible au plus fort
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
| **LearningAgent** | Apprend des avis de l'utilisateur ; peut refuser une correction qui dégrade le modèle | Mémoire des cas relus |
""")
    st.markdown("### Déroulement")
    show(ui.agents_track("done", True, True, ("ok", "A appris de votre avis")))
    st.markdown("""
1. Le coordinateur reçoit l'image et demande un contrôle de qualité.
2. Si l'image est valide, il demande la classification au CNN.
3. Il transmet les probabilités et la qualité à l'agent Décision et, en parallèle, demande
   une carte de chaleur à l'agent Explicabilité.
4. Si la décision est incertaine, une seconde analyse est lancée (une seule fois).
5. Le résultat final est renvoyé à l'interface, avec la carte si elle est disponible.
6. Si l'utilisateur donne son avis, l'agent Apprentissage l'étudie ; le coordinateur transmet ensuite
   la correction à l'agent Classification.
""")
    st.markdown("### Les 7 classes (HAM10000)")
    st.dataframe(pd.DataFrame(list(CLASS_LABELS.items()), columns=["Code", "Classe"]),
                 hide_index=True)

st.markdown('<div class="disclaimer">Projet académique du module Systèmes Multi-Agents. '
            'Ne constitue pas un outil de diagnostic médical.</div>', unsafe_allow_html=True)
