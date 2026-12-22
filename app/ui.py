"""Composants visuels de l'interface Streamlit : thème « verre liquide » et petits blocs HTML.

Toute la mise en forme est ici ; streamlit_app.py ne contient que la logique d'affichage.
"""
import base64
import html

import streamlit as st

# Palette : le champ sombre d'un dermatoscope, la lumière polarisée (sarcelle) et la peau (rose).
ABYSS = "#0A1417"
LENS = "#5EEAD4"
SKIN = "#F0A6A0"
AMBER = "#F6C177"
FROST = "#E8F1F2"
MIST = "#A9BCC1"
DANGER = "#FF8A8A"

LEVEL_COLORS = {"Low": DANGER, "Medium": AMBER, "High": LENS}

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap");
:root {
  --abyss: #0A1417; --lens: #5EEAD4; --skin: #F0A6A0; --amber: #F6C177;
  --frost: #E8F1F2; --mist: #A9BCC1; --danger: #FF8A8A;
  --glass: rgba(255, 255, 255, 0.055);
  --glass-strong: rgba(255, 255, 255, 0.09);
  --edge: rgba(255, 255, 255, 0.14);
  --blur: blur(22px) saturate(160%);
  --display: "Bricolage Grotesque", "Segoe UI", system-ui, sans-serif;
  --body: "Instrument Sans", "Segoe UI", system-ui, sans-serif;
}

/* Fond : des lueurs floues derrière le verre */
.stApp {
  background:
    radial-gradient(42rem 42rem at 8% 12%, rgba(94, 234, 212, 0.20), transparent 60%),
    radial-gradient(38rem 38rem at 92% 78%, rgba(240, 166, 160, 0.18), transparent 60%),
    radial-gradient(30rem 30rem at 70% 8%, rgba(120, 140, 255, 0.10), transparent 60%),
    var(--abyss);
  background-attachment: fixed;
  color: var(--frost);
  font-family: var(--body);
}
.stApp p, .stApp li, .stApp label { font-family: var(--body); }
h1, h2, h3, h4 { font-family: var(--display) !important; letter-spacing: -0.01em; color: var(--frost); }
#MainMenu, footer, [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1240px; }

/* Panneau de verre réutilisable */
.glass {
  background: linear-gradient(145deg, var(--glass-strong), var(--glass));
  backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--edge);
  border-radius: 24px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18), 0 18px 50px rgba(0, 0, 0, 0.35);
  padding: 22px 24px;
  margin-bottom: 16px;
}
.glass h3 { font-size: 1.05rem; font-weight: 600; margin: 0 0 14px 0; padding: 0; color: var(--mist); }

/* En-tête */
.masthead { display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
  flex-wrap: wrap; margin-bottom: 22px; }
.masthead h1 { font-size: clamp(1.9rem, 3.4vw, 2.8rem); font-weight: 700; line-height: 1.05;
  margin: 0; padding: 0; max-width: 20ch; }
.masthead p { color: var(--mist); margin: 10px 0 0 0; max-width: 60ch; font-size: 1rem; line-height: 1.5; }
.live { display: inline-flex; align-items: center; gap: 10px; padding: 9px 16px; border-radius: 999px;
  background: var(--glass-strong); border: 1px solid var(--edge); backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur); font-size: .9rem; color: var(--frost); white-space: nowrap; }
.live i { width: 9px; height: 9px; border-radius: 50%; background: var(--lens);
  box-shadow: 0 0 0 4px rgba(94, 234, 212, 0.18); }
.live.off i { background: var(--amber); box-shadow: 0 0 0 4px rgba(246, 193, 119, 0.18); }

/* La lentille : l'image vue comme au dermatoscope */
.lens-wrap { overflow: hidden; display: flex; flex-direction: column; align-items: center; padding: 28px 18px 18px; }
.lens { position: relative; width: min(290px, 100%); box-sizing: border-box; aspect-ratio: 1; border-radius: 50%;
  padding: 10px; background: conic-gradient(from 210deg, rgba(255,255,255,.35), rgba(255,255,255,.05),
  rgba(94,234,212,.45), rgba(255,255,255,.05), rgba(240,166,160,.4), rgba(255,255,255,.35));
  box-shadow: 0 25px 60px rgba(0,0,0,.45), 0 0 0 1px rgba(255,255,255,.12); }
.lens img, .lens .lens-empty { width: 100%; height: 100%; border-radius: 50%; object-fit: cover; display: block; }
.lens::after { content: ""; position: absolute; inset: 10px; border-radius: 50%; pointer-events: none;
  background: radial-gradient(circle at 30% 22%, rgba(255,255,255,.28), transparent 38%),
              radial-gradient(circle at 50% 50%, transparent 58%, rgba(0,0,0,.55) 100%); }
.lens .lens-empty { background: radial-gradient(circle at 50% 45%, #18323A, #0C191D 70%);
  display: flex; align-items: center; justify-content: center; text-align: center;
  color: var(--mist); font-size: .95rem; padding: 0 18%; line-height: 1.45; }
.lens-ring { position: absolute; inset: -7px; border-radius: 50%; border: 2px solid var(--ring, transparent);
  box-shadow: 0 0 24px var(--ring, transparent); }
.lens-caption { margin-top: 16px; color: var(--mist); font-size: .88rem; text-align: center;
  overflow-wrap: anywhere; }

/* Verdict */
.verdict { display: grid; grid-template-columns: 1fr auto; gap: 18px 28px; align-items: center; }
.verdict .code { font-family: var(--display); font-size: clamp(2.6rem, 5vw, 3.6rem); font-weight: 700;
  line-height: 1; color: var(--frost); }
.verdict .name { color: var(--mist); font-size: 1.05rem; margin-top: 6px; }
.status { display: inline-block; margin-top: 14px; padding: 6px 14px; border-radius: 999px;
  font-weight: 600; font-size: .92rem; border: 1px solid currentColor; background: rgba(0,0,0,.18); }
.note { margin-top: 12px; color: var(--frost); font-size: .95rem; line-height: 1.5; max-width: 52ch; }
.gauge { text-align: center; }
.gauge svg { display: block; margin: 0 auto; }
.gauge .lbl { color: var(--mist); font-size: .85rem; margin-top: 4px; }
.facts { display: flex; gap: 32px; flex-wrap: wrap; margin-top: 4px; padding-top: 16px;
  border-top: 1px solid rgba(255,255,255,.10); grid-column: 1 / -1; }
.fact b { display: block; font-family: var(--display); font-size: 1.3rem; font-weight: 600; color: var(--frost); }
.fact span { color: var(--mist); font-size: .85rem; }

/* Probabilités */
.prow { display: grid; grid-template-columns: 64px minmax(0, 1fr) 64px; gap: 5px 14px;
  align-items: center; margin: 12px 0; }
.prow .c { grid-row: 1 / span 2; font-weight: 600; color: var(--frost); }
.prow .n { grid-column: 2; grid-row: 1; color: var(--mist); font-size: .85rem; }
.prow .t { grid-column: 2; grid-row: 2; height: 8px; border-radius: 999px; background: rgba(255,255,255,.08);
  overflow: hidden; }
.prow .f { height: 100%; border-radius: 999px; background: rgba(169, 188, 193, .55); }
.prow.top .f { background: linear-gradient(90deg, var(--lens), #9AF5E6); box-shadow: 0 0 14px rgba(94,234,212,.5); }
.prow .v { grid-row: 1 / span 2; grid-column: 3; text-align: right; font-variant-numeric: tabular-nums;
  color: var(--frost); }

/* Parcours entre agents (une vraie séquence : numérotée) */
.agents { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin-bottom: 16px; }
.agent { border-radius: 18px; padding: 12px 14px; background: var(--glass); border: 1px solid var(--edge);
  backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); }
.agent .k { color: var(--mist); font-size: .8rem; }
.agent .a { font-weight: 600; color: var(--frost); margin-top: 2px; }
.agent .s { font-size: .85rem; margin-top: 4px; color: var(--mist); }
.agent.ok .s { color: var(--lens); }
.agent.re .s { color: var(--amber); }
.agent.bad .s { color: var(--danger); }
.agent.idle { opacity: .6; }

/* Carte de chaleur */
.heat { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }
.heat figure { margin: 0; }
.heat img { width: 100%; border-radius: 14px; display: block; }
.heat figcaption { color: var(--mist); font-size: .85rem; margin-top: 8px; }
.heat-scale { display: flex; align-items: center; gap: 10px; margin-top: 14px; color: var(--mist); font-size: .85rem; }
.heat-scale i { flex: 0 1 180px; height: 8px; border-radius: 999px;
  background: linear-gradient(90deg, #4662D7, #1AE4B6, #FABA39, #E4460A, #7A0403); }
.heat-note { margin-top: 12px; line-height: 1.5; color: var(--frost); }
.heat-note.edge { color: var(--amber); }

/* Message court */
.notice { border-radius: 18px; padding: 14px 18px; margin-bottom: 16px; line-height: 1.5;
  background: var(--glass); border: 1px solid var(--edge); border-left: 4px solid var(--c, var(--lens));
  backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); color: var(--frost); }

.empty { text-align: center; padding: 64px 24px; color: var(--mist); line-height: 1.5; }
.empty b { display: block; color: var(--frost); font-family: var(--display); font-size: 1.35rem;
  font-weight: 600; margin-bottom: 6px; }
.disclaimer { font-size: .82rem; color: var(--mist); text-align: center; margin: 36px 0 8px; }

/* Widgets Streamlit passés au verre */
section[data-testid="stSidebar"] > div { background: rgba(10, 20, 23, 0.55);
  backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); border-right: 1px solid var(--edge); }
[data-testid="stFileUploaderDropzone"] { background: var(--glass); border: 1.5px dashed rgba(94,234,212,.45);
  border-radius: 20px; backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); }
[role="tablist"] { gap: 6px; background: var(--glass); border: 1px solid var(--edge) !important;
  border-radius: 999px; padding: 5px; width: fit-content; backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur); margin-bottom: 10px; box-shadow: none !important; }
[role="tablist"] [role="tab"] { border-radius: 999px; padding: 8px 18px; height: auto; color: var(--mist);
  border: none !important; }
[role="tablist"] [role="tab"][aria-selected="true"] { background: rgba(94, 234, 212, 0.16); color: var(--frost); }
[role="tablist"] [role="tab"] p { font-weight: 500; }
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display: none; }
.stButton > button, .stDownloadButton > button { border-radius: 999px; padding: .6rem 1.3rem;
  font-weight: 600; border: 1px solid var(--edge); background: var(--glass-strong); color: var(--frost); }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #5EEAD4, #7DD3FC);
  color: #062226; border: none; box-shadow: 0 10px 30px rgba(94,234,212,.35); }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--lens); color: var(--frost); }
.stButton > button[kind="primary"]:hover { color: #062226; filter: brightness(1.06); }
button:focus-visible, [role="tab"]:focus-visible, input:focus-visible {
  outline: 2px solid var(--lens) !important; outline-offset: 3px; }
[data-testid="stExpander"] details { background: var(--glass); border: 1px solid var(--edge); border-radius: 18px;
  backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }

@media (max-width: 760px) {
  .verdict { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: no-preference) {
  .lens-ring { animation: settle 1.6s cubic-bezier(.2,.7,.2,1) 1; }
  @keyframes settle { from { transform: scale(.94); opacity: 0; } to { transform: scale(1); opacity: 1; } }
}
</style>
"""


def inject_css() -> None:
    # Pas de ligne vide : le Markdown de Streamlit couperait le bloc <style> en deux.
    css = "\n".join(line for line in CSS.splitlines() if line.strip())
    st.markdown(css, unsafe_allow_html=True)


def masthead(title: str, subtitle: str, live: bool, live_text: str) -> str:
    cls = "live" if live else "live off"
    return (f'<div class="masthead"><div><h1>{html.escape(title)}</h1>'
            f'<p>{html.escape(subtitle)}</p></div>'
            f'<div class="{cls}" role="status"><i aria-hidden="true"></i>{html.escape(live_text)}</div></div>')


def lens(image_bytes: bytes = None, mime: str = "image/jpeg", caption: str = "",
         ring: str = None) -> str:
    """L'image dans une lentille circulaire ; l'anneau prend la couleur du statut."""
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode()
        inner = f'<img src="data:{mime};base64,{b64}" alt="Image analysée : {html.escape(caption)}">'
    else:
        inner = '<div class="lens-empty">Déposez une image dermatoscopique ci-dessous</div>'
    ring_html = f'<div class="lens-ring" style="--ring:{ring}"></div>' if ring else ""
    cap = f'<div class="lens-caption">{html.escape(caption)}</div>' if caption else ""
    return f'<div class="glass lens-wrap"><div class="lens">{inner}{ring_html}</div>{cap}</div>'


def gauge(score: float, color: str, label: str, size: int = 136) -> str:
    """Anneau de confiance (0-100) en SVG."""
    r = size / 2 - 10
    circ = 2 * 3.14159265 * r
    frac = max(0.0, min(100.0, score)) / 100
    c = size / 2
    return (f'<div class="gauge"><svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
            f'role="img" aria-label="{html.escape(label)} : {score:.0f} sur 100">'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="rgba(255,255,255,.10)" stroke-width="10"/>'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="{color}" stroke-width="10" '
            f'stroke-linecap="round" stroke-dasharray="{circ * frac:.1f} {circ:.1f}" '
            f'transform="rotate(-90 {c} {c})" style="filter:drop-shadow(0 0 8px {color}66)"/>'
            f'<text x="50%" y="50%" text-anchor="middle" dominant-baseline="central" fill="#E8F1F2" '
            f'style="font-family:var(--display);font-size:{size * 0.27:.0f}px;font-weight:700">{score:.0f}</text>'
            f'</svg><div class="lbl">{html.escape(label)}</div></div>')


def verdict(code: str, name: str, status_text: str, status_color: str, note: str,
            score: float, level: str, facts: list) -> str:
    facts_html = "".join(f'<div class="fact"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>'
                         for k, v in facts)
    return (f'<div class="glass"><div class="verdict"><div>'
            f'<div class="code">{html.escape(code)}</div><div class="name">{html.escape(name)}</div>'
            f'<span class="status" style="color:{status_color}">{html.escape(status_text)}</span>'
            f'<div class="note">{html.escape(note)}</div></div>'
            f'{gauge(score, LEVEL_COLORS.get(level, LENS), f"Confiance floue sur 100, niveau {level}")}'
            f'<div class="facts">{facts_html}</div></div></div>')


def notice(text: str, color: str = LENS) -> str:
    return f'<div class="notice" style="--c:{color}">{html.escape(text)}</div>'


def empty(title: str, text: str) -> str:
    return f'<div class="glass empty"><b>{html.escape(title)}</b>{html.escape(text)}</div>'


def prob_bars(probabilities: dict, labels: dict) -> str:
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    rows = []
    for i, (code, p) in enumerate(ranked):
        top = " top" if i == 0 else ""
        rows.append(
            f'<div class="prow{top}"><div class="c">{html.escape(code)}</div>'
            f'<div class="n">{html.escape(labels.get(code, ""))}</div>'
            f'<div class="t"><div class="f" style="width:{p * 100:.1f}%"></div></div>'
            f'<div class="v">{p * 100:.1f} %</div></div>')
    return '<div class="glass"><h3>Probabilités du CNN pour les 7 classes</h3>' + "".join(rows) + "</div>"


def heatmap_panel(image_bytes: bytes, mime: str, overlay_jpg: bytes, code: str,
                  edge: bool, simulated: bool) -> str:
    """Image d'origine et carte Grad-CAM côte à côte, avec légende."""
    original = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
    heat = f"data:image/jpeg;base64,{base64.b64encode(overlay_jpg).decode()}"
    code = html.escape(code)
    if simulated:
        text = "Carte simulée : les agents tournent avec un CNN simulé."
    elif edge:
        text = ("Attention : le CNN s'est surtout appuyé sur le bord de l'image, peut-être pas sur "
                "la lésion. Vérifiez le cadrage avant de vous fier au résultat.")
    else:
        text = f"Les zones chaudes ont le plus compté pour la classe {code}."
    cls = "heat-note edge" if edge and not simulated else "heat-note"
    return (f'<div class="glass"><h3>Ce que le CNN a regardé</h3><div class="heat">'
            f'<figure><img src="{original}" alt="Image d\'origine"><figcaption>Image d\'origine</figcaption></figure>'
            f'<figure><img src="{heat}" alt="Carte de chaleur Grad-CAM pour la classe {code}">'
            f'<figcaption>Carte Grad-CAM, classe {code}</figcaption></figure></div>'
            f'<div class="heat-scale"><span>faible</span><i aria-hidden="true"></i><span>forte</span></div>'
            f'<div class="{cls}">{text}</div></div>')


def agents_track(state: str = "idle", reanalysed: bool = False, explained: bool = False) -> str:
    """Les 5 étapes du SMA. state : idle | done | rejected | error."""
    steps = [("Agent Qualité", "Contrôle et prétraitement"),
             ("Agent Classification", "CNN EfficientNetB0"),
             ("Agent Décision", "Logique floue"),
             ("Agent Explicabilité", "Carte Grad-CAM"),
             ("Coordinateur", "Résultat final")]
    out = []
    for i, (agent, idle_text) in enumerate(steps):
        if state == "idle":
            cls, text = "idle", idle_text
        elif state == "rejected":
            cls, text = ("bad", "Image refusée") if i == 0 else ("idle", "Non sollicité")
        elif state == "error":
            cls, text = "bad", "Interrompu"
        else:
            cls, text = "ok", "Terminé"
            if i == 2 and reanalysed:
                cls, text = "re", "A demandé une réanalyse"
            if i == 3:
                cls, text = ("ok", "Carte prête") if explained else ("idle", "Pas de carte")
        out.append(f'<div class="agent {cls}"><div class="k">Étape {i + 1}</div>'
                   f'<div class="a">{agent}</div><div class="s">{text}</div></div>')
    return '<div class="agents">' + "".join(out) + "</div>"
