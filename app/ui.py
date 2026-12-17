"""Composants visuels (CSS + petits blocs HTML) de l'interface Streamlit."""
import html

import streamlit as st

TEAL = "#2DD4BF"

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(120deg, #0F766E 0%, #2563EB 55%, #7C3AED 100%); color: #fff;
  padding: 28px 32px; border-radius: 18px; margin-bottom: 20px;
  box-shadow: 0 10px 30px rgba(37,99,235,.35);}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0; font-weight: 800;}
.hero p {color: #E0F2FE; margin: 0 0 14px 0; font-size: 1.05rem;}
.chip {display: inline-block; background: rgba(255,255,255,.20); color: #fff;
  border: 1px solid rgba(255,255,255,.35); border-radius: 999px; padding: 4px 13px;
  margin-right: 8px; font-size: .82rem; font-weight: 600;}
.card {background: #162038; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
  border: 1px solid #2A3A5E; box-shadow: 0 4px 16px rgba(0,0,0,.35);}
.card h4 {margin: 0 0 12px 0; color: #F1F5F9; font-size: 1.05rem;}
.kpi {background: #162038; border-radius: 14px; padding: 16px 18px; height: 100%;
  border: 1px solid #2A3A5E; border-top: 3px solid #2DD4BF; box-shadow: 0 4px 16px rgba(0,0,0,.35);}
.kpi-label {color: #94A3B8; font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em;}
.kpi-value {color: #FFFFFF; font-size: 2.1rem; font-weight: 800; line-height: 1.25;}
.kpi-sub {color: #A9B8D0; font-size: .88rem; margin-top: 6px;}
.bar {background: #2A3A5E; border-radius: 999px; height: 9px; margin-top: 8px; overflow: hidden;}
.bar-fill {height: 9px; border-radius: 999px;}
.banner {border-radius: 12px; padding: 14px 18px; font-weight: 700; margin-bottom: 14px; font-size: 1rem;}
.banner.ok {background: rgba(34,197,94,.16); color: #86EFAC; border: 1px solid #22C55E;}
.banner.warn {background: rgba(245,158,11,.16); color: #FCD34D; border: 1px solid #F59E0B;}
.banner.bad {background: rgba(239,68,68,.16); color: #FCA5A5; border: 1px solid #EF4444;}
.banner.info {background: rgba(56,189,248,.14); color: #7DD3FC; border: 1px solid #38BDF8;}
.prow {display: flex; align-items: center; margin: 9px 0;}
.plabel {width: 62px; font-weight: 800; color: #FFFFFF; font-size: .92rem;}
.pname {width: 215px; color: #A9B8D0; font-size: .85rem;}
.pbar {flex: 1; background: #2A3A5E; border-radius: 999px; height: 13px; overflow: hidden;}
.pfill {height: 13px; border-radius: 999px; background: #64748B;}
.pfill.top {background: linear-gradient(90deg, #14B8A6, #38BDF8);}
.pval {width: 66px; text-align: right; font-weight: 700; color: #FFFFFF; font-size: .92rem;}
.steps {margin: 4px 0 12px 0;}
.step {display: inline-block; border-radius: 999px; padding: 6px 14px; font-size: .85rem;
  font-weight: 700; margin: 3px 0;}
.step.ok {background: rgba(34,197,94,.18); color: #86EFAC; border: 1px solid #22C55E;}
.step.bad {background: rgba(239,68,68,.18); color: #FCA5A5; border: 1px solid #EF4444;}
.step.re {background: rgba(245,158,11,.18); color: #FCD34D; border: 1px solid #F59E0B;}
.arrow {color: #64748B; margin: 0 6px; font-weight: 700;}
.sma-badge {background: rgba(245,158,11,.16); color: #FCD34D; border: 1px solid #F59E0B;
  border-radius: 10px; padding: 8px 12px; font-size: .85rem; font-weight: 600; margin-bottom: 10px;}
.placeholder {text-align: center; color: #A9B8D0; padding: 60px 20px;}
.placeholder b {color: #FFFFFF; font-size: 1.15rem;}
.disclaimer {font-size: .8rem; color: #94A3B8; text-align: center; margin-top: 28px;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list) -> str:
    chips_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    return (f'<div class="hero"><h1>{html.escape(title)}</h1>'
            f'<p>{html.escape(subtitle)}</p>{chips_html}</div>')


def banner(kind: str, text: str) -> str:
    return f'<div class="banner {kind}">{html.escape(text)}</div>'


def kpi(label: str, value: str, sub: str = "", bar: float = None, color: str = TEAL) -> str:
    bar_html = ""
    if bar is not None:
        width = max(0.0, min(100.0, bar))
        bar_html = f'<div class="bar"><div class="bar-fill" style="width:{width:.0f}%;background:{color}"></div></div>'
    return (f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>{bar_html}'
            f'<div class="kpi-sub">{html.escape(sub)}</div></div>')


def prob_bars(probabilities: dict, labels: dict) -> str:
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    rows = []
    for i, (code, p) in enumerate(ranked):
        top = " top" if i == 0 else ""
        rows.append(
            f'<div class="prow"><div class="plabel">{html.escape(code)}</div>'
            f'<div class="pname">{html.escape(labels.get(code, ""))}</div>'
            f'<div class="pbar"><div class="pfill{top}" style="width:{p * 100:.1f}%"></div></div>'
            f'<div class="pval">{p * 100:.1f}%</div></div>')
    return '<div class="card"><h4>Probabilités par classe</h4>' + "".join(rows) + "</div>"


def pipeline(rejected: bool, reanalysed: bool) -> str:
    if rejected:
        return ('<div class="steps"><span class="step bad">Qualité ✗ rejetée</span></div>')
    steps = ['<span class="step ok">Qualité ✓</span>',
             '<span class="step ok">Classification CNN ✓</span>']
    if reanalysed:
        steps.append('<span class="step re">Réanalyse demandée</span>')
    steps.append('<span class="step ok">Décision floue ✓</span>')
    steps.append('<span class="step ok">Résultat</span>')
    return '<div class="steps">' + '<span class="arrow">→</span>'.join(steps) + "</div>"
