"""Test complet du SMA avec le VRAI CNN sur les images de la demo, et mesure du temps d'analyse.

Prerequis : serveur XMPP lance dans un autre terminal (`spade run`), models/efficientnet.keras
present, images preparees par `python -m evaluation.demo_images --images <dossier>`.

    python -m evaluation.end_to_end                     # demarre lui-meme les 4 agents (vrai CNN)
    python -m evaluation.end_to_end --external-agents   # agents deja lances (python -m agents.run_agents)

Pour chaque image : type de reponse, classe, confiance, statut, reanalyse, avertissement, et
deux temps :
  - temps_client : de l'envoi d'ANALYZE_IMAGE a la reception de la reponse, vu par l'interface
    (inclut la connexion XMPP de l'agent Interface) ;
  - temps_sma : du premier au dernier message de la conversation dans le journal
    (traitement par les agents seuls).
Exigence du cahier des charges : moins de 10 secondes par image.
"""
import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import spade

from agents.client import analyze_image_async
from agents.protocol import read_log
from agents.run_agents import build_agents

LIMIT_S = 10.0


def sma_duration(conversation_id: str) -> float:
    ts = [datetime.fromisoformat(e["timestamp"]) for e in read_log(conversation_id)
          if e.get("direction") == "sent"]
    return round((max(ts) - min(ts)).total_seconds(), 3) if len(ts) > 1 else float("nan")


def expected_type(name: str) -> str:
    if name.startswith("deforme_") or name.startswith("pas_une_image"):
        return "IMAGE_REJECTED"
    return "FINAL_RESULT"


async def main(images_dir: str, external: bool, out_dir: str):
    files = sorted(Path(images_dir).glob("*.jpg"))
    if not files:
        raise SystemExit(f"Aucune image dans {images_dir} (voir evaluation/demo_images.py)")
    agents = {}
    if not external:
        t0 = time.perf_counter()
        agents = build_agents(mock_cnn=False, mock_decision=False)
        for a in agents.values():
            await a.start(auto_register=True)
        print(f"Agents demarres (chargement du modele compris) en {time.perf_counter() - t0:.1f} s")
    rows = []
    try:
        for f in files:
            t = time.perf_counter()
            r = await analyze_image_async(str(f), wait=60)
            dt = round(time.perf_counter() - t, 3)
            c = r.get("content", {})
            row = {"image": f.name, "attendu": expected_type(f.name), "reponse": r.get("type"),
                   "classe": c.get("predicted_class"), "confiance": c.get("confidence"),
                   "niveau": c.get("level"), "statut": c.get("status"),
                   "qualite": c.get("quality_score"), "reanalyse": c.get("reanalyzed"),
                   "avertissement": c.get("warning"),
                   "motif": c.get("reason") or c.get("error"),
                   "temps_client_s": dt, "temps_sma_s": sma_duration(r.get("conversation_id"))}
            row["ok"] = row["reponse"] == row["attendu"]
            rows.append(row)
            print(f"[{'OK' if row['ok'] else 'ECART'}] {f.name:45s} {row['reponse']:15s} "
                  f"{row['classe'] or '':6s} {row['statut'] or row['motif']}  {dt:.2f} s")
    finally:
        for a in agents.values():
            await a.stop()

    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "e2e_results.csv", index=False)
    analysed = df[df["reponse"] == "FINAL_RESULT"]
    summary = {
        "images": len(df), "conformes": int(df["ok"].sum()),
        "temps_client_moyen_s": round(df["temps_client_s"].mean(), 3),
        "temps_client_max_s": round(df["temps_client_s"].max(), 3),
        "temps_sma_moyen_s": round(df["temps_sma_s"].mean(), 3),
        "temps_sma_max_s": round(df["temps_sma_s"].max(), 3),
        "temps_moyen_images_analysees_s": round(analysed["temps_client_s"].mean(), 3) if len(analysed) else None,
        "temps_moyen_avec_reanalyse_s": round(analysed.loc[analysed["reanalyse"] == True, "temps_client_s"].mean(), 3)  # noqa: E712
        if (analysed["reanalyse"] == True).any() else None,  # noqa: E712
        "exigence_moins_de_10_s": bool(df["temps_client_s"].max() < LIMIT_S),
    }
    (out / "e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/demo")
    ap.add_argument("--external-agents", action="store_true")
    ap.add_argument("--out", default="results/e2e")
    a = ap.parse_args()
    spade.run(main(a.images, a.external_agents, a.out))
