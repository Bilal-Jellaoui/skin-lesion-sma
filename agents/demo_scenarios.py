"""Teste les 5 scénarios du cahier des charges (section 15) avec CNN/décision simulés.

    python -m agents.demo_scenarios
"""
import os

os.environ.setdefault("AGENT_TIMEOUT", "3")  # avant l'import de config

import asyncio  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import spade  # noqa: E402

from agents.client import analyze_image_async  # noqa: E402
from agents.run_agents import build_agents  # noqa: E402

IMG_DIR = Path("results/test_images")


def make_images():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base = np.clip(150 + rng.normal(0, 25, (450, 600, 3)), 0, 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 0.7)
    cv2.imwrite(str(IMG_DIR / "nominal.png"), base)
    cv2.imwrite(str(IMG_DIR / "ambiguous_case.png"), base)
    cv2.imwrite(str(IMG_DIR / "blurry.png"), cv2.GaussianBlur(base, (0, 0), 12))
    cv2.imwrite(str(IMG_DIR / "dark.png"), (base * 0.15).astype(np.uint8))
    (IMG_DIR / "not_an_image.jpg").write_text("ceci n'est pas une image")


async def main():
    make_images()
    agents = build_agents(mock_cnn=True, mock_decision=True)
    for a in agents.values():
        await a.start(auto_register=True)
    results = []

    async def run(name, path, expect_type, expect_status=None, expect_reanalyzed=None):
        r = await analyze_image_async(str(path), wait=30)
        c = r["content"]
        ok = r["type"] == expect_type
        if expect_status:
            ok = ok and c.get("status") == expect_status
        if expect_reanalyzed is not None:
            ok = ok and c.get("reanalyzed") == expect_reanalyzed
        results.append(ok)
        detail = c.get("reason") or c.get("error") or \
            f"{c.get('predicted_class')} conf={c.get('confidence')} {c.get('status')} reanalyzed={c.get('reanalyzed')}"
        print(f"[{'PASS' if ok else 'FAIL'}] {name:32s} -> {r['type']} | {detail}")

    await run("1. Image nette et valide", IMG_DIR / "nominal.png", "FINAL_RESULT", "CLAIR", False)
    await run("2a. Image floue", IMG_DIR / "blurry.png", "IMAGE_REJECTED")
    await run("2b. Image très sombre", IMG_DIR / "dark.png", "IMAGE_REJECTED")
    await run("3. Image ambiguë (réanalyse unique)", IMG_DIR / "ambiguous_case.png",
              "FINAL_RESULT", "INCERTAIN", True)
    await run("4. Fichier non image", IMG_DIR / "not_an_image.jpg", "IMAGE_REJECTED")
    await agents["decision"].stop()  # 5. agent éteint
    await asyncio.sleep(1)
    await run("5. Agent éteint (timeout)", IMG_DIR / "nominal.png", "ERROR")

    for name, a in agents.items():
        if name != "decision":
            await a.stop()
    print(f"\n{sum(results)}/{len(results)} scénarios OK. Journal : results/messages_log.jsonl")


if __name__ == "__main__":
    spade.run(main())
