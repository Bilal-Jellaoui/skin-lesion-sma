"""Tests du systeme flou. Lancer : python tests/test_fuzzy.py (depuis la racine du depot)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fuzzy.fuzzy_system import build_decision, compute_confidence, compute_from_probabilities  # noqa: E402


def check(name, result, level=None, status=None):
    ok = (level is None or result["level"] == level) and (status is None or result["status"] == status)
    print(f"[{'OK' if ok else 'ECHEC'}] {name}: score={result['confidence_score']} "
          f"niveau={result['level']} statut={result['status']}")
    assert ok, f"{name} : attendu level={level} status={status}"


# Cas typiques
check("Image nette, CNN tres sur",
      compute_confidence(p1=0.95, margin=0.85, quality=0.9), "High", "CLAIR")
check("Probabilites proches (ambigu)",
      compute_confidence(p1=0.45, margin=0.05, quality=0.8), "Low", "INCERTAIN")
check("Cas intermediaire",
      compute_confidence(p1=0.70, margin=0.30, quality=0.6), "Medium", "CLAIR")
check("Mauvaise qualite meme si CNN sur",
      compute_confidence(p1=0.95, margin=0.80, quality=0.1), None, "INCERTAIN")

# A partir d'un dictionnaire de probabilites
probas = {"MEL": 0.48, "NV": 0.44, "BKL": 0.04, "BCC": 0.02, "AKIEC": 0.01, "DF": 0.005, "VASC": 0.005}
check("Dictionnaire : MEL 0.48 vs NV 0.44", compute_from_probabilities(probas, 0.8), "Low", "INCERTAIN")

# Balayage : aucune combinaison ne doit planter ni sortir de [0, 100]
count = 0
for p1 in [i / 20 for i in range(0, 21)]:
    for margin in [i / 20 for i in range(0, 21)]:
        if margin > p1:
            continue
        for quality in [i / 10 for i in range(0, 11)]:
            r = compute_confidence(p1, margin, quality)
            assert 0.0 <= r["confidence_score"] <= 100.0
            count += 1
print(f"[OK] Balayage de {count} combinaisons sans erreur")

# Monotonie simple : plus la marge augmente, la confiance ne doit pas baisser
scores = [compute_confidence(0.9, mg, 0.9)["confidence_score"] for mg in [0.0, 0.2, 0.4, 0.6, 0.8]]
print("Scores selon la marge (p1=0.9, qualite=0.9) :", scores)
assert all(a <= b + 1e-6 for a, b in zip(scores, scores[1:])), "La confiance devrait croitre avec la marge"
print("[OK] Monotonie par rapport a la marge")
# Details (utilises par l'explorateur flou de l'interface)
d = compute_confidence(0.7, 0.3, 0.6, details=True)
assert set(d["memberships"]) == {"p1", "margin", "quality"} and len(d["aggregated"]) == 1001
print("[OK] Mode details (degres d'appartenance + sortie agregee)")
# Contrat avec le Coordinator (docs/messages.md)
ambigu = {"MEL": 0.46, "NV": 0.40, "BKL": 0.07, "BCC": 0.03, "AKIEC": 0.02, "DF": 0.01, "VASC": 0.01}
clair = {"NV": 0.88, "MEL": 0.05, "BKL": 0.03, "BCC": 0.02, "AKIEC": 0.01, "DF": 0.005, "VASC": 0.005}
t, c = build_decision({"probabilities": ambigu, "quality_score": 0.8, "allow_reanalyze": True})
assert t == "REANALYZE" and "reason" in c, (t, c)
t, c = build_decision({"probabilities": ambigu, "quality_score": 0.8, "allow_reanalyze": False})
assert t == "DECISION_RESULT" and c["status"] == "INCERTAIN", (t, c)
t, c = build_decision({"probabilities": clair, "quality_score": 0.8, "allow_reanalyze": True})
assert t == "DECISION_RESULT" and c["status"] == "CLAIR" and c["level"] == "High", (t, c)
assert {"confidence", "level", "status"} <= set(c)
print("[OK] Contrat Coordinator : REANALYZE / DECISION_RESULT")
print("Tous les tests sont passes.")
