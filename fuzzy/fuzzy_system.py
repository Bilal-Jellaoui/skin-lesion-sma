"""Systeme d'inference floue pour la confiance de la decision (Membre 3).

Methode : Mamdani. Outil : scikit-fuzzy (fonctions trimf, trapmf, interp_membership, defuzz).

Entrees  : p1      = probabilite maximale du CNN            [0, 1]
           margin  = p1 - p2 (ecart avec la 2e classe)      [0, 1]
           quality = score de qualite de l'image            [0, 1]
Sortie   : confidence [0, 100], defuzzification par centroide.

Statut : confidence < 40 -> INCERTAIN ; sinon CLAIR (Medium de 40 a 70, High au-dela de 70).

Les fonctions d'appartenance et les regles sont celles du cahier des charges (section 9),
plus 4 regles de couverture (R7 a R10) pour qu'aucune combinaison ne reste sans regle.
"""
import numpy as np
import skfuzzy as fuzz

# ----------------------------------------------------------------------------
# Univers de discours
# ----------------------------------------------------------------------------
X_UNIT = np.linspace(0.0, 1.0, 101)
X_CONF = np.linspace(0.0, 100.0, 1001)

# ----------------------------------------------------------------------------
# Fonctions d'appartenance (valeurs de depart : a calibrer apres les tests)
# ----------------------------------------------------------------------------
MF_P1 = {
    "low": fuzz.trapmf(X_UNIT, [0.0, 0.0, 0.3, 0.5]),
    "medium": fuzz.trimf(X_UNIT, [0.3, 0.55, 0.8]),
    "high": fuzz.trapmf(X_UNIT, [0.6, 0.8, 1.0, 1.0]),
}
MF_MARGIN = {
    "small": fuzz.trapmf(X_UNIT, [0.0, 0.0, 0.1, 0.25]),
    "medium": fuzz.trimf(X_UNIT, [0.1, 0.3, 0.5]),
    "large": fuzz.trapmf(X_UNIT, [0.35, 0.55, 1.0, 1.0]),
}
MF_QUALITY = {
    "poor": fuzz.trapmf(X_UNIT, [0.0, 0.0, 0.2, 0.4]),
    "acceptable": fuzz.trimf(X_UNIT, [0.2, 0.5, 0.8]),
    "good": fuzz.trapmf(X_UNIT, [0.6, 0.8, 1.0, 1.0]),
}
MF_CONF = {
    "low": fuzz.trapmf(X_CONF, [0, 0, 20, 45]),
    "medium": fuzz.trimf(X_CONF, [30, 55, 80]),
    "high": fuzz.trapmf(X_CONF, [65, 85, 100, 100]),
}

UNCERTAIN_THRESHOLD = 40.0
HIGH_THRESHOLD = 70.0


def _deg(universe, mf, value):
    """Degre d'appartenance d'une valeur a un ensemble flou."""
    value = float(np.clip(value, universe[0], universe[-1]))
    return float(fuzz.interp_membership(universe, mf, value))


# ----------------------------------------------------------------------------
# Regles : (id, description, fonction(p, m, q) -> force, ensemble de sortie)
# ET = minimum
# ----------------------------------------------------------------------------
RULES = [
    ("R1", "Qualite Poor -> Confiance Low",
     lambda p, m, q: q["poor"], "low"),
    ("R2", "p1 Low ET marge Small -> Low",
     lambda p, m, q: min(p["low"], m["small"]), "low"),
    ("R3", "p1 High ET marge Large ET qualite Good -> High",
     lambda p, m, q: min(p["high"], m["large"], q["good"]), "high"),
    ("R4", "p1 High ET marge Small -> Medium",
     lambda p, m, q: min(p["high"], m["small"]), "medium"),
    ("R5", "p1 Medium ET marge Medium -> Medium",
     lambda p, m, q: min(p["medium"], m["medium"]), "medium"),
    ("R6", "p1 High ET marge Large ET qualite Acceptable -> Medium",
     lambda p, m, q: min(p["high"], m["large"], q["acceptable"]), "medium"),
    # Regles de couverture (ajoutees au cahier des charges)
    ("R7", "p1 Low -> Low",
     lambda p, m, q: p["low"], "low"),
    ("R8", "p1 Medium ET marge Small -> Low",
     lambda p, m, q: min(p["medium"], m["small"]), "low"),
    ("R9", "p1 Medium ET marge Large -> Medium",
     lambda p, m, q: min(p["medium"], m["large"]), "medium"),
    ("R10", "p1 High ET marge Medium -> Medium",
     lambda p, m, q: min(p["high"], m["medium"]), "medium"),
]


def membership_curves() -> dict:
    """Courbes des fonctions d'appartenance (pour l'affichage / le rapport).

    Retourne {variable: (x, {ensemble: y})}.
    """
    return {
        "p1": (X_UNIT, MF_P1),
        "margin": (X_UNIT, MF_MARGIN),
        "quality": (X_UNIT, MF_QUALITY),
        "confidence": (X_CONF, MF_CONF),
    }


def compute_confidence(p1: float, margin: float, quality: float, details: bool = False) -> dict:
    """Calcule la confiance floue.

    Retourne {"confidence_score": float, "level": "Low|Medium|High",
              "status": "CLAIR|INCERTAIN", "fired_rules": [(id, description, force), ...]}
    Avec details=True, ajoute "memberships" (degres d'appartenance) et "aggregated"
    (courbe de sortie agregee avant defuzzification), utiles pour l'explorateur flou.
    """
    p = {k: _deg(X_UNIT, v, p1) for k, v in MF_P1.items()}
    m = {k: _deg(X_UNIT, v, margin) for k, v in MF_MARGIN.items()}
    q = {k: _deg(X_UNIT, v, quality) for k, v in MF_QUALITY.items()}

    aggregated = np.zeros_like(X_CONF)
    fired = []
    for rule_id, description, strength_fn, out_set in RULES:
        strength = float(strength_fn(p, m, q))
        if strength > 0.0:
            fired.append((rule_id, description, round(strength, 3)))
            # implication (ecretage) puis agregation (maximum)
            aggregated = np.fmax(aggregated, np.fmin(strength, MF_CONF[out_set]))

    if aggregated.sum() == 0.0:
        # Securite : aucune regle ne s'est declenchee -> on ne donne aucune confiance
        score = 0.0
    else:
        score = float(fuzz.defuzz(X_CONF, aggregated, "centroid"))

    if score < UNCERTAIN_THRESHOLD:
        level, status = "Low", "INCERTAIN"
    elif score <= HIGH_THRESHOLD:
        level, status = "Medium", "CLAIR"
    else:
        level, status = "High", "CLAIR"

    result = {
        "confidence_score": round(score, 1),
        "level": level,
        "status": status,
        "fired_rules": fired,
    }
    if details:
        result["memberships"] = {
            "p1": {k: round(v, 3) for k, v in p.items()},
            "margin": {k: round(v, 3) for k, v in m.items()},
            "quality": {k: round(v, 3) for k, v in q.items()},
        }
        result["aggregated"] = aggregated.tolist()
    return result


def compute_from_probabilities(probabilities: dict, quality: float) -> dict:
    """Calcule la confiance a partir du dictionnaire {classe: probabilite} du CNN."""
    ranked = sorted(probabilities.values(), reverse=True)
    p1 = ranked[0]
    p2 = ranked[1] if len(ranked) > 1 else 0.0
    result = compute_confidence(p1, p1 - p2, quality)
    result["p1"] = round(p1, 4)
    result["margin"] = round(p1 - p2, 4)
    return result


def build_decision(content: dict) -> tuple:
    """Applique le contrat de docs/messages.md pour EVALUATE_CONFIDENCE.

    content = {"probabilities": {...}, "quality_score": float, "allow_reanalyze": bool}
    Retourne (type_de_message, contenu) :
      - ("REANALYZE", {"reason": ...})        si INCERTAIN et allow_reanalyze
      - ("DECISION_RESULT", {"confidence", "level", "status", ...}) sinon
    """
    d = compute_from_probabilities(content["probabilities"], content["quality_score"])
    if d["status"] == "INCERTAIN" and content.get("allow_reanalyze", False):
        return "REANALYZE", {"reason": f"confiance faible ({d['confidence_score']})"}
    return "DECISION_RESULT", {
        "confidence": d["confidence_score"],
        "level": d["level"],
        "status": d["status"],
        "p1": d["p1"],
        "margin": d["margin"],
        "fired_rules": d["fired_rules"],
    }
