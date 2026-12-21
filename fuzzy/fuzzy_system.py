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
# Fonctions d'appartenance
#
# Valeurs CALIBREES sur la validation du CNN (results/cnn/val_predictions.csv) :
# on a releve l'exactitude du CNN par tranche de p1 et de marge, puis place les
# ensembles "Low / Medium / High" la ou l'exactitude change (p1 < 0.5 : environ 40 % de
# reussite ; p1 > 0.9 : environ 97 %). Le Test n'a pas servi a choisir ces valeurs.
# A RE-VERIFIER si le modele change : python -m evaluation.eval_fuzzy --val ... --test ...
#
# trapmf = [a, b, c, d] (trapeze)   trimf = [a, b, c] (triangle)
# ----------------------------------------------------------------------------
MF_PARAMS = {
    "p1": {"low": ("trap", [0.0, 0.0, 0.4, 0.6]),
           "medium": ("tri", [0.4, 0.6, 0.85]),
           "high": ("trap", [0.7, 0.9, 1.0, 1.0])},
    "margin": {"small": ("trap", [0.0, 0.0, 0.1, 0.3]),
               "medium": ("tri", [0.15, 0.4, 0.65]),
               "large": ("trap", [0.5, 0.8, 1.0, 1.0])},
    "quality": {"poor": ("trap", [0.0, 0.0, 0.2, 0.4]),
                "acceptable": ("tri", [0.2, 0.5, 0.8]),
                "good": ("trap", [0.6, 0.8, 1.0, 1.0])},
    "confidence": {"low": ("trap", [0, 0, 20, 45]),
                   "medium": ("tri", [30, 55, 80]),
                   "high": ("trap", [65, 85, 100, 100])},
}


def _build(universe, spec: dict) -> dict:
    out = {}
    for name, (kind, abc) in spec.items():
        out[name] = fuzz.trapmf(universe, abc) if kind == "trap" else fuzz.trimf(universe, abc)
    return out


MF_P1 = _build(X_UNIT, MF_PARAMS["p1"])
MF_MARGIN = _build(X_UNIT, MF_PARAMS["margin"])
MF_QUALITY = _build(X_UNIT, MF_PARAMS["quality"])
MF_CONF = _build(X_CONF, MF_PARAMS["confidence"])

UNCERTAIN_THRESHOLD = 40.0
HIGH_THRESHOLD = 70.0

# ----------------------------------------------------------------------------
# Filet de securite melanome (ajoute apres l'evaluation du CNN v2)
#
# Le CNN ne retrouve que 53 % des melanomes du test : 46 sur 167 sont classes NV.
# Regle : si p(MEL) >= MEL_SAFETY_THRESHOLD alors que la classe predite est une autre,
# le statut passe a INCERTAIN avec un avertissement. La classe predite, la confiance floue
# et le niveau ne changent pas : seul le statut (et donc la revision conseillee) change.
# Seuil choisi sur la VALIDATION (python -m evaluation.melanoma_safety_net) : le plus haut
# seuil qui signale au moins 85 % des melanomes de validation -> 0,15 (89 % en validation,
# 79 % sur le test). Outil pedagogique, pas un outil medical.
# ----------------------------------------------------------------------------
MEL_CLASS = "MEL"
MEL_SAFETY_THRESHOLD = 0.15
MEL_WARNING = "mélanome possible, révision conseillée"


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


def melanoma_alert(probabilities: dict, threshold: float = MEL_SAFETY_THRESHOLD) -> bool:
    """Vrai si p(MEL) depasse le seuil alors que la classe predite n'est pas MEL."""
    if MEL_CLASS not in probabilities:
        return False
    predicted = max(probabilities, key=probabilities.get)
    return predicted != MEL_CLASS and probabilities[MEL_CLASS] >= threshold


def build_decision(content: dict) -> tuple:
    """Applique le contrat de docs/messages.md pour EVALUATE_CONFIDENCE.

    content = {"probabilities": {...}, "quality_score": float, "allow_reanalyze": bool}
    Retourne (type_de_message, contenu) :
      - ("REANALYZE", {"reason": ...})        si INCERTAIN et allow_reanalyze
      - ("DECISION_RESULT", {"confidence", "level", "status", ...}) sinon

    Le filet de securite melanome s'applique a la decision finale seulement : il ne
    declenche pas de reanalyse a lui seul (la reanalyse sert aux confiances faibles).
    """
    probabilities = content["probabilities"]
    d = compute_from_probabilities(probabilities, content["quality_score"])
    if d["status"] == "INCERTAIN" and content.get("allow_reanalyze", False):
        return "REANALYZE", {"reason": f"confiance faible ({d['confidence_score']})"}
    result = {
        "confidence": d["confidence_score"],
        "level": d["level"],
        "status": d["status"],
        "p1": d["p1"],
        "margin": d["margin"],
        "fired_rules": d["fired_rules"],
        "melanoma_alert": False,
    }
    if melanoma_alert(probabilities):
        result["status"] = "INCERTAIN"
        result["melanoma_alert"] = True
        result["warning"] = (f"{MEL_WARNING} (p(MEL) = {probabilities[MEL_CLASS]:.2f}"
                             f" >= {MEL_SAFETY_THRESHOLD})")
    return "DECISION_RESULT", result
