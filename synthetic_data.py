

"""
synthetic_v2.py
----------------
Pure-Python synthetic patient generator matching the Patient schema in
patient_v2.py. 

Patients are drawn from 4 hidden archetypes crossing disease severity and
social vulnerability, with per-patient noise so it's not a trivially
separable toy problem. 
"""

import random
from patient import Patient

ARCHETYPES = {
    "severe_vulnerable": dict(severity=1.0, vulnerability=1.0, weight=0.28),
    "severe_resourced":  dict(severity=1.0, vulnerability=0.0, weight=0.20),
    "mild_vulnerable":   dict(severity=0.0, vulnerability=1.0, weight=0.27),
    "mild_resourced":    dict(severity=0.0, vulnerability=0.0, weight=0.25),
}


def _bernoulli(rng, p):
    return "Y" if rng.random() < p else "N"


def _blend_choice(rng, categories, low_probs, high_probs, level):
    """Blend two probability vectors by `level` in [0,1] and sample.
    level=0 -> pure low_probs, level=1 -> pure high_probs."""
    probs = [(1 - level) * lo + level * hi for lo, hi in zip(low_probs, high_probs)]
    total = sum(probs)
    probs = [p / total for p in probs]
    return rng.choices(categories, weights=probs, k=1)[0]


def generate_synthetic_patients(n=120, seed=42):
    """
    Returns
    -------
    patients : list[Patient]
    true_archetype : dict[patient_id -> archetype name]  (validation only)
    """

    rng = random.Random(seed)
    names = list(ARCHETYPES.keys())
    weights = [ARCHETYPES[nm]["weight"] for nm in names]

    patients = []
    true_archetype = {}

    for i in range(1, n + 1):
        arch_name = rng.choices(names, weights=weights, k=1)[0]
        a = ARCHETYPES[arch_name]

        # per-patient noise so archetypes aren't purely deterministic 0/1
        sev = min(1.0, max(0.0, rng.gauss(a["severity"], 0.25)))
        vuln = min(1.0, max(0.0, rng.gauss(a["vulnerability"], 0.25)))

        shortbreath = _bernoulli(rng, 0.10 + 0.55 * sev)
        headache    = _bernoulli(rng, 0.20 + 0.35 * sev)
        musclepain  = _bernoulli(rng, 0.15 + 0.55 * sev)
        chestpain   = _bernoulli(rng, 0.05 + 0.55 * sev)
        cough       = _bernoulli(rng, 0.20 + 0.55 * sev)
        fatigue     = _bernoulli(rng, 0.25 + 0.60 * sev)

        housing = _blend_choice(
            rng, ["Stable", "Unstable", "Homeless"],
            low_probs=[0.90, 0.08, 0.02], high_probs=[0.35, 0.45, 0.20], level=vuln,
        )
        employment = _blend_choice(
            rng, ["Employed", "Unemployed", "Retired", "Disabled"],
            low_probs=[0.65, 0.05, 0.15, 0.15], high_probs=[0.15, 0.40, 0.10, 0.35], level=vuln,
        )
        education = _blend_choice(
            rng, ["No HS", "HS Diploma", "2/4 Year", "Graduate/Professional"],
            low_probs=[0.05, 0.20, 0.35, 0.40], high_probs=[0.30, 0.40, 0.20, 0.10], level=vuln,
        )
        social_support = _blend_choice(
            rng, ["Strong", "Moderate", "Weak"],
            low_probs=[0.65, 0.25, 0.10], high_probs=[0.15, 0.35, 0.50], level=vuln,
        )
        access_to_care = _blend_choice(
            rng, ["Excellent", "Good", "Fair", "Poor"],
            low_probs=[0.50, 0.30, 0.15, 0.05], high_probs=[0.05, 0.15, 0.35, 0.45], level=vuln,
        )

        p = Patient(
            i, shortbreath, headache, musclepain, chestpain, cough, fatigue,
            housing, employment, education, social_support, access_to_care,
        )
        patients.append(p)
        true_archetype[i] = arch_name

    return patients, true_archetype