"""Explainable candidate/job matching prototype; no external APIs."""
from __future__ import annotations
import re
from pathlib import Path
from typing import Any

import joblib
from src.generate_data import SKILLS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

ALIASES = {"sklearn": "scikit-learn", "ml": "machine learning", "natural language processing": "nlp", "powerbi": "power bi", "js": "javascript", " ms excel": "excel"}
QUALIFICATIONS = ["phd", "master", "bachelor", "btech", "b.e", "mba", "bsc", "msc", "degree", "diploma"]
QUAL_RANK = {"diploma": 1, "bsc": 2, "bachelor": 2, "btech": 2, "b.e": 2, "master": 3, "msc": 3, "mba": 3, "phd": 4}

def _norm(text: str) -> str:
    text = (text or "").lower()
    for alias, canonical in ALIASES.items():
        text = re.sub(rf"(?<!\w){re.escape(alias.strip())}(?!\w)", canonical, text)
    return re.sub(r"\s+", " ", text)

def extract_skills(text: str) -> set[str]:
    t = _norm(text)
    return {s for s in SKILLS if re.search(rf"(?<![\w+#]){re.escape(s)}(?![\w+#])", t)}

def _years(text: str) -> float | None:
    vals = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", _norm(text))
    return max(map(float, vals)) if vals else None

def _qualification(text: str) -> str | None:
    t = _norm(text)
    found = [q for q in QUAL_RANK if re.search(rf"(?<!\w){re.escape(q)}(?!\w)", t)]
    return max(found, key=lambda q: QUAL_RANK[q]) if found else None

def _requirements(jd: str) -> tuple[set[str], set[str]]:
    t = _norm(jd)
    mandatory = set()
    for line in re.split(r"[\n.;]", t):
        if any(w in line for w in ("must", "required", "mandatory", "minimum", "essential")):
            mandatory |= extract_skills(line)
    return extract_skills(jd), mandatory

def _features(resume: str, jd: str) -> dict[str, float]:
    rs, js = extract_skills(resume), _requirements(jd)[0]
    overlap = rs & js
    jyears, ryears = _years(jd), _years(resume)
    # Keep numeric missingness explicit; never treat absent text as a confirmed mismatch.
    return {
        "skill_recall": len(overlap) / max(1, len(js)),
        "skill_precision": len(overlap) / max(1, len(rs)),
        "skill_jaccard": len(overlap) / max(1, len(rs | js)),
        "mandatory_recall": len(rs & _requirements(jd)[1]) / max(1, len(_requirements(jd)[1])),
        "experience_gap": (ryears - jyears) if ryears is not None and jyears is not None else 0.0,
        "experience_known": float(ryears is not None),
        "experience_required": float(jyears is not None),
        "qualification_signal": float(_qualification(resume) is not None),
        "job_qualification_signal": float(_qualification(jd) is not None),
        "resume_tokens": min(len(_norm(resume).split()), 1000) / 1000,
        "job_tokens": min(len(_norm(jd).split()), 1000) / 1000,
        **{f"skill:{s}": float(s in overlap) for s in SKILLS},
    }

def predict(resume: str, job_description: str) -> dict[str, Any]:
    """Return a JSON-serializable assessment. Score is a calibrated model estimate, not hiring probability."""
    if not isinstance(resume, str) or not isinstance(job_description, str):
        raise TypeError("resume and job_description must be strings")
    if not resume.strip() or not job_description.strip():
        raise ValueError("resume and job_description must not be empty")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model missing. Run: python -m src.train")
    bundle = joblib.load(MODEL_PATH)
    x = bundle["vectorizer"].transform([_features(resume, job_description)])
    p = float(bundle["model"].predict_proba(x)[0, 1])
    score = int(round(p * 100))
    suitability = "Suitable" if score >= 70 else "Partially Suitable" if score >= 40 else "Unsuitable"
    rs, js = extract_skills(resume), _requirements(job_description)[0]
    mandatory = _requirements(job_description)[1]
    req_years, res_years = _years(job_description), _years(resume)
    req_qual, res_qual = _qualification(job_description), _qualification(resume)
    if not req_qual:
        qualification = {"resume_qualification": res_qual, "required_qualification": None, "status": "not specified in job text"}
    elif not res_qual:
        qualification = {"resume_qualification": None, "required_qualification": req_qual, "status": "unknown - not stated in resume text"}
    else:
        qualification = {"resume_qualification": res_qual, "required_qualification": req_qual,
                         "status": "meets" if QUAL_RANK[res_qual] >= QUAL_RANK[req_qual] else "below"}
    return {
        "matching_score": score,
        "suitability": suitability,
        "matched_skills": sorted(rs & js),
        "missing_mandatory_requirements": sorted(mandatory - rs),
        "experience_assessment": {"resume_years": res_years, "required_years": req_years, "status": "unknown" if res_years is None or req_years is None else ("meets" if res_years >= req_years else "below")},
        "qualification_assessment": qualification,
        "explanation": f"Matched {len(rs & js)} of {len(js)} recognized job skills. {len(mandatory-rs)} recognized mandatory skill(s) are absent from the resume text. An absent signal means unknown, not proof the candidate lacks it. Score thresholds are prototype decision bands; review evidence before any decision.",
        "score_meaning": "0-100 model score trained on synthetic labels; not a probability of job performance.",
    }
