from __future__ import annotations

import html
import json
from pathlib import Path
import streamlit as st
import pandas as pd
from pypdf import PdfReader

from src.matcher import predict, extract_skills, _requirements, MODEL_PATH

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="CampusPe | Fit with evidence", page_icon="✳️", layout="wide")

if not MODEL_PATH.exists():
    with st.spinner("Preparing the reproducible synthetic model for this environment…"):
        try:
            from src.train import main as train_model
            train_model()
        except Exception as exc:
            st.error(f"Model setup failed: {exc}")
            st.stop()

DEMO_RESUME = """ANANYA SHARMA | DATA ANALYST
3 years of experience | Bengaluru

PROFILE
Data analyst focused on turning business questions into clear, measurable insights.

SKILLS
Python, SQL, pandas, NumPy, statistics, Power BI, Tableau, Excel, Git

EXPERIENCE
Data Analyst | Northstar Retail | 2023–Present
- Built Python and SQL reporting workflows for weekly sales analysis.
- Created Power BI dashboards used by a 12-person operations team.
- Used statistical analysis to investigate changes in conversion and retention.

EDUCATION
Bachelor's degree in Statistics
"""

DEMO_JOB = """DATA ANALYST | CAMPUSPE

What you will do
Turn product and business data into practical insights for cross-functional teams.

Must have
- Required: Python and SQL
- Required: pandas and statistics
- Minimum 2 years of analytics experience
- Bachelor's degree in a quantitative field required

Nice to have
- Power BI or Tableau
- Experience explaining results to non-technical partners
"""

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "job_text" not in st.session_state:
    st.session_state.job_text = ""
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "Paste resume"
if "fit_result" not in st.session_state:
    st.session_state.fit_result = None
if "fit_inputs" not in st.session_state:
    st.session_state.fit_inputs = None

def load_demo() -> None:
    st.session_state.resume_text = DEMO_RESUME
    st.session_state.job_text = DEMO_JOB
    st.session_state.input_mode = "Paste resume"
    st.session_state.fit_result = None
    st.session_state.fit_inputs = None

st.markdown("""
<style>
:root { --ink:#17283d; --muted:#607184; --paper:#f4f6f2; --mint:#d7f5e5; --green:#176b4d; --line:#dfe7e1; --coral:#ed8e68; }
html, body, [class*="css"] { font-family:'DM Sans',system-ui,sans-serif; }
.stApp { background:var(--paper); color:var(--ink); }
header[data-testid="stHeader"] { background:rgba(244,246,242,.88); }
div[data-testid="stAppViewContainer"] > .main { padding-top:1.2rem; }
.block-container { max-width:1160px; padding-top:1.2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',system-ui,sans-serif !important; color:var(--ink) !important; letter-spacing:-.035em; }
.brandbar { display:flex; align-items:center; gap:10px; margin-bottom:28px; color:var(--ink); font-weight:700; letter-spacing:.01em; }
.brandmark { display:inline-flex; width:34px;height:34px;border-radius:11px;align-items:center;justify-content:center;background:#173c35;color:white;font-size:19px; }
.brandmeta { color:#718073;font-size:11px;font-weight:700;letter-spacing:.13em;text-transform:uppercase;margin-left:4px; }
.hero { border-radius:26px; padding:35px 40px; color:white; background:radial-gradient(circle at 88% 15%,rgba(237,142,104,.55),transparent 25%),linear-gradient(120deg,#143d36 0%,#173d45 55%,#244756 100%); margin-bottom:28px; position:relative;overflow:hidden; }
.hero-kicker { color:#bce8d0;font-size:12px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;margin:0 0 11px; }
.hero h1 { font-family:'Manrope',system-ui,sans-serif; font-size:42px; line-height:1.08; color:white !important; margin:0 0 12px; }
.hero-copy { color:#e3eee8;font-size:16px;max-width:680px;line-height:1.6;margin:0; }
.hero-note { margin-top:21px;display:inline-flex;align-items:center;gap:8px;border:1px solid rgba(255,255,255,.19);border-radius:999px;padding:8px 12px;color:#e5f0e9;font-size:12px;background:rgba(255,255,255,.07); }
.section-label { color:#267056;text-transform:uppercase;letter-spacing:.13em;font-size:11px;font-weight:700;margin:3px 0 7px; }
.section-title { font-family:'Manrope',sans-serif;font-size:23px;font-weight:800;letter-spacing:-.035em;color:#17283d;margin:0 0 5px; }
.section-sub { color:#647487;font-size:13px;margin:0 0 15px;line-height:1.55; }
.stButton>button { border-radius:12px;border:1px solid #d2e4d9;background:#e4f5e9;color:#1d5e47;font-weight:700;padding:.58rem 1rem; }
.stButton>button:hover { border-color:#78b394;color:#154e3b;background:#d8f0e1; }
.stButton>button[kind="primary"] { background:#176b4d;border-color:#176b4d;color:#fff; }
.stButton>button[kind="primary"]:hover { background:#12543d;border-color:#12543d;color:#fff; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:rgba(255,255,255,.9);border:1px solid var(--line);border-radius:20px;padding:20px 22px; }
div[data-testid="stTextArea"] textarea { background:#fbfcfa;border:1px solid #dce5de;border-radius:12px;color:#23384a;font-size:13px;line-height:1.55; }
div[data-testid="stFileUploader"] section { background:#fbfcfa;border:1px dashed #a9c7b6;border-radius:13px; }
.result-banner { background:#fff;border:1px solid var(--line);border-radius:22px;padding:24px 28px;display:flex;align-items:center;justify-content:space-between;gap:25px;margin:15px 0 18px; }
.result-label { color:#267056;font-size:11px;font-weight:700;letter-spacing:.13em;text-transform:uppercase;margin-bottom:5px; }
.result-heading { color:#17283d;font-family:'Manrope',system-ui,sans-serif;font-size:27px;font-weight:800;letter-spacing:-.04em;margin:0 0 5px; }
.result-explainer { color:#657688;font-size:13px;line-height:1.5;margin:0;max-width:650px; }
.score { min-width:112px;text-align:center; }
.score-number { color:#176b4d;font-family:'Manrope',system-ui,sans-serif;font-size:38px;font-weight:800;letter-spacing:-.06em;line-height:1; }
.score-caption { color:#68798a;font-size:11px;margin-top:6px; }
.pill { display:inline-flex;align-items:center;border-radius:999px;padding:6px 10px;font-size:11px;font-weight:700;margin:4px 5px 3px 0; }
.pill-good { background:#def4e7;color:#175c42; }
.pill-warn { background:#fff0df;color:#8b4b19; }
.pill-neutral { background:#edf1f4;color:#4d6174; }
.evidence-row { display:flex;justify-content:space-between;gap:12px;align-items:center;padding:11px 0;border-bottom:1px solid #edf0ed;font-size:13px; }
.evidence-row:last-child { border-bottom:0; }
.evidence-name { color:#243a4b;font-weight:600; }
.evidence-status { color:#647487;font-size:12px;text-align:right; }
.metric-box { min-height:115px;background:#f7faf7;border:1px solid #e5ece6;border-radius:15px;padding:15px; }
.metric-title { color:#718074;text-transform:uppercase;letter-spacing:.1em;font-size:10px;font-weight:700; }
.metric-value { color:#1c3345;font-family:'Manrope',system-ui,sans-serif;font-size:21px;font-weight:800;margin-top:6px; }
.metric-detail { color:#697a88;font-size:12px;margin-top:4px; }
.footnote { color:#748174;font-size:11px;line-height:1.55;border-top:1px solid #dfe7e1;padding-top:15px;margin-top:30px; }
@media(max-width:700px){.hero{padding:27px 24px}.hero h1{font-size:33px}.result-banner{align-items:flex-start;flex-direction:column}.score{text-align:left}}
</style>
<div class="brandbar"><span class="brandmark">✳</span><span>CampusPe</span><span class="brandmeta">Talent intelligence · prototype</span></div>
<section class="hero"><p class="hero-kicker">Candidate fit, made explainable</p><h1>Fit with evidence.</h1><p class="hero-copy">A resume is more than a keyword count. Explore how skills, experience and qualifications line up with a role, with clear signals you can review.</p><span class="hero-note">● Offline model &nbsp;·&nbsp; Human review stays in control</span></section>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Explore the prototype",
    ["Live Match Evaluator", "Statistical Findings", "Model Benchmark", "Error & Challenging Cases", "Critical Thinking"],
    label_visibility="visible",
    key="page_nav",
)
st.sidebar.caption("Synthetic research prototype · Human review required")

if page == "Statistical Findings":
    st.markdown('<div class="section-label">Research notebook / 01</div><div class="section-title">Patterns in the synthetic benchmark</div><div class="section-sub">Every figure below is generated from 1,200 reproducible synthetic pairs. These patterns describe the simulation, not real applicants.</div>', unsafe_allow_html=True)
    findings = json.loads((ROOT / "artifacts" / "data_findings.json").read_text(encoding="utf-8"))
    f0, f1, f2, f3, f4 = findings
    m1,m2,m3 = st.columns(3)
    m1.metric("Synthetic pairs", f"{f0['n']:,}")
    m2.metric("Suitable labels", f"{f0['positive_rate']:.1%}")
    m3.metric("Recognized skill terms", "30", help="Fixed synthetic vocabulary used in the prototype")
    a,b = st.columns(2, gap="large")
    with a:
        st.markdown("#### Skill recall by simulated outcome")
        st.bar_chart(pd.DataFrame({"Mean skill recall":[f1["unsuitable"],f1["suitable"]]},index=["Unsuitable","Suitable"]), y="Mean skill recall", color="#176b4d")
        st.caption(f"Mean recall: {f1['unsuitable']:.3f} for unsuitable labels and {f1['suitable']:.3f} for suitable labels.")
    with b:
        rates=f3["rates_by_status"]
        st.markdown("#### Suitable-label rate by experience evidence")
        st.bar_chart(pd.DataFrame({"Suitable-label rate":[rates[k].get("1",0) for k in ["below","meets","unknown"]]},index=["Below","Meets","Unknown"]),y="Suitable-label rate",color="#e38a64")
        st.caption("The label rule treats missing experience as unknown; this is not an empirical hiring trend.")
    st.markdown("#### Additional findings")
    a,b,c=st.columns(3)
    a.metric("Unmet mandatory signals · unsuitable",f"{f2['unmet_rate_unsuitable']:.1%}")
    b.metric("Unmet mandatory signals · suitable",f"{f2['unmet_rate_suitable']:.1%}")
    b.metric("Skill recall ↔ label",f"{f4['correlations']['skill_recall']['label']:.3f}")
    c.metric("Mandatory coverage ↔ label",f"{f4['correlations']['mandatory_met']['label']:.3f}")
    st.warning("These associations are partly built into the synthetic labeling formula. Do not generalize them to real people or jobs.")
    st.markdown('<div class="footnote">Source: deterministic generated benchmark · seed 42 · descriptive statistics only</div>',unsafe_allow_html=True)
    st.stop()

if page == "Model Benchmark":
    report=json.loads((ROOT / "artifacts" / "evaluation.json").read_text(encoding="utf-8"))
    st.markdown('<div class="section-label">Model lab / 02</div><div class="section-title">Compare before you choose</div><div class="section-sub">Models are ranked on validation F1. The locked test set is reported only for the selected model.</div>',unsafe_allow_html=True)
    rows=report["model_comparison_on_validation"]
    table=pd.DataFrame(rows).rename(columns={"model":"Model","validation_accuracy":"Accuracy","validation_balanced_accuracy":"Balanced accuracy","validation_precision":"Precision","validation_recall":"Recall","validation_f1":"F1","validation_roc_auc":"ROC AUC","train_accuracy":"Train accuracy"})
    st.dataframe(table,hide_index=True,width="stretch",column_config={"Accuracy":st.column_config.NumberColumn(format="%.3f"),"Balanced accuracy":st.column_config.NumberColumn(format="%.3f"),"Precision":st.column_config.NumberColumn(format="%.3f"),"Recall":st.column_config.NumberColumn(format="%.3f"),"F1":st.column_config.NumberColumn(format="%.3f"),"ROC AUC":st.column_config.NumberColumn(format="%.3f"),"Train accuracy":st.column_config.NumberColumn(format="%.3f")})
    test=report["selected_model_locked_test_metrics"]
    st.markdown("#### Locked test · selected random forest")
    c1,c2,c3,c4,c5=st.columns(5)
    for col,key,label in [(c1,"accuracy","Accuracy"),(c2,"balanced_accuracy","Balanced accuracy"),(c3,"precision","Precision"),(c4,"recall","Recall"),(c5,"f1","F1")]: col.metric(label,f"{test[key]:.3f}")
    st.markdown("#### Test confusion matrix")
    st.dataframe(pd.DataFrame(test["confusion_matrix"],index=["Actual unsuitable","Actual suitable"],columns=["Predicted unsuitable","Predicted suitable"]),width="stretch")
    st.info("The majority model scores 91.7% accuracy by predicting the dominant class, but has zero suitable-class recall. Accuracy alone would hide this failure. Results measure only the synthetic generator.")
    st.stop()

if page == "Error & Challenging Cases":
    report=json.loads((ROOT / "artifacts" / "evaluation.json").read_text(encoding="utf-8"))
    cases=report["misclassified_cases"]
    st.markdown('<div class="section-label">Failure analysis / 03</div><div class="section-title">Where the model gets it wrong</div><div class="section-sub">The held-out synthetic test includes false positives and false negatives. Each case below exposes a different boundary or data-quality issue.</div>',unsafe_allow_html=True)
    summary=[]
    for i,case in enumerate(cases[:5],1):
        actual="Suitable" if case["actual"] else "Unsuitable"
        pred="Suitable" if case["predicted"] else "Unsuitable"
        summary.append({"Case":i,"Error":"False positive" if case["predicted"] else "False negative","Actual (simulated)":actual,"Predicted":pred,"Skill recall":case["skill_recall"],"Experience evidence":case["experience_status"]})
    st.dataframe(pd.DataFrame(summary),hide_index=True,width="stretch",column_config={"Skill recall":st.column_config.NumberColumn(format="%.2f")})
    st.caption("Test set errors: 9 false positives and 7 false negatives. These labels come from a simulation, not a human review panel.")
    for i,case in enumerate(cases[:5],1):
        with st.expander(f"Case {i} · pair {case['pair_id']} · {'FP' if case['predicted'] else 'FN'}"):
            st.write(f"**Skill recall:** {case['skill_recall']:.2f} · **Experience evidence:** {case['experience_status']}")
            st.write("**Synthetic resume:**")
            st.code(case["resume"])
            st.write("**Synthetic job description:**")
            st.code(case["job_description"])
            st.caption("Root cause review: compare explicit skills and experience signals with the synthetic label rule; noisy labels and unseen wording can invert an otherwise plausible assessment.")
    st.warning("Do not treat any error here as evidence about a real candidate. Use these cases to guide extraction and validation improvements.")
    st.stop()

if page == "Critical Thinking":
    st.markdown('<div class="section-label">Interview notes / 04</div><div class="section-title">Questions worth asking of every model</div><div class="section-sub">The answers below are tied to this prototype’s measured results and limits.</div>',unsafe_allow_html=True)
    answers=[
        ("A model reports 98% accuracy. Is it reliable?","Not from accuracy alone. Compare with the majority baseline, inspect confusion matrix, balanced accuracy, precision/recall, F1 and calibration, then validate with person- and source-separated data. Here, the majority baseline reaches 91.7% accuracy while missing every suitable example."),
        ("How do you find the root cause of an error?","Review false positives and negatives with job-related reason codes. Segment by missing experience, mandatory-skill coverage and resume length, then check whether parsing or the label caused the error. The current report stores ten concrete test errors."),
        ("How can performance improve without more data?","Improve alias and context handling, run feature ablations, audit label ambiguity, calibrate decision bands on validation data, and route uncertain cases for human review. Preserve a locked test set."),
        ("What about unseen skills, roles and profiles?","The regex vocabulary cannot infer semantic equivalents. The prototype marks unrecognized skills as unknown; production should add tested ontology/semantic normalization, out-of-distribution detection and human review."),
        ("How should a deployed model be monitored?","Track score and feature drift, missing fields, override rates, latency and delayed outcomes. Recheck calibration and error rates by job family and relevant lawful groups, version each model/data snapshot and define rollback thresholds."),
        ("What are the three biggest limitations?","Synthetic labels are not real outcomes; regex extraction misses context and synonyms; and a random synthetic split overstates transfer. Remedies are independently reviewed examples, extraction validation, and candidate/source/time-separated external evaluation."),
    ]
    for q,a in answers:
        with st.expander(q,expanded=False): st.write(a)
    st.stop()

top_l, top_r = st.columns([1, 1], vertical_alignment="center")
with top_l:
    st.markdown('<div class="section-label">01 / Set up your review</div><div class="section-title">Start with a candidate and a role</div><div class="section-sub">Paste text or use a PDF. Try the sample first for a quick walkthrough.</div>', unsafe_allow_html=True)
with top_r:
    st.button("✦  Load guided demo", on_click=load_demo, width="stretch")

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown('<div class="section-label">Candidate profile</div><div class="section-title">Resume</div>', unsafe_allow_html=True)
        mode = st.radio("Resume input", ["Paste resume", "Upload PDF"], horizontal=True, key="input_mode", label_visibility="collapsed")
        resume_text = ""
        if mode == "Paste resume":
            resume_text = st.text_area("Resume text", height=250, key="resume_text", placeholder="Paste resume text here…")
        else:
            uploaded = st.file_uploader("Choose a PDF resume", type=["pdf"], key="resume_pdf")
            if uploaded:
                try:
                    resume_text = "\n".join(page.extract_text() or "" for page in PdfReader(uploaded).pages)
                    if resume_text.strip():
                        st.success(f"Text extracted from {uploaded.name}")
                        with st.expander("Review extracted text"):
                            st.text_area("Extracted resume text", value=resume_text, height=180, key="pdf_text_preview", label_visibility="collapsed")
                    else:
                        st.warning("No selectable text found. This may be a scanned PDF; paste the resume text instead.")
                except Exception as exc:
                    st.error(f"Could not read this PDF: {exc}")

with right:
    with st.container(border=True):
        st.markdown('<div class="section-label">Role requirements</div><div class="section-title">Job description</div>', unsafe_allow_html=True)
        job_text = st.text_area("Job description", height=250, key="job_text", placeholder="Paste the role description and mark must-have requirements clearly…")
        st.caption("Tip: phrases such as “required”, “must have” or “minimum” identify mandatory signals.")

analyze_col, hint_col = st.columns([1, 2], vertical_alignment="center")
with analyze_col:
    run = st.button("Analyze candidate fit  →", type="primary", width="stretch")
with hint_col:
    st.caption("No third-party AI service is used. Text is processed by the server running this app; avoid real candidate data in this prototype.")

if run:
    try:
        st.session_state.fit_result = predict(resume_text, job_text)
        st.session_state.fit_inputs = (resume_text, job_text)
    except Exception as exc:
        st.session_state.fit_result = None
        st.session_state.fit_inputs = None
        st.error(str(exc))

result = st.session_state.fit_result
if result and st.session_state.fit_inputs != (resume_text, job_text):
    result = None
    st.info("Your resume or job description changed. Run the analysis again to refresh the result.")
if result:
    st.markdown('<div class="section-label" style="margin-top:32px">02 / Evidence review</div><div class="section-title">A clear read on role fit</div><div class="section-sub">Use the score as a navigation aid. Check the evidence below before drawing a conclusion.</div>', unsafe_allow_html=True)
    status = result["suitability"]
    score = result["matching_score"]
    safe_status = html.escape(status)
    summary = html.escape(result["explanation"])
    st.markdown(f'''<div class="result-banner"><div><div class="result-label">Model assessment · {safe_status}</div><div class="result-heading">{safe_status} for this role</div><p class="result-explainer">{summary}</p></div><div class="score"><div class="score-number">{score}<span style="font-size:17px">/100</span></div><div class="score-caption">synthetic-model fit signal</div></div></div>''', unsafe_allow_html=True)

    matched = result["matched_skills"]
    req_skills = sorted(extract_skills(job_text))
    mandatory = set(_requirements(job_text)[1])
    missing = set(result["missing_mandatory_requirements"])
    c1, c2 = st.columns([1.15, .85], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="section-label">Skill-by-skill evidence</div><div class="section-title">What showed up in the resume?</div>', unsafe_allow_html=True)
            if not req_skills:
                st.info("No skills from the prototype vocabulary were recognized in the job description.")
            else:
                for skill in req_skills:
                    is_match = skill in matched
                    is_mandatory = skill in mandatory
                    label = "Found in resume" if is_match else "Not stated in resume text"
                    badge = "Required" if is_mandatory else "Preferred / mentioned"
                    color_class = "pill-good" if is_match else ("pill-warn" if is_mandatory else "pill-neutral")
                    st.markdown(f'<div class="evidence-row"><span><span class="evidence-name">{html.escape(skill)}</span> <span class="pill pill-neutral">{badge}</span></span><span class="evidence-status"><span class="pill {color_class}">{label}</span></span></div>', unsafe_allow_html=True)
            st.caption("Only terms in the prototype skill vocabulary are matched. ‘Not stated’ means the text did not provide evidence; it does not prove the candidate lacks the skill.")
    with c2:
        with st.container(border=True):
            st.markdown('<div class="section-label">Role essentials</div><div class="section-title">Signals to verify</div>', unsafe_allow_html=True)
            if missing:
                st.warning("Not evidenced in the resume text: " + ", ".join(sorted(missing)) + ". Verify with the candidate before treating these as gaps.")
            else:
                st.success("All recognized mandatory skill signals appear in the resume text.")
            exp = result["experience_assessment"]
            exp_status = {"meets":"Requirement evidenced", "below":"Below stated minimum", "unknown":"Not enough text to assess"}.get(exp["status"], "Not enough text to assess")
            q = result["qualification_assessment"]
            q_status = q["status"]
            q_labels = {"meets":"Requirement evidenced", "below":"Below stated level", "unknown - not stated in resume text":"Not stated in resume text", "not specified in job text":"No requirement stated"}
            q_status_label = q_labels.get(q_status, q_status)
            exp_years = "Not stated" if exp["resume_years"] is None else f"{exp['resume_years']:g} years"
            req_years = "Not stated" if exp["required_years"] is None else f"{exp['required_years']:g} years"
            st.markdown(f'<div class="metric-box"><div class="metric-title">Experience</div><div class="metric-value">{html.escape(exp_status)}</div><div class="metric-detail">Resume: {html.escape(exp_years)} &nbsp;·&nbsp; Role asks: {html.escape(req_years)}</div></div>', unsafe_allow_html=True)
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            candidate_qual = q["resume_qualification"] or "Not stated"
            required_qual = q["required_qualification"] or "Not specified"
            st.markdown(f'<div class="metric-box"><div class="metric-title">Qualification</div><div class="metric-value">{html.escape(q_status_label)}</div><div class="metric-detail">Resume: {html.escape(candidate_qual)} &nbsp;·&nbsp; Role asks: {html.escape(required_qual)}</div></div>', unsafe_allow_html=True)

    with st.expander("How to interpret this score"):
        st.write(result["score_meaning"])
        st.write("Prototype review bands: **70–100** suitable signal, **40–69** partial signal, **0–39** unsuitable signal. These thresholds are provisional and were not validated against real hiring outcomes.")
        st.write("The synthetic benchmark is imbalanced, the skill vocabulary is limited, and this tool may miss synonyms, context, negation and transferable skills. Do not use the score to reject or rank people without independent validation and human review.")

st.markdown('<div class="footnote">CampusPe · AI/ML assignment prototype &nbsp;|&nbsp; Built for transparent review, not automated hiring. No external LLM or paid API is used. A hosted app processes input on its host server.</div>', unsafe_allow_html=True)
