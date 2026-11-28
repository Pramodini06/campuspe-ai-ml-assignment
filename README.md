# CampusPe candidate–job suitability prototype

This repository implements an offline Python prototype that compares resume text with a job description. It returns a 0–100 model score, one of three review bands, recognized matched skills, absent mandatory signals, experience and qualification assessments, and a plain language explanation. It is a research prototype, not a hiring decision system.

## Run it

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.analyze
streamlit run app.py
```

On Windows, you can instead double-click `Run-CampusPe-App.bat`. It creates the virtual environment, installs dependencies if needed, trains the model for that Python environment, and starts Streamlit. Keep the command window open and open the printed Local URL in Edge or Chrome on the same computer. A `localhost` URL opened inside another computer's embedded browser cannot reach this local server.

## Deploy on Streamlit Community Cloud

Community Cloud deploys from a GitHub repository. Put the contents of this folder in a repository, then create an app at [share.streamlit.io](https://share.streamlit.io/) using branch `main` and entry point `app.py`. The first boot trains the synthetic model automatically; subsequent sessions reuse it while the container is running. No secrets are required. Hosted resumes and job descriptions are processed by the Streamlit host, so use synthetic or consented test text only.

You can also call the JSON-serializable API:

```python
from src.matcher import predict
result = predict(resume_text, job_description_text)
```

The UI accepts pasted resume text or a PDF, and has a guided sample to demo the workflow. Its sidebar includes live evaluation, statistical findings, model comparison, error analysis, and critical-thinking responses. PDF extraction uses `pypdf`; scanned image PDFs need OCR and are not handled. The model is generated locally by `python -m src.train` and saved under `artifacts/`.

## Dataset, labels, and assumptions

`src.generate_data.generate()` deterministically generates 1,200 synthetic resume/job pairs from a fixed vocabulary of 30 hard and soft skills. There are no real people, employers, or scraped documents. `data/synthetic_pairs.csv` is generated when training runs. Ground truth is a simulated rubric: 58% recognized job-skill recall, 25% experience compatibility, and 17% mandatory-skill coverage; a threshold of 0.63 creates the label, with 3.5% random label flips to represent ambiguity. Missing experience is treated as unknown in the label rubric. This is not human-annotated relevance and cannot establish real-world hiring validity.

Quality checks: a fixed seed makes the rows reproducible; empty and malformed inputs are rejected by the callable API; aliases are normalized; unrecognized skills are not silently reported as absent from the candidate's actual abilities; missing years are returned as unknown. Synthetic generation is intentionally small and vocabulary-limited. It may create unrealistic combinations, label shortcuts, and a class balance unlike CampusPe's data. The curated skill vocabulary and regex extraction can miss synonyms, context, negation, proficiency, recency, and transferable skills. The label noise is a simulation, not a measured annotation disagreement.

Potential bias: explicit resume wording is rewarded, which can disadvantage candidates with different writing styles, career breaks, nontraditional credentials, or limited English. The feature set avoids names, age, gender, and other demographic fields, but this alone does not establish fairness. Do not use the score to rank or reject real applicants without representative, consented data, job-related validation, human review, and legal/privacy review.

## Analysis and modeling

Training extracts pairwise features: skill recall, precision and Jaccard overlap, mandatory coverage, experience gap and missingness indicators, qualification signals, length signals, plus per-skill matched indicators. `DictVectorizer` is fitted on training rows only. No candidate identifier or direct label feature is included. Synthetic data is generated before a stratified random row split, so the evaluation measures interpolation within this synthetic generator; it does not prove generalization to unseen roles or real profiles.

The training run compares a majority-class baseline, class-balanced logistic regression, class-balanced random forest, and calibrated RBF SVM. F1 on validation selected the random forest. On validation it achieved F1 0.524, balanced accuracy 0.801, precision 0.423, recall 0.688 and ROC AUC 0.884. The majority baseline had 91.7% accuracy but F1 0 and balanced accuracy 0.500, illustrating why accuracy alone is misleading. After selection, the random forest was refit on train plus validation and scored once on the 240-row locked test: accuracy 0.933, balanced accuracy 0.813, precision 0.609, recall 0.667, F1 0.636, ROC AUC 0.777; confusion matrix [[210, 9], [7, 14]] (rows actual unsuitable/suitable, columns predicted unsuitable/suitable). Its 96.5% train accuracy versus 89.6% validation accuracy signals a generalization gap worth investigating. These results remain measurements of a synthetic rule-generated benchmark, not evidence of real hiring performance.

Run `python -m src.train` to produce `artifacts/evaluation.json`, `artifacts/model.joblib`, and `data/synthetic_pairs.csv`. The experiment log records the validation comparison, locked test metrics, split sizes, and up to ten false predictions. The selected model is selected by validation F1; report it as exploratory, not as a final deployment choice.

## Five data-backed findings

`src.analyze` writes `artifacts/data_findings.json` and two SVG charts. In the generated 1,200 rows, the positive label rate is 8.58%. Mean skill recall was 0.185 for unsuitable and 0.435 for suitable labels. Mandatory requirements were unmet in 93.8% of unsuitable versus 52.4% of suitable examples. Suitable label rates were 4.1% where experience was below the requirement, 9.4% where it met the requirement, and 12.8% where experience evidence was unknown. Skill recall and the label correlated at 0.354; mandatory coverage and label correlated at 0.391. These five findings are direct consequences in part of the simulated labeling rubric and should not be interpreted as workforce patterns.

![Synthetic skill recall by label](artifacts/skill_recall_by_label.svg)

![Synthetic label rates by experience evidence](artifacts/label_rate_by_experience.svg)

## Error analysis and known challenging cases

The locked test produced 16 mistakes (9 false positives, 7 false negatives); ten are retained in the evaluation artifact. Five illustrative cases: (1) pair 944 was a false positive with 3 of 5 years and 0.43 skill recall; (2) pair 662 was a false negative with unknown experience and no recognized overlap, despite its simulated suitable label; (3) pair 412 was a false positive with 1 of 7 years despite 0.57 skill recall; (4) pair 985 was a false negative with a noisy suitable label, no recognized skill overlap, and 0.5 of 7 years; (5) pair 928 was a false positive even though stated experience met the requirement and skill recall was 0.50. The generated label rule creates some counterintuitive ground truth, so these are model-versus-simulation errors, not adjudicated candidate judgments. Immediate measurable improvements include evaluating a mandatory-skill feature ablation, tuning score thresholds on validation to raise suitable-class precision from the current 0.423 validation level, tracking false-positive rate specifically on below-requirement cases, and adding unseen-skill extraction coverage checks. Any semantic normalizer should be compared on the same locked pairs and a reviewed extraction sample.

## Critical thinking

1. **Is 98% accuracy reliable?** Not by itself. Check the class distribution and majority baseline; inspect the confusion matrix, precision, recall, F1, balanced accuracy, and PR AUC; verify labels and duplicates; split by candidate/source/time to prevent leakage; inspect calibration and confidence intervals; test a locked external set and subgroup performance. This prototype demonstrates why: a synthetic split only evaluates its own generator, and the majority baseline is reported alongside the ML models.
2. **Find root causes of errors.** Review false positives and negatives with job-relevant reason codes, stratify by experience missingness, skill coverage, category, and profile length, inspect label ambiguity and extraction misses, then test hypotheses with targeted ablations. The JSON preserves error examples and key engineered signals.
3. **Improve without new data.** Audit labels and duplicates; improve normalization/negation and missing-value handling; compare feature ablations and model calibration; tune thresholds against explicit error costs on an existing validation set; use group-aware cross-validation; add uncertainty/review routing. Avoid repeatedly tuning on the locked test set.
4. **Handle unseen skills, roles, and profiles.** The current regex handles unseen vocabulary only as raw text length; it cannot infer semantic equivalence. It abstains from claiming unknown skills are confirmed mismatches and reports missing years as unknown. For production, use a maintained skill ontology with synonym/embedding retrieval, an out-of-distribution signal, and a human-review fallback, then validate without per-input retraining.
5. **Monitor deployment.** Track input/feature drift, missingness, score distributions, override rates, latency, and delayed human outcomes; review calibration and error rates by job family and relevant lawful groups. Use alert thresholds, periodic audits, versioned data/model snapshots, and rollback. Do not infer quality from score drift alone.
6. **Three key limitations and remedies.** (a) Synthetic labels are not real job outcomes: obtain consented, job-related, independently adjudicated examples. (b) Regex vocabulary loses context and unseen skills: expand normalization and test extraction against reviewed examples. (c) Random synthetic split overstates transfer: use candidate/source/time-separated and external evaluations, then monitor after deployment. A fourth limitation is that the model score is not calibrated to hiring outcomes; calibrate with representative validation data and publish decision costs.

## AI use and reproducibility

AI assistance was used to draft code and documentation. All assignment claims are based on the included generator and reproducible local evaluation, not an external language model or paid API. Python and dependency versions can affect output; the seed and model settings are fixed in `src/train.py`. Keep synthetic labels, evaluation metrics, and limitations visible when presenting this work.
