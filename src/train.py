"""Generate transparent synthetic pairs, compare models, and save reproducible artifacts."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.matcher import _features
from src.generate_data import generate

ROOT = Path(__file__).resolve().parents[1]
DATA, ART = ROOT / "data", ROOT / "artifacts"
SEED = 42

def main():
    DATA.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    df=pd.DataFrame(generate())
    df.to_csv(DATA/"synthetic_pairs.csv",index=False)
    X=[_features(r.resume,r.job_description) for r in df.itertuples()]
    y=df.label.to_numpy()
    ix_trainval,ix_test=train_test_split(np.arange(len(y)),test_size=.20,random_state=SEED,stratify=y)
    ix_train,ix_val=train_test_split(ix_trainval,test_size=.20,random_state=SEED,stratify=y[ix_trainval])
    vec=DictVectorizer(sparse=True)
    Xtr=vec.fit_transform([X[i] for i in ix_train]); Xval=vec.transform([X[i] for i in ix_val])
    models={
        "majority_baseline":DummyClassifier(strategy="prior"),
        "logistic_regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED),
        "random_forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight="balanced",random_state=SEED,n_jobs=-1),
        "rbf_svm":make_pipeline(StandardScaler(with_mean=False),CalibratedClassifierCV(SVC(C=1.0,kernel="rbf",class_weight="balanced",random_state=SEED),method="sigmoid",cv=3)),
    }
    results=[]; validation_preds={}
    for name,model in models.items():
        model.fit(Xtr,y[ix_train]); pred=model.predict(Xval)
        proba=model.predict_proba(Xval)[:,1] if hasattr(model,"predict_proba") else np.zeros(len(pred))
        results.append({"model":name,"validation_accuracy":accuracy_score(y[ix_val],pred),"validation_balanced_accuracy":balanced_accuracy_score(y[ix_val],pred),
                        "validation_precision":precision_score(y[ix_val],pred,zero_division=0),"validation_recall":recall_score(y[ix_val],pred,zero_division=0),
                        "validation_f1":f1_score(y[ix_val],pred,zero_division=0),"validation_roc_auc":roc_auc_score(y[ix_val],proba) if len(set(y[ix_val]))>1 else None,
                        "train_accuracy":accuracy_score(y[ix_train],model.predict(Xtr))})
        validation_preds[name]=pred
    results.sort(key=lambda d:(d["validation_f1"],d["validation_balanced_accuracy"]),reverse=True)
    selected_name=next(r["model"] for r in results if r["model"]!="majority_baseline")
    # Refit only the selected model on train+validation; the locked test is used once for final reporting.
    selected=models[selected_name]
    vec=DictVectorizer(sparse=True)
    Xfit=vec.fit_transform([X[i] for i in ix_trainval]); Xtest=vec.transform([X[i] for i in ix_test])
    selected.fit(Xfit,y[ix_trainval])
    pred_test=selected.predict(Xtest)
    proba_test=selected.predict_proba(Xtest)[:,1]
    test_metrics={"accuracy":accuracy_score(y[ix_test],pred_test),"balanced_accuracy":balanced_accuracy_score(y[ix_test],pred_test),
                  "precision":precision_score(y[ix_test],pred_test,zero_division=0),"recall":recall_score(y[ix_test],pred_test,zero_division=0),
                  "f1":f1_score(y[ix_test],pred_test,zero_division=0),"roc_auc":roc_auc_score(y[ix_test],proba_test),
                  "confusion_matrix":confusion_matrix(y[ix_test],pred_test).tolist()}
    joblib.dump({"model":selected,"vectorizer":vec,"model_name":selected_name,"seed":SEED},ART/"model.joblib")
    mis=[]
    for k, i in enumerate(ix_test):
        if int(pred_test[k]) != int(y[i]):
            row=df.iloc[i]
            mis.append({"pair_id":int(i),"actual":int(y[i]),"predicted":int(pred_test[k]),"skill_recall":row.skill_recall,
                        "experience_status":row.experience_status,"resume":row.resume,"job_description":row.job_description})
    report={"seed":SEED,"n":len(df),"train_n":len(ix_train),"validation_n":len(ix_val),"train_plus_validation_n":len(ix_trainval),"test_n":len(ix_test),"positive_rate":float(y.mean()),"selected_model":selected_name,
            "model_comparison_on_validation":results,"selected_model_locked_test_metrics":test_metrics,
            "confusion_matrix_labels":["unsuitable","suitable"],"misclassified_cases":mis[:10],
            "split":"stratified random pair train/validation/locked-test split; synthetic generation seed fixed; no candidate/company identity features"}
    (ART/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="misclassified_cases"},indent=2))

if __name__=="__main__": main()
