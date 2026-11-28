"""Descriptive statistics and SVG charts for the generated benchmark."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"synthetic_pairs.csv"
OUT=ROOT/"artifacts"

def svg_bar(title, labels, values, path, suffix=""):
    w,h=760,390; left,top,bottom=220,70,320; maxv=max(values) or 1
    bars=[]
    for i,(label,val) in enumerate(zip(labels,values)):
        y=top+i*38; bw=(w-left-70)*val/maxv
        bars.append(f'<text x="{left-12}" y="{y+18}" text-anchor="end" font-size="13">{label}</text><rect x="{left}" y="{y}" width="{bw:.1f}" height="25" fill="#2563eb"/><text x="{left+bw+8:.1f}" y="{y+18}" font-size="13">{val:.3f}{suffix}</text>')
    body=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="100%" height="100%" fill="white"/><text x="{left}" y="35" font-size="19" font-weight="bold">{title}</text>'+''.join(bars)+'</svg>'
    path.write_text(body,encoding="utf-8")

def main():
    df=pd.read_csv(DATA); OUT.mkdir(exist_ok=True)
    findings=[]
    findings.append({"finding":"Benchmark size and positive-label share","n":len(df),"positive_rate":round(float(df.label.mean()),4)})
    findings.append({"finding":"Mean simulated skill recall by label","unsuitable":round(float(df[df.label==0].skill_recall.mean()),4),"suitable":round(float(df[df.label==1].skill_recall.mean()),4)})
    findings.append({"finding":"Mandatory-skill coverage by label","unmet_rate_unsuitable":round(float(1-df[df.label==0].mandatory_met.mean()),4),"unmet_rate_suitable":round(float(1-df[df.label==1].mandatory_met.mean()),4)})
    exp=pd.crosstab(df.experience_status,df.label,normalize="index").round(4).to_dict(orient="index")
    findings.append({"finding":"Label mix by experience evidence status","rates_by_status":exp})
    corr=df[["skill_recall","mandatory_met","label"]].corr(numeric_only=True).round(4).to_dict()
    findings.append({"finding":"Feature/label correlations (descriptive only)","correlations":corr})
    (OUT/"data_findings.json").write_text(json.dumps(findings,indent=2),encoding="utf-8")
    means=df.groupby("label").skill_recall.mean()
    svg_bar("Mean skill recall by synthetic label",["Unsuitable","Suitable"],[means.get(0,0),means.get(1,0)],OUT/"skill_recall_by_label.svg")
    rates=df.groupby("experience_status").label.mean()
    svg_bar("Suitable-label rate by experience evidence",list(rates.index),list(rates.values),OUT/"label_rate_by_experience.svg")
    print(json.dumps(findings,indent=2))
if __name__=="__main__":main()
