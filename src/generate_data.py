"""Deterministic synthetic benchmark generator; only Python standard library required."""
import csv, random
from pathlib import Path

SKILLS = ["python", "sql", "machine learning", "deep learning", "nlp", "pandas", "numpy", "scikit-learn", "statistics", "excel", "power bi", "tableau", "data visualization", "aws", "azure", "docker", "git", "communication", "project management", "marketing", "sales", "financial modeling", "accounting", "javascript", "react", "html", "css", "java", "testing", "linux"]

SEED = 42
def generate(n=1200):
    rng=random.Random(SEED); rows=[]
    for i in range(n):
        js=set(rng.sample(SKILLS,rng.randint(3,9))); rs=set(rng.sample(SKILLS,rng.randint(1,12)))
        mandatory=set(rng.sample(sorted(js),min(len(js),rng.randint(1,3))))
        ry=rng.choice([None,0,1,2,3,5,7]); cy=rng.choice([None,0,.5,1,2,3,4,6,8,12])
        jd="Skills: "+", ".join(sorted(js))+". " + ("Required: "+", ".join(sorted(mandatory))+". " if mandatory else "") + (f"Minimum {ry} years experience. " if ry is not None else "")
        resume="Experience: "+", ".join(sorted(rs))+". "+(f"{cy} years experience. " if cy is not None else "")+rng.choice(["Bachelor degree","Master degree","degree not stated","Diploma","qualification not stated"])
        recall=len(js&rs)/len(js); meets=mandatory<=rs
        exp_ok=ry is None or cy is None or cy>=ry
        label=int(.58*recall+.25*float(exp_ok)+.17*float(meets)>=.63)
        if rng.random()<.035: label=1-label
        rows.append({"pair_id":i,"resume":resume,"job_description":jd,"label":label,"skill_recall":recall,
                     "mandatory_met":int(meets),"experience_status":"unknown" if ry is None or cy is None else ("meets" if exp_ok else "below")})
    return rows

def main():
    out=Path(__file__).resolve().parents[1]/"data"/"synthetic_pairs.csv";out.parent.mkdir(exist_ok=True)
    rows=generate()
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")
if __name__=="__main__":main()
