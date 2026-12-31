"""Rejoue G6 (vérification des affirmations) sur des réponses brutes déjà générées, sans
régénérer : python tools/replay_g6.py results/benchmarks/e2e_<label>/rows.jsonl sortie.json
Les articles sont pris en entier dans data/processed/articles.json (le pipeline peut n'avoir
fourni qu'un sous-chunk) : le rejeu est donc un peu plus indulgent que l'exécution réelle."""
import json, sys
sys.path.insert(0, "src")
from verify_claims import ClaimVerifier
from generate import extract_citations
A = {a["numero_article"]: a["texte"] for a in json.load(open("data/processed/articles.json", encoding="utf-8"))["articles"]}
R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
v = ClaimVerifier()
out = []
for r in R:
    if not r.get("verification"):
        continue
    arts = {n: A[n] for n in r["context_articles"] if n in A}
    res = v.verify(r["raw_answer"], arts, extract_citations, question=r["question"])
    old = r["verification"]["decision"], r["verification"]["reason"]
    out.append(dict(id=r["id"], perimetre=r["perimetre"], old=old, new=(res.decision, res.reason),
                    claims=[(c.status, c.article, round(c.entail, 2), round(c.contradiction, 2), c.missing_values, c.text[:110]) for c in res.claims]))
    print(r["id"], r["perimetre"], old, "->", (res.decision, res.reason))
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
