"""Re-mesure, avec le même instrument (G6 actuel, articles entiers), les affirmations des
réponses AFFICHÉES de plusieurs exécutions de bench_e2e, pour une comparaison équitable :
python tools/rescore_shown.py results/benchmarks/e2e_avant results/benchmarks/e2e_apres"""
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
from verify_claims import ClaimVerifier
from generate import extract_citations

A = {a["numero_article"]: a["texte"] for a in json.load(open("data/processed/articles.json", encoding="utf-8"))["articles"]}
v = ClaimVerifier()
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(Path(d) / "rows.jsonl", encoding="utf-8")]
    n = bad = resp = resp_bad = 0
    detail = []
    for r in rows:
        if r["refused"]:
            continue
        arts = {k: A[k] for k in r["context_articles"] if k in A}
        shown = "\n".join(l for l in r["answer"].splitlines() if not l.strip().startswith("_Une partie"))
        res = v.verify(shown, arts, extract_citations, question=r["question"])
        b = [c for c in res.claims if c.status != "verifiee"]
        n += len(res.claims); bad += len(b); resp += 1; resp_bad += bool(b)
        detail += [(r["id"], c.status, round(c.entail, 2), c.text[:140]) for c in b]
    out = {"reponses": resp, "affirmations": n, "non_verifiees": bad, "reponses_avec_non_verifiee": resp_bad}
    print(d, json.dumps(out))
    json.dump({"resume": out, "detail": detail}, open(Path(d) / "affirmations_rescore.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
