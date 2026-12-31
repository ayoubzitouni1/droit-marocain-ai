"""Rejoue G1-G5 (code actuel) sur les raw_answer stockés ; compte les décisions qui changent."""
import json, sys, glob, os
sys.path.insert(0, "src")
import generate as g
def decide(raw, ctx):
    if raw is None: return None
    if g.is_refusal(raw): return "modele"
    if g.explicit_out_of_context(raw, ctx): return "citation_hors_contexte"
    cited = g.extract_citations(raw, ctx)
    if not cited: return "non_sourcee"
    if g.content_words(raw) < g.MIN_CONTENT_WORDS: return "reponse_vide"
    return None
tot = chg = 0
for f in sorted(glob.glob(sys.argv[1] + "/**/*.jsonl", recursive=True)):
    if "generation" not in os.path.basename(f) and "results/generations" not in f.replace("\\","/"): continue
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if "raw_answer" not in r or r.get("refusal_reason") == "score_retrieval": continue
        tot += 1
        new = decide(r["raw_answer"], r["context_articles"])
        if new != r.get("refusal_reason"):
            chg += 1
            print(f"{os.path.relpath(f, sys.argv[1])} {r['id']}: {r.get('refusal_reason')} -> {new}")
print(f"{chg} décisions changées sur {tot}")
