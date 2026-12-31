"""Audit : envoie les 35 questions au gestionnaire de conversation de l'app (App.chat_stream),
configuration identique à .claude/launch.json (auto, Qwen 1.5B en secours, G6 actif).
Aucun fichier du projet n'est modifié ; la réponse brute du modèle est capturée en enveloppant
make_turn dans CE script."""
import sys, json, time, os
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/src"); os.chdir(ROOT)
from app import App
Q = json.load(open(sys.argv[3], encoding="utf-8"))
app = App(generator="auto", local_model="Qwen/Qwen2.5-1.5B-Instruct", verify=True)
print("generator:", app.rag.generator.name, flush=True)
raw = {}
orig = app.make_turn
def make_turn(question, r, cfg, wall_s):
    raw["raw"] = r.raw_answer; raw["contexts"] = r.contexts
    return orig(question, r, cfg, wall_s)
app.make_turn = make_turn
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] for l in open(OUT, encoding="utf-8")}
with open(OUT, "a", encoding="utf-8") as f:
    for q in Q:
        if q["id"] in done: continue
        raw.clear(); t0 = time.perf_counter(); first = None; n = 0
        rec = {"id": q["id"], "cat": q["cat"], "q": q["q"]}
        try:
            store, cid = None, None
            for msgs, store, cid in app.chat_stream(q["q"], store, cid, {}):
                n += 1
                if first is None and n >= 2: first = time.perf_counter() - t0
            wall = time.perf_counter() - t0
            turn = app._find(store, cid)["turns"][-1]
            rec.update(wall=round(wall, 2), first_update=round(first or wall, 2), raw=raw.get("raw"),
                       contexts=raw.get("contexts"), **{k: turn.get(k) for k in
                       ("answer", "refused", "reason", "cited", "context", "generator", "t", "retrieval",
                        "verification", "fallback", "error", "error_detail", "notes")})
        except Exception as e:
            rec["crash"] = f"{type(e).__name__}: {e}"
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(rec["id"], rec.get("wall"), rec.get("refused"), rec.get("reason"), rec.get("cited"), rec.get("context"), rec.get("crash", ""), flush=True)
