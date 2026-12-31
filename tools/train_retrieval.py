"""Fine-tuning de la recherche sur les questions synthétiques (tools/make_synthetic_questions.py).

    python tools/train_retrieval.py mine     # négatifs difficiles, avec le système d'origine
    python tools/train_retrieval.py embed    # encodeur bge-m3      -> models/bge-m3-ft
    python tools/train_retrieval.py rerank   # bge-reranker-v2-m3   -> models/bge-reranker-v2-m3-ft
    python tools/train_retrieval.py val      # Recall@1/5 sur la validation synthétique, avant/après

Choix (sobres, adaptés à une T4 de 16 Go, sans recherche d'hyperparamètres sur les jeux
d'évaluation — ceux-ci ne servent qu'à la comparaison finale, via src/benchmark.py) :
- 1 époque, lr 1e-5, warmup 10 %, fp16 mixte, graine 42 ;
- couche d'embeddings des mots GELÉE (≈ 256 M paramètres sur 568 M pour XLM-R large) :
  moins de mémoire et moins d'oubli du vocabulaire général et de l'arabe ;
- encodeur : MultipleNegativesRankingLoss (version « cached », grands lots en peu de mémoire)
  avec 1 négatif difficile et lots sans doublon de passage (plusieurs questions par passage) ;
- reranker : entropie croisée binaire, 1 positif + 3 négatifs difficiles par question, tirés
  du pool que le reranker voit en production (dense + BM25 fusionnés, 20 premiers).
Négatifs difficiles : passages d'AUTRES articles, rangs 3 à 20 ; un autre passage du même
article n'est jamais pris comme négatif.
"""
from __future__ import annotations

import argparse
import os
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
DATA = ROOT / "data/train"
MODELS = ROOT / "models"
EMBED_BASE, EMBED_FT = "BAAI/bge-m3", MODELS / "bge-m3-ft"
RERANK_BASE, RERANK_FT = "BAAI/bge-reranker-v2-m3", MODELS / "bge-reranker-v2-m3-ft"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def seed_all() -> None:
    import numpy as np
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def chunks_by_id() -> dict[str, dict]:
    return {c["id"]: c for c in read_jsonl(ROOT / "index/chunks.jsonl")}


def cmd_mine(a) -> None:
    from retrieve import HybridRetriever, RetrieverConfig
    rows = read_jsonl(a.data)
    ch = chunks_by_id()
    r = HybridRetriever(ROOT / "index")
    cfg = RetrieverConfig(use_rerank=False, dedup_articles=False, spell_correct=False, split_multi=False,
                          article_lookup=False)
    rng = random.Random(SEED)
    out = DATA / "mined.jsonl"
    t0 = time.perf_counter()
    with open(out, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            hits = r.retrieve(row["question"], config=cfg, top_k=20)
            pool = [h.chunk_id for h in hits]
            negs = [c for c in pool[2:] if ch[c]["numero_article"] != row["article"]]
            rng.shuffle(negs)
            f.write(json.dumps({**row, "rang_origine": pool.index(row["chunk_id"]) + 1 if row["chunk_id"] in pool else None,
                                "negatifs": negs[:3]}, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"  {i}/{len(rows)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"-> {out}")


def freeze_word_embeddings(hf_model) -> int:
    base = getattr(hf_model, "roberta", None) or getattr(hf_model, "base_model", hf_model)
    n = 0
    for p in base.embeddings.word_embeddings.parameters():
        p.requires_grad = False
        n += p.numel()
    return n


def cmd_embed(a) -> None:
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    seed_all()
    ch = chunks_by_id()
    rows = [r for r in read_jsonl(DATA / "mined.jsonl") if r["split"] == "train" and r["negatifs"]]
    ds = Dataset.from_dict({"anchor": [r["question"] for r in rows],
                            "positive": [ch[r["chunk_id"]]["text"] for r in rows],
                            "negative": [ch[r["negatifs"][0]]["text"] for r in rows]})
    model = SentenceTransformer(EMBED_BASE, device=a.device)
    model.max_seq_length = a.max_seq_length
    frozen = freeze_word_embeddings(model[0].auto_model)
    # checkpointing NON réentrant : la variante réentrante, avec les embeddings gelés, ne propage
    # aucun gradient (« Gradients will be None ») et a bloqué le run Kaggle v15 pendant 12 h.
    model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=a.mini_batch)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(MODELS / "_ckpt_embed"), num_train_epochs=1, per_device_train_batch_size=a.batch,
        learning_rate=a.lr, warmup_ratio=0.1, fp16=a.device.startswith("cuda"), seed=SEED, data_seed=SEED,
        batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=10, save_strategy="no", report_to="none")
    t0 = time.perf_counter()
    SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss).train()
    model.save(str(EMBED_FT))
    info = {"base": EMBED_BASE, "exemples": len(rows), "epoques": 1, "lr": a.lr, "lot": a.batch,
            "max_seq_length": a.max_seq_length, "parametres_geles": frozen,
            "duree_s": round(time.perf_counter() - t0, 1), "graine": SEED}
    (EMBED_FT / "training_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def cmd_rerank(a) -> None:
    import torch
    from sentence_transformers import InputExample
    from sentence_transformers.cross_encoder import CrossEncoder
    from torch.utils.data import DataLoader
    seed_all()
    ch = chunks_by_id()
    rows = [r for r in read_jsonl(DATA / "mined.jsonl") if r["split"] == "train" and r["negatifs"]]
    ex = []
    for r in rows:
        ex.append(InputExample(texts=[r["question"], ch[r["chunk_id"]]["text"]], label=1.0))
        ex += [InputExample(texts=[r["question"], ch[n]["text"]], label=0.0) for n in r["negatifs"][:3]]
    ce = CrossEncoder(RERANK_BASE, num_labels=1, max_length=a.max_seq_length, device=a.device)
    frozen = freeze_word_embeddings(ce.model)
    g = torch.Generator().manual_seed(SEED)
    dl = DataLoader(ex, shuffle=True, batch_size=a.batch, generator=g)
    t0 = time.perf_counter()
    ce.fit(train_dataloader=dl, epochs=1, warmup_steps=int(0.1 * len(dl)), optimizer_params={"lr": a.lr},
           use_amp=a.device.startswith("cuda"), show_progress_bar=False)
    ce.save(str(RERANK_FT))
    info = {"base": RERANK_BASE, "questions": len(rows), "paires": len(ex), "epoques": 1, "lr": a.lr,
            "lot": a.batch, "max_length": a.max_seq_length, "parametres_geles": frozen,
            "duree_s": round(time.perf_counter() - t0, 1), "graine": SEED}
    (RERANK_FT / "training_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def cmd_val(a) -> None:
    """Contrôle rapide sur la validation synthétique (passages jamais vus à l'entraînement)."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import CrossEncoder
    ch = chunks_by_id()
    ids = sorted(ch)
    val = [r for r in read_jsonl(DATA / "mined.jsonl") if r["split"] == "val"]
    res: dict = {"n_val": len(val)}
    dt = torch.float16 if a.device.startswith("cuda") else torch.float32
    for tag, path in (("origine", EMBED_BASE), ("fine-tuné", str(EMBED_FT))):
        if tag == "fine-tuné" and not EMBED_FT.exists():
            continue
        m = SentenceTransformer(path, device=a.device, model_kwargs={"torch_dtype": dt})
        P = m.encode([ch[i]["text"] for i in ids], normalize_embeddings=True, batch_size=16)
        Q = m.encode([r["question"] for r in val], normalize_embeddings=True, batch_size=32)
        rank = np.argsort(-(Q @ P.T), axis=1)
        arts = np.array([ch[i]["numero_article"] for i in ids])
        hit = [[arts[j] for j in row[:5]] for row in rank]
        res[f"encodeur {tag}"] = {"R@1": float(np.mean([h[0] == r["article"] for h, r in zip(hit, val)])),
                                  "R@5": float(np.mean([r["article"] in h for h, r in zip(hit, val)]))}
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for tag, path in (("origine", RERANK_BASE), ("fine-tuné", str(RERANK_FT))):
        if tag == "fine-tuné" and not RERANK_FT.exists():
            continue
        ce = CrossEncoder(path, max_length=512, device=a.device, automodel_args={"torch_dtype": dt})
        ok1 = []
        for r in val:                       # reranking du pool d'origine (positif + négatifs minés)
            cands = [r["chunk_id"]] + r["negatifs"]
            s = ce.predict([(r["question"], ch[c]["text"]) for c in cands], show_progress_bar=False)
            ok1.append(int(np.argmax(s)) == 0)
        res[f"reranker {tag} (positif contre 3 négatifs difficiles)"] = {"R@1": float(np.mean(ok1))}
        del ce
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = DATA / "validation_synthetique.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["mine", "embed", "rerank", "val"])
    ap.add_argument("--data", default=DATA / "synthetic.jsonl", type=Path)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--mini-batch", type=int, default=8, help="embed : sous-lot de la perte « cached »")
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--device", default="cuda", help="cuda ou cpu (essai local)")
    a = ap.parse_args()
    # un seul GPU : avec 2 T4 Kaggle, le Trainer passe en DataParallel, incompatible avec la perte
    # « cached » + checkpointing (blocage du run v15). À fixer avant le premier import de torch.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if a.batch is None:
        a.batch = 32 if a.cmd == "embed" else 16
    MODELS.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    {"mine": cmd_mine, "embed": cmd_embed, "rerank": cmd_rerank, "val": cmd_val}[a.cmd](a)


if __name__ == "__main__":
    main()
