"""
Graphiques avant/après (SVG) à partir des résultats MESURÉS de results/benchmarks/*/summary.json.

    python tools/make_charts.py                                   -> results/figures/*.svg
    python tools/make_charts.py --before nb_origine --after nb_optimise --out results/figures_nb

Aucune dépendance : les SVG sont écrits directement (les marques sont placées à partir des
données). Couleurs : palette catégorielle de référence validée (bleu = version d'origine,
orange = version optimisée), avec variante sombre ; les valeurs sont écrites en clair sur
chaque barre et reprises dans les tableaux du README (vue tableau).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "results/benchmarks"
OUT = ROOT / "results/figures"
W = 400
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
STYLE = """
<style>
  .s {fill:#ffffff} .t1 {fill:#191919} .t2 {fill:#666666} .ax {stroke:#d9d9d9}
  .c1 {fill:#257de0} .c2 {fill:#f47230} .c3 {fill:#00b894} .c4 {fill:#f2a600}
  .gap {stroke:#ffffff}
  @media (prefers-color-scheme: dark) {
    .s {fill:#191919} .t1 {fill:#efefef} .t2 {fill:#9c9c9c} .ax {stroke:#3a3a3a}
    .c1 {fill:#338ced} .c2 {fill:#e76624} .c3 {fill:#00a888} .c4 {fill:#d28e05}
    .gap {stroke:#191919}
  }
  text {font-family: %s}
</style>""" % FONT


def load(label: str) -> dict:
    return json.loads((B / label / "summary.json").read_text(encoding="utf-8"))


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def svg(h: int, body: list[str], title: str, desc: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
            f'role="img" aria-labelledby="t d"><title id="t">{esc(title)}</title>'
            f'<desc id="d">{esc(desc)}</desc>{STYLE}'
            f'<rect class="s" width="{W}" height="{h}"/>' + "".join(body) + "</svg>\n")


def text(x, y, s, cls="t1", size=11, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def bar(x, y, w, h, cls, round_end=True) -> str:
    """Barre horizontale ancrée à gauche ; extrémité droite arrondie (4 px)."""
    if w <= 0:
        return ""
    r = min(4, w / 2, h / 2) if round_end else 0
    return (f'<path class="{cls}" d="M{x:.1f},{y:.1f} h{w - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} '
            f'v{h - 2 * r:.1f} q0,{r:.1f} -{r:.1f},{r:.1f} h-{w - r:.1f} z"/>')


def legend(y, items) -> list[str]:
    out, x = [], 16
    for cls, lab in items:
        out.append(f'<rect class="{cls}" x="{x}" y="{y - 9}" width="10" height="10" rx="2"/>')
        out.append(text(x + 14, y, lab, "t2", 10.5))
        x += 22 + len(lab) * 5.6
    return out


# -- 1. latence de la recherche par étape ------------------------------------------------
def chart_search(base: dict, opt: dict) -> str:
    """Barres groupées par étape. Pas de barre empilée : les moyennes par étape portent sur
    des populations différentes (les requêtes « article N » sautent le reranker), leur somme
    n'est pas le total mesuré."""
    def ms(s, k):
        lat = s["retrieval"]["dense+bm25+rerank"]["latence_s"]
        if k == "bm25_s":
            return (lat["bm25_s"]["mean"] + lat["fuse_s"]["mean"]) * 1000
        return lat[k]["mean"] * 1000

    rows = [("Total mesuré", "total_s"), ("Reranker", "rerank_s"), ("Encodage de la requête", "embed_s"),
            ("Recherche dense", "dense_s"), ("BM25 + fusion RRF", "bm25_s")]
    vmax = max(ms(base, "total_s"), ms(opt, "total_s"))
    x0, xw, top = 16, 270, 58
    body = [text(16, 22, "Temps de recherche par question (ms)", size=13, weight=600),
            text(16, 38, "Tesla T4, dense+BM25+reranker, 70 requêtes × 3 exécutions", "t2", 10)]
    for i, (lab, k) in enumerate(rows):
        y = top + i * 44
        body.append(text(x0, y, lab, size=11, weight=600))
        for j, (v, cls) in enumerate([(ms(base, k), "c1"), (ms(opt, k), "c2")]):
            yy = y + 5 + j * 15
            body.append(bar(x0, yy, v / vmax * xw, 12, cls))
            body.append(text(x0 + v / vmax * xw + 6, yy + 10, f"{v:.1f} ms" if v < 10 else f"{v:.0f} ms",
                             size=10))
    yl = top + len(rows) * 44 + 2
    body += legend(yl, [("c1", "version d'origine"), ("c2", "version optimisée")])
    body.append(text(16, yl + 18, "Reranker : 20 candidats au lieu de 30, triés par longueur.", "t2", 9.5))
    body.append(text(16, yl + 31, "Dense : recherche exacte au lieu de HNSW.", "t2", 9.5))
    return svg(yl + 40, body, "Temps de recherche par étape, avant et après optimisation",
               f"Total {ms(base, 'total_s'):.0f} ms avant, {ms(opt, 'total_s'):.0f} ms après, sur Tesla T4.")


# -- 2. délai avant le premier mot affiché ------------------------------------------------
def chart_first_word(base: dict, opt: dict) -> str:
    def gen(s, key):
        return next((v for k, v in (s.get("generation") or {}).items() if key in k), None)

    def before(g):     # sans streaming : le 1er mot arrive avec la réponse complète
        lat = g["latence_s"]
        return lat["recherche"]["mean"] + lat["generation_hors_attentes_quota"]["mean"], \
            lat["generation_hors_attentes_quota"]["n"]

    def after(g):
        lat = g["latence_s"]
        return lat["premier_fragment_depuis_question"]["mean"], lat["premier_fragment_depuis_question"]["n"]

    groups = [("gpt-oss-120b (Groq)", gen(base, "groq"), gen(opt, "groq")),
              ("Qwen2.5-7B 4 bits (local)", gen(base, "7B"), gen(opt, "7B"))]
    vals = [(lab, before(b), after(o)) for lab, b, o in groups
            if b and o and b["latence_s"]["generation_hors_attentes_quota"]["n"]
            and o["latence_s"]["premier_fragment_depuis_question"]["n"]]
    if not vals:
        return ""
    vmax = max(max(b[0], a[0]) for _, b, a in vals)
    x0, xw, top = 16, 240, 60
    scale = xw / vmax
    body = [text(16, 22, "Délai avant le premier mot affiché (s)", size=13, weight=600),
            text(16, 38, "Tesla T4, depuis la question, hors attentes de quota", "t2", 10)]
    for i, (lab, (b, nb), (a, na)) in enumerate(vals):
        y = top + i * 66
        body.append(text(x0, y, lab, size=11, weight=600))
        for j, (v, n, cls, tag) in enumerate([(b, nb, "c1", "origine"), (a, na, "c2", "optimisée")]):
            yy = y + 6 + j * 22
            body.append(bar(x0, yy, v * scale, 18, cls))
            body.append(text(x0 + v * scale + 6, yy + 13, f"{v:.2f} s (n = {n})", size=10.5))
    yl = top + len(vals) * 66 + 2
    body += legend(yl, [("c1", "origine (réponse entière)"), ("c2", "optimisée (streaming)")])
    body.append(text(16, yl + 18, "n faible pour Groq : la plupart des appels ont attendu", "t2", 9.5))
    body.append(text(16, yl + 31, "le quota gratuit et sont exclus de cette mesure.", "t2", 9.5))
    return svg(yl + 40, body, "Délai avant le premier mot affiché, avant et après streaming",
               "; ".join(f"{lab} : {b:.2f} s avant, {a:.2f} s après" for lab, (b, _), (a, _) in vals))


# -- 3. qualité : conservée ------------------------------------------------------------------
def chart_quality(base: dict, opt: dict) -> str:
    def rq(s, m):
        return s["retrieval"]["dense+bm25+rerank"]["qualite"]["questions"][m]

    def gq(s, m):
        g = next(v for k, v in s["generation"].items() if "groq" in k)
        return (g["qualite"].get(m) or {}).get("mean")      # None : non mesuré (ex. quota)

    metrics = [("Recall@1", rq(base, "recall@1"), rq(opt, "recall@1")),
               ("Recall@5", rq(base, "recall@5"), rq(opt, "recall@5")),
               ("MRR@10", rq(base, "mrr@10"), rq(opt, "mrr@10")),
               ("Précision des citations (stricte)", gq(base, "citation_precision"),
                gq(opt, "citation_precision")),
               ("Refus correct hors périmètre", gq(base, "refus_correct"), gq(opt, "refus_correct"))]
    metrics = [m for m in metrics if m[1] is not None and m[2] is not None]
    x0, xw, top = 16, 330, 58
    body = [text(16, 22, "Qualité avant / après optimisation (0 à 1)", size=13, weight=600),
            text(16, 38, "40 questions ; citations et refus : gpt-oss-120b via Groq", "t2", 10)]
    for i, (lab, b, a) in enumerate(metrics):
        y = top + i * 44
        body.append(text(x0, y, lab, size=11, weight=600))
        for j, (v, cls) in enumerate([(b, "c1"), (a, "c2")]):
            yy = y + 5 + j * 15
            body.append(bar(x0, yy, v * (xw - 50), 12, cls))
            body.append(text(x0 + v * (xw - 50) + 6, yy + 10, f"{v:.3f}", size=10))
    yl = top + len(metrics) * 44 + 2
    body += legend(yl, [("c1", "version d'origine"), ("c2", "version optimisée")])
    body.append(text(16, yl + 18, "Une question = 0,025 sur 40. La précision des citations", "t2", 9.5))
    body.append(text(16, yl + 31, "varie de ±0,02 d'une exécution à l'autre.", "t2", 9.5))
    return svg(yl + 40, body, "Qualité avant et après optimisation",
               "; ".join(f"{lab} {b:.3f} → {a:.3f}" for lab, b, a in metrics))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="baseline")
    ap.add_argument("--after", default="optimized_final")
    ap.add_argument("--out", default=OUT, type=Path)
    a = ap.parse_args(argv)
    base, opt = load(a.before), load(a.after)
    a.out.mkdir(parents=True, exist_ok=True)
    charts = []
    for name, fn in [("latence_recherche.svg", chart_search), ("premier_mot.svg", chart_first_word),
                     ("qualite.svg", chart_quality)]:
        try:
            charts.append((name, fn(base, opt)))
        except (KeyError, StopIteration, TypeError) as e:   # ex. génération Groq absente (quota)
            print(f"{name} non produit : données manquantes ({type(e).__name__} {e})")
    for name, s in charts:
        if s:
            (a.out / name).write_text(s, encoding="utf-8")
            print("écrit", a.out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
