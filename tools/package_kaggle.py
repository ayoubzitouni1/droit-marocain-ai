"""Crée dist/rag-code-travail-maroc.zip à téléverser comme Dataset Kaggle.

Contenu : le code, les tests, le PDF source et les jeux d'évaluation. Exclus : .venv/, .env
(clés), index/ et data/processed/ (reconstruits par le notebook), caches.

Inclus aussi s'ils existent : results/generations/ et results/ragas/ (caches de l'évaluation).
Les générations coûtent des jetons d'API (quota quotidien Groq : 200 000 jetons pour
gpt-oss-120b, atteint par UNE évaluation complète) : en les joignant, une nouvelle exécution
Kaggle reprend au jugement RAGAS au lieu de tout régénérer.

    python tools/package_kaggle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "tests", "tools", "app.py", "requirements.txt", "README.md",
           "data/raw/code-du-travail-fr.pdf", "data/eval"]
OPTIONAL = ["results/generations", "results/ragas"]
OUT = ROOT / "dist" / "rag-code-travail-maroc.zip"


def files():
    for item in INCLUDE + [o for o in OPTIONAL if (ROOT / o).exists()]:
        p = ROOT / item
        if p.is_file():
            yield p
        else:
            yield from (f for f in sorted(p.rglob("*"))
                        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc")


def main():
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files():
            rel = f.relative_to(ROOT).as_posix()
            assert not rel.startswith((".venv", ".env")), rel
            z.write(f, f"rag-code-travail-maroc/{rel}")
            n += 1
    print(f"{OUT} : {n} fichiers, {OUT.stat().st_size / 1e6:.2f} Mo")


if __name__ == "__main__":
    main()
