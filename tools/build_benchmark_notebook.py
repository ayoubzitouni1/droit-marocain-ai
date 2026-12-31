"""Génère le notebook Kaggle de benchmark (latence par étape + qualité, même jeu de test).

    python tools/build_benchmark_notebook.py notebook_benchmark_kaggle.ipynb [--plan baseline|optimized|final|qu|qwen|livrable|vitesse]

Plans :
  baseline  : version d'origine — recherche (4 configurations × 70 requêtes × 3 exécutions),
              Qwen2.5-1.5B / 7B en 4 bits et Groq gpt-oss-120b (2 × 48 questions).
  qwen      : uniquement les générateurs locaux du plan baseline (relance après échec).
  optimized : étape 3 — dans la MÊME session, pour comparer à matériel identique :
              (a) la version d'origine (--preset baseline) et la version optimisée, recherche seule ;
              (b) le balayage de la taille du pool du reranker (k_rerank = 10, 15, 20, 30) ;
              (c) le pipeline complet en streaming (1er fragment) : Qwen2.5-7B et 3B en 4 bits,
                  puis Groq gpt-oss-120b si le quota le permet.
  qu        : compréhension de la requête (arabe, fautes, multi) — recherche avec/sans, puis
              pipeline complet en streaming sur les jeux de robustesse (Qwen2.5-7B, Groq).
  livrable  : notebook final (notebook_kaggle_optimise.ipynb) — pipeline complet, tests,
              évaluation du retrieval, comparaison origine / optimisée sur les mêmes données
              (recherche × 3 exécutions + jeux de robustesse ; génération Groq), rapports,
              graphiques et démonstration. Qwen2.5-7B en option (RUN_QWEN).
Sorties : /kaggle/working/benchmarks.zip (results/benchmarks/<label>/).
"""
import json
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "notebook_benchmark_kaggle.ipynb"
PLAN = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else "baseline"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


def bench(args: str, check: bool = False) -> str:
    return f"run(f'{{PY}} src/benchmark.py {args}', check={check})"


if PLAN == "livrable":
    md("""
# Assistant RAG — Code du travail marocain (loi 65-99) : version optimisée

Notebook final, exécutable de bout en bout sur Kaggle (GPU T4, Internet activé) :
1. environnement isolé (Python 3.10, versions épinglées) ; 2. parsing, index, tests ;
3. évaluation du retrieval ; 4. comparaison **version d'origine / version optimisée** sur les
mêmes données (latence par étape, Recall@k, MRR, robustesse) ; 5. génération avec garde-fous
(citations, refus, 1er mot affiché) ; 6. rapports et graphiques ; 7. démonstration.

**Prérequis** : Dataset du projet ajouté via *Add Input* ; secret `GROQ_API_KEY` (*Add-ons →
Secrets*) pour la génération. Aucune clé n'est écrite dans ce notebook.
""")
md("" if PLAN == "livrable" else f"""
# Benchmark — assistant RAG Code du travail marocain (plan `{PLAN}`)

Mesure le temps de **chaque étape** (encodage de la requête, recherche dense, BM25, fusion RRF,
reranker, génération, premier fragment affiché) et la qualité (Recall@k, MRR, citations, refus)
sur les **mêmes données de test** : 40 questions, 8 hors périmètre, 22 requêtes par mots-clés.
Plusieurs exécutions ; latences moyenne / p50 / p95. Résultats dans `results/benchmarks/`.
""")
code('''
import glob, os, shutil, subprocess

def run(cmd, check=True):
    """Affiche la sortie en direct ; lève une exception en cas d'échec si check=True."""
    print(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"}, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        if check:
            raise RuntimeError(f"Échec (code {p.returncode}) : {cmd}")
        print(f"[non bloquant] échec (code {p.returncode})")

found = sorted(glob.glob('/kaggle/input/**/src/generate.py', recursive=True))
assert found, "Projet introuvable : ajouter le Dataset via « Add Input »."
PROJECT = '/kaggle/working/rag-code-travail-maroc'
shutil.copytree(os.path.dirname(os.path.dirname(found[0])), PROJECT, dirs_exist_ok=True)
os.chdir(PROJECT)
VENV = '/tmp/venv'; PY = f'{VENV}/bin/python'
run('pip install -q uv==0.5.11')
run(f'uv venv {VENV} --python 3.10')
run(f'uv pip install --python {PY} torch==2.5.1 -r requirements.txt')
run('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv')
run('free -g; df -h /kaggle/working | tail -1; nproc')
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['GROQ_API_KEY'] = UserSecretsClient().get_secret('GROQ_API_KEY')
    print('GROQ_API_KEY chargée depuis les Secrets Kaggle')
except Exception as e:
    print('GROQ_API_KEY absente :', type(e).__name__)
''')
md("## 1. Parsing, index et tests")
code("""
run(f'{PY} src/parse_code.py')
run(f'{PY} src/validate_parse.py > /dev/null')
run(f'{PY} src/index.py --batch-size 32')
run(f'{PY} -m unittest discover -s tests')
""")

if PLAN in ("baseline", "qwen"):
    lab = "baseline"
    code(bench(f"env --label {lab}", True))
    if PLAN == "baseline":
        md("## 2. Recherche seule — 4 configurations × 70 requêtes × 3 exécutions")
        code(bench(f"retrieval --label {lab} --preset baseline --runs 3", True))
    md("## 3. Pipeline complet — générateurs locaux (2 × 48 questions)")
    code("for model in ('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-7B-Instruct'):\n    "
         + bench(f"generation --label {lab} --preset baseline --generator qwen --model {{model}} --runs 2"))
    if PLAN == "baseline":
        md("## 4. Pipeline complet — Groq gpt-oss-120b (2 × 48 questions, non bloquant)")
        code("if os.environ.get('GROQ_API_KEY'):\n    "
             + bench(f"generation --label {lab} --preset baseline --generator groq --runs 2"))
    reports = [lab]
elif PLAN == "final":
    md("""
## 2. Version optimisée finale — recherche seule (3 exécutions) et pipeline complet en streaming
Après correction du décodage SSE (UTF-8) et du calcul exact sans BLAS multithread ; k_rerank = 20.
""")
    code(bench("retrieval --label optimized_final --runs 3", True))
    code(bench("generation --label optimized_final --generator qwen --model Qwen/Qwen2.5-7B-Instruct --runs 2 --stream") + "\n"
         + "if os.environ.get('GROQ_API_KEY'):\n    "
         + bench("generation --label optimized_final --generator groq --runs 1 --stream"))
    reports = ["optimized_final"]
elif PLAN == "qu":
    md("""
## 2. Compréhension de la requête — arabe, fautes de frappe, questions multiples
Jeux dérivés des 40 + 8 questions (data/eval/robustesse/, mêmes articles attendus). Même session :
(a) recherche sans compréhension de la requête (`--preset optimized_no_qu`) et avec, 3 exécutions,
    sur les jeux standard ET de robustesse (contrôle de non-régression) ;
(b) pipeline complet en streaming sur chaque jeu de robustesse : garde-fous en arabe, refus
    hors périmètre, citations. Qwen2.5-7B puis Groq gpt-oss-120b (quota : reprise automatique).
""")
    code(bench("retrieval --label qu_off --preset optimized_no_qu --runs 3 --robustness", True) + "\n"
         + bench("retrieval --label qu_on --runs 3 --robustness", True))
    code("SETS = {'ar': 'questions_ar.json', 'fautes': 'questions_fautes.json', 'multi': 'questions_multi.json'}\n"
         "for k, f in SETS.items():\n    "
         + bench("generation --label qu_gen_{k} --questions data/eval/robustesse/{f} --generator qwen "
                 "--model Qwen/Qwen2.5-7B-Instruct --runs 1 --stream") + "\n"
         + "if os.environ.get('GROQ_API_KEY'):\n    for k, f in SETS.items():\n        "
         + bench("generation --label qu_gen_{k} --questions data/eval/robustesse/{f} --generator groq --runs 1 --stream"))
    reports = ["qu_off", "qu_on", "qu_gen_ar", "qu_gen_fautes", "qu_gen_multi"]
elif PLAN == "livrable":
    md("""
## 2. Évaluation du retrieval (tableaux 4.1 et 4.2 du README)
""")
    code("run(f'{PY} src/verify_questions.py')\n"
         "run(f'{PY} src/verify_questions.py --keywords')\n"
         "run(f'{PY} src/eval_retrieval.py')\n"
         "run(f'{PY} src/eval_retrieval.py --questions data/eval/keyword_queries.json --name retrieval_keywords')")
    md("""
## 3. Recherche : version d'origine et version optimisée, même session, 3 exécutions
La version d'origine est rejouée avec `--preset baseline` (HNSW, k_rerank = 30, sans compréhension
de la requête). Mêmes données : 40 questions, 8 hors périmètre, 22 mots-clés, et les jeux de
robustesse (arabe, fautes de frappe, questions multiples).
""")
    code(bench("env --label nb_origine", True) + "\n" + bench("env --label nb_optimise", True) + "\n"
         + bench("retrieval --label nb_origine --preset baseline --runs 3 --robustness", True) + "\n"
         + bench("retrieval --label nb_optimise --runs 3 --robustness", True))
    md("""
## 4. Pipeline complet : génération (48 questions), garde-fous, citations, refus
Groq gpt-oss-120b : version d'origine sans streaming, version optimisée en streaming (1er
fragment). Le quota gratuit (200 000 jetons/jour) suffit à environ deux passes de 48 questions ;
en cas d'arrêt pour quota, relancer la cellule plus tard : la reprise est automatique.
Qwen2.5-7B en local (4 bits) : mettre `RUN_QWEN = True` (environ 2 × 10 min sur T4).
""")
    code("RUN_QWEN = False\n"
         "if os.environ.get('GROQ_API_KEY'):\n    "
         + bench("generation --label nb_origine --preset baseline --generator groq --runs 1") + "\n    "
         + bench("generation --label nb_optimise --generator groq --runs 1 --stream") + "\n"
         "else:\n    print('GROQ_API_KEY absente : génération Groq ignorée')\n"
         "if RUN_QWEN:\n    "
         + bench("generation --label nb_origine --preset baseline --generator qwen --model Qwen/Qwen2.5-7B-Instruct --runs 1") + "\n    "
         + bench("generation --label nb_optimise --generator qwen --model Qwen/Qwen2.5-7B-Instruct --runs 1 --stream"))
    md("""
## 5. Rapports et graphiques
`results/benchmarks/nb_*/summary.md` (tableaux avant / après) et `results/figures_nb/*.svg`.
""")
    code(bench("report --label nb_origine") + "\n" + bench("report --label nb_optimise") + "\n"
         "run(f'{PY} tools/make_charts.py --before nb_origine --after nb_optimise --out results/figures_nb', check=False)\n"
         "from IPython.display import SVG, Markdown, display\n"
         "for f in sorted(glob.glob('results/figures_nb/*.svg')):\n    display(SVG(filename=f))\n"
         "display(Markdown(open('results/benchmarks/nb_optimise/summary.md', encoding='utf-8').read()))")
    md("""
## 6. Démonstration de bout en bout
Trois questions (dont une hors périmètre) avec le générateur disponible (Groq si la clé est
présente). L'interface Gradio (`app.py`) se lance en local : `python app.py --generator groq`.
""")
    code("run(f'{PY} src/demo.py generation', check=False)")
    md("## 7. Archive des résultats")
    code("""
shutil.make_archive('/kaggle/working/resultats', 'zip', root_dir=PROJECT, base_dir='results')
print('-> /kaggle/working/resultats.zip')
""")
    reports = []
elif PLAN == "train":
    md("""
## 2. Questions synthétiques (Qwen2.5-7B GGUF, local, sans quota)
4 questions par passage (2 formelles, 2 familières). Les questions trop proches d'une question
d'évaluation (cosinus ≥ 0,85) sont retirées ; 10 % des passages sont réservés à la validation.
""")
    code("""
os.environ['LD_LIBRARY_PATH'] = ':'.join(glob.glob(f'{VENV}/lib/python3.10/site-packages/nvidia/*/lib')
                                         + [os.environ.get('LD_LIBRARY_PATH', '')])
run(f'uv pip install --python {PY} llama-cpp-python==0.3.4 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121')
# essai à blanc sur 12 passages : toute la chaîne (génération, minage, 2 entraînements, contrôle)
# échoue en quelques minutes plutôt qu'après 1 h 30 de génération ; puis tout est effacé.
# chaque étape de l'essai est bornée à 20 min (`timeout`) : un blocage échoue vite au lieu de
# consommer les 12 h de la session (cause de l'échec du run v15).
run(f'timeout 1200 {PY} tools/make_synthetic_questions.py --out data/train/synthetic.jsonl --limit 12 --max-sim 0.99')
for step in ('mine', 'embed', 'rerank', 'val'):
    run(f'timeout 1200 {PY} tools/train_retrieval.py {step}')
shutil.rmtree('data/train'); shutil.rmtree('models')
run(f'{PY} tools/make_synthetic_questions.py --out data/train/synthetic.jsonl')
run('cat data/train/synthetic.stats.json')
""")
    md("""
## 3. Entraînement : négatifs difficiles, encodeur, reranker, contrôle sur la validation synthétique
""")
    code("""
run(f'{PY} tools/train_retrieval.py mine')
run(f'timeout 7200 {PY} tools/train_retrieval.py embed')
run(f'timeout 7200 {PY} tools/train_retrieval.py rerank')
run(f'{PY} tools/train_retrieval.py val')
run(f'{PY} src/index.py --batch-size 32 --model models/bge-m3-ft --out index_ft')
""")
    md("""
## 4. Comparaison sur les MÊMES jeux d'évaluation (jamais vus à l'entraînement), 2 exécutions
origine · encodeur fine-tuné · reranker fine-tuné · les deux. On ne garde un modèle que s'il
améliore sans dégrader : questions, mots-clés, fautes, arabe, multi, familier, hors périmètre (G4).
""")
    code("""
FT_RR = 'RAG_RERANK_MODEL=models/bge-reranker-v2-m3-ft '
for label, index, env in (('train_origine', 'index', ''), ('train_embed', 'index_ft', ''),
                          ('train_rerank', 'index', FT_RR), ('train_both', 'index_ft', FT_RR)):
    run(f'{env}{PY} src/benchmark.py retrieval --label {label} --index {index} --runs 2 --robustness '
        f'--configs dense,dense+bm25+rerank', check=True)
""")
    reports = ["train_origine", "train_embed", "train_rerank", "train_both"]
    md("## 5. Archive des modèles (pour l'app locale)")
    code("""
for m in ('bge-m3-ft', 'bge-reranker-v2-m3-ft'):
    shutil.make_archive(f'/kaggle/working/{m}', 'zip', root_dir=f'{PROJECT}/models', base_dir=m)
shutil.make_archive('/kaggle/working/train_data', 'zip', root_dir=PROJECT, base_dir='data/train')
run('ls -la /kaggle/working')
""")
elif PLAN in ("vitesse", "vitesse_groq"):
  if PLAN == "vitesse":
      md("""
## 2. Reranker : longueur maximale des paires (512 / 384 / 256 jetons), 3 exécutions
Le temps du reranker croît avec la longueur des paires. On ne garde une valeur plus courte que
si AUCUNE métrique de qualité ne baisse, sur aucun jeu (standard, mots-clés, robustesse).
""")
      code("for ml in (512, 384, 256):\n    "
         + bench("retrieval --label vit_ml{ml} --runs 3 --robustness --configs dense+bm25+rerank --set rerank_max_length={ml}", True))
      md("""
## 3. Générateurs rapides : même pipeline, mêmes 48 questions, streaming, budget de sortie 400 jetons
* llama.cpp (GGUF Q4_K_M officiels de Qwen) au lieu de bitsandbytes 4 bits (10-11 jetons/s mesurés) ;
* modèles Groq plus petits que gpt-oss-120b (quota séparé par modèle) ;
* Gemini si le secret `GEMINI_API_KEY` est attaché.
""")
      code("""
import json, urllib.request
os.environ['LD_LIBRARY_PATH'] = ':'.join(glob.glob(f'{VENV}/lib/python3.10/site-packages/nvidia/*/lib')
                                         + [os.environ.get('LD_LIBRARY_PATH', '')])
run(f'uv pip install --python {PY} llama-cpp-python==0.3.4 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121', check=False)
run(f'{PY} -c "import llama_cpp; print(llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())"', check=False)
for model in ('Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct'):
      """ + bench("generation --label vitesse --generator gguf --model {model} --runs 2 --stream --max-tokens 400") + """
""")
  code("""
try:
    os.environ['GEMINI_API_KEY'] = UserSecretsClient().get_secret('GEMINI_API_KEY')
except Exception as e:
    print('GEMINI_API_KEY absente :', type(e).__name__)
groq_models = []
if os.environ.get('GROQ_API_KEY'):
    import requests   # urllib est refusé par l'API Groq (HTTP 403, constaté le 10/12/2026)
    r = requests.get('https://api.groq.com/openai/v1/models', timeout=30,
                     headers={'Authorization': 'Bearer ' + os.environ['GROQ_API_KEY']})
    r.raise_for_status()
    ids = sorted(m['id'] for m in r.json()['data'])
    print('Modèles Groq disponibles :', ids)
    groq_models = [m for m in ('openai/gpt-oss-20b', 'llama-3.1-8b-instant',
                               'meta-llama/llama-4-scout-17b-16e-instruct') if m in ids]
for model in groq_models:
    """ + bench("generation --label vitesse --generator groq --model {model} --runs 1 --stream --max-tokens 400") + """
if os.environ.get('GEMINI_API_KEY'):
    """ + bench("generation --label vitesse --generator gemini --runs 1 --max-tokens 400") + """
""")
  reports = ["vit_ml512", "vit_ml384", "vit_ml256", "vitesse"] if PLAN == "vitesse" else ["vitesse"]
else:  # optimized
    md("""
## 2. Recherche seule — version d'origine et version optimisée, même session, 3 exécutions
La version d'origine est relancée ici (`--preset baseline`) pour comparer sur le même matériel.
""")
    code(bench("retrieval --label baseline_rerun --preset baseline --runs 3", True) + "\n"
         + bench("retrieval --label optimized --runs 3", True))
    md("""
## 3. Taille du pool du reranker (k_rerank)
Choix fait sur les jeux d'évaluation eux-mêmes (pas de jeu de validation séparé) : on retient la
plus petite valeur qui ne dégrade AUCUNE métrique, sur aucun des deux jeux. Limite signalée.
""")
    code("for k in (10, 15, 20):\n    "
         + bench("retrieval --label optimized_k{k} --runs 2 --configs dense+bm25+rerank --set k_rerank={k}", True))
    md("""
## 4. Pipeline complet en streaming — premier fragment affiché (non bloquant)
Qwen2.5-7B (fiable mais lent) et Qwen2.5-3B (candidat pour un GPU de 4 Go) en 4 bits ;
Groq gpt-oss-120b en dernier (quota gratuit : reprise automatique en cas d'arrêt).
""")
    code("for model in ('Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-3B-Instruct'):\n    "
         + bench("generation --label optimized --generator qwen --model {model} --runs 2 --stream") + "\n"
         + "if os.environ.get('GROQ_API_KEY'):\n    "
         + bench("generation --label optimized --generator groq --runs 1 --stream"))
    reports = ["baseline_rerun", "optimized", "optimized_k10", "optimized_k15", "optimized_k20"]

if reports:
  md("## Rapports")
  code("\n".join(bench(f"report --label {lab}") for lab in reports) + """
shutil.make_archive('/kaggle/working/benchmarks', 'zip', root_dir=PROJECT, base_dir='results/benchmarks')
print('-> /kaggle/working/benchmarks.zip')
""")

cells = [c for c in cells if "".join(c["source"]).strip()]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
                   "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"{OUT} : {len(cells)} cellules (plan {PLAN})")
