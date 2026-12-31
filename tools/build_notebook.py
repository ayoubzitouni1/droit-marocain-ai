"""Génère le notebook d'orchestration pour Colab ou Kaggle (mêmes étapes, environnement différent).

    python tools/build_notebook.py notebook_colab.ipynb
    python tools/build_notebook.py notebook_kaggle.ipynb      # cible déduite du nom de fichier
"""
import json
import sys

OUT = sys.argv[1]
KAGGLE = "kaggle" in OUT.lower()
cells = []


def pick(colab, kaggle):
    return kaggle if KAGGLE else colab


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


RUN_DEF = '''import os, subprocess

def run(cmd):
    """Exécute une commande shell en affichant sa sortie, et lève une exception si elle échoue :
    contrairement à `!cmd`, une erreur arrête alors « Run All » sur la cellule fautive."""
    print(f"$ {cmd}")
    # PYTHONUNBUFFERED : sinon la sortie du sous-processus Python reste en mémoire tampon et
    # rien ne s'affiche avant la fin (une longue génération semble alors bloquée).
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"},
                         text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"Échec (code {p.returncode}) : {cmd}")

'''


def _to_run(line: str) -> str:
    """`!commande` -> `run(f'''commande''')` (sauf `!ls`, purement informatif)."""
    stripped = line.lstrip()
    if not stripped.startswith("!") or stripped.startswith("!ls"):
        return line
    indent = line[: len(line) - len(stripped)]
    cmd = stripped[1:].rstrip("\n")
    return f"{indent}run(f'''{cmd}''')\n"


def code(s):
    lines = [_to_run(l) for l in s.strip("\n").splitlines(True)]
    src = "".join(lines)
    if "VENV = " in src:                     # cellule d'installation : définit run() en premier
        src = RUN_DEF + src
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.splitlines(True)})


# --- Introduction ---------------------------------------------------------------
PREP_COLAB = """
Prérequis : copier le dossier du projet dans Google Drive, sous `MyDrive/rag-code-travail-maroc`, avec :
`src/`, `tests/`, `app.py`, `data/raw/code-du-travail-fr.pdf`, `data/eval/` et `requirements.txt`.
Ne **pas** copier `.venv/` (environnement Windows) ni `.env` (clés locales) : sur Colab, les clés vont dans les *Secrets*.
`index/` et `data/processed/` sont reconstruits par le notebook (étapes 1 et 2).

Clés d'API (étapes 5-6) : icône clé à gauche → ajouter `GROQ_API_KEY` et/ou `GEMINI_API_KEY`,
et activer « Accès au notebook ». Sans clé, la génération bascule sur Qwen2.5-7B-Instruct 4 bits en local ;
RAGAS exige en revanche une clé (le juge est un LLM distant).

Exécution : *Exécution > Modifier le type d'exécution > GPU T4*.
"""
PREP_KAGGLE = """
**Préparation sur Kaggle (une seule fois)**
1. *Datasets → New Dataset* : téléverser `rag-code-travail-maroc.zip` (créé par `python tools/package_kaggle.py`).
   Il contient `src/`, `tests/`, `app.py`, `requirements.txt`, le PDF et `data/eval/` — ni `.venv/` ni `.env`.
2. Dans ce notebook : *Add Input* → ajouter ce Dataset.
3. *Settings* : **Accelerator = GPU T4 x2** et **Internet = On** (nécessaire pour `pip` et les modèles
   Hugging Face ; Kaggle exige pour cela un compte vérifié par téléphone).
4. *Add-ons → Secrets* : ajouter `GROQ_API_KEY` et/ou `GEMINI_API_KEY`, puis cocher leur accès pour ce notebook.
   Sans clé, la génération bascule sur Qwen2.5-7B-Instruct 4 bits en local ; RAGAS exige en revanche une clé.

Le Dataset est en lecture seule : le projet est copié dans `/kaggle/working`, où sont écrits `index/` et `results/`.
**Ces fichiers disparaissent à la fin d'une session interactive** : téléchargez `results.zip` (dernière cellule)
ou utilisez *Save Version → Save & Run All* pour les conserver comme « Output » du notebook.
"""
md("""
# Assistant juridique RAG — Code du travail marocain (loi 65-99)

Ce notebook **orchestre** le pipeline : tout le code est dans `src/`.
""" + pick(PREP_COLAB, PREP_KAGGLE) + """
| Section | Contenu | Script |
|---|---|---|
| 0 | Environnement, données du projet, dépendances épinglées | `requirements.txt` |
| 1 | Parsing PDF → articles + porte de qualité | `src/parse_code.py`, `src/validate_parse.py` |
| 2 | Indexation BGE-m3 / ChromaDB / BM25 | `src/index.py` |
| 3 | Retrieval hybride (dense, BM25, RRF, reranking) | `src/retrieve.py` |
| 4 | Jeux d'évaluation vérifiés + Recall@k / MRR | `src/verify_questions.py`, `src/eval_retrieval.py` |
| 5 | Génération ancrée et garde-fous | `src/generate.py` |
| 6 | RAGAS + taux de refus → `results/ablations.md` | `src/eval_rag.py` |
| 7 | Interface Gradio | `app.py` |
| 8 | Synthèse des résultats | — |

Toutes les décisions techniques, les résultats et les limites sont documentés dans `README.md`.
""")

# --- 0. Environnement -----------------------------------------------------------
md("## 0. Environnement")
code(pick(colab="""
from google.colab import drive
drive.mount('/content/drive')
PROJECT = '/content/drive/MyDrive/rag-code-travail-maroc'
%cd $PROJECT
!ls
""", kaggle="""
# Le Dataset est monté en lecture seule sous /kaggle/input/<nom-du-dataset>/ (parfois dans un
# sous-dossier) : on localise le projet, puis on le copie dans /kaggle/working (inscriptible).
import glob, os, shutil
found = sorted(glob.glob('/kaggle/input/**/src/generate.py', recursive=True))
assert found, "Projet introuvable : ajoutez le Dataset via « Add Input » (voir la préparation ci-dessus)."
SRC = os.path.dirname(os.path.dirname(found[0]))
PROJECT = '/kaggle/working/rag-code-travail-maroc'
shutil.copytree(SRC, PROJECT, dirs_exist_ok=True)
%cd $PROJECT
!ls
"""))
md("""
### Environnement isolé (Python 3.10, versions épinglées)
""" + pick("Colab", "Kaggle") + """ fournit Python 3.12-3.13 et un torch récent, incompatibles avec certaines versions épinglées
(par exemple `numpy==1.26.4`, pour lequel il n'existe aucune version Python 3.13). Plutôt que de changer les versions, on recrée
**l'environnement exact validé en local** : Python 3.10, `torch==2.5.1` et `requirements.txt`, dans un venv créé avec `uv`.
Tous les scripts sont ensuite lancés avec cet interpréteur (`{PY}`). Le noyau du notebook ne sert qu'à afficher les résultats.
L'installation prend quelques minutes (torch fait environ 2,5 Go).
""")
code("""
VENV = '""" + pick("/content/venv", "/tmp/venv") + """'  # hors de l'espace sauvegardé
PY = f'{VENV}/bin/python'
!pip install -q uv==0.5.11
!uv venv {VENV} --python 3.10
!uv pip install --python {PY} torch==2.5.1 -r requirements.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv
!{PY} -c "import sys, torch, numpy, chromadb, ragas, gradio; print(sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__)"
""")

# --- 1. Parsing -----------------------------------------------------------------
md("""
## 1. Parsing et porte de qualité
`validate_parse.py` renvoie un code de sortie non nul en cas de trou de numérotation inexpliqué :
la cellule suivante s'arrête alors, et il ne faut pas poursuivre.
""")
code("""
!{PY} src/parse_code.py
!{PY} src/validate_parse.py > /dev/null
print("Porte de qualité : OK")
""")
code("""
from IPython.display import Markdown, display
display(Markdown(open('data/processed/validation_report.md', encoding='utf-8').read()))
""")

# --- 2. Indexation --------------------------------------------------------------
md("""
## 2. Indexation (BGE-m3 → ChromaDB persisté, BM25 sérialisé)
""" + pick("Les sorties vont dans `index/` sur le Drive, ce qui les conserve entre les sessions.",
           "Les sorties vont dans `index/` sous `/kaggle/working` (à conserver via *Save Version* ou `results.zip`)."))
code("""
!{PY} src/index.py --batch-size 32
# Pour reconstruire Chroma sans ré-encoder : !{PY} src/index.py --reuse-embeddings
""")
code("""
import json
m = json.load(open('index/manifest.json', encoding='utf-8'))
print(json.dumps(m, indent=2, ensure_ascii=False))
""")
md("Contrôle rapide de l'index dense : une requête encodée avec le même modèle doit retrouver des articles pertinents.")
code("""
!{PY} src/demo.py dense
""")

# --- 3. Retrieval ---------------------------------------------------------------
md("""
## 3. Retrieval hybride (dense + BM25 → RRF → reranking)
Chaque composant s'active ou se désactive par `RetrieverConfig`, ce qui sert aux ablations.
La colonne `stages` donne le rang de chaque chunk à chaque étape.
""")
code("""
!{PY} src/demo.py retrieval
""")
code("""
!{PY} src/demo.py stages
""")

# --- 4. Évaluation du retrieval -------------------------------------------------
md("""
## 4. Jeux d'évaluation et évaluation du retrieval
Deux jeux, tous deux vérifiés automatiquement contre le corpus :
- `questions.json` : 40 questions en langage naturel (+ 8 hors périmètre) ;
- `keyword_queries.json` : 22 requêtes courtes par mots-clés, déclarées à l'avance pour tester l'hypothèse lexicale.
""")
code("""
!{PY} src/verify_questions.py
!{PY} src/verify_questions.py --keywords
""")
code("""
!{PY} src/eval_retrieval.py
!{PY} src/eval_retrieval.py --questions data/eval/keyword_queries.json --name retrieval_keywords
""")
code("""
display(Markdown(open('results/retrieval.md', encoding='utf-8').read()))
display(Markdown(open('results/retrieval_keywords.md', encoding='utf-8').read()))
""")

# --- 5. Génération --------------------------------------------------------------
md("""
## 5. Génération ancrée
Le générateur est choisi automatiquement : Groq si `GROQ_API_KEY` est défini, sinon Gemini (`GEMINI_API_KEY`),
sinon Qwen2.5-7B-Instruct en 4 bits en local.
""" + pick("Sur Colab, enregistrez la clé dans *Secrets* (icône clé)",
           "Sur Kaggle, enregistrez la clé dans *Add-ons → Secrets*")
   + " sous le nom `GROQ_API_KEY` ou `GEMINI_API_KEY` : elle n'apparaît ainsi jamais dans le notebook.")
code(pick(colab="""
import os
from google.colab import userdata
for k in ('GROQ_API_KEY', 'GEMINI_API_KEY'):
    try:
        os.environ[k] = userdata.get(k)
        print(k, 'chargée depuis les Secrets Colab')
    except Exception:
        print(k, 'absente')
""", kaggle="""
import os
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
for k in ('GROQ_API_KEY', 'GEMINI_API_KEY'):
    try:
        os.environ[k] = secrets.get_secret(k)
        print(k, 'chargée depuis les Secrets Kaggle')
    except Exception:
        print(k, "absente (Add-ons → Secrets, puis cocher l'accès pour ce notebook)")
"""))
code("""
!{PY} -m unittest tests/test_generate.py
""")
code("""
# Les clés chargées ci-dessus sont transmises au sous-processus via les variables d'environnement.
# Démonstration NON bloquante : si le quota quotidien de l'API est épuisé (Groq gratuit : 200 000
# jetons/jour pour gpt-oss-120b), l'évaluation de la section 6 peut quand même reprendre depuis
# ses générations en cache.
try:
    run(f'''{PY} src/demo.py generation''')
except RuntimeError as e:
    print("Démonstration ignorée (quota d'API ?) :", e)
""")

# --- 6. Évaluation complète -----------------------------------------------------
md("""
## 6. Évaluation complète et ablations → `results/ablations.md`
Trois temps, chacun mis en cache dans `results/` :
1. `generate` : 48 questions × 3 configurations (dense / dense+BM25 / dense+BM25+reranker), même générateur ;
2. `judge` : RAGAS (faithfulness, answer relevancy, context precision et recall), avec un LLM juge via Groq ou Gemini ;
3. `report` : agrégation, y compris les métriques déterministes (refus, citations, Recall@5).

Une interruption (quota, déconnexion) ne fait rien perdre : relancer la cellule reprend là où elle s'était arrêtée.
Pour éviter le biais d'auto-évaluation, utilisez de préférence un juge différent du générateur
(par exemple générateur Groq, juge Gemini).
""")
code("""
# Générateur Groq, juge Gemini : deux modèles distincts. Fournisseurs explicites (pas « auto ») :
# sans clé, la cellule échoue tout de suite au lieu de basculer silencieusement sur Qwen local.
# -u : progression affichée en direct.
!{PY} -u src/eval_rag.py generate --generator groq
""")
code("""
# Juge : Gemini si GEMINI_API_KEY est présente, sinon Groq (le rapport signale alors un éventuel biais
# d'auto-évaluation si le juge est le même modèle que le générateur).
!{PY} -u src/eval_rag.py judge --judge gemini
""")
code("""
!{PY} src/eval_rag.py report
display(Markdown(open('results/ablations.md', encoding='utf-8').read()))
""")

# --- 7. Interface ---------------------------------------------------------------
md("""
## 7. Interface Gradio
`--share` crée un lien public temporaire (72 h), nécessaire pour ouvrir l'interface depuis """
   + pick("Colab", "Kaggle") + """.
La cellule reste en cours d'exécution tant que l'interface est ouverte : l'interrompre (■) pour l'arrêter.
""")
code("""
!{PY} -m unittest tests/test_app.py
import os
# En exécution non interactive (Kaggle « Save & Run All », ou --no-gradio), l'interface tournerait
# indéfiniment et bloquerait le notebook jusqu'à sa limite de temps : on ne la lance pas.
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch" or os.environ.get("SKIP_GRADIO"):
    print("Exécution non interactive : interface Gradio non lancée.")
else:
    !{PY} app.py --share
""")

# --- 8. Synthèse ----------------------------------------------------------------
md("""
## 8. Synthèse des résultats
Tous les tableaux sont relus depuis `results/` : aucun chiffre n'est saisi à la main dans ce notebook.
""")
code("""
import os
for f in ['results/retrieval.md', 'results/retrieval_keywords.md', 'results/ablations.md']:
    if os.path.exists(f):
        display(Markdown(f'**`{f}`**'))
        display(Markdown(open(f, encoding='utf-8').read()))
    else:
        print(f'{f} : absent — exécuter la section correspondante')
""")
if KAGGLE:
    code("""
# Archive à télécharger depuis le panneau Output : /kaggle/working/results.zip
import shutil
shutil.make_archive('/kaggle/working/results', 'zip', root_dir=PROJECT, base_dir='results')
print('-> /kaggle/working/results.zip')
""")

meta = ({"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
         "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
         "language_info": {"name": "python"}}
        if KAGGLE else
        {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
         "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{OUT} : {len(cells)} cellules ({'Kaggle' if KAGGLE else 'Colab'})")
