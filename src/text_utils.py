"""
Tokenisation lexicale partagée par l'indexation BM25 (src/index.py) et la recherche
(src/retrieve.py). Elle DOIT être identique des deux côtés : c'est pourquoi elle vit
dans un module à part.

Choix (justifiés par la nature des requêtes juridiques, souvent lexicales) :
  * minuscules + suppression des accents (« congé » == « conge ») ;
  * nombres conservés comme jetons, y compris composés : « 65-99 », « 1.11.170 »,
    « 44 » — c'est précisément ce que le dense rate ;
  * jeton composite `art<N>` pour toute mention « article N » / « art. N » /
    « articles N et M » : « article 35 » devient UN jeton rare et discriminant,
    au lieu de deux jetons très fréquents (« article », « 35 ») ;
  * jeton `artid<N>` émis UNIQUEMENT pour l'article lui-même (depuis ses
    métadonnées) et dans la requête : l'article 35 l'emporte ainsi sur les articles
    qui se contentent de le citer (renvois « conformément à l'article 35 ») ;
  * stop-words français retirés, racinisation Snowball française (licenciement /
    licencié / licencier -> même racine) ; désactivable pour les ablations.
"""
from __future__ import annotations

import re
import unicodedata

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("french")

# Liste courte et explicite (pas de dépendance NLTK) ; « pas »/« ne » conservés
# volontairement : la négation porte du sens en droit (« ne peut excéder »).
FRENCH_STOPWORDS = frozenset("""
a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je la le les
leur leurs lui ma mais me meme mes moi mon nos notre nous on ou par pour qu que qui sa
se ses son sur ta te tes toi ton tu un une vos votre vous c d j l m n s t y ete etre
est sont ont a dont ainsi cela celui celle ceux celles lequel laquelle lesquels
""".split())

_ART_REF_RE = re.compile(
    r"\bart(?:icle)?s?\.?\s+((?:premier|\d+)(?:\s*(?:,|et|à|a|ou)\s*\d+)*)", re.I)
_TOKEN_RE = re.compile(r"\d+(?:[.\-/]\d+)*|[a-z]+")


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def article_refs(text: str) -> list[int]:
    """Numéros d'articles mentionnés : « articles 274, 275 et 277 » -> [274, 275, 277]."""
    out: list[int] = []
    for m in _ART_REF_RE.finditer(text):
        for tok in re.findall(r"premier|\d+", m.group(1), re.I):
            out.append(1 if tok.lower() == "premier" else int(tok))
    return out


def tokenize(text: str, *, stem: bool = True, query: bool = False) -> list[str]:
    """Tokenise un document (query=False) ou une requête (query=True)."""
    norm = strip_accents(text.lower()).replace("'", " ").replace("’", " ")
    toks = [t for t in _TOKEN_RE.findall(norm) if t not in FRENCH_STOPWORDS]
    if stem:
        toks = [t if t[0].isdigit() else _STEMMER.stemWord(t) for t in toks]
    refs = article_refs(text)
    toks += [f"art{n}" for n in refs]
    if query:
        toks += [f"artid{n}" for n in refs]
    return toks


def document_tokens(text: str, numero_article: int, *, stem: bool = True) -> list[str]:
    """Jetons d'un chunk : texte + identité de l'article (artid<N>)."""
    return tokenize(text, stem=stem) + [f"artid{numero_article}"]
