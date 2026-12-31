"""
Compréhension de la requête, à coût quasi nul (aucun appel à un LLM) :

  * is_arabic        : détecte une question en arabe. Le corpus est en français : BM25 n'y apporte
                       aucun signal (jetons arabes absents de l'index) et ne fait qu'ajouter du bruit
                       à la fusion. Le dense (bge-m3) et le reranker sont multilingues.
  * split_questions  : « A ? Et B ? » -> ["A ?", "B ?"]. Chaque partie est cherchée séparément et
                       les résultats sont entrelacés, pour que le contexte contienne les articles
                       des DEUX demandes.
  * SpellCorrector   : corrige les fautes de frappe d'après le vocabulaire du corpus (distance de
                       Damerau-Levenshtein 1, ou 2 pour les mots de 10 lettres et plus). Un mot n'est
                       corrigé que s'il est ABSENT du corpus, que sa racine (Snowball) n'y figure
                       pas non plus (forme fléchie légitime) et qu'un mot proche y figure ; à
                       distance égale, le plus fréquent l'emporte.

Pourquoi pas de reformulation ni de multi-requêtes par LLM : cela ajoute un appel au modèle
(0,5 à 1 s avec Groq, plusieurs secondes en local) AVANT la recherche, pour un gain mesuré
nul ou faible ici (Recall@5 déjà ≥ 0,94 sur les questions bien formées).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def is_arabic(text: str, threshold: float = 0.3) -> bool:
    letters = _LETTER.findall(text)
    return bool(letters) and sum(bool(_ARABIC.match(c)) for c in letters) / len(letters) >= threshold


_SPLIT = re.compile(r"(?<=[?؟])\s+")
_LETTER_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_LEAD = re.compile(r"^(?:et|ou|mais|aussi|و|أو)\s+", re.IGNORECASE)


def split_questions(text: str, min_words: int = 4) -> list[str]:
    """Découpe sur les points d'interrogation. Une partie trop courte (« Et lui ? ») est
    rattachée à la précédente : elle n'a pas de sens seule. Renvoie [text] s'il n'y a qu'une
    demande."""
    parts = [p.strip() for p in _SPLIT.split(text.strip()) if p.strip()]
    merged: list[str] = []
    for p in parts:
        p2 = _LEAD.sub("", p)
        if merged and len(_LETTER_WORD.findall(p2)) < min_words:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p2[0].upper() + p2[1:] if p2 else p2)
    return merged if len(merged) > 1 else [text]


def _fold(w: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


def damerau(a: str, b: str, cap: int) -> int:
    """Distance de Damerau-Levenshtein (transpositions adjacentes), coupée au-delà de cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def _suffix_only(a: str, b: str) -> bool:
    """Vrai si a et b ne diffèrent que par la fin : l'un prolonge l'autre, ou seule la
    dernière lettre change."""
    return a.startswith(b) or b.startswith(a) or (len(a) == len(b) and a[:-1] == b[:-1])


class SpellCorrector:
    def __init__(self, texts, min_len: int = 5, extra_words=()):
        import snowballstemmer
        self._stem = snowballstemmer.stemmer("french").stemWord
        raw = Counter(w.lower() for t in texts for w in _WORD.findall(t))
        self.freq = Counter()
        for w, n in raw.items():
            self.freq[_fold(w)] += n
        # racines du corpus : un mot absent mais dont la racine existe (« situations »,
        # « calculer ») est une forme fléchie légitime, pas une faute. Snowball dépend des
        # accents (« élevée » et « elevee » n'ont pas la même racine) : on garde les deux
        # versions, racine du mot accentué et racine du mot sans accents.
        self.stems = {_fold(self._stem(w)) for w in raw} | {self._stem(w) for w in self.freq}
        # forme accentuée la plus fréquente de chaque mot du corpus : « duree » -> « durée ».
        # Beaucoup de questions sont tapées sans accents ; le dense et le reranker, entraînés sur
        # du texte accentué, y sont sensibles (mesuré : la correction seule, sans accents,
        # faisait reculer l'article attendu sur 4 requêtes du jeu « fautes »).
        best: dict[str, tuple[int, str]] = {}
        for w, n in raw.items():
            f = _fold(w)
            if n > best.get(f, (0, ""))[0]:
                best[f] = (n, w)
        self.accented = {f: w for f, (_, w) in best.items() if w != f}
        # mots de question absents du Code mais légitimes : ne jamais les « corriger »
        for w in extra_words:
            self.freq[_fold(w)] += 1
        self.min_len = min_len
        self.by_len: dict[int, list[str]] = {}
        for w in self.freq:
            self.by_len.setdefault(len(w), []).append(w)

    def correct_word(self, w: str) -> str | None:
        f = _fold(w)
        if len(f) < self.min_len or f in self.freq or _ARABIC.search(f):
            return None
        if self._stem(f) in self.stems or _fold(self._stem(w.lower())) in self.stems:
            return None
        # distance 2 seulement pour les mots longs : sur un mot moyen, elle peut changer le sens
        # (« maximale » -> « minimale », constaté au test sur les questions propres)
        cap = 2 if len(f) >= 10 else 1
        best = None
        for L in range(len(f) - cap, len(f) + cap + 1):
            for cand in self.by_len.get(L, ()):
                if cand[0] != f[0]:                # la 1re lettre est rarement fautive
                    continue
                d = damerau(f, cand, cap)
                # même racine, ou différence limitée à la terminaison (« entrer »/« entre »,
                # « encourt »/« encouru ») : flexion probable d'un mot correct, pas une faute
                if d <= cap and self._stem(cand) != self._stem(f) and not _suffix_only(f, cand):
                    key = (d, -self.freq[cand], cand)
                    if best is None or key < best[0]:
                        best = (key, cand)
        return best[1] if best else None

    def correct(self, text: str, restore_accents: bool = True) -> tuple[str, list[tuple[str, str]]]:
        """Texte corrigé et liste des corrections de fautes (les accents restaurés n'y figurent
        pas : ce n'est pas une faute de l'utilisateur). Un mot déjà accentué n'est jamais
        ré-accentué autrement ; les mots de moins de 4 lettres non plus (« a »/« à », « ou »/« où »)."""
        fixes: list[tuple[str, str]] = []

        def sub(m):
            w = m.group()
            c = self.correct_word(w)
            if c:
                out = self.accented.get(c, c) if restore_accents else c
                fixes.append((w, out))
            elif restore_accents and len(w) >= 4 and _fold(w) == w.lower():
                out = self.accented.get(w.lower(), w)
                # « augmente »/« augmenté », « embauche »/« embauché » : un -e final est aussi
                # correct (verbe conjugué) ; on ne restaure pas un accent porté par le seul é final
                if re.sub(r"é(s?)$", r"e\1", out) == w.lower():
                    return w
            else:
                return w
            return out[0].upper() + out[1:] if w[0].isupper() else out
        return _WORD.sub(sub, text), fixes


# Mots fréquents dans les QUESTIONS mais absents (ou rares) dans le texte du Code : sans cette
# liste, « combien » ou « peut-on » pourraient être « corrigés » vers un mot proche du corpus.
QUESTION_WORDS = """combien quelle quelles quels quel lorsque pendant comment pourquoi est-ce
peut-elle peut-il peut-on faut-il a-t-il doit-il doit-elle combien salarie salariee employe
employee patron entreprise societe embauche embauche embaucher licencie licenciee virer
demission demissionner conge conges maternite paternite naissance mariage enfant adolescent
usine commerce syndicat syndicats interim interimaire interimaires cadre cadres heures jours
semaine semaines mois annees ancienneté majoration majoree nuit samedi dimanche
entrer encourt encourir""".split()
# NB : « entrer » et « encourt » ont été ajoutés après avoir constaté qu'ils étaient « corrigés »
# à tort (vers « entier », « encouru ») sur les questions d'évaluation propres : liste ouverte ;
# un vrai déploiement gagnerait à s'appuyer sur un dictionnaire français complet.


# --- Lexique familier -> termes du Code (expansion de la requête BM25) -----------------
# BM25 ne trouve que les mots du texte : « enceinte » ne rencontre jamais « grossesse »
# (art. 152), « viré » jamais « licenciement ». On AJOUTE les termes du Code à la requête
# lexicale ; la question d'origine est gardée telle quelle pour l'encodeur dense et le
# reranker. Liste générale du vocabulaire courant du travail, écrite d'après le texte du
# Code (et non d'après les réponses attendues des jeux d'évaluation). Désactivable :
# RetrieverConfig(legal_synonyms=False).
LEGAL_SYNONYMS: dict[str, str] = {
    "enceinte": "grossesse maternité", "grossesse": "maternité", "accoucher": "accouchement",
    "accouche": "accouchement", "bebe": "naissance enfant", "allaiter": "allaitement",
    "vire": "licenciement", "viree": "licenciement", "virer": "licenciement",
    "renvoye": "licenciement", "renvoyee": "licenciement", "patron": "employeur",
    "boss": "employeur", "boite": "entreprise employeur", "taf": "travail", "boulot": "travail",
    "job": "travail emploi", "paie": "salaire", "paye": "salaire", "smig": "salaire minimum légal",
    "smic": "salaire minimum légal", "demissionner": "démission", "vacances": "congé annuel payé",
    "malade": "maladie", "cdd": "contrat durée déterminée", "cdi": "contrat durée indéterminée",
    "sup": "supplémentaires", "stagiaire": "stage", "chomage": "perte d'emploi",
    "harcelement": "harcèlement sexuel", "mineur": "mineurs âge", "gamin": "enfant mineurs",
}


def legal_expansion(text: str) -> str:
    """Termes du Code à ajouter à la requête lexicale (chaîne vide si aucun)."""
    words = {_fold(w) for w in _WORD.findall(text)}
    out = []
    for w in sorted(words):
        extra = LEGAL_SYNONYMS.get(w)
        if extra and extra not in out:
            out.append(extra)
    return " ".join(out)


# --- Périmètre de la question ----------------------------------------------------------
# Vocabulaire du travail (formes repliées, préfixes) : sert à distinguer, parmi les questions
# que la recherche ne relie à aucun article, celles qui relèvent du droit du travail (non
# couvertes par le texte) de celles qui en sortent (divorce, TVA, visa...).
_LABOUR_PREFIXES = (
    "travail", "travaill", "salari", "employ", "patron", "embauch", "licenci", "demission",
    "conge", "salaire", "paie", "paye", "preavis", "indemnit", "contrat", "cdd", "cdi",
    "syndic", "greve", "delegu", "inspect", "apprenti", "stagiaire", "stage", "emploi",
    "heures", "repos", "accident", "maladie", "maternit", "paternit", "enceinte", "grossesse",
    "harcel", "interim", "entreprise", "boulot", "taf", "job", "vire", "anciennet", "retraite",
    "smig", "smag", "smic", "essai", "faute", "dommages", "reintegr", "prud", "mutation",
    "promotion", "horaire", "nuit", "jours feries", "bulletin", "certificat de travail",
)
# Sources que le corpus ne contient pas (vérifié : aucune occurrence dans les 589 articles).
_OUT_OF_CORPUS = re.compile(r"\bjurisprudenc\w*|\bdoctrine\w*|\bprécédents? judiciaires?", re.I)
_STOP = set("""le la les un une des du de d l à au aux et ou en est sont quel quelle quels quelles
que qui quoi comment combien pour par sur dans avec sans ce cette ces mon ma mes ton ta tes son
sa ses je tu il elle on nous vous ils elles c ça cela y a ai as avez peut faut doit dit prévoit
loi code maroc marocain article""".split())


def question_scope(text: str) -> dict:
    """{"labour": vocabulaire du travail présent, "hors_corpus": terme désignant une source
    absente du corpus (jurisprudence…) ou None, "mots": nombre de mots porteurs de sens}."""
    f = _fold(text)
    words = [w for w in (_fold(x) for x in _WORD.findall(text)) if len(w) >= 3 and w not in _STOP]
    labour = any(p in f for p in _LABOUR_PREFIXES if " " in p) or any(
        w.startswith(p) for w in words for p in _LABOUR_PREFIXES if " " not in p)
    m = _OUT_OF_CORPUS.search(text)
    return {"labour": labour, "hors_corpus": m.group(0) if m else None, "mots": len(words)}

