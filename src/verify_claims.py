"""G6 — vérification des affirmations d'une réponse par rapport au TEXTE des articles fournis.

Les garde-fous G1-G5 contrôlent la forme : refus, citations présentes et dans le contexte,
réponse non vide. Ils ne contrôlent pas le fond : une réponse peut citer un vrai article
et lui faire dire autre chose. Exemple observé avec Qwen2.5-1.5B (congé annuel, 13/12/2026) :
« le congé annuel payé peut être utilisé pour compenser la perte de temps due aux absences
(article 231) ». L'article 231 ne dit rien de tel.

Pour chaque réponse, ce module :
  A. découpe la réponse en affirmations (phrases, puces), sans les cadres (« Voici : ») ni
     l'avertissement juridique, et supprime les répétitions en boucle ;
  B. vérifie chaque affirmation par NLI (inférence textuelle) contre les passages des
     articles fournis au modèle : implication, neutralité ou contradiction ;
  C. contrôle chaque valeur chiffrée (jours, semaines, mois, années, heures, %, dirhams),
     écrite en chiffres ou en lettres, dans les articles, avec les seules équivalences d'unité
     exactes (1 semaine = 7 jours, 1 an = 12 mois) ;
  D. décide : affirmation vérifiée (gardée, avec la citation de l'article qui la soutient),
     non justifiée (retirée), contredite ou chiffre sans source (réponse rejetée).

Le modèle NLI est local (mDeBERTa-v3 multilingue, 279 M de paramètres, révision épinglée) :
aucun appel externe, environ 0,05 à 0,1 s par paire sur CPU, quelques paires par affirmation
grâce à un pré-filtrage lexical des passages.

Principe : en cas de doute, on retire ou on refuse. Une absence de réponse vaut mieux
qu'une réponse juridiquement inventée."""
from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass, field

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NLI_REVISION = "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"

# Seuils. ENTAIL_MIN : probabilité d'implication à partir de laquelle une affirmation est
# considérée comme soutenue par un passage. CONTRA_MIN / CONTRA_MAX_ENTAIL : une affirmation
# est « contredite » si un des passages les plus proches la contredit nettement ET qu'aucun
# passage ne la soutient. Calibrage : docs/CHOIX_TECHNIQUES.md § 9.
ENTAIL_MIN = 0.8            # implication exigée pour une reformulation
ENTAIL_QUOTE_MIN = 0.5      # … ou pour une reprise quasi littérale de l'article
QUOTE_COVERAGE = 0.9        # part des mots pleins de l'affirmation présents dans le passage
VERIFIED_CONTRA_MAX = 0.5   # au-delà, un passage proche dit le contraire : pas « vérifiée »
CONTRA_MIN = 0.7
CONTRA_MAX_ENTAIL = 0.2
WINDOWS_PER_CLAIM = 5
MIN_CLAIM_WORDS = 4

# --------------------------------------------------------------------------------------
# Nombres : chiffres et lettres, avec unité
# --------------------------------------------------------------------------------------
_NUM_WORDS = {
    "zero": 0, "zéro": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
    "six": 6, "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12,
    "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16, "vingt": 20, "vingts": 20,
    "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60, "cent": 100, "cents": 100,
    "mille": 1000,
}
_UNIT_WORDS = {
    "jour": "jour", "jours": "jour", "journee": "jour", "journees": "jour",
    "semaine": "semaine", "semaines": "semaine", "mois": "mois",
    "an": "an", "ans": "an", "annee": "an", "annees": "an",
    "heure": "heure", "heures": "heure", "h": "heure", "minute": "minute", "minutes": "minute",
    "%": "pct", "pourcent": "pct", "pourcents": "pct",
    "dirham": "dh", "dirhams": "dh", "dh": "dh", "dhs": "dh",
    "fois": "fois",
}
# Équivalences exactes autorisées entre unités : (unité de la réponse, unité du texte, facteur)
# — la valeur de la réponse doit valoir facteur × valeur du texte.
_CONVERSIONS = [("jour", "semaine", 7), ("semaine", "jour", 1 / 7), ("mois", "an", 12),
                ("an", "mois", 1 / 12), ("minute", "heure", 60), ("heure", "minute", 1 / 60)]
# Chiffres arabes orientaux -> chiffres latins
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _strip_references(text: str) -> str:
    """Retire ce qui n'est pas une valeur juridique : numéros d'articles et de lois, alinéas,
    ordinaux, chemins (livre/titre/chapitre)."""
    t = re.sub(r"\([^()]*\b(?:art(?:icle)?s?\.?|المادة|المواد)[^()]*\)", " ", text, flags=re.I)
    t = re.sub(r"(?:\b(?:art(?:icle)?s?\.?)|المادة|المادتين|المادتان|المواد)\s+"
               r"(?:premier|\d+)(?:\s*(?:,|،|et|à|ou|-|و)\s*\d+)*", " ", t, flags=re.I)
    t = re.sub(r"\b(?:loi|dahir|décret|decret)\s+(?:n°|no|n\.|numéro)?\s*[\d\-.]+", " ", t, flags=re.I)
    t = re.sub(r"n°\s*[\d\-.]+", " ", t, flags=re.I)
    t = re.sub(r"\b\d+\s*(?:er|re|e|ème|eme|°|º)(?=\W|$)", " ", t, flags=re.I)        # 1er, 4e, 2°
    t = re.sub(r"\b(?:livre|titre|chapitre|section|alinéa|alinea|paragraphe)\s+[\wéè]+", " ", t, flags=re.I)
    return t


_CODE = r"(?:du |le )?(?:code du travail|CONTEXTE|présent code)(?: marocain)?"
_ATTRIBUTION = [
    # « selon l'article 14 du Code du travail », « conformément aux articles 232 et 234 »
    re.compile(r",?\s*(?:selon|d'après|d’après|conformément à|conformément aux|en vertu de|"
               r"comme le (?:précise|prévoit|stipule|dispose))\s+(?:l'|l’|les |la |le )?"
               r"(?:(?:dispositions? (?:de |du |des )?)?(?:art(?:icle)?s?\.?\s+(?:premier|\d+)"
               r"(?:\s*(?:,|et|à)\s*\d+)*)(?:\s+" + _CODE + r")?|" + _CODE + r")", re.I),
    # « L'article 232 précise que … », « Le Code du travail prévoit que … »
    re.compile(r"^\s*(?:l'|l’|les |le |la )?(?:art(?:icle)?s?\s+(?:premier|\d+)(?:\s*(?:,|et)\s*\d+)*"
               r"(?:\s+" + _CODE + r")?|" + _CODE + r")\s+(?:précise|prévoit|stipule|dispose|indique|"
               r"souligne|énonce|fixe|établit)(?:nt)?\s+que\s+", re.I),
    re.compile(r"\s*\((?:version consolidée|texte consolidé)[^()]*\)", re.I),
    re.compile(r"\s+(?:du|dans le|selon le) CONTEXTE\b", re.I),
]


def neutral_hypothesis(text: str) -> str:
    """Retire les formules d'attribution (« selon l'article 14 du Code du travail ») : elles ne
    disent rien du fond et font chuter l'implication NLI (0,45 au lieu de 0,9 pour une phrase
    exacte). Le numéro cité reste contrôlé à part (G3 et attribution)."""
    t = text
    for rx in _ATTRIBUTION:
        t = rx.sub(" " if rx.pattern.startswith("^") is False else "", t)
    t = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", t)).strip(" ,")
    return (t[:1].upper() + t[1:]) if t else text


def _words_to_number(ws: list[str]) -> float | None:
    total, cur, seen = 0, 0, False
    for i, w in enumerate(ws):
        if w == "et":
            continue
        v = _NUM_WORDS.get(w)
        if v is None:
            return None
        seen = True
        if v == 1000:
            total += max(cur, 1) * 1000
            cur = 0
        elif v == 100:
            cur = max(cur, 1) * 100 if cur < 100 else cur
        elif v == 20 and i > 0 and ws[i - 1] == "quatre":          # quatre-vingt(s)
            cur += 80 - 4
        else:
            cur += v
    return float(total + cur) if seen else None


_TOKEN = re.compile(r"\d+(?:[   .]\d{3})*(?:,\d+)?|%|[a-zà-ÿ]+", re.I)


def extract_values(text: str, *, strip_refs: bool = True) -> list[tuple[float, str | None]]:
    """Valeurs chiffrées d'un texte : [(valeur, unité ou None)]. « un/une » ne comptent que
    suivis d'une unité (« un mois », « une semaine ») ; « et demi(e) » ajoute 0,5."""
    t = text.translate(_AR_DIGITS)
    if strip_refs:
        t = _strip_references(t)
    t = re.sub(r"pour\s*cent|p\.\s*100", " pourcent ", t, flags=re.I)
    toks = [_fold(m.group(0)) for m in _TOKEN.finditer(t)]
    # « quatre-vingt-dix » : le motif ne capture pas les tirets, les mots arrivent à la suite
    out: list[tuple[float, str | None]] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        val, j = None, i
        if tok[0].isdigit():
            val = float(re.sub(r"[   .]", "", tok).replace(",", "."))
            j = i + 1
        elif tok in _NUM_WORDS:
            k = i
            while k < len(toks) and (toks[k] in _NUM_WORDS or (toks[k] == "et" and k + 1 < len(toks)
                                                                and toks[k + 1] in _NUM_WORDS)):
                k += 1
            ws = toks[i:k]
            if ws in (["un"], ["une"]) and not (k < len(toks) and toks[k] in _UNIT_WORDS):
                i += 1
                continue
            val, j = _words_to_number(ws), k
        if val is None:
            i += 1
            continue
        unit = None
        for k in range(j, min(j + 3, len(toks))):            # « 44 heures », « 2288 heures par »
            if toks[k] in _UNIT_WORDS:
                unit = _UNIT_WORDS[toks[k]]
                j = k + 1
                break
            if toks[k] not in ("de", "d", "du", "des", "jours"):
                break
        if j + 1 < len(toks) and toks[j] == "et" and toks[j + 1] in ("demi", "demie"):
            val += 0.5
            j += 2
        out.append((val, unit))
        i = max(j, i + 1)
    return out


def value_supported(v: float, unit: str | None, source: list[tuple[float, str | None]]) -> bool:
    for w, u in source:
        if abs(v - w) < 1e-9 and (unit is None or u is None or unit == u):
            return True
        for a, b, f in _CONVERSIONS:
            if unit == a and u == b and abs(v - w * f) < 1e-9:
                return True
    return False


# --------------------------------------------------------------------------------------
# Découpage de la réponse en affirmations
# --------------------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<!\bart)(?<!\bn°)(?<=[.!?؟;])\s+(?=[A-ZÀ-ÿ«\"(\-•*؀-ۿ\d])")
_BULLET = re.compile(r"^\s*(?:[-*•·]|\d+[.)])\s+")
_DISCLAIMER_HINT = "ne constitue pas un conseil juridique"


def _content_words(text: str) -> int:
    t = _strip_references(text)
    return len(re.findall(r"[A-Za-zÀ-ÿ؀-ۿ]{3,}", t))


@dataclass
class Unit:
    text: str                 # texte affiché
    line: int                 # ligne d'origine (pour reconstruire la mise en forme)
    hypothesis: str           # texte vérifié (puce + phrase d'introduction)
    is_claim: bool


def split_units(answer: str) -> tuple[list[Unit], int]:
    """Phrases et puces de la réponse. Renvoie aussi le nombre de répétitions supprimées."""
    units, seen, repeats = [], set(), 0
    lead = ""
    for li, line in enumerate(answer.splitlines()):
        raw = line.strip()
        if not raw:
            continue
        bullet = bool(_BULLET.match(raw))
        for s in (_SENT_SPLIT.split(raw) if not bullet else [raw]):
            s = s.strip()
            if not s or _DISCLAIMER_HINT in s.lower():
                continue
            key = re.sub(r"\W+", " ", _fold(_strip_references(s))).strip()
            if key in seen and len(key) > 20:
                repeats += 1
                continue
            core = _BULLET.sub("", s).strip("*_ ")
            # « … mois. (article 14) » : citation isolée rattachée à la phrase qui précède
            if units and units[-1].line == li and _content_words(core) == 0 and re.search(r"\d", core):
                prev = units[-1]
                units[-1] = Unit(f"{prev.text} {s}", li, prev.hypothesis, prev.is_claim)
                continue
            seen.add(key)
            has_value = any(u for _, u in extract_values(core))
            is_claim = _content_words(core) >= MIN_CLAIM_WORDS or has_value
            if core.rstrip("*_ ").endswith(("?", "؟")):
                is_claim = False                    # reprise de la question, n'affirme rien
            elif re.search(r"\bCONTEXTE\b", core) and not has_value and _content_words(
                    neutral_hypothesis(core)) <= MIN_CLAIM_WORDS:
                is_claim = False                    # « Ces affirmations sont tirées du CONTEXTE. »
            if s.rstrip("*_ ").endswith(":"):
                lead, is_claim = core.rstrip(":*_ "), False
            hyp = f"{lead} : {core}" if bullet and lead else core
            hyp = re.sub(r"\s*\((?:art(?:icle)?s?\.?|المادة|المواد)[^()]*\)", "", hyp, flags=re.I)
            units.append(Unit(s, li, neutral_hypothesis(re.sub(r"\*\*|__", "", hyp).strip()), is_claim))
        if not bullet and not raw.rstrip("*_ ").endswith(":"):
            lead = ""
    return units, repeats


# --------------------------------------------------------------------------------------
# Passages des articles (prémisses NLI)
# --------------------------------------------------------------------------------------
_ART_SENT = re.compile(r"(?<=[.;:])\s+|\n+")


_LIST_ITEM = re.compile(r"^\s*(?:[-*•·]|\d+\s*[).°]|[a-z]\))\s*")


def _list_windows(text: str, max_words: int) -> list[str]:
    """Articles en liste (« 1) Mariage : - du salarié : quatre jours ; ») : chaque élément
    reçoit la phrase d'introduction et son titre, sinon « quatre jours » n'a plus de sujet."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if sum(bool(_LIST_ITEM.match(l)) for l in lines) < 2:
        return []
    intro = next((l for l in lines if not _LIST_ITEM.match(l)), "")
    out, header = [], ""
    for l in lines:
        if l == intro:
            continue
        if l.rstrip().endswith(":"):
            header = l
            continue
        if _LIST_ITEM.match(l):
            w = " ".join(x for x in (intro, header, l) if x)
            if len(w.split()) <= max_words:
                out.append(w)
    return out


def article_windows(text: str, max_words: int = 120) -> list[str]:
    """Fenêtres de 1 ou 2 phrases consécutives : une affirmation résume souvent deux phrases
    voisines (« durée … ; elle peut être prolongée … »). Plus, pour les listes, un passage par
    élément avec son contexte."""
    sents = [s.strip() for s in _ART_SENT.split(text) if len(s.strip()) > 3]
    out = []
    for i in range(len(sents)):
        for n in (1, 2):
            if i + n > len(sents):
                break
            w = " ".join(sents[i:i + n])
            if len(w.split()) <= max_words and w not in out:
                out.append(w)
    out += [w for w in _list_windows(text, max_words) if w not in out]
    return out or [text[:1500]]


def _stems(text: str) -> set[str]:
    from text_utils import tokenize
    return {t for t in tokenize(_strip_references(text), stem=True) if not t[0].isdigit()}


# --------------------------------------------------------------------------------------
# Vérification
# --------------------------------------------------------------------------------------
@dataclass
class ClaimCheck:
    text: str
    status: str                      # "verifiee" | "non_justifiee" | "contredite" | "chiffre_non_justifie"
    article: int | None              # article qui soutient l'affirmation (meilleure implication)
    cited: list[int]                 # articles cités par la phrase
    entail: float
    contradiction: float
    missing_values: list[str] = field(default_factory=list)
    premise: str | None = None


@dataclass
class Verification:
    decision: str                    # "ok" | "partielle" | "rejet"
    reason: str | None               # motif du rejet
    answer: str                      # réponse reconstruite (affirmations vérifiées seulement)
    claims: list[ClaimCheck]
    repeats_removed: int
    cited: list[int]
    seconds: float
    pairs: int

    def summary(self) -> dict:
        return {"decision": self.decision, "reason": self.reason, "seconds": round(self.seconds, 3),
                "pairs": self.pairs, "repeats_removed": self.repeats_removed,
                "claims": [{"text": c.text[:300], "status": c.status, "article": c.article,
                            "cited": c.cited, "entail": round(c.entail, 3),
                            "contradiction": round(c.contradiction, 3),
                            "missing_values": c.missing_values} for c in self.claims]}


class ClaimVerifier:
    """Vérificateur NLI local. `device` : "cpu" (défaut, laisse le GPU à la recherche),
    "cuda" ou "auto" ; RAG_VERIFY_DEVICE force le choix."""

    def __init__(self, model: str = NLI_MODEL, revision: str | None = NLI_REVISION,
                 device: str = "cpu", batch_size: int = 8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = os.environ.get("RAG_VERIFY_DEVICE", device)
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device, self.batch_size = dev, batch_size
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        kw = {"torch_dtype": torch.float16} if dev == "cuda" else {}
        self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision, **kw).to(dev).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = labels["entailment"], labels["contradiction"]
        self.name = f"{model}@{(revision or 'main')[:8]}"

    def nli(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        """[(prémisse, hypothèse)] -> [(p_implication, p_contradiction)]."""
        import torch
        out = []
        for i in range(0, len(pairs), self.batch_size):
            b = pairs[i:i + self.batch_size]
            x = self.tok([p for p, _ in b], [h for _, h in b], return_tensors="pt", padding=True,
                         truncation="only_first", max_length=512).to(self.device)
            with torch.no_grad():
                p = self.model(**x).logits.float().softmax(-1).cpu()
            out += [(float(r[self.i_ent]), float(r[self.i_con])) for r in p]
        return out

    def verify(self, answer: str, articles: dict[int, str], extract_citations=None,
               question: str | None = None) -> Verification:
        """`articles` : {numéro: texte} des articles FOURNIS au modèle (le contexte).
        `extract_citations(text, context)` : fonction de generate.py (évite un import circulaire)."""
        t0 = time.perf_counter()
        units, repeats = split_units(answer)
        ctx = list(articles)
        windows = [(n, w) for n in ctx for w in article_windows(articles[n])]
        win_stems = [_stems(w) for _, w in windows]
        art_values = {n: extract_values(articles[n], strip_refs=False) for n in ctx}
        all_values = [v for n in ctx for v in art_values[n]]
        # « un salarié de 17 ans », « à 23 heures » : valeurs posées par l'utilisateur. Elles
        # n'ont pas à figurer dans la loi ; le sens de la phrase reste vérifié par le NLI.
        question_values = extract_values(question) if question else []

        from text_utils import article_refs
        # renvois présents dans les articles fournis (« prévue à l'article 532 ») : une
        # affirmation peut les reprendre ; tout autre numéro d'article est invérifiable ici
        known_refs = set(ctx) | {r for n in ctx for r in article_refs(articles[n])}
        claims: list[ClaimCheck] = []
        todo: list[tuple[int, list[int]]] = []          # (indice de l'affirmation, fenêtres)
        pairs: list[tuple[str, str]] = []
        for ui, u in enumerate(units):
            if not u.is_claim:
                continue
            cited = extract_citations(u.text, ctx) if extract_citations else []
            # C. chiffres : chaque valeur doit figurer dans un article du contexte
            missing = []
            for v, unit in extract_values(u.hypothesis):
                if not value_supported(v, unit, all_values) and not value_supported(v, unit, question_values):
                    missing.append(f"{v:g}" + (f" {unit}" if unit else ""))
            # B. passages candidats : recouvrement lexical, puis au moins un passage par article cité
            hs = _stems(u.hypothesis)
            score = [len(hs & ws) / (len(hs) or 1) for ws in win_stems]
            order = sorted(range(len(windows)), key=lambda i: -score[i])
            pick = order[:WINDOWS_PER_CLAIM]
            for n in cited:
                best = next((i for i in order if windows[i][0] == n), None)
                if best is not None and best not in pick:
                    pick.append(best)
            unknown = [r for r in article_refs(u.text) if r not in known_refs]
            claims.append(ClaimCheck(u.text, "", None, cited, 0.0, 0.0, missing))
            if unknown:
                claims[-1].missing_values = missing + [f"article {r}" for r in unknown]
            todo.append((ui, pick))
            pairs += [(windows[i][1], u.hypothesis) for i in pick]

        probs = self.nli(pairs) if pairs else []
        k = 0
        for c, (ui, pick) in zip(claims, todo):
            res = probs[k:k + len(pick)]
            k += len(pick)
            best = max(range(len(pick)), key=lambda j: res[j][0])
            c.entail = res[best][0]
            c.article = windows[pick[best]][0]
            c.premise = windows[pick[best]][1]
            # contradiction : seulement sur les passages les plus proches (les 3 premiers),
            # un passage sans rapport « contredit » souvent par simple différence de sujet
            c.contradiction = max(r[1] for r in res[:3])
            # implication vers un article cité, de préférence (citation conservée telle quelle)
            cited_ok = [res[j][0] for j in range(len(pick)) if windows[pick[j]][0] in c.cited]
            if cited_ok and max(cited_ok) >= ENTAIL_MIN:
                j = max((j for j in range(len(pick)) if windows[pick[j]][0] in c.cited),
                        key=lambda j: res[j][0])
                c.article, c.premise, c.entail = windows[pick[j]][0], windows[pick[j]][1], res[j][0]
            unit_values = [m for m in c.missing_values
                           if not m.replace(".", "").isdigit() and not m.startswith("article")]
            if unit_values:
                c.status = "chiffre_non_justifie"       # valeur juridique (avec unité) sans source
            elif self._supported(c) and not c.missing_values:
                c.status = "verifiee"
            elif c.contradiction >= CONTRA_MIN and c.entail < CONTRA_MAX_ENTAIL:
                c.status = "contredite"
            else:
                c.status = "non_justifiee"

        decision, reason = "ok", None
        if any(c.status == "contredite" for c in claims):
            decision, reason = "rejet", "affirmation_contredite"
        elif any(c.status == "chiffre_non_justifie" for c in claims):
            decision, reason = "rejet", "chiffre_non_justifie"
        elif not any(c.status == "verifiee" for c in claims):
            decision, reason = "rejet", "non_justifiee"
        elif any(c.status == "non_justifiee" for c in claims):
            decision = "partielle"

        text, cited = self._rebuild(units, claims, extract_citations, ctx) if decision != "rejet" else ("", [])
        return Verification(decision, reason, text, claims, repeats, cited,
                            time.perf_counter() - t0, len(pairs))

    @staticmethod
    def _supported(c: "ClaimCheck") -> bool:
        """Implication forte, ou reprise quasi littérale ; jamais si un passage proche contredit.
        Un seuil à 0,5 laissait passer des phrases inventées (0,69 pour « le congé annuel sert
        à compenser les absences » face à l'article 235) : docs/CHOIX_TECHNIQUES.md § 9."""
        if c.contradiction >= VERIFIED_CONTRA_MAX:
            return False
        if c.entail >= ENTAIL_MIN:
            return True
        hs = _stems(neutral_hypothesis(c.text))
        cov = len(hs & _stems(c.premise or "")) / (len(hs) or 1)
        return c.entail >= ENTAIL_QUOTE_MIN and cov >= QUOTE_COVERAGE

    @staticmethod
    def _rebuild(units: list[Unit], claims: list[ClaimCheck], extract_citations, ctx) -> tuple[str, list[int]]:
        """Réponse affichée : affirmations vérifiées, chacune avec la citation de l'article qui
        la soutient (ajoutée si la phrase n'en avait pas ou citait un autre article)."""
        by_text = {c.text: c for c in claims}
        lines: dict[int, list[str]] = {}
        cited: list[int] = []
        pending: list[tuple[int, str]] = []             # cadres (« Voici : ») gardés si suivis
        for u in units:
            if not u.is_claim:
                if _content_words(u.text) > 0:
                    pending.append((u.line, u.text))
                continue
            c = by_text[u.text]
            if c.status != "verifiee":
                continue
            for li, t in pending:
                lines.setdefault(li, []).append(t)
            pending = []
            s = u.text
            if c.article not in c.cited:
                # retire les citations de la phrase qui ne la soutiennent pas, ajoute la bonne
                s = re.sub(r"\s*\((?:art(?:icle)?s?\.?|المادة|المواد)[^()]*\)", "", s, flags=re.I).rstrip()
                end = s[-1] if s and s[-1] in ".!?؟;" else ""
                s = (s[:-1] if end else s).rstrip() + f" (article {c.article}){end or '.'}"
            lines.setdefault(u.line, []).append(s)
            for n in (extract_citations(s, ctx) if extract_citations else [c.article]):
                if n not in cited:
                    cited.append(n)
        text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
        return text.strip(), cited
