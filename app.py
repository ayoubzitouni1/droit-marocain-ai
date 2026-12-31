"""
« Droit Marocain AI » — interface de l'assistant juridique RAG (Code du travail, loi 65-99).

Architecture de l'interface (Gradio Blocks + CSS, sans dépendance supplémentaire) :
  * barre latérale : nouvelle conversation, historique (conservé dans le navigateur,
    gr.BrowserState chiffré), suppression, paramètres, mention de la source juridique ;
  * zone principale : accueil (titre, saisie, suggestions), puis fil de conversation ;
  * réponse diffusée au fil de l'eau (streaming), présentée comme un BROUILLON tant que les
    garde-fous G1-G6 n'ont pas vérifié le texte complet ; la réponse finale (ou le refus)
    remplace alors le brouillon : le streaming ne contourne aucun contrôle ;
  * une réponse = contenu, « Sources juridiques » (articles RÉELLEMENT cités et présents dans le
    contexte, dépliables), avertissement juridique, actions (copier, sources) ;
  * refus juridiques (bleu) et pannes techniques (rouge, « Réessayer ») toujours distingués ;
    aucun détail technique (trace, chemin, clé) n'est envoyé au navigateur ;
  * paramètres : modèle de génération (seulement ceux que le backend peut charger), sources,
    langue ; en avancé : mesures réelles du backend et composants de la recherche.

Le backend (recherche, génération, garde-fous) n'est pas modifié par l'interface.

Lancement :
    python app.py                       # générateur auto (Groq si clé valide, sinon Qwen local)
    python app.py --generator groq      # Groq uniquement
    python app.py --generator gguf      # Qwen2.5 GGUF via llama.cpp (local)
    HOST=0.0.0.0 PORT=8080 APP_AUTH=admin:motdepasse python app.py   # déploiement
    python app.py --share               # lien public temporaire (Colab)
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # pas de télémétrie Gradio
import gradio as gr  # noqa: E402
import gradio_client.utils as _gcu  # noqa: E402

# Gradio 5.9.1 : la description de l'API plante sur un schéma JSON booléen
# (« additionalProperties: true », produit par gr.BrowserState) -> page blanche.
_orig_schema_type = _gcu._json_schema_to_python_type


def _schema_type(schema, defs=None):
    return "Any" if isinstance(schema, bool) else _orig_schema_type(schema, defs)


_gcu._json_schema_to_python_type = _schema_type

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT / "src"))
from generate import (DISCLAIMER, ENV_PATH, FallbackGenerator, GroqGenerator, QwenLocalGenerator,  # noqa: E402
                      RAGPipeline, groq_key_status, make_generator, read_env_value)
from query_understanding import is_arabic  # noqa: E402
from retrieve import HybridRetriever, RetrieverConfig  # noqa: E402

APP_NAME = "Droit Marocain AI"
LEVELS = [("livre", "Livre"), ("titre", "Titre"), ("chapitre", "Chapitre"),
          ("section", "Section"), ("sous_section", "Sous-section")]
REASONS = {
    "modele": "le modèle a indiqué que les articles retrouvés ne permettent pas de répondre",
    "non_sourcee": "la réponse générée ne citait aucun article : elle a été bloquée",
    "citation_hors_contexte": "la réponse citait un article non fourni : elle a été bloquée",
    "score_retrieval": "aucun article suffisamment pertinent n'a été retrouvé",
    "reponse_vide": "la réponse générée citait des articles sans rien affirmer : elle a été bloquée",
    "hors_domaine": "la question ne relève pas du droit du travail",
    "hors_corpus": "la question porte sur une source que le corpus ne contient pas",
    "precision_requise": "la question est trop générale pour être reliée à un article",
    "affirmation_contredite": "une affirmation de la réponse générée contredisait le texte "
                              "de l'article : la réponse a été rejetée",
    "chiffre_non_justifie": "la réponse générée contenait une valeur (durée, taux, montant) "
                            "absente des articles : elle a été rejetée",
    "non_justifiee": "aucune affirmation de la réponse générée n'était justifiée par le texte "
                     "des articles : elle a été rejetée",
}
RELATED_REASONS = ("score_retrieval", "hors_corpus", "precision_requise")
LOCAL_FALLBACK_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SUGGESTIONS = [
    "Quelle est la durée légale du travail ?",
    "Quels sont les droits du salarié en cas de licenciement ?",
    "Comment fonctionne le congé annuel payé ?",
    "Quelle est la durée de la période d'essai ?",
]
CONV_MAX = 30          # conversations conservées dans le navigateur
# G4 : refus sans appeler le LLM si le meilleur score du reranker est < 0,01 (questions en
# français ; voir generate.py). Rejoué sur les réponses enregistrées (results/benchmarks) :
# 0 question du périmètre bloquée sur 615, 102 questions hors périmètre sur 116 refusées.
# Seuil choisi sur les jeux d'évaluation eux-mêmes (pas de jeu de validation séparé).
MIN_SCORE = 0.01
# Budget de sortie : les réponses vérifiées font 40-290 jetons (p95 mesuré) ; une réponse
# partie en boucle montait à 700 jetons (85 s avec Qwen 1.5B en local). Voir README §6.
MAX_TOKENS = 400
# Modèles Groq proposés dans les paramètres (le même GroqGenerator, seul le nom change).
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]   # disponibles et mesurés le 10/12/2026

# « perf » (mesures et détails techniques) est désormais masqué par défaut : réservé aux
# utilisateurs avancés, activable dans les paramètres.
DEFAULT_SETTINGS = {"model": None, "sources": True, "perf": False, "lang": "fr",
                    "dense": True, "bm25": True, "rerank": True}

# --- icônes (SVG en ligne : aucune ressource servie depuis le disque) -----------------
_SVG = ("<svg viewBox='0 0 24 24' width='{s}' height='{s}' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{p}</svg>")
_PATHS = {
    "info": "<circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/>",
    "alert": "<path d='M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z'/><path d='M12 9v4M12 17h.01'/>",
    "error": "<circle cx='12' cy='12' r='10'/><path d='m15 9-6 6M9 9l6 6'/>",
    "offline": "<path d='M2 2l20 20M8.5 16.5a5 5 0 0 1 7 0M2 8.8a15 15 0 0 1 4.2-2.7M10.7 5.1A15 15 0 0 1 22 8.8M5 12.9a10 10 0 0 1 5.2-2.8M19 12.9a10 10 0 0 0-2-1.6M12 20h.01'/>",
    "compass": "<circle cx='12' cy='12' r='10'/><path d='m16.2 7.8-2.1 6.3-6.3 2.1 2.1-6.3z'/>",
    "search": "<circle cx='11' cy='11' r='8'/><path d='m21 21-4.3-4.3'/>",
    "edit": "<path d='M12 20h9'/><path d='M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z'/>",
    "copy": "<rect x='9' y='9' width='13' height='13' rx='2'/><path d='M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1'/>",
    "book": "<path d='M4 19.5A2.5 2.5 0 0 1 6.5 17H20V2H6.5A2.5 2.5 0 0 0 4 4.5z'/><path d='M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5'/>",
    "check": "<path d='M20 6 9 17l-5-5'/>",
    "retry": "<path d='M3 12a9 9 0 0 1 15-6.7L21 8'/><path d='M21 3v5h-5'/><path d='M21 12a9 9 0 0 1-15 6.7L3 16'/><path d='M8 16H3v5'/>",
    "shield": "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/>",
}


def icon(name: str, size: int = 18) -> str:
    return _SVG.format(s=size, p=_PATHS[name])


# Refus (décision juridique : le texte ne permet pas de répondre) — jamais confondus avec une
# panne technique (ERRORS), qui propose « Réessayer ».
REFUSAL_UI = {
    "hors_domaine": "out_of_scope", "hors_corpus": "no_source", "precision_requise": "vague",
}   # tout autre motif (G4, refus du modèle, garde-fous G1-G6) : « informations insuffisantes »

# --- textes de l'interface (le contenu juridique reste en français) -------------------
T = {
    "fr": {
        "new": "Nouvelle conversation", "history": "Conversations", "delete": "Supprimer cette conversation",
        "settings": "Paramètres", "empty_hist": "Vos conversations apparaîtront ici.",
        "source_line": "Code du travail marocain – Loi 65-99",
        "title": "Votre assistant en droit du travail marocain",
        "subtitle": "Obtenez des réponses claires et sourcées à partir du Code du travail marocain.",
        "placeholder": "Posez votre question sur le Code du travail marocain...",
        "sources": "Sources juridiques", "show": "Afficher", "hide": "Masquer",
        "total": "total", "search": "recherche", "gen": "génération", "first": "1er mot",
        "articles": "article(s) utilisé(s)", "cache": "réponse déjà calculée (cache)",
        "verified": "Sources vérifiées", "reason": "Motif",
        "related": "Articles proches à consulter",
        "related_note": "Aucun de ces articles ne répond directement à la question : ce sont les plus proches retrouvés dans le Code, donnés comme pistes de lecture, sans conclusion juridique.",
        "tech": "Détails techniques", "analysing": "Analyse de votre question…",
        "writing": "Rédaction de la réponse…",
        "draft": "Rédaction en cours — les sources sont vérifiées à la fin",
        "copy": "Copier", "copied": "Copié", "view_sources": "Sources", "retry": "Réessayer",
        "set_title": "Paramètres", "set_model": "Modèle de génération",
        "set_model_info": "Seuls les modèles disponibles sur ce serveur sont proposés.",
        "set_sources": "Afficher les sources juridiques",
        "set_perf": "Afficher les mesures et détails techniques",
        "set_lang": "Langue de l'interface", "set_adv": "Recherche (avancé)",
        "set_dense": "Recherche sémantique", "set_bm25": "Recherche par mots-clés",
        "set_rerank": "Reclassement des résultats", "close": "Fermer",
        "foot": "Assistant d'information juridique : il ne remplace pas un avocat ou un conseil juridique.",
        "checked": "affirmations vérifiées", "fallback": "modèle de secours utilisé",
        "notes_ar": "question en arabe : recherche multilingue, réponse en arabe",
        "notes_fix": "fautes corrigées", "notes_multi": "questions détectées, recherchées séparément",
        # refus juridiques
        "out_of_scope_t": "Question hors du périmètre",
        "out_of_scope_m": "Je peux répondre uniquement aux questions couvertes par le Code du travail marocain présent dans ma base documentaire.",
        "no_source_t": "Source non couverte",
        "no_source_m": "Cette question porte sur une source (jurisprudence, décret, autre texte…) que ma base documentaire ne contient pas : elle comprend uniquement le Code du travail marocain.",
        "vague_t": "Question à préciser",
        "vague_m": "Votre question est trop générale pour être reliée à un article. Précisez la situation : type de contrat, ancienneté, motif…",
        "insufficient_t": "Informations insuffisantes",
        "insufficient_m": "Je n'ai pas trouvé suffisamment d'informations dans le texte du Code pour répondre avec certitude.",
        # saisie
        "too_short_t": "Question trop courte",
        "too_short_m": "Veuillez saisir une question plus précise concernant le Code du travail marocain.",
        "no_retriever_t": "Recherche désactivée",
        "no_retriever_m": "Activez au moins un des deux modes de recherche dans les paramètres.",
        # erreurs techniques
        "network_t": "Connexion impossible",
        "network_m": "Nous ne pouvons pas contacter le service actuellement. Veuillez réessayer dans quelques instants.",
        "busy_t": "Service momentanément saturé",
        "busy_m": "Le service reçoit trop de demandes. Veuillez réessayer dans une minute.",
        "unavailable_t": "Service indisponible",
        "unavailable_m": "Le service de génération n'est pas disponible pour le moment. Veuillez réessayer plus tard ; si le problème persiste, contactez l'administrateur.",
        "model_t": "Impossible de générer une réponse",
        "model_m": "Une erreur est survenue pendant le traitement de votre question. Veuillez réessayer.",
        "tech_note": "Incident technique : aucune réponse juridique n'a été produite.",
    },
    "en": {
        "new": "New conversation", "history": "Conversations", "delete": "Delete this conversation",
        "settings": "Settings", "empty_hist": "Your conversations will appear here.",
        "source_line": "Moroccan Labour Code – Law 65-99",
        "title": "Your assistant for Moroccan labour law",
        "subtitle": "Get clear, sourced answers from the Moroccan Labour Code. Legal sources are quoted in French.",
        "placeholder": "Ask your question about the Moroccan Labour Code...",
        "sources": "Legal sources", "show": "Show", "hide": "Hide",
        "total": "total", "search": "search", "gen": "generation", "first": "first word",
        "articles": "article(s) used", "cache": "answer served from cache",
        "verified": "Sources verified", "reason": "Reason",
        "related": "Related articles to read",
        "related_note": "None of these articles answers the question directly: they are the closest ones found in the Code, given as leads to read, with no legal conclusion.",
        "tech": "Technical details", "analysing": "Analysing your question…",
        "writing": "Writing the answer…",
        "draft": "Writing — sources are verified at the end",
        "copy": "Copy", "copied": "Copied", "view_sources": "Sources", "retry": "Retry",
        "set_title": "Settings", "set_model": "Generation model",
        "set_model_info": "Only models available on this server are listed.",
        "set_sources": "Show legal sources",
        "set_perf": "Show measurements and technical details",
        "set_lang": "Interface language", "set_adv": "Retrieval (advanced)",
        "set_dense": "Semantic search", "set_bm25": "Keyword search",
        "set_rerank": "Result re-ranking", "close": "Close",
        "foot": "Legal information assistant: it does not replace a lawyer or legal advice.",
        "checked": "claims verified", "fallback": "backup model used",
        "notes_ar": "Arabic question: multilingual search, answer in Arabic",
        "notes_fix": "typos fixed", "notes_multi": "questions detected, searched separately",
        "out_of_scope_t": "Question out of scope",
        "out_of_scope_m": "I can only answer questions covered by the Moroccan Labour Code in my document base.",
        "no_source_t": "Source not covered",
        "no_source_m": "This question concerns a source (case law, decree, other text…) that my document base does not contain: it only holds the Moroccan Labour Code.",
        "vague_t": "Please be more specific",
        "vague_m": "Your question is too general to be linked to an article. Describe the situation: contract type, seniority, reason…",
        "insufficient_t": "Not enough information",
        "insufficient_m": "I could not find enough information in the text of the Code to answer with certainty.",
        "too_short_t": "Question too short",
        "too_short_m": "Please enter a more specific question about the Moroccan Labour Code.",
        "no_retriever_t": "Search disabled",
        "no_retriever_m": "Enable at least one of the two search modes in the settings.",
        "network_t": "Unable to connect",
        "network_m": "We cannot reach the service right now. Please try again in a few moments.",
        "busy_t": "Service temporarily busy",
        "busy_m": "The service is receiving too many requests. Please try again in a minute.",
        "unavailable_t": "Service unavailable",
        "unavailable_m": "The generation service is not available right now. Please try again later; if the problem persists, contact the administrator.",
        "model_t": "Unable to generate an answer",
        "model_m": "An error occurred while processing your question. Please try again.",
        "tech_note": "Technical incident: no legal answer was produced.",
    },
}


def state_secret() -> str:
    """Clé de chiffrement de l'historique stocké dans le navigateur (gr.BrowserState).
    Par défaut Gradio en tire une au hasard à chaque lancement : l'historique devenait illisible
    après un redémarrage. Elle est créée une fois, localement (fichier ignoré par git)."""
    import secrets
    f = ROOT / ".app_state_secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32), encoding="utf-8")
    return f.read_text(encoding="utf-8").strip()


def tr(lang: str, key: str) -> str:
    return T.get(lang, T["fr"]).get(key, T["fr"][key])


def _s(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 1000:.0f} ms" if x < 1 else f"{x:.1f} s".replace(".", ",")


def _gpu_note() -> str | None:
    """Avertit si un LLM local doit partager un petit GPU avec bge-m3 et le reranker."""
    try:
        import torch
        if torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / 2**30
            if gb < 6:
                return (f"GPU de {gb:.1f} Go : le modèle local partage la mémoire avec la recherche "
                        "et le reranker ; une réponse peut prendre 15 à 30 s. Pour des réponses en "
                        "~1 s, lancez l'app avec --generator groq (clé GROQ_API_KEY).")
    except Exception:   # noqa: BLE001 — simple avertissement
        pass
    return None


_CITE = re.compile(r"\((articles?\s[^)]*?\d[^)]*)\)", re.IGNORECASE)


def mark_citations(text: str) -> str:
    """Met en évidence les références « (article N) » DÉJÀ présentes dans la réponse vérifiée
    (aucune référence n'est ajoutée ni modifiée : seul le style change)."""
    return _CITE.sub(lambda m: f"<span class='cite'>{m.group(1)}</span>", text)


def _escape_answer(text: str) -> str:
    """Le texte du modèle (ou de l'utilisateur) est du Markdown : tout HTML brut est neutralisé."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class App:
    def __init__(self, generator: str = "auto", model: str | None = None, index: str = "index",
                 k: int = 5, min_score: float | None = MIN_SCORE, *, generator_obj=None,
                 retriever_obj=None, max_tokens: int = MAX_TOKENS, answer_cache: int = 256,
                 verify: bool = False, verifier_obj=None, local_model: str = LOCAL_FALLBACK_MODEL):
        """`generator_obj` / `retriever_obj` / `verifier_obj` : injection (tests).
        `verify` : active G6 (vérification des affirmations, verify_claims.py)."""
        data = json.loads((ROOT / "data/processed/articles.json").read_text(encoding="utf-8"))
        self.articles = {a["numero_article"]: a for a in data["articles"]}
        self.version = data["meta"]["version_du_texte"]
        self.auto, self.local_model, self.groq_status = generator == "auto" and generator_obj is None, local_model, None
        self._env_mtime = ENV_PATH.stat().st_mtime if ENV_PATH.exists() else None
        if generator_obj is not None:
            gen = generator_obj
        elif self.auto:
            gen = self._auto_generator(model)
        else:
            gen = make_generator(generator, **({"model": model} if model else {}))
        if verifier_obj is None and verify:
            from verify_claims import ClaimVerifier
            verifier_obj = ClaimVerifier()
        self.rag = RAGPipeline(retriever_obj or HybridRetriever(ROOT / index, cache_size=128), gen, k_context=k,
                               min_rerank_score=min_score or None, max_tokens=max_tokens,
                               answer_cache_size=answer_cache,
                               articles_path=ROOT / "data/processed/articles.json", verifier=verifier_obj)
        self.notice = _gpu_note() if gen.name.startswith(("local", "gguf")) else None
        # Générateurs sélectionnables : celui qui est chargé, plus — s'il s'agit de Groq — les
        # autres modèles Groq (même client, aucun chargement local). Un modèle local n'est pas
        # proposé en bascule : le charger prendrait plusieurs minutes et de la mémoire GPU.
        self._set_generators(gen)

    def _set_generators(self, gen):
        self.generators = {gen.name: gen}
        self.model_choices = [gen.name]
        if isinstance(gen, (GroqGenerator, FallbackGenerator)):
            self.model_choices += [f"groq:{m}" for m in GROQ_MODELS if f"groq:{m}" != gen.name]

    # -- choix automatique : Groq si la clé est valide, sinon modèle local -----------------
    def _auto_generator(self, model: str | None = None, local=None):
        """Groq (gpt-oss-120b) si GROQ_API_KEY est valide — vérifiée par l'API, jamais affichée —,
        avec repli automatique sur le modèle local (chargé seulement au premier besoin, ou déjà
        chargé : `local`). Sinon, le modèle local seul ; le motif est affiché dans l'interface."""
        # le .env ACTUEL prime sur la variable chargée au démarrage (clé remplacée depuis)
        key = read_env_value("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
        state, msg = groq_key_status(key)
        self.groq_status = msg
        print(f"  [Groq] {msg}", flush=True)
        if state == "ok":
            primary = GroqGenerator(model=model, api_key=key, timeout=30, max_retries=2)
            factory = None if local is not None else (lambda: QwenLocalGenerator(model=self.local_model))
            return FallbackGenerator(primary, fallback=local, fallback_factory=factory)
        return local or QwenLocalGenerator(model=self.local_model)

    def refresh_generator(self) -> None:
        """Clé ajoutée ou corrigée dans .env après le lancement : relue à la question suivante
        (simple date de modification du fichier ; aucun redémarrage nécessaire)."""
        if not self.auto or not ENV_PATH.exists():
            return
        mtime = ENV_PATH.stat().st_mtime
        if mtime == self._env_mtime:
            return
        self._env_mtime = mtime
        current = self.rag.generator
        if isinstance(current, FallbackGenerator):
            return                                         # Groq déjà actif
        gen = self._auto_generator(local=current)
        if gen is not current:
            self.rag.generator = gen
            self._set_generators(gen)
            self.notice = None

    # -- générateur choisi dans les paramètres ---------------------------------------
    def use_generator(self, name: str | None):
        name = name if name in self.model_choices else self.model_choices[0]
        if name not in self.generators:
            base = self.generators[self.model_choices[0]]
            base = getattr(base, "primary", base)
            self.generators[name] = GroqGenerator(model=name.split(":", 1)[1], api_key=base.api_key)
        self.rag.generator = self.generators[name]
        return self.rag.generator

    # -- rendu d'un article (carte dépliable) ----------------------------------------
    @staticmethod
    def article_path(a: dict) -> str:
        return " › ".join(
            f"{lab} {a[k]['numero']}" + (f" — {a[k]['intitule']}" if a[k]["intitule"] else "")
            for k, lab in LEVELS if a.get(k))

    @staticmethod
    def article_subtitle(a: dict) -> str:
        """Intitulé de la subdivision la plus fine (les articles du Code n'ont pas de titre propre)."""
        for k, _ in reversed(LEVELS):
            if a.get(k) and a[k].get("intitule"):
                return a[k]["intitule"]
        return ""

    def article_card(self, n: int, lang: str = "fr") -> str:
        a = self.articles[n]
        badge = "" if a["statut"] == "en_vigueur" else \
            f"<span class='badge'>{html.escape(a['statut'].replace('_', ' '))}</span>"
        body = html.escape(a["texte"]) or "<em>(texte supprimé)</em>"
        notes = "".join(f"<div>Note {x['numero']} : {html.escape(x['texte'])}</div>" for x in a["notes"])
        sub = self.article_subtitle(a)
        return (f"<details class='src'><summary>"
                f"<span class='art-no'>{html.escape(a['intitule'])}</span>{badge}"
                + (f"<span class='art-sub'>{html.escape(sub)}</span>" if sub else "")
                + f"<span class='toggle'><span class='show'>{tr(lang, 'show')}</span>"
                  f"<span class='hide'>{tr(lang, 'hide')}</span></span></summary>"
                f"<div class='art-path'>{html.escape(self.article_path(a))}</div>"
                f"<div class='art-body'>{body}</div>"
                + (f"<div class='art-notes'>{notes}</div>" if notes else "") + "</details>")

    def sources_html(self, cited: list[int], lang: str = "fr") -> str:
        """Cartes des articles CITÉS par la réponse vérifiée (tous présents dans le contexte, G3)."""
        known = [n for n in cited if n in self.articles]
        if not known:
            return ""
        return (f"<div class='sources'><div class='sources-title'>{tr(lang, 'sources')} "
                f"<span class='count'>{len(known)}</span></div>"
                + "".join(self.article_card(n, lang) for n in known) + "</div>")

    def related_html(self, turn: dict, lang: str = "fr", n: int = 3) -> str:
        """Refus G4 (score du reranker trop bas) : les articles les mieux classés, présentés comme
        PISTES DE LECTURE et jamais comme réponse. Uniquement des articles réellement retournés par
        la recherche et présents dans le corpus ; le refus reste un refus."""
        if not turn.get("refused") or turn.get("reason") not in RELATED_REASONS:
            return ""
        seen = []
        for h in turn.get("retrieval") or []:
            a = h.get("article")
            if a in self.articles and a not in seen:
                seen.append(a)
            if len(seen) == n:
                break
        if not seen:
            return ""
        return (f"<div class='sources related'><div class='sources-title'>{tr(lang, 'related')} "
                f"<span class='count'>{len(seen)}</span></div>"
                f"<div class='related-note'>{tr(lang, 'related_note')}</div>"
                + "".join(self.article_card(a, lang) for a in seen) + "</div>")

    # -- ce que la compréhension de la requête a fait ------------------------------
    def query_notes(self, lang: str = "fr") -> list[str]:
        info = getattr(self.rag.retriever, "last_query_info", None) or {}
        out = []
        if info.get("langue") == "ar":
            out.append(tr(lang, "notes_ar"))
        if info.get("corrections"):
            out.append(tr(lang, "notes_fix") + " : "
                       + ", ".join(f"{a} → {b}" for a, b in info["corrections"][:4]))
        if info.get("parties"):
            out.append(f"{len(info['parties'])} {tr(lang, 'notes_multi')}")
        return out

    # -- tour de conversation : données mesurées, puis rendu ----------------------------
    def make_turn(self, question: str, r, cfg, wall_s: float | None) -> dict:
        t = r.timings
        return {
            "q": question, "answer": r.answer.replace(DISCLAIMER, "").strip(), "refused": r.refused,
            "reason": r.refusal_reason, "cited": r.cited_articles, "context": r.context_articles,
            "generator": r.generator, "retriever": cfg.name(), "notes": self.query_notes(),
            "t": {"total": round(wall_s, 3) if wall_s is not None else t.get("total_s"),
                  "retrieval": t.get("retrieval_s"), "generation": t.get("generation_s"),
                  "ttft": t.get("ttft_s"), "cache": bool(t.get("cache")),
                  "stages": {k: v for k, v in (t.get("retrieval_stages") or {}).items()
                             if k.endswith("_s") and isinstance(v, (int, float))},
                  "retries": t.get("retries")},
            "retrieval": [{"article": h["article"], "score": h["score"],
                           "dense": h["stages"].get("dense_rank"), "bm25": h["stages"].get("bm25_rank"),
                           "rerank": h["stages"].get("rerank_rank")} for h in r.retrieval],
            "error": None, "ts": time.time(),
            "fallback": getattr(self.rag.generator, "last_fallback", None),
            "verification": r.verification,
        }

    def error_turn(self, question: str, e: Exception) -> dict:
        """Panne technique : le détail (type, message) part dans le journal du serveur, jamais
        dans le navigateur (chemins locaux, messages d'API). L'utilisateur voit une catégorie."""
        kind = self.explain_error(e)
        print(f"  [erreur:{kind}] {type(e).__name__}: {str(e)[:300]}", flush=True)
        return {"q": question, "answer": "", "refused": False, "reason": None, "cited": [], "context": [],
                "generator": self.rag.generator.name, "retriever": "", "notes": [], "t": {},
                "retrieval": [], "error": kind, "ts": time.time()}

    # -- rendu d'une réponse ----------------------------------------------------------
    @staticmethod
    def card(kind: str, ico: str, title: str, msg: str, extra: str = "") -> str:
        """Carte d'état : refus juridique (« info »), saisie à corriger (« warn ») ou panne (« error »)."""
        return (f"<div class='state-card {kind}'><div class='state-ico'>{icon(ico, 20)}</div>"
                f"<div class='state-txt'><div class='state-title'>{html.escape(title)}</div>"
                f"<div class='state-msg'>{html.escape(msg)}</div>{extra}</div></div>")

    def error_html(self, turn: dict, lang: str = "fr") -> str:
        kind = turn["error"] if turn["error"] in ("network", "busy", "unavailable") else "model"
        ico = {"network": "offline", "busy": "alert", "unavailable": "alert"}.get(kind, "error")
        retry = (f"<span class='act retry' role='button' tabindex='0'>{icon('retry', 15)}"
                 f"<span>{tr(lang, 'retry')}</span></span>")
        return self.card("error", ico, tr(lang, f"{kind}_t"), tr(lang, f"{kind}_m"),
                         f"<div class='state-note'>{tr(lang, 'tech_note')}</div>"
                         f"<div class='actions'>{retry}</div>")

    def refusal_html(self, turn: dict, lang: str = "fr") -> str:
        kind = REFUSAL_UI.get(turn["reason"], "insufficient")
        ico = {"out_of_scope": "compass", "no_source": "book", "vague": "edit"}.get(kind, "search")
        reason = REASONS.get(turn["reason"], turn["reason"] or "")
        detail = (f"<div class='state-note'>{tr(lang, 'reason')} : {html.escape(reason)}.</div>"
                  if kind == "insufficient" and reason else "")
        return self.card("info", ico, tr(lang, f"{kind}_t"), tr(lang, f"{kind}_m"), detail)

    def body_html(self, turn: dict) -> str:
        body = mark_citations(_escape_answer(turn["answer"]))
        cls = "answer-body rtl" if is_arabic(turn["answer"]) else "answer-body"   # langue de la RÉPONSE
        return f"<div class='{cls}'>\n\n{body}\n\n</div>"

    @staticmethod
    def disclaimer_html() -> str:
        return f"<div class='disc'>{icon('shield', 14)}<span>{html.escape(DISCLAIMER)}</span></div>"

    def answer_md(self, turn: dict, lang: str = "fr") -> str:
        """Corps de la réponse (Markdown) + avertissement juridique, une seule fois."""
        if turn.get("error"):
            return self.error_html(turn, lang)
        if turn["refused"]:
            return f"{self.refusal_html(turn, lang)}\n\n{self.disclaimer_html()}"
        return f"{self.body_html(turn)}\n\n{self.disclaimer_html()}"

    def actions_html(self, turn: dict, lang: str, with_sources: bool) -> str:
        """Actions utiles seulement : copier la réponse, consulter les sources."""
        items = [f"<span class='verdict'>{icon('check', 14)}{tr(lang, 'verified')}</span>",
                 f"<span class='act copy' role='button' tabindex='0' data-done='{tr(lang, 'copied')}'>"
                 f"{icon('copy', 15)}<span>{tr(lang, 'copy')}</span></span>"]
        if with_sources:
            items.append(f"<span class='act view-src' role='button' tabindex='0'>{icon('book', 15)}"
                         f"<span>{tr(lang, 'view_sources')} ({len(turn['cited'])})</span></span>")
        return f"<div class='actions'>{''.join(items)}</div>"

    def meta_html(self, turn: dict, lang: str = "fr") -> str:
        """Mesures RÉELLES du backend (paramètre « mesures et détails techniques »)."""
        t = turn.get("t") or {}
        if turn.get("error"):
            return ""
        if t.get("cache"):
            parts = [tr(lang, "cache")]
        else:
            parts = [f"{tr(lang, 'total')} {_s(t.get('total'))}",
                     f"{tr(lang, 'search')} {_s(t.get('retrieval'))}",
                     f"{tr(lang, 'gen')} {_s(t.get('generation'))}"]
            if t.get("ttft") is not None and t.get("retrieval") is not None:
                parts.append(f"{tr(lang, 'first')} {_s(t['retrieval'] + t['ttft'])}")
        parts.append(f"{len(turn['cited'])} {tr(lang, 'articles')}")
        v = turn.get("verification")
        if v and not t.get("cache"):
            n_ok = sum(c["status"] == "verifiee" for c in v["claims"])
            n_out = sum(c["status"] != "verifiee" for c in v["claims"])
            parts.append(f"{tr(lang, 'checked')} {n_ok}/{n_ok + n_out}")
        if turn.get("fallback"):
            parts.append(tr(lang, "fallback"))
        notes = "".join(f"<span class='note'>{html.escape(n)}</span>" for n in turn.get("notes") or [])
        rows = "".join(
            f"<tr><td>{i}</td><td>{h['article']}</td><td>{h['score']:.4f}</td><td>{h['dense'] or '—'}</td>"
            f"<td>{h['bm25'] or '—'}</td><td>{h['rerank'] or '—'}</td></tr>"
            for i, h in enumerate(turn.get("retrieval") or [], 1))
        stages = " · ".join(f"{k.removesuffix('_s')} {_s(v)}" for k, v in (t.get("stages") or {}).items())
        tech = (f"<details class='tech'><summary>{tr(lang, 'tech')}</summary>"
                f"<div>modèle : <code>{html.escape(turn['generator'])}</code> · "
                f"recherche : <code>{html.escape(turn['retriever'])}</code></div>"
                + (f"<div>{tr(lang, 'search')} : {html.escape(stages)}</div>" if stages else "")
                + (f"<div>quota : {t['retries']} nouvel(s) essai(s)</div>" if t.get("retries") else "")
                + self._verification_html(turn.get("verification"))
                + f"<div>articles consultés : {turn['context'] or '—'} · cités : {turn['cited'] or '—'}</div>"
                + ("<table><tr><th>Rang</th><th>Article</th><th>Score</th><th>Dense</th><th>BM25</th>"
                   f"<th>Rerank</th></tr>{rows}</table>" if rows else "") + "</details>")
        return f"<div class='meta'><span>{' · '.join(parts)}</span>{notes}</div>{tech}"

    @staticmethod
    def _verification_html(v: dict | None) -> str:
        """Détail G6 (repliable) : chaque affirmation, son statut et l'article qui la soutient."""
        if not v:
            return ""
        labels = {"verifiee": "✓ vérifiée", "non_justifiee": "✗ retirée (non justifiée)",
                  "contredite": "✗ contredite", "chiffre_non_justifie": "✗ valeur sans source"}
        rows = "".join(
            f"<tr><td>{html.escape(labels.get(c['status'], c['status']))}</td>"
            f"<td>{c['article'] or '—'}</td><td>{c['entail']:.2f}</td>"
            f"<td>{html.escape(c['text'][:160])}"
            + (f" <em>({html.escape(', '.join(c['missing_values']))})</em>" if c["missing_values"] else "")
            + "</td></tr>" for c in v["claims"])
        return ("<div>vérification des affirmations (G6) : "
                f"{html.escape(v['decision'])} · {v['pairs']} paires NLI · {v['seconds']:.2f} s</div>"
                + (f"<table><tr><th>Statut</th><th>Article</th><th>Implication</th><th>Affirmation</th></tr>"
                   f"{rows}</table>" if rows else ""))

    def render_turn(self, turn: dict, settings: dict) -> str:
        """Ordre : contenu, sources juridiques, avertissement, actions (puis mesures si demandées)."""
        lang = settings.get("lang", "fr")
        if turn.get("error"):
            return self.error_html(turn, lang)
        show_src = settings.get("sources", True)
        if turn["refused"]:
            out = self.refusal_html(turn, lang)
            rel = self.related_html(turn, lang) if show_src else ""
            out += ("\n\n" + rel if rel else "") + "\n\n" + self.disclaimer_html()
        else:
            src = self.sources_html(turn["cited"], lang) if show_src else ""
            out = (self.body_html(turn) + ("\n\n" + src if src else "") + "\n\n" + self.disclaimer_html()
                   + "\n\n" + self.actions_html(turn, lang, bool(src)))
        if settings.get("perf"):
            out += "\n\n" + self.meta_html(turn, lang)
        return out

    def messages(self, conv: dict | None, settings: dict) -> list[dict]:
        msgs = []
        for turn in (conv or {}).get("turns", []):
            msgs.append({"role": "user", "content": _escape_answer(turn["q"])})
            msgs.append({"role": "assistant", "content": self.render_turn(turn, settings)})
        return msgs

    # -- appel non diffusé (tests, scripts) ------------------------------------------
    def ask(self, question: str, use_dense: bool = True, use_bm25: bool = True, use_rerank: bool = True):
        """(réponse Markdown, sources HTML, détails HTML) pour une question."""
        question = (question or "").strip()
        if key := self._validate(question, use_dense, use_bm25, "fr"):
            return self.validation_html(key, "fr"), "", ""
        cfg = RetrieverConfig(use_dense=use_dense, use_bm25=use_bm25, use_rerank=use_rerank)
        turn = self.make_turn(question, self.rag.answer(question, retriever_config=cfg), cfg, None)
        return self.answer_md(turn), self.sources_html(turn["cited"]), self.meta_html(turn)

    @staticmethod
    def _validate(question: str, use_dense: bool, use_bm25: bool, lang: str = "fr") -> str | None:
        """Clé du problème de saisie (« empty », « no_retriever », « too_short ») ou None."""
        if not question:
            return "empty"
        if not (use_dense or use_bm25):
            return "no_retriever"
        # Une saisie sans au moins 3 lettres ou chiffres (« a », « ? ») ne peut rien retrouver :
        # on évite 30 à 40 s de génération inutile.
        if sum(ch.isalnum() for ch in question) < 3:
            return "too_short"
        return None

    def validation_html(self, key: str, lang: str) -> str:
        if key == "empty":
            return ""
        return self.card("warn", "edit" if key == "too_short" else "alert",
                         tr(lang, f"{key}_t"), tr(lang, f"{key}_m"))

    # -- conversation diffusée (interface) -------------------------------------------
    @staticmethod
    def _find(store: dict, cid: str | None) -> dict | None:
        return next((c for c in (store or {}).get("items", []) if c["id"] == cid), None)

    @staticmethod
    def conv_choices(store: dict) -> list[tuple[str, str]]:
        return [(c["title"], c["id"]) for c in (store or {}).get("items", [])]

    def chat_stream(self, question: str, store: dict | None, cid: str | None, settings: dict | None):
        """Produit (messages, store, cid) à chaque étape : brouillon diffusé, puis réponse vérifiée.
        Le brouillon n'est JAMAIS enregistré ; seule la réponse finale (ou le refus) l'est."""
        settings = {**DEFAULT_SETTINGS, **(settings or {})}
        lang = settings["lang"]
        store = {"items": [dict(c, turns=list(c["turns"])) for c in (store or {}).get("items", [])]}
        question = (question or "").strip()
        conv = self._find(store, cid)
        if key := self._validate(question, settings["dense"], settings["bm25"], lang):
            # saisie vide : rien ne se passe ; sinon la saisie et sa carte forment un échange à part
            # (non enregistré), jamais fondu dans la bulle de la réponse précédente
            notice = ([] if key == "empty"
                      else [{"role": "user", "content": _escape_answer(question)},
                            {"role": "assistant", "content": self.validation_html(key, lang)}])
            yield self.messages(conv, settings) + notice, store, cid
            return
        if conv is None:
            conv = {"id": uuid.uuid4().hex[:12], "title": question[:60] + ("…" if len(question) > 60 else ""),
                    "turns": [], "ts": time.time()}
            store["items"].insert(0, conv)
            store["items"] = store["items"][:CONV_MAX]
            cid = conv["id"]
        self.refresh_generator()
        self.use_generator(settings.get("model"))
        cfg = RetrieverConfig(use_dense=settings["dense"], use_bm25=settings["bm25"],
                              use_rerank=settings["rerank"])
        past = self.messages(conv, settings)
        user = {"role": "user", "content": _escape_answer(question)}

        def pending(inner: str) -> list[dict]:
            return past + [user, {"role": "assistant", "content": inner}]

        typing = "<span class='typing'><i></i><i></i><i></i></span>"
        yield pending(f"<div class='waiting'>{typing}{tr(lang, 'analysing')}</div>"), store, cid
        t0 = time.perf_counter()
        try:
            final = None
            for ev in self.rag.answer_stream(question, retriever_config=cfg, stream=True):
                if ev["type"] == "retrieval":
                    yield pending(f"<div class='waiting'>{typing}{tr(lang, 'writing')}</div>"), store, cid
                elif ev["type"] == "delta" and ev["text"].strip():
                    draft = _escape_answer(ev["text"].strip())
                    cls = "draft rtl" if is_arabic(draft) else "draft"
                    yield pending(f"<div class='draft-label'>{typing}{tr(lang, 'draft')}</div>"
                                  f"<div class='{cls}'>\n\n{draft}<span class='caret'></span>\n\n</div>"), store, cid
                elif ev["type"] == "final":
                    final = ev["answer"]
            turn = self.make_turn(question, final, cfg, time.perf_counter() - t0)
        except Exception as e:   # noqa: BLE001 — l'utilisateur voit une erreur claire, jamais le brouillon
            turn = self.error_turn(question, e)
        conv["turns"].append(turn)
        conv["ts"] = time.time()
        yield past + [user, {"role": "assistant", "content": self.render_turn(turn, settings)}], store, cid

    @staticmethod
    def explain_error(e: Exception) -> str:
        """Catégorie d'une panne technique (affichée sans aucun détail sensible)."""
        s, name = str(e), type(e).__name__
        if "429" in s or "tentatives" in s:
            return "busy"
        if "non défini" in s or "HTTP 401" in s or "Invalid API Key" in s or "HTTP 403" in s:
            return "unavailable"
        if "Connection" in name or "Timeout" in name or "ConnectError" in name:
            return "network"
        return "model"

    @staticmethod
    def retry_store(store: dict | None, cid: str | None) -> tuple[dict, str]:
        """« Réessayer » : retire le dernier tour s'il est une panne, et renvoie sa question."""
        store = {"items": [dict(c, turns=list(c["turns"])) for c in (store or {}).get("items", [])]}
        conv = App._find(store, cid)
        if conv and conv["turns"] and conv["turns"][-1].get("error"):
            return store, conv["turns"].pop()["q"]
        return store, ""

    # -- fragments HTML de l'interface -------------------------------------------------
    def welcome_html(self, lang: str) -> str:
        return (f"<div class='welcome'><div class='hero-badge'>{icon('book', 14)}"
                f"{tr(lang, 'source_line')}</div><h1>{tr(lang, 'title')}</h1>"
                f"<p>{tr(lang, 'subtitle')}</p></div>")

    @staticmethod
    def source_html(lang: str) -> str:
        return f"<div class='side-source'>{icon('book', 14)}<span>{tr(lang, 'source_line')}</span></div>"

    @staticmethod
    def model_label(name: str) -> str:
        """Nom lisible d'un générateur (le nom technique reste la valeur du choix)."""
        if name.startswith("groq:") or name.startswith("fallback"):
            m = re.search(r"gpt-oss-(\d+b)", name)
            return f"GPT-OSS {m.group(1).upper()} (Groq)" if m else "Groq"
        if name.startswith("gemini"):
            return "Gemini"
        if name.startswith(("local", "gguf")):
            m = re.search(r"Qwen[\w.]*?-(\d+(?:\.\d+)?B)", name)
            return f"Qwen {m.group(1)} (local)" if m else "Modèle local"
        return name

    # -- interface ---------------------------------------------------------------------
    def build(self) -> gr.Blocks:
        theme = gr.themes.Base(
            primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate,
            font=["Inter", "Segoe UI", "system-ui", "-apple-system", "Roboto", "sans-serif"],
            font_mono=["JetBrains Mono", "Consolas", "ui-monospace", "monospace"],
            radius_size=gr.themes.sizes.radius_lg)
        css = (ASSETS / "app.css").read_text(encoding="utf-8")
        # logo en ligne (data URI) : aucun chemin du serveur n'apparaît dans la page
        logo = "data:image/svg+xml;base64," + base64.b64encode((ASSETS / "logo.svg").read_bytes()).decode()
        secret = state_secret()
        choices = [(self.model_label(m), m) for m in self.model_choices]
        with gr.Blocks(title=APP_NAME, css=css, theme=theme, js=PAGE_JS, fill_height=True,
                       analytics_enabled=False) as demo:
            store = gr.BrowserState({"items": []}, storage_key="droit_marocain_ai_conversations",
                                    secret=secret)
            settings = gr.BrowserState(dict(DEFAULT_SETTINGS), storage_key="droit_marocain_ai_settings",
                                       secret=secret)
            cid = gr.State(None)
            pending_q = gr.State("")

            with gr.Row(elem_id="shell", equal_height=False):
                # ---------------- barre latérale ----------------
                with gr.Column(elem_id="sidebar", scale=0, min_width=272):
                    gr.HTML(f"<div class='brand'><img src='{logo}' alt=''>"
                            f"<div class='brand-name'>{APP_NAME}</div></div>")
                    new_btn = gr.Button("＋  " + tr("fr", "new"), elem_id="new-btn", variant="primary")
                    hist_title = gr.HTML(f"<div class='side-title'>{tr('fr', 'history')}</div>")
                    conv_list = gr.Radio(choices=[], value=None, show_label=False, container=False,
                                         elem_id="conv-list", visible=False)
                    hist_empty = gr.HTML(f"<div class='side-empty'>{tr('fr', 'empty_hist')}</div>")
                    del_btn = gr.Button(tr("fr", "delete"), elem_id="del-btn",
                                        variant="secondary", size="sm", visible=False)
                    gr.HTML("<div class='side-spacer'></div>", elem_id="side-spacer")
                    set_btn = gr.Button(tr("fr", "settings"), elem_id="set-btn", variant="secondary", size="sm")
                    source = gr.HTML(self.source_html("fr"))

                # ---------------- zone principale ----------------
                with gr.Column(elem_id="main", scale=1):
                    with gr.Row(elem_id="topbar"):
                        menu_btn = gr.Button("☰", elem_id="menu-btn", size="sm", scale=0, min_width=44)
                        gr.HTML(f"<div class='topbar-title'><img src='{logo}' alt=''>{APP_NAME}</div>")
                    welcome = gr.HTML(self.welcome_html("fr"), elem_id="welcome")
                    chat = gr.Chatbot(type="messages", elem_id="chat", show_label=False, visible=False,
                                      sanitize_html=False, render_markdown=True, show_copy_button=False,
                                      bubble_full_width=False, scale=1, min_height=300,
                                      autoscroll=True, show_share_button=False)
                    with gr.Column(elem_id="dock"):
                        with gr.Row(elem_id="composer", equal_height=True):
                            q = gr.Textbox(show_label=False, placeholder=tr("fr", "placeholder"), lines=1,
                                           max_lines=1, autofocus=True, container=False, scale=1,
                                           elem_id="q", max_length=2000)
                            send = gr.Button("", elem_id="send-btn", variant="primary", scale=0, min_width=44)
                        with gr.Row(elem_id="suggestions") as sugg_box:
                            sugg_btns = [gr.Button(s, elem_classes=["sugg"], size="sm") for s in SUGGESTIONS]
                        foot = gr.HTML(f"<div class='foot'>{tr('fr', 'foot')}</div>")
                    retry_btn = gr.Button("retry", elem_id="retry-btn")      # déclenché par la carte d'erreur

            # ---------------- fenêtre des paramètres ----------------
            with gr.Column(visible=False, elem_id="settings-modal") as modal:
                with gr.Column(elem_id="settings-panel"):
                    set_title = gr.HTML(f"<div class='modal-title'>{tr('fr', 'set_title')}</div>")
                    s_model = gr.Dropdown(choices, value=self.model_choices[0],
                                          label=tr("fr", "set_model"), info=tr("fr", "set_model_info"),
                                          interactive=len(self.model_choices) > 1)
                    s_sources = gr.Checkbox(True, label=tr("fr", "set_sources"))
                    s_lang = gr.Radio([("Français", "fr"), ("English", "en")], value="fr",
                                      label=tr("fr", "set_lang"))
                    with gr.Accordion(tr("fr", "set_adv"), open=False) as adv:
                        s_perf = gr.Checkbox(False, label=tr("fr", "set_perf"))
                        s_dense = gr.Checkbox(True, label=tr("fr", "set_dense"))
                        s_bm25 = gr.Checkbox(True, label=tr("fr", "set_bm25"))
                        s_rerank = gr.Checkbox(True, label=tr("fr", "set_rerank"))
                    close_btn = gr.Button(tr("fr", "close"), variant="primary", elem_id="close-btn")

            # ---------------- logique ----------------
            def view(store_v, cid_v, settings_v):
                """Tout ce qui dépend de la conversation courante et des paramètres."""
                st = {**DEFAULT_SETTINGS, **(settings_v or {})}
                conv = self._find(store_v, cid_v)
                has = bool(conv and conv["turns"])
                ch = self.conv_choices(store_v)
                return (gr.update(value=self.messages(conv, st), visible=has),
                        gr.update(value=self.welcome_html(st["lang"]), visible=not has),
                        gr.update(visible=not has),
                        gr.update(choices=ch, value=cid_v if conv else None, visible=bool(ch)),
                        gr.update(visible=not ch),
                        gr.update(visible=conv is not None))

            view_out = [chat, welcome, sugg_box, conv_list, hist_empty, del_btn]

            def relabel(settings_v):
                st = {**DEFAULT_SETTINGS, **(settings_v or {})}
                L = st["lang"]
                return (gr.update(value="＋  " + tr(L, "new")), f"<div class='side-title'>{tr(L, 'history')}</div>",
                        f"<div class='side-empty'>{tr(L, 'empty_hist')}</div>",
                        gr.update(value=tr(L, "delete")), self.source_html(L),
                        gr.update(value=tr(L, "settings")), gr.update(placeholder=tr(L, "placeholder")),
                        f"<div class='foot'>{tr(L, 'foot')}</div>",
                        f"<div class='modal-title'>{tr(L, 'set_title')}</div>",
                        gr.update(value=st["model"] if st["model"] in self.model_choices else self.model_choices[0],
                                  label=tr(L, "set_model"), info=tr(L, "set_model_info")),
                        gr.update(value=st["sources"], label=tr(L, "set_sources")),
                        gr.update(value=st["perf"], label=tr(L, "set_perf")),
                        gr.update(value=L, label=tr(L, "set_lang")), gr.update(label=tr(L, "set_adv")),
                        gr.update(value=st["dense"], label=tr(L, "set_dense")),
                        gr.update(value=st["bm25"], label=tr(L, "set_bm25")),
                        gr.update(value=st["rerank"], label=tr(L, "set_rerank")),
                        gr.update(value=tr(L, "close")))

            relabel_out = [new_btn, hist_title, hist_empty, del_btn, source, set_btn, q,
                           foot, set_title, s_model, s_sources, s_perf, s_lang, adv,
                           s_dense, s_bm25, s_rerank, close_btn]

            demo.load(relabel, [settings], relabel_out, show_progress="hidden") \
                .then(view, [store, cid, settings], view_out, show_progress="hidden")

            def lock(text):
                """Vide et verrouille la saisie pendant la génération."""
                return gr.update(value="", interactive=False), gr.update(interactive=False), text

            def run(text, store_v, cid_v, settings_v):
                listed = False
                for msgs, store_new, cid_new in self.chat_stream(text, store_v, cid_v, settings_v):
                    has = bool(msgs)
                    side = (gr.update(), gr.update(), gr.update())
                    if not listed and cid_new:      # la conversation apparaît dès l'envoi
                        side, listed = view(store_new, cid_new, settings_v)[3:], True
                    yield (gr.update(value=msgs, visible=has), gr.update(visible=not has),
                           gr.update(visible=not has), store_new, cid_new) + tuple(side)

            def unlock(store_v, cid_v, settings_v):
                return (gr.update(interactive=True), gr.update(interactive=True)) + view(store_v, cid_v, settings_v)[3:]

            run_out = [chat, welcome, sugg_box, store, cid, conv_list, hist_empty, del_btn]
            unlock_out = [q, send, conv_list, hist_empty, del_btn]

            def chain(ev):
                ev.then(run, [pending_q, store, cid, settings], run_out, show_progress="hidden") \
                  .then(unlock, [store, cid, settings], unlock_out, show_progress="hidden")

            for trigger in (q.submit, send.click):
                chain(trigger(lock, [q], [q, send, pending_q], queue=False))
            for b, text in zip(sugg_btns, SUGGESTIONS):
                chain(b.click(lambda t=text: (gr.update(value="", interactive=False),
                                              gr.update(interactive=False), t),
                              None, [q, send, pending_q], queue=False))
            # « Réessayer » (carte d'erreur) : la panne est retirée de l'historique, la question rejouée
            chain(retry_btn.click(self.retry_store, [store, cid], [store, pending_q], queue=False))

            # conversations
            new_btn.click(lambda s, st: (None,) + view(s, None, st), [store, settings], [cid] + view_out,
                          show_progress="hidden")
            conv_list.input(lambda c, s, st: (c,) + view(s, c, st), [conv_list, store, settings],
                            [cid] + view_out, show_progress="hidden")

            def delete(store_v, cid_v, settings_v):
                new_store = {"items": [c for c in (store_v or {}).get("items", []) if c["id"] != cid_v]}
                return (new_store, None) + view(new_store, None, settings_v)
            del_btn.click(delete, [store, cid, settings], [store, cid] + view_out, show_progress="hidden")

            # paramètres
            set_btn.click(lambda: gr.update(visible=True), None, modal)
            close_btn.click(lambda: gr.update(visible=False), None, modal)

            def save(model, sources_v, perf, lang, dense, bm25, rerank, store_v, cid_v):
                st = {"model": model, "sources": sources_v, "perf": perf, "lang": lang,
                      "dense": dense, "bm25": bm25, "rerank": rerank}
                return (st,) + view(store_v, cid_v, st)
            s_inputs = [s_model, s_sources, s_perf, s_lang, s_dense, s_bm25, s_rerank, store, cid]
            for comp in (s_model, s_sources, s_perf, s_dense, s_bm25, s_rerank):
                comp.input(save, s_inputs, [settings] + view_out, show_progress="hidden")
            s_lang.input(save, s_inputs, [settings] + view_out, show_progress="hidden") \
                .then(relabel, [settings], relabel_out, show_progress="hidden")
        return demo


# Palette claire imposée (charte pensée pour un fond clair). Tout le comportement côté
# navigateur passe par la délégation d'événements ci-dessous (aucun appel réseau) :
# menu mobile, actions rendues dans les messages (copier, sources, réessayer).
PAGE_JS = """
() => {
  for (const el of [document.documentElement, document.body, document.querySelector('gradio-app')])
    el && el.classList.remove('dark');
  const label = () => {                                   // boutons à icône seule : nom accessible
    document.querySelector('#send-btn')?.setAttribute('aria-label', 'Envoyer la question');
    document.querySelector('#menu-btn')?.setAttribute('aria-label', 'Ouvrir le menu');
  };
  label(); setTimeout(label, 1500);
  // Pannes réseau / serveur : Gradio affiche des notifications brutes en anglais (« Connection
  // errored out. ») et des pastilles « Erreur » sur les composants. On les masque (CSS) et on
  // affiche à la place un bandeau clair, en français, avec une action utile.
  const banner = (net) => {
    let b = document.querySelector('#net-banner');
    if (!b) {
      b = document.createElement('div'); b.id = 'net-banner'; b.setAttribute('role', 'alert');
      document.body.appendChild(b);
    }
    b.innerHTML = `<div class="nb-ico">!</div><div class="nb-txt"><div class="nb-title">${
      net ? 'Connexion impossible' : 'Une erreur est survenue'}</div><div class="nb-msg">${
      net ? 'Nous ne pouvons pas contacter le service actuellement. Veuillez réessayer dans quelques instants.'
          : "L'application a rencontré un problème technique. Rechargez la page pour continuer."
      }</div></div><button type="button" class="nb-btn">Recharger la page</button>`
      + '<button type="button" class="nb-close" aria-label="Fermer">×</button>';
    b.querySelector('.nb-btn').onclick = () => location.reload();
    b.querySelector('.nb-close').onclick = () => b.remove();
  };
  new MutationObserver((muts) => {
    for (const m of muts) for (const n of m.addedNodes) {
      if (!(n instanceof HTMLElement)) continue;
      const t = n.matches?.('.toast-body.error') ? n : n.querySelector?.('.toast-body.error');
      if (t) { banner(/connection|network|fetch/i.test(t.innerText)); document.body.classList.remove('busy'); }
    }
  }).observe(document.body, {childList: true, subtree: true});
  const shell = () => document.querySelector('#shell');
  const msgOf = (el) => el.closest('.message-row') || el.closest('.message') || document;
  const copyText = async (txt) => {
    try { await navigator.clipboard.writeText(txt); return true; } catch (e) {
      const ta = document.createElement('textarea'); ta.value = txt;
      ta.style.position = 'fixed'; ta.style.opacity = '0'; document.body.appendChild(ta); ta.select();
      let ok = false; try { ok = document.execCommand('copy'); } catch (e2) {}
      ta.remove(); return ok;
    }
  };
  const act = async (a, e) => {
    e.preventDefault(); e.stopPropagation();
    const m = msgOf(a);
    if (a.classList.contains('copy')) {
      const body = m.querySelector('.answer-body');
      if (!body) return;
      const lab = a.querySelector('span'); const old = lab.textContent;
      if (await copyText(body.innerText.trim())) {
        a.classList.add('done'); lab.textContent = a.dataset.done || 'OK';
        setTimeout(() => { a.classList.remove('done'); lab.textContent = old; }, 1600);
      }
    } else if (a.classList.contains('view-src')) {
      const box = m.querySelector('.sources');
      if (!box) return;
      const cards = [...box.querySelectorAll('details.src')];
      const open = !cards.every((d) => d.open);
      cards.forEach((d) => { d.open = open; });
      box.scrollIntoView({behavior: 'smooth', block: 'nearest'});
    } else if (a.classList.contains('retry')) {
      document.querySelector('#retry-btn')?.click();
    }
  };
  document.addEventListener('click', (e) => {
    const a = e.target.closest('.act');
    if (a) { act(a, e); return; }
    const s = shell();
    if (e.target.closest('#menu-btn')) { s?.classList.toggle('sb-open'); return; }
    // la barre latérale mobile se referme : clic à côté, ou choix d'une action
    if (s?.classList.contains('sb-open') && (!e.target.closest('#sidebar')
        || e.target.closest('#new-btn, #set-btn, #conv-list label'))) s.classList.remove('sb-open');
  }, true);
  document.addEventListener('keydown', (e) => {
    const a = e.target.closest?.('.act');
    if (a && (e.key === 'Enter' || e.key === ' ')) act(a, e);
    if (e.key === 'Escape') shell()?.classList.remove('sb-open');
  });
}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="auto", choices=["auto", "groq", "gemini", "qwen", "gguf"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--index", default="index")
    ap.add_argument("--rerank-model", default=None,
                    help="chemin d'un reranker fine-tuné (ex. models/bge-reranker-v2-m3-ft)")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--share", action="store_true", help="lien public Gradio (Colab)")
    # Déploiement : adresse et port lus aussi dans l'environnement (HOST / PORT, conventions des
    # hébergeurs ; GRADIO_SERVER_NAME / GRADIO_SERVER_PORT sont aussi reconnus).
    ap.add_argument("--host", default=os.environ.get("HOST") or os.environ.get("GRADIO_SERVER_NAME") or "127.0.0.1",
                    help="adresse d'écoute (0.0.0.0 dans un conteneur ou derrière un reverse proxy)")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860))
    ap.add_argument("--min-score", type=float, default=MIN_SCORE,
                    help="barrière G4 sur le score du reranker (0 = désactivée)")
    ap.add_argument("--no-verify", action="store_true",
                    help="désactive G6 (vérification des affirmations) : comportement antérieur")
    ap.add_argument("--local-model", default=LOCAL_FALLBACK_MODEL,
                    help="modèle local utilisé sans clé Groq valide, ou en repli")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="budget de sortie du LLM (coupe les réponses parties en boucle)")
    a = ap.parse_args(argv)
    if a.rerank_model:
        os.environ["RAG_RERANK_MODEL"] = a.rerank_model
    app = App(a.generator, a.model, a.index, a.k, a.min_score, max_tokens=a.max_tokens,
              verify=not a.no_verify, local_model=a.local_model)
    if app.notice:                                # information d'exploitation : journal, pas l'interface
        print(f"  [info] {app.notice}", flush=True)
    app.rag.retriever.retrieve("préchauffage")   # charge bge-m3 + reranker avant la 1re question
    # Accès protégé (optionnel) : APP_AUTH="utilisateur:motdepasse[,autre:motdepasse]"
    auth = [tuple(x.split(":", 1)) for x in os.environ.get("APP_AUTH", "").split(",") if ":" in x] or None
    app.build().queue(default_concurrency_limit=1).launch(
        share=a.share, server_name="0.0.0.0" if a.share else a.host, server_port=a.port,
        show_api=False, show_error=False, auth=auth, favicon_path=str(ASSETS / "logo.svg"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
