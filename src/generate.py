"""
Génération ancrée : question -> HybridRetriever -> contexte d'articles -> LLM -> réponse
citée, avec garde-fous déterministes.

Générateur pluggable
--------------------
Une interface (`Generator.generate(messages, ...) -> str`), trois implémentations :
  * GroqGenerator    (défaut si GROQ_API_KEY est défini)  — API OpenAI-compatible
  * GeminiGenerator  (si GEMINI_API_KEY est défini)        — API REST generateContent
  * QwenLocalGenerator (repli local)  — Qwen2.5-7B-Instruct quantifié 4 bits (NF4,
    bitsandbytes), décodage glouton ; ~5,5 Go de VRAM, tient sur une T4.
`make_generator("auto")` choisit Groq, puis Gemini, puis Qwen local.

Garanties « jamais hors contexte »
----------------------------------
Le prompt système impose de répondre uniquement depuis les articles fournis, de citer
« (article N) » et de refuser avec une phrase fixe sinon. Comme un LLM peut désobéir,
la sortie est ensuite CONTRÔLÉE par le code (et non par le modèle) :
  G1. refus explicite du modèle (phrase de refus)            -> refus
  G2. réponse sans aucune citation d'article                  -> refus (« non sourcée »)
  G3. citation d'un article absent du contexte récupéré       -> refus (« citation hors contexte »)
  G4. (optionnel) score du 1er document après reranking < seuil -> refus sans appel au LLM
  G5. réponse sans contenu (< 2 mots hors citations/intitulés)  -> refus (« réponse vide »)
Formes de citation acceptées : « (article N) » toujours ; « selon l'article N » et « (N) »
seulement si N est dans le contexte (voir `extract_citations`).
La réponse brute du modèle est toujours conservée (`raw_answer`) pour l'analyse.
Le rappel « ceci n'est pas un conseil juridique » est demandé au modèle ET ajouté par
le code s'il manque, pour qu'il soit présent dans 100 % des réponses.

Usage :
    python src/generate.py "Quelle est la durée du congé de maternité ?" [--generator qwen]
"""
from __future__ import annotations

import abc
import argparse
import json
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SEED = 42


def load_dotenv(path: Path = Path(__file__).resolve().parents[1] / ".env") -> list[str]:
    """Charge les lignes CLE=valeur d'un fichier .env à la racine du projet, sans écraser
    une variable déjà définie. Renvoie les NOMS chargés (jamais les valeurs)."""
    loaded = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
                loaded.append(k)
    return loaded


load_dotenv()

from query_understanding import is_arabic  # noqa: E402
from text_utils import article_refs as _article_refs  # noqa: E402

REFUSAL = ("Je ne trouve pas la réponse à cette question dans les articles du Code du "
           "travail marocain qui m'ont été fournis.")
# Précisions ajoutées au refus selon le cas (la phrase REFUSAL reste en tête : les outils
# d'évaluation et l'interface la reconnaissent).
SCOPE_NOTES = {
    "hors_domaine": "Cette question ne relève pas du Code du travail marocain (loi 65-99), "
                    "seul texte de mon corpus.",
    "hors_corpus": "Mon corpus contient uniquement le texte du Code du travail (loi 65-99) : il ne "
                   "comprend ni jurisprudence ni doctrine. Les articles du Code proches de votre "
                   "question sont indiqués ci-dessous.",
    "precision_requise": "Votre question est trop générale pour être reliée à un article précis. "
                         "Précisez ce que vous cherchez (une durée, un droit, une procédure…) ; "
                         "les articles proches sont indiqués ci-dessous.",
    "score_retrieval": "La question relève du droit du travail, mais aucun article du Code ne "
                       "la traite directement.",
}
PARTIAL_NOTE = ("_Une partie de la réponse générée a été retirée : elle n'était pas justifiée "
                "par le texte des articles fournis._")
DISCLAIMER = ("Cette réponse est fournie à titre informatif à partir du Code du travail "
              "(version consolidée du 26 octobre 2011) et ne constitue pas un conseil "
              "juridique.")

SYSTEM_PROMPT = f"""Tu es un assistant d'information juridique spécialisé dans le Code du travail marocain (loi n° 65-99).

RÈGLES STRICTES :
1. Tu réponds UNIQUEMENT à partir des articles fournis dans le CONTEXTE. N'utilise aucune connaissance extérieure, même si tu crois connaître la réponse.
2. Chaque affirmation doit être suivie de sa source sous la forme « (article N) », où N est le numéro d'un article du CONTEXTE. Ne cite jamais un article qui n'est pas dans le CONTEXTE.
   Format attendu : « <affirmation tirée du CONTEXTE> (article <numéro>). »
3. Si le CONTEXTE ne permet pas de répondre, ou si la question ne relève pas du droit du travail marocain, réponds exactement et uniquement : « {REFUSAL} »
4. Si le CONTEXTE ne répond qu'en partie, réponds à cette partie et indique clairement ce qui n'est pas couvert.
5. Reprends fidèlement les chiffres, durées et conditions du texte, sans les arrondir ni les extrapoler. N'invente pas de calcul que le texte ne prévoit pas.
6. Réponds en français, de façon concise (quelques phrases ou une courte liste).
7. Termine par la phrase : « {DISCLAIMER} »"""


# --- Interface des générateurs ----------------------------------------------------
class Generator(abc.ABC):
    name: str = "abstract"
    # Instrumentation de la dernière génération (lue par benchmark.py) : jetons consommés
    # ({"prompt_tokens", "completion_tokens", "reasoning_tokens"} selon le fournisseur) et
    # nombre de nouveaux essais (429/5xx), dont les attentes gonflent la latence mesurée.
    last_usage: dict | None = None
    last_retries: int = 0

    @abc.abstractmethod
    def generate(self, messages: list[dict], *, temperature: float = 0.0,
                 max_tokens: int = 700, seed: int = SEED) -> str:
        """messages : [{"role": "system"|"user", "content": str}] -> texte généré."""

    def stream(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 700,
               seed: int = SEED):
        """Génère par morceaux (itérateur de fragments de texte). Par défaut : un seul morceau.
        Le texte complet est identique à celui de generate() (mêmes paramètres, même décodage)."""
        yield self.generate(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)

    def info(self) -> dict:
        return {"name": self.name}


def _raise_api_error(provider: str, r) -> None:
    """Erreur HTTP lisible : inclut la réponse de l'API (ex. « model decommissioned »),
    au lieu d'un simple « 404 Not Found »."""
    if r.status_code < 400:
        return
    hint = ""
    if r.status_code in (400, 404):
        hint = (f" — le modèle est peut-être retiré : lister les modèles disponibles et passer "
                f"--model (ou la variable {provider.upper()}_MODEL)")
    raise RuntimeError(f"{provider} HTTP {r.status_code}{hint}. Réponse : {r.text[:500]}")


class GroqGenerator(Generator):
    URL = "https://api.groq.com/openai/v1/chat/completions"

    # Les fournisseurs retirent régulièrement leurs modèles : le défaut est surchargeable par
    # variable d'environnement (GROQ_MODEL) ou par argument.
    # llama-3.3-70b-versatile a été retiré par Groq (HTTP 404 constaté le 29/11/2026) ;
    # modèles listés via GET /openai/v1/models à cette date.
    DEFAULT_MODEL = "openai/gpt-oss-120b"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout: int = 60, max_retries: int = 8):
        model = model or os.environ.get("GROQ_MODEL") or self.DEFAULT_MODEL
        self.model, self.timeout, self.max_retries = model, timeout, max_retries
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY non défini")
        self.name = f"groq:{model}"

    def request_body(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> dict:
        """Corps de requête. Les modèles « à raisonnement » (gpt-oss, qwen3) décomptent leurs
        jetons de réflexion du budget de sortie : avec max_tokens=700 la réponse finale
        risquait d'être tronquée, voire vide (-> faux refus « non sourcée »). On réduit donc
        l'effort de raisonnement et on élargit le budget ; la réflexion n'est jamais renvoyée
        dans `content`."""
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "seed": seed}
        m = self.model.lower()
        if "gpt-oss" in m:
            body.update(reasoning_effort="low", max_tokens=max(max_tokens, 3000))
        elif "qwen3" in m:
            body.update(reasoning_format="hidden", max_tokens=max(max_tokens, 3000))
        return body

    def generate(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> str:
        import requests
        body = self.request_body(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.last_usage, self.last_retries = None, 0
        for attempt in range(self.max_retries):
            self.last_retries = attempt
            r = requests.post(self.URL, json=body, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.api_key}"})
            if r.status_code == 429 or r.status_code >= 500:       # quota / indisponibilité
                # quota gratuit (jetons/minute) : on attend le délai indiqué, borné à 60 s
                wait = min(60.0, float(r.headers.get("retry-after", 2 ** (attempt + 1))))
                print(f"  [{type(self).__name__}] HTTP {r.status_code}, nouvel essai dans {wait:.0f} s", flush=True)
                time.sleep(wait)
                continue
            _raise_api_error("Groq", r)
            js = r.json()
            u = js.get("usage") or {}
            self.last_usage = {"prompt_tokens": u.get("prompt_tokens"),
                               "completion_tokens": u.get("completion_tokens"),
                               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                               "server_total_s": u.get("total_time"), "queue_s": u.get("queue_time")}
            return strip_reasoning(js["choices"][0]["message"].get("content") or "")
        _raise_api_error("Groq", r)
        raise RuntimeError(f"Groq : échec après {self.max_retries} tentatives ({r.status_code})")

    def stream(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED):
        """Server-Sent Events (API compatible OpenAI). Seul `delta.content` est renvoyé : la
        réflexion des modèles gpt-oss arrive dans un champ séparé et n'est jamais affichée."""
        import requests
        body = self.request_body(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
        body.update(stream=True, stream_options={"include_usage": True})
        self.last_usage, self.last_retries = None, 0
        for attempt in range(self.max_retries):
            self.last_retries = attempt
            r = requests.post(self.URL, json=body, timeout=self.timeout, stream=True,
                              headers={"Authorization": f"Bearer {self.api_key}"})
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(60.0, float(r.headers.get("retry-after", 2 ** (attempt + 1))))
                print(f"  [{type(self).__name__}] HTTP {r.status_code}, nouvel essai dans {wait:.0f} s", flush=True)
                r.close()
                time.sleep(wait)
                continue
            _raise_api_error("Groq", r)
            with r:
                for kind, val in parse_sse(r.iter_lines()):
                    if kind == "usage":
                        self.last_usage = val
                    else:
                        yield val
            return
        _raise_api_error("Groq", r)
        raise RuntimeError(f"Groq : échec après {self.max_retries} tentatives ({r.status_code})")

    def info(self):
        return {"name": self.name, "provider": "groq", "model": self.model}


def parse_sse(lines):
    """Flux Server-Sent Events d'une API compatible OpenAI -> ("text", fragment) | ("usage", dict).

    Les lignes sont des OCTETS décodés ici en UTF-8. Ne pas utiliser
    iter_lines(decode_unicode=True) : sans « charset » dans l'en-tête text/event-stream,
    requests décode en Latin-1, ce qui corrompt les accents et l'espace insécable fine
    (U+202F) que gpt-oss place dans « (article 184) » — la citation n'était alors plus
    reconnue et la réponse refusée (G2). Constaté au benchmark du 09/12/2026 : 22,5 % de
    refus à tort en streaming contre 5 % sans."""
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        js = json.loads(data)
        u = js.get("usage") or (js.get("x_groq") or {}).get("usage")
        if u:
            yield "usage", {"prompt_tokens": u.get("prompt_tokens"),
                            "completion_tokens": u.get("completion_tokens"),
                            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                            "server_total_s": u.get("total_time"), "queue_s": u.get("queue_time")}
        for ch in js.get("choices") or []:
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                yield "text", piece


class GeminiGenerator(Generator):
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    DEFAULT_MODEL = "gemini-3.8-flash"   # 2.5-flash retiré pour les nouveaux comptes (01/12/2026)

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout: int = 60, max_retries: int = 8):
        model = model or os.environ.get("GEMINI_MODEL") or self.DEFAULT_MODEL
        self.model, self.timeout, self.max_retries = model, timeout, max_retries
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY non défini")
        self.name = f"gemini:{model}"

    def generate(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> str:
        import requests
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "user" if m["role"] == "user" else "model",
                     "parts": [{"text": m["content"]}]} for m in messages if m["role"] != "system"]
        config = {"temperature": temperature, "maxOutputTokens": max_tokens, "seed": seed}
        if "flash" in self.model and "2.5" in self.model:
            # Gemini 2.5 Flash « réfléchit » par défaut et ces jetons sont pris sur
            # maxOutputTokens : on désactive la réflexion (budget 0, autorisé pour Flash).
            config["thinkingConfig"] = {"thinkingBudget": 0}
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": config}
        self.last_usage, self.last_retries = None, 0
        for attempt in range(self.max_retries):
            self.last_retries = attempt
            r = requests.post(self.URL.format(model=self.model), json=body, timeout=self.timeout,
                              headers={"x-goog-api-key": self.api_key})
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** (attempt + 1)))
                continue
            _raise_api_error("Gemini", r)
            js = r.json()
            u = js.get("usageMetadata") or {}
            self.last_usage = {"prompt_tokens": u.get("promptTokenCount"),
                               "completion_tokens": u.get("candidatesTokenCount"),
                               "reasoning_tokens": u.get("thoughtsTokenCount")}
            cand = js.get("candidates") or [{}]
            parts = cand[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        _raise_api_error("Gemini", r)
        raise RuntimeError(f"Gemini : échec après {self.max_retries} tentatives ({r.status_code})")

    def info(self):
        return {"name": self.name, "provider": "gemini", "model": self.model}


def _release_gpu_cache() -> None:
    """Rend au pilote la mémoire que PyTorch garde en réserve après une génération (cache KV) :
    sans cela, le reranker qui suit déborde en mémoire système sur un GPU de 4 Go
    (mesuré : reranker P95 29 s -> 2,4 s ; voir docs/CHOIX_TECHNIQUES.md § 10)."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class QwenLocalGenerator(Generator):
    """Repli local : Qwen2.5-Instruct en 4 bits NF4, décodage glouton (déterministe)."""

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", revision: str | None = None,
                 load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name, self.revision = model, revision
        self.name = f"local:{model}" + (":4bit" if load_in_4bit else "")
        kw: dict = {"device_map": "auto", "revision": revision}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            kw["torch_dtype"] = torch.float16
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        self.model.eval()

    def generate(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> str:
        import torch
        torch.manual_seed(seed)
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        gen_kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0,
                  "pad_token_id": self.tok.eos_token_id}
        if temperature > 0:
            gen_kw["temperature"] = temperature
        else:  # neutralise les paramètres d'échantillonnage du generation_config du modèle
            gen_kw.update(temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kw)
        n_in = inputs["input_ids"].shape[1]
        self.last_usage = {"prompt_tokens": int(n_in), "completion_tokens": int(out.shape[1] - n_in),
                           "reasoning_tokens": 0}
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        _release_gpu_cache()
        return text

    def stream(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED):
        """Même décodage que generate(), texte rendu au fil de l'eau (TextIteratorStreamer)."""
        import threading
        import torch
        from transformers import TextIteratorStreamer
        torch.manual_seed(seed)
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        gen_kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0,
                  "pad_token_id": self.tok.eos_token_id, "streamer": streamer}
        if temperature > 0:
            gen_kw["temperature"] = temperature
        else:
            gen_kw.update(temperature=None, top_p=None, top_k=None)
        result: dict = {}

        def work():
            with torch.no_grad():
                result["out"] = self.model.generate(**inputs, **gen_kw)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        for piece in streamer:
            if piece:
                yield piece
        th.join()
        n_in = inputs["input_ids"].shape[1]
        self.last_usage = {"prompt_tokens": int(n_in),
                           "completion_tokens": int(result["out"].shape[1] - n_in), "reasoning_tokens": 0}
        _release_gpu_cache()

    def info(self):
        return {"name": self.name, "provider": "transformers", "model": self.model_name,
                "revision": self.revision, "decoding": "greedy"}


class LlamaCppGenerator(Generator):
    """Qwen2.5-Instruct au format GGUF (llama.cpp), décodage glouton.

    Pourquoi : la quantification 4 bits de bitsandbytes est lente en inférence — mesuré
    10-11 jetons/s sur T4 (Qwen 3B et 7B) ; sur une GTX 1650 Ti (4 Go), 1er jeton après
    9,5-12,8 s et 2,6-8 jetons/s (Qwen 1.5B). llama.cpp exécute des noyaux 4 bits (Q4_K_M)
    dédiés, bien plus rapides pour la lecture du contexte comme pour la génération.
    Les poids sont les GGUF officiels de Qwen (dépôt Qwen/Qwen2.5-*-Instruct-GGUF)."""

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct-GGUF", quant: str = "q4_k_m",
                 revision: str | None = None, n_ctx: int = 4096, n_gpu_layers: int = -1):
        from huggingface_hub import snapshot_download
        from llama_cpp import Llama
        if not model.endswith("-GGUF"):
            model = model + "-GGUF"
        d = snapshot_download(model, revision=revision, allow_patterns=[f"*{quant}*.gguf"])
        files = sorted(Path(d).glob(f"*{quant}*.gguf"))
        if not files:
            raise RuntimeError(f"aucun fichier *{quant}*.gguf dans {model}")
        # Fichier découpé (…-00001-of-0000N.gguf) : llama.cpp charge la suite depuis le 1er.
        self.model_name, self.quant, self.revision = model, quant, revision
        self.name = f"gguf:{model}:{quant}"
        self.llm = Llama(model_path=str(files[0]), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers,
                         seed=SEED, verbose=False)

    def _kw(self, temperature, max_tokens, seed):
        return {"temperature": temperature, "max_tokens": max_tokens, "seed": seed,
                "top_k": 1 if temperature == 0 else 40}

    def generate(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> str:
        out = self.llm.create_chat_completion(messages=messages, **self._kw(temperature, max_tokens, seed))
        u = out.get("usage") or {}
        self.last_usage = {"prompt_tokens": u.get("prompt_tokens"),
                           "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": 0}
        return out["choices"][0]["message"].get("content") or ""

    def stream(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED):
        parts = []
        for chunk in self.llm.create_chat_completion(messages=messages, stream=True,
                                                     **self._kw(temperature, max_tokens, seed)):
            piece = chunk["choices"][0].get("delta", {}).get("content")
            if piece:
                parts.append(piece)
                yield piece
        text = "".join(parts)
        self.last_usage = {"prompt_tokens": None,   # non exposé en streaming par llama-cpp-python
                           "completion_tokens": len(self.llm.tokenize(text.encode("utf-8"), add_bos=False)),
                           "reasoning_tokens": 0}

    def info(self):
        return {"name": self.name, "provider": "llama.cpp", "model": self.model_name,
                "quant": self.quant, "revision": self.revision, "decoding": "greedy"}


# --- Disponibilité de Groq et repli ----------------------------------------------
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def read_env_value(name: str, path: Path = ENV_PATH) -> str | None:
    """Valeur ACTUELLE d'une variable dans .env (relu à chaque appel : une clé ajoutée après
    le lancement est prise en compte). Jamais affichée ni journalisée."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == name:
            return v.strip().strip('"').strip("'") or None
    return None


def groq_key_status(api_key: str | None, timeout: float = 8.0) -> tuple[str, str]:
    """État d'une clé Groq, SANS jamais renvoyer ni afficher la clé :
    ("ok" | "absente" | "format" | "refusee" | "injoignable", message lisible).
    Vérification par GET /models (gratuit, ne consomme aucun jeton)."""
    if not api_key:
        return "absente", "clé GROQ_API_KEY absente de .env"
    if not api_key.startswith("gsk_"):
        return "format", "clé GROQ_API_KEY invalide (une clé Groq commence par « gsk_ »)"
    try:
        import requests
        r = requests.get("https://api.groq.com/openai/v1/models", timeout=timeout,
                         headers={"Authorization": f"Bearer {api_key}"})
    except Exception as e:                                  # noqa: BLE001 — réseau, DNS, proxy
        return "injoignable", f"Groq injoignable ({type(e).__name__})"
    if r.status_code in (401, 403):
        return "refusee", f"clé GROQ_API_KEY refusée par Groq (HTTP {r.status_code})"
    if r.status_code >= 400:
        return "injoignable", f"Groq indisponible (HTTP {r.status_code})"
    return "ok", "clé Groq valide"


class FallbackGenerator(Generator):
    """Générateur principal (Groq) avec repli automatique sur un générateur local si l'appel
    échoue (clé refusée, réseau, quota épuisé après les nouveaux essais). Le générateur de
    repli n'est chargé qu'au premier besoin (`fallback_factory`) ou fourni déjà chargé.
    En streaming, le repli n'a lieu que si aucun fragment n'a encore été envoyé : on ne
    recolle jamais deux réponses. `name` désigne le générateur qui a produit la DERNIÈRE
    réponse ; `last_fallback` en donne le motif (None si le principal a répondu)."""

    def __init__(self, primary: Generator, fallback: Generator | None = None, fallback_factory=None):
        self.primary, self._fallback, self.fallback_factory = primary, fallback, fallback_factory
        self.name, self.last_fallback = primary.name, None

    @property
    def fallback(self) -> Generator | None:
        if self._fallback is None and self.fallback_factory is not None:
            self._fallback = self.fallback_factory()
        return self._fallback

    def _switch(self, e: Exception) -> Generator:
        fb = self.fallback
        if fb is None:
            raise e
        self.last_fallback = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"  [repli] {self.primary.name} indisponible ({type(e).__name__}) -> {fb.name}", flush=True)
        self.name = fb.name
        return fb

    def generate(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED) -> str:
        self.name, self.last_fallback = self.primary.name, None
        try:
            out = self.primary.generate(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
            src = self.primary
        except Exception as e:                              # noqa: BLE001
            src = self._switch(e)
            out = src.generate(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.last_usage, self.last_retries = src.last_usage, src.last_retries
        return out

    def stream(self, messages, *, temperature=0.0, max_tokens=700, seed=SEED):
        self.name, self.last_fallback = self.primary.name, None
        sent, src = False, self.primary
        try:
            for piece in self.primary.stream(messages, temperature=temperature, max_tokens=max_tokens, seed=seed):
                sent = True
                yield piece
        except Exception as e:                              # noqa: BLE001
            if sent:
                raise
            src = self._switch(e)
            yield from src.stream(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.last_usage, self.last_retries = src.last_usage, src.last_retries

    def info(self):
        return {"name": self.name, "provider": "fallback", "primary": self.primary.info(),
                "fallback": self._fallback.info() if self._fallback else None}


def strip_reasoning(text: str) -> str:
    """Retire un éventuel bloc de réflexion <think>...</think> laissé dans la réponse."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def make_generator(kind: str = "auto", **kw) -> Generator:
    if kind == "groq" or (kind == "auto" and os.environ.get("GROQ_API_KEY")):
        return GroqGenerator(**kw)
    if kind == "gemini" or (kind == "auto" and (os.environ.get("GEMINI_API_KEY")
                                                or os.environ.get("GOOGLE_API_KEY"))):
        return GeminiGenerator(**kw)
    if kind == "gguf":
        return LlamaCppGenerator(**kw)
    if kind in ("auto", "qwen", "local"):
        return QwenLocalGenerator(**kw)
    raise ValueError(f"générateur inconnu : {kind}")


# --- Pipeline RAG -----------------------------------------------------------------
@dataclass
class RAGAnswer:
    question: str
    answer: str                       # réponse finale (après garde-fous), disclaimer inclus
    refused: bool
    refusal_reason: str | None        # None | "modele" | "non_sourcee" | "citation_hors_contexte" | "score_retrieval"
                                      # | G6 : "affirmation_contredite" | "chiffre_non_justifie" | "non_justifiee"
    cited_articles: list[int]         # articles cités dans la réponse finale
    context_articles: list[int]       # articles fournis au modèle, dans l'ordre
    contexts: list[str]               # textes fournis (pour RAGAS)
    raw_answer: str | None            # sortie brute du modèle
    generator: str
    retrieval: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    verification: dict | None = None  # G6 : affirmation par affirmation (verify_claims.py)


# « article 53 », « art. 53 », « articles 48 et 49 » ; en arabe « المادة 53 », « المواد 48 و49 »
_CITE_RE = re.compile(
    r"(?:\b(?:art(?:icle)?s?\.?)|المادة|المادتين|المادتان|المواد)\s+"
    r"((?:premier|\d+)(?:\s*(?:,|،|et|à|ou|-|و)\s*(?:\d+)(?![°º\d]))*)", re.I)
# « (article 496, 2°) » : « 2° » est un alinéa, pas l'article 2 (lookahead ci-dessus).


def _numbers(groups: str) -> list[int]:
    out: list[int] = []
    for m in _CITE_RE.finditer(groups):
        prev = None
        for tok in re.findall(r"premier|\d+", m.group(1), re.I):
            n = 1 if tok.lower() == "premier" else int(tok)
            # « (article 533, 3) » : un petit nombre (≤ 9) qui suit un numéro plus grand
            # dans la même citation est un alinéa, pas l'article 3. Les listes d'articles
            # sont croissantes (« articles 152, 154 et 156 »).
            if prev is not None and n <= 9 and n < prev:
                continue
            prev = n
            if n not in out:
                out.append(n)
    return out


def extract_citations(text: str, context: list[int] | None = None) -> list[int]:
    """Articles cités comme SOURCES par la réponse.

    Forme explicite, imposée par le prompt : « (article 53) », « (articles 48 et 49) »,
    « (art. 41) » — toujours comptée (et contrôlée par G3 si hors contexte).

    Formes libres, comptées UNIQUEMENT si l'article fait partie du contexte fourni
    (`context`) : « selon l'article 143, ... » et numéro seul entre parenthèses « (205) ».
    Les petits modèles citent souvent ainsi (diagnostic sur Qwen2.5-1.5B) ; exiger la
    forme exacte bloquait des réponses justes et sourcées. Une mention libre d'un article
    ABSENT du contexte (« conformément à l'article 532 », renvoi recopié du texte) est
    ignorée : ce n'est pas une source, et ce n'est pas non plus un motif de refus.
    Sans `context`, seule la forme explicite est comptée."""
    paren = re.findall(r"\(([^()]*)\)", text)
    out = _numbers(" ; ".join(paren))
    if context is None:
        return out
    ctx = set(context)
    outside = re.sub(r"\([^()]*\)", " ", text)                     # texte hors parenthèses
    loose = _numbers(outside)
    loose += [int(g) for g in (p.strip() for p in paren) if g.isdigit()]   # « (205) »
    for n in loose:
        if n in ctx and n not in out:
            out.append(n)
    return out


MIN_CONTENT_WORDS = 2


def content_words(text: str) -> int:
    """Nombre de mots de contenu une fois retirés les citations, numéros et intitulés
    d'articles. Une réponse « (articles 348 et 494) » ou une simple liste d'intitulés
    vaut 0 : elle cite sans rien affirmer (observé chez Qwen2.5-1.5B, y compris sur une
    question hors périmètre, qui passait alors G1-G3)."""
    t = re.sub(r"\([^()]*\)", " ", text)                         # citations, chemins
    t = re.sub(r"(?:\b(?:art(?:icle)?s?\.?)|المادة|المواد)\s+(?:premier|\d+)\b", " ", t, flags=re.I)
    t = re.sub(r"\b(?:livre|titre|chapitre|section)\s+[\wéè]+", " ", t, flags=re.I)
    # lettres latines ET arabes : sans les secondes, toute réponse en arabe valait 0 mot (G4)
    return len(re.findall(r"[A-Za-zÀ-ÿ\u0600-\u06FF]{2,}", t))


def explicit_out_of_context(text: str, context: list[int]) -> list[int]:
    """Citations explicites « (article N) » vers un article non fourni -> motif de G3."""
    return [n for n in extract_citations(text) if n not in set(context)]


def is_refusal(text: str) -> bool:
    """Refus du modèle, y compris légèrement déformé (« Je ne trouve la réponse… »,
    observé chez Qwen2.5-1.5B). Ne regarde que le début de la réponse : une réponse
    sourcée qui contient « je ne trouve pas » plus loin n'est pas un refus."""
    t = re.sub(r"\s+", " ", text.lower()).strip(" «»\"'*")
    if t.startswith(("je ne trouve", "je n'ai pas trouvé")) or REFUSAL.lower()[:60] in t:
        return True
    # Refus implicite, en première phrase : « Selon le CONTEXTE, il n'y a pas mentionné de taux
    # de TVA (article 494) » (Qwen2.5-1.5B, question hors périmètre). Sans ce test, la citation
    # d'un article du contexte suffit à passer G2. On exige une absence rapportée au texte
    # (« contexte », « mentionné », « aucune information »…) : une réponse négative sur le fond,
    # comme « Il n'y a pas de préavis pendant la période d'essai », n'est pas un refus.
    first = re.split(r"(?<=[.!?؟])\s", t, maxsplit=1)[0]
    # même logique en arabe : absence rapportée au texte fourni (« لا يتضمن السياق… »)
    if re.search(r"لا (ي|ت)(تضمن|حتوي|ذكر|وجد)|لم (ي|ت)(رد|ذكر|تضمن)|لا توجد (أي )?معلومات"
                 r"|لا يمكن(ني)? (ال)?إجابة|لا أجد|غير (مذكور|وارد)", first):
        return True
    return bool(re.search(
        r"pas (été )?mentionn|ne mentionne pas|aucune (information|mention|indication)"
        r"|ne (contient|fournit|permet) pas|contexte[^.]*\b(pas|aucun|aucune)\b"
        r"|\b(pas|aucun|aucune)\b[^.]*contexte", first))


def with_disclaimer(text: str) -> str:
    text = text.strip()
    return text if "ne constitue pas un conseil juridique" in text.lower() else f"{text}\n\n{DISCLAIMER}"


class RAGPipeline:
    def __init__(self, retriever, generator: Generator, *, k_context: int = 5,
                 min_rerank_score: float | None = None, max_article_chars: int = 4000,
                 articles_path: str | Path = "data/processed/articles.json",
                 max_tokens: int = 700, answer_cache_size: int = 0, verifier=None):
        self.retriever, self.generator = retriever, generator
        # G6 (verify_claims.ClaimVerifier) : contrôle du FOND de la réponse, affirmation par
        # affirmation, contre le texte des articles fournis. None = comportement antérieur (G1-G5).
        self.verifier = verifier
        self.k_context, self.min_rerank_score = k_context, min_rerank_score
        # Budget de sortie : coupe les réponses parties en boucle (mesuré : 700 jetons, 85 s
        # avec Qwen 1.5B). Les garde-fous G1-G5 s'appliquent au texte tronqué comme aux autres.
        self.max_tokens = max_tokens
        # Cache des réponses FINALES (déjà passées par G1-G5) : une question répétée ne refait
        # ni recherche ni appel au LLM. Désactivé par défaut (benchmarks) ; activé dans l'app.
        self.answer_cache_size = answer_cache_size
        self._answer_cache: "OrderedDict[tuple, RAGAnswer]" = OrderedDict()
        self.max_article_chars = max_article_chars
        data = json.loads(Path(articles_path).read_text(encoding="utf-8"))
        self.articles = {a["numero_article"]: a for a in data["articles"]}

    def context_block(self, hit) -> str:
        """Article complet si raisonnable (le modèle voit tout l'article, pas un fragment),
        sinon le sous-chunk récupéré (articles très longs, ex. art. 586)."""
        a = self.articles[hit.numero_article]
        body = a["texte"] if len(a["texte"]) <= self.max_article_chars else hit.text.split("\n\n", 1)[-1]
        if a["statut"] == "abrogé":
            body = "[Article abrogé] " + " ".join(n["texte"] for n in a["notes"])
        path = " > ".join(f"{k.capitalize()} {a[k]['numero']}" for k in ("livre", "titre", "chapitre", "section")
                          if a.get(k))
        return f"[{a['intitule']}] ({path})\n{body}"

    def build_messages(self, question: str, contexts: list[str]) -> list[dict]:
        ctx = "\n\n---\n\n".join(contexts)
        # Rappel en fin de message : les petits modèles suivent mieux la consigne la plus récente
        user = (f"CONTEXTE :\n\n{ctx}\n\n---\n\nQUESTION : {question}\n\n"
                "Rappel : rédige une réponse en phrases complètes à partir du CONTEXTE "
                "uniquement, et termine chaque phrase par sa source sous la forme (article N).")
        if is_arabic(question):
            # Ajout réservé aux questions en arabe : le prompt système, mesuré en français, ne
            # change pas. Citations et refus restent dans la forme contrôlée par les garde-fous.
            user += ("\n\nLa QUESTION est en arabe : réponds en arabe, à partir du CONTEXTE en "
                     "français. Garde chaque source sous la forme (article N), N en chiffres. "
                     f"Si le CONTEXTE ne permet pas de répondre, écris exactement, en français : « {REFUSAL} »")
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def answer(self, question: str, retriever_config=None) -> RAGAnswer:
        """Réponse complète (non diffusée). Même chemin que answer_stream()."""
        final = None
        for ev in self.answer_stream(question, retriever_config, stream=False):
            if ev["type"] == "final":
                final = ev["answer"]
        return final

    def answer_stream(self, question: str, retriever_config=None, *, stream: bool = True):
        """Événements successifs :
            {"type": "retrieval", "articles": [...], "timings": {...}}
            {"type": "delta", "text": <texte brut cumulé>}      (brouillon NON vérifié)
            {"type": "final", "answer": RAGAnswer}               (après les garde-fous G1-G5)
        Les garde-fous s'appliquent au texte COMPLET : le streaming n'en contourne aucun.
        L'interface doit présenter les deltas comme un brouillon et les remplacer par la
        réponse finale, qui peut être un refus."""
        t0 = time.perf_counter()
        key = None
        if self.answer_cache_size:
            cfg0 = retriever_config or self.retriever.config
            key = (" ".join(question.lower().split()), repr(cfg0), self.generator.name,
                   self.k_context, self.max_tokens, self.min_rerank_score)
            hit = self._answer_cache.get(key)
            if hit is not None:
                self._answer_cache.move_to_end(key)
                dt = round(time.perf_counter() - t0, 4)
                yield {"type": "retrieval", "articles": hit.context_articles, "timings": {"cache": True},
                       "retrieval_s": dt}
                yield {"type": "final", "answer": replace(
                    hit, timings={"retrieval_s": dt, "generation_s": 0.0, "total_s": dt,
                                  "retrieval_stages": {}, "cache": True})}
                return
        for ev in self._answer_stream(question, retriever_config, stream, t0):
            if ev["type"] == "final" and key is not None:
                self._answer_cache[key] = ev["answer"]
                while len(self._answer_cache) > self.answer_cache_size:
                    self._answer_cache.popitem(last=False)
            yield ev

    def _answer_stream(self, question: str, retriever_config, stream: bool, t0: float):
        hits = self.retriever.retrieve(question, config=retriever_config, top_k=self.k_context)
        t_ret = time.perf_counter() - t0
        ret_stages = {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in getattr(self.retriever, "last_timings", {}).items()}
        ctx_articles = [h.numero_article for h in hits]
        contexts = [self.context_block(h) for h in hits]
        retrieval = [{"article": h.numero_article, "chunk_id": h.chunk_id, "score": round(h.score, 4),
                      "stages": h.stages} for h in hits]
        yield {"type": "retrieval", "articles": ctx_articles, "timings": ret_stages,
               "retrieval_s": round(t_ret, 3)}

        def done(answer, refused, reason, cited, raw, t_gen, ttft=None, verification=None, t_ver=None):
            t = self._timings(t_ret, t_gen, ret_stages, raw is not None)
            if ttft is not None:
                t["ttft_s"] = round(ttft, 3)          # du début de la génération au 1er fragment
            if t_ver is not None:
                t["verify_s"] = round(t_ver, 3)
                t["total_s"] = round(t["total_s"] + t_ver, 3)
            return {"type": "final", "answer": RAGAnswer(
                question, with_disclaimer(answer), refused, reason, cited, ctx_articles, contexts,
                raw, self.generator.name, retrieval, t, verification)}

        # G0 : source absente du corpus (« que dit la jurisprudence… ») -> pas d'appel au LLM,
        # qui répondrait avec les seuls articles et laisserait croire à une jurisprudence
        from query_understanding import question_scope
        scope = question_scope(question)
        if scope["hors_corpus"]:
            yield done(f"{REFUSAL} {SCOPE_NOTES['hors_corpus']}", True, "hors_corpus", [], None, 0.0)
            return

        # G4 : barrière optionnelle sur la confiance du reranker
        cfg = retriever_config or self.retriever.config
        # Non appliquée aux questions en arabe : le score croisé arabe→français du reranker est
        # bas même pour les bonnes réponses (≈ 0,002, mesuré sur questions_ar), il bloquerait tout.
        if (self.min_rerank_score is not None and cfg.use_rerank and not is_arabic(question)
                and (not hits or hits[0].score < self.min_rerank_score)):
            # motif précisé : hors du droit du travail / trop vague / travail mais non traité
            if not scope["labour"]:
                why = "hors_domaine"
            elif scope["mots"] <= 2 and not _article_refs(question):
                why = "precision_requise"
            else:
                why = "score_retrieval"
            yield done(f"{REFUSAL} {SCOPE_NOTES[why]}", True, why, [], None, 0.0)
            return

        messages = self.build_messages(question, contexts)
        t1 = time.perf_counter()
        ttft = None
        if stream:
            parts = []
            for piece in self.generator.stream(messages, max_tokens=self.max_tokens):
                if ttft is None:
                    ttft = time.perf_counter() - t1
                parts.append(piece)
                yield {"type": "delta", "text": strip_reasoning("".join(parts))}
            raw = strip_reasoning("".join(parts))
        else:
            raw = self.generator.generate(messages, max_tokens=self.max_tokens)
        t_gen = time.perf_counter() - t1

        reason = None
        if is_refusal(raw):                                       # G1
            reason = "modele"
        elif explicit_out_of_context(raw, ctx_articles):          # G3
            reason = "citation_hors_contexte"
        text, verification, t_ver = raw, None, None
        if not reason and self.verifier is not None:             # G6 : le fond, pas la forme
            # texte exact fourni au modèle (article entier ou sous-chunk), sans l'en-tête
            arts = {n: c.split("\n", 1)[-1] for n, c in zip(ctx_articles, contexts)}
            v = self.verifier.verify(raw, arts, extract_citations, question=question)
            verification, t_ver = v.summary(), v.seconds
            if v.decision == "rejet":
                reason = v.reason
            else:
                # affirmations vérifiées seulement ; une phrase juste mais non citée reçoit la
                # citation de l'article qui la soutient (G2 s'applique ensuite à ce texte)
                text = v.answer
                if v.decision == "partielle":
                    text += "\n\n" + PARTIAL_NOTE
        cited = [] if reason else extract_citations(text, ctx_articles)
        if not reason and not cited:                              # G2
            reason = "non_sourcee"
        elif not reason and content_words(text) < MIN_CONTENT_WORDS:   # G5
            reason = "reponse_vide"
        if reason:
            yield done(REFUSAL, True, reason, [], raw, t_gen, ttft, verification, t_ver)
        else:
            yield done(text, False, None, cited, raw, t_gen, ttft, verification, t_ver)

    def _timings(self, t_ret: float, t_gen: float, ret_stages: dict, generated: bool) -> dict:
        """Temps (s) de la réponse. retrieval_s / generation_s : format historique de
        results/generations ; le détail par étape et les jetons servent aux benchmarks."""
        t = {"retrieval_s": round(t_ret, 3), "generation_s": round(t_gen, 3),
             "total_s": round(t_ret + t_gen, 3), "retrieval_stages": ret_stages}
        if generated:
            t["usage"] = self.generator.last_usage
            t["retries"] = self.generator.last_retries
        return t


def main(argv=None) -> int:
    from retrieve import HybridRetriever
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--generator", default="auto", choices=["auto", "groq", "gemini", "qwen", "gguf"])
    ap.add_argument("--model", default=None, help="nom du modèle pour le générateur choisi")
    ap.add_argument("-k", type=int, default=5, help="nombre d'articles en contexte")
    ap.add_argument("--min-rerank-score", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    gen = make_generator(a.generator, **({"model": a.model} if a.model else {}))
    rag = RAGPipeline(HybridRetriever("index"), gen, k_context=a.k,
                      min_rerank_score=a.min_rerank_score)
    r = rag.answer(a.question)
    if a.json:
        print(json.dumps(asdict(r), ensure_ascii=False, indent=1))
    else:
        print(r.answer)
        print(f"\n[articles cités : {r.cited_articles} | contexte : {r.context_articles} | "
              f"refus : {r.refusal_reason} | {r.generator} | {r.timings}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
