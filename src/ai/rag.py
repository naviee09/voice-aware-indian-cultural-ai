import json
import math
import os
from pathlib import Path
import threading
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "data" / "cultural_kb.json"
TRANSLATIONS = ROOT / "data" / "cultural_kb_translations.json"
CULTURAL_CONTEXT = ROOT / "data" / "cultural_context.json"
MAX_CONTEXT_RESULTS = 5
_VECTOR_LOCK = threading.Lock()
_VECTOR_MODEL = None
_VECTOR_INDEX = None
_VECTOR_DOCUMENTS = None
_VECTOR_CACHE_KEY = None


def tokenize(text):
    tokens = []
    current = []
    for character in text.casefold():
        category = unicodedata.category(character)[0]
        if category in {"L", "N"} or (category == "M" and current):
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def vector_rag_configuration():
    enabled = os.getenv("AI_ENABLE_VECTOR_RAG", "").strip().lower() in {"1", "true", "yes", "on"}
    model = os.getenv(
        "RAG_EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ).strip()
    try:
        import importlib.util
        sentence_transformers_installed = importlib.util.find_spec("sentence_transformers") is not None
        faiss_installed = importlib.util.find_spec("faiss") is not None
    except (ImportError, ValueError):
        sentence_transformers_installed = False
        faiss_installed = False
    installed = sentence_transformers_installed and faiss_installed
    available = enabled and installed and bool(model)
    return {
        "enabled": enabled,
        "installed": installed,
        "sentence_transformers_installed": sentence_transformers_installed,
        "faiss_installed": faiss_installed,
        "model": model,
        "available": available,
        "status": "configured" if available else (
            "dependencies_missing" if enabled and not installed else
            "disabled" if not enabled else "model_missing"
        ),
    }


def load_documents():
    with KNOWLEDGE_BASE.open(encoding="utf-8") as file:
        records = json.load(file)
    with TRANSLATIONS.open(encoding="utf-8") as file:
        translations = json.load(file)
    with CULTURAL_CONTEXT.open(encoding="utf-8") as file:
        expressions = json.load(file)

    documents = []
    for record in records:
        documents.append({
            "id": record["id"],
            "source": f'{record["title"]} ({record["id"]})',
            "text": f'{record["title"]}. {record["text"]}',
            "language": record.get("language", "en"),
        })
        for locale, localized in translations.items():
            item = localized.get(record["id"])
            if item:
                documents.append({
                    "id": f'{record["id"]}_{locale}',
                    "source": f'{item["title"]} ({locale})',
                    "text": f'{item["title"]}. {item["text"]}',
                    "language": locale,
                })
    for expression in expressions:
        documents.append({
            "id": expression["id"],
            "source": expression["source"],
            "text": (
                f'{expression["expression"]}. Literal meaning: {expression["literal_meaning"]} '
                f'Contextual meaning: {expression["contextual_meaning"]} '
                f'Usage note: {expression["usage_note"]}'
            ),
            "language": expression["language"],
        })
    return documents


def _retrieve_vectors(query, documents, limit):
    global _VECTOR_MODEL, _VECTOR_INDEX, _VECTOR_DOCUMENTS, _VECTOR_CACHE_KEY
    configuration = vector_rag_configuration()
    if not configuration["available"]:
        if not configuration["enabled"]:
            raise RuntimeError("Embedding retrieval is disabled.")
        if not configuration["installed"]:
            raise RuntimeError("Vector retrieval needs Sentence Transformers and FAISS; install requirements-vector.txt.")
        raise RuntimeError("Set a non-empty RAG_EMBEDDING_MODEL.")

    cache_key = (
        configuration["model"],
        hash(tuple((document["id"], document["text"]) for document in documents)),
    )
    with _VECTOR_LOCK:
        if _VECTOR_CACHE_KEY != cache_key:
            try:
                import faiss
                import numpy
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError("Vector retrieval needs Sentence Transformers and FAISS; install requirements-vector.txt.") from error
            model = SentenceTransformer(configuration["model"])
            vectors = model.encode(
                [document["text"] for document in documents],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(numpy.float32)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            _VECTOR_MODEL = model
            _VECTOR_INDEX = index
            _VECTOR_DOCUMENTS = documents
            _VECTOR_CACHE_KEY = cache_key

        query_vector = _VECTOR_MODEL.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, indices = _VECTOR_INDEX.search(query_vector, min(limit, len(_VECTOR_DOCUMENTS)))
        return [
            {
                **_VECTOR_DOCUMENTS[index],
                "score": round(float(score), 4),
            }
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]


def retrieve(query, documents=None, limit=MAX_CONTEXT_RESULTS):
    terms = tokenize(query)
    if not terms:
        return []
    documents = load_documents() if documents is None else documents
    if os.getenv("AI_ENABLE_VECTOR_RAG", "").strip().lower() in {"1", "true", "yes", "on"}:
        return _retrieve_vectors(query, documents, limit)
    tokenized_documents = [tokenize(document["text"]) for document in documents]
    document_count = len(documents)
    document_frequency = {}
    for tokens in tokenized_documents:
        for token in set(tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    average_length = sum(map(len, tokenized_documents)) / max(document_count, 1)
    query_counts = {term: terms.count(term) for term in set(terms)}
    ranked = []
    for document, tokens in zip(documents, tokenized_documents):
        token_counts = {}
        for token in tokens:
            token_counts[token] = token_counts.get(token, 0) + 1
        length_norm = 1.2 * (1 - 0.75 + 0.75 * len(tokens) / max(average_length, 1))
        score = 0.0
        for term, query_count in query_counts.items():
            frequency = token_counts.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log(
                1 + (document_count - document_frequency.get(term, 0) + 0.5)
                / (document_frequency.get(term, 0) + 0.5)
            )
            score += inverse_frequency * (frequency * 2.2) / (frequency + length_norm) * query_count
            if any(ord(character) > 127 for character in term):
                score += inverse_frequency * 3
        if score > 0:
            ranked.append((score, document))

    ranked.sort(key=lambda result: (-result[0], result[1]["source"]))
    top_score = ranked[0][0] if ranked else 0
    return [
        {
            **document,
            "score": round(score / top_score, 4) if top_score else 0,
        }
        for score, document in ranked[:limit]
    ]


def build_grounded_prompt(question, language, retrieved):
    language_name = {
        "en-IN": "English",
        "hi-IN": "Hindi",
        "ta-IN": "Tamil",
        "te-IN": "Telugu",
        "kn-IN": "Kannada",
        "bn-IN": "Bengali",
    }.get(language, language)
    context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in retrieved
    ) or "(No relevant local cultural passages were retrieved.)"
    return (
        f"Requested answer language: {language_name}\n"
        f"User question: {question}\n\n"
        "Retrieved local cultural knowledge (use only when relevant):\n"
        f"{context}\n\n"
        "Answer the question using the retrieved passages. If they do not contain enough "
        "information, say so and ask a helpful clarification. Do not present an inference "
        "about sarcasm, humour, emotion, or intent as fact."
    )
