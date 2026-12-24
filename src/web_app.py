from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import closing
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from urllib.parse import parse_qs, unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai.providers import (  # noqa: E402
    PROVIDER_SPECS,
    compare_providers,
    configured_provider_ids,
    provider_configuration,
    run_provider,
)
from ai.rag import build_grounded_prompt, load_documents, retrieve, vector_rag_configuration  # noqa: E402
from ai.speech import SUPPORTED_AUDIO_EXTENSIONS, transcribe_audio, whisper_configuration  # noqa: E402


WEB_ROOT = ROOT / "web"
KNOWLEDGE_BASE = ROOT / "data" / "cultural_kb.json"
TRANSLATIONS = ROOT / "data" / "cultural_kb_translations.json"
HISTORY_DATABASE = ROOT / "outputs" / "voice_history.sqlite3"
PORT = 8000
MAX_QUERY_LENGTH = 200
MAX_REQUEST_BYTES = 8192
MAX_AUDIO_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_RESULTS = 8
MAX_HISTORY_RECORDS = 100
SUPPORTED_LANGUAGES = {"en-IN", "hi-IN", "ta-IN", "te-IN", "kn-IN", "bn-IN"}
STOP_WORDS = {
    "a", "about", "an", "and", "are", "at", "do", "for", "how", "i", "in",
    "is", "it", "me", "of", "on", "or", "the", "tell", "to", "what", "when",
    "where", "which", "who", "why", "with",
    "क्या", "कैसे", "की", "के", "में", "मुझे", "बताएं", "बताइए", "और", "है",
    "என்ன", "எப்படி", "என்றால்", "என்பது", "பற்றி", "சொல்லுங்கள்", "இது", "ஒரு",
    "ఏమిటి", "ఏమి", "ఎలా", "గురించి", "చెప్పండి", "ఇది", "ఒకటి",
    "ಏನು", "ಹೇಗೆ", "ಬಗ್ಗೆ", "ಹೇಳಿ", "ಇದು", "ಒಂದು",
    "কী", "কি", "কীভাবে", "সম্পর্কে", "বলুন", "এটি", "একটি", "হয়",
}
VOICE_METRIC_FIELDS = {
    "duration_s": (0, 60 * 60),
    "pace_words_per_minute": (0, 2000),
    "average_pitch_hz": (0, 2000),
    "rms_dbfs": (-200, 0),
}
FALLBACK_LANGUAGE = {
    "hi-IN": "मुझे सांस्कृतिक जानकारी के संग्रह में इसका उत्तर नहीं मिला। किसी त्योहार, भोजन, कपड़े, संगीत, नृत्य, अभिवादन या विरासत स्थल के बारे में पूछें।",
    "ta-IN": "பண்பாட்டுத் தகவல் தொகுப்பில் இதற்கான பதில் கிடைக்கவில்லை. திருவிழா, உணவு, உடை, இசை, நடனம், வாழ்த்து அல்லது மரபுத் தளம் பற்றி கேளுங்கள்.",
    "te-IN": "సాంస్కృతిక సమాచారంలో దీనికి సమాధానం దొరకలేదు. పండుగ, ఆహారం, దుస్తులు, సంగీతం, నృత్యం, అభివాదం లేదా వారసత్వ ప్రదేశం గురించి అడగండి.",
    "kn-IN": "ಸಾಂಸ್ಕೃತಿಕ ಮಾಹಿತಿಯಲ್ಲಿ ಇದಕ್ಕೆ ಉತ್ತರ ಸಿಗಲಿಲ್ಲ. ಹಬ್ಬ, ಆಹಾರ, ಉಡುಪು, ಸಂಗೀತ, ನೃತ್ಯ, ವಂದನೆ ಅಥವಾ ಪರಂಪರೆಯ ಸ್ಥಳದ ಬಗ್ಗೆ ಕೇಳಿ.",
    "bn-IN": "সাংস্কৃতিক তথ্যভাণ্ডারে এর উত্তর পাওয়া যায়নি। উৎসব, খাবার, পোশাক, সঙ্গীত, নৃত্য, অভিবাদন বা ঐতিহ্যস্থল সম্পর্কে জিজ্ঞাসা করুন।",
}


def load_local_environment():
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for line_number, raw_line in enumerate(env_file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid .env syntax on line {line_number}.")
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
            raise ValueError(f"Invalid environment variable name on .env line {line_number}.")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(name, value)


load_local_environment()


def model_capabilities():
    packages = {
        "whisper": importlib.util.find_spec("whisper") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "sentence_transformers": importlib.util.find_spec("sentence_transformers") is not None,
        "faiss": importlib.util.find_spec("faiss") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
    }
    model_families = {
        "openai_whisper": ("OpenAI Whisper Python package (not used by this app)", "whisper"),
        "wav2vec2": ("wav2vec2 speech models", "transformers"),
        "hubert": ("HuBERT speech models", "transformers"),
        "bert": ("BERT text models", "transformers"),
        "indicbert": ("IndicBERT", "transformers"),
        "xlm_roberta": ("XLM-RoBERTa", "transformers"),
        "sentence_transformers": ("Sentence Transformers embeddings", "sentence_transformers"),
        "faiss": ("FAISS vector search", "faiss"),
        "pytorch": ("PyTorch local inference runtime", "torch"),
    }
    capabilities = {
        key: {
            "name": label,
            "installed": packages[package],
            "status": "package_detected_not_wired" if packages[package] else "not_installed",
        }
        for key, (label, package) in model_families.items()
    }
    whisper = whisper_configuration()
    capabilities["whisper"] = {
        "name": "Whisper speech-to-text via Faster Whisper",
        "installed": whisper["installed"],
        "enabled": whisper["enabled"],
        "model": whisper["model"],
        "status": whisper["status"],
    }
    vector = vector_rag_configuration()
    for key in ("sentence_transformers", "faiss"):
        capabilities[key]["enabled"] = vector["enabled"]
        if vector["available"]:
            capabilities[key]["status"] = "configured"
        elif vector["enabled"]:
            capabilities[key]["status"] = vector["status"]
        elif capabilities[key]["installed"]:
            capabilities[key]["status"] = "disabled"
    return capabilities


def choose_llm_response(question, language, retrieved, requested_provider=None):
    configured = configured_provider_ids()
    preferred = requested_provider or os.getenv("AI_PREFERRED_PROVIDER", "").strip()
    fallback = [
        item.strip().lower()
        for item in os.getenv("AI_FALLBACK_PROVIDERS", "").split(",")
        if item.strip()
    ]
    if requested_provider:
        ordered = [requested_provider] if requested_provider in configured else []
    else:
        if not preferred and configured:
            preferred = configured[0]
        ordered = [
            provider for provider in [preferred, *fallback]
            if provider in configured
        ]
        ordered = list(dict.fromkeys(ordered))

    attempts = []
    prompt = build_grounded_prompt(question, language, retrieved)
    for provider in ordered:
        result = run_provider(provider, prompt)
        attempts.append(result)
        if result["status"] == "success":
            return {
                "status": "success",
                "provider": provider,
                "model": result["model"],
                "latency_ms": result["latency_ms"],
                "attempts": attempts,
                "answer": result["response"],
            }
    return {
        "status": "fallback_local",
        "provider": None,
        "model": None,
        "latency_ms": None,
        "attempts": attempts,
        "answer": None,
    }


def models_status():
    vector = vector_rag_configuration()
    retrieval_name = (
        f'Sentence Transformers + FAISS ({vector["model"]})'
        if vector["available"]
        else (
            f'Vector retrieval ({vector["status"]})'
            if vector["enabled"]
            else "Local BM25 cultural retrieval"
        )
    )
    return {
        "providers": provider_configuration(),
        "local_models": model_capabilities(),
        "retrieval": {
            "name": retrieval_name,
            "status": "active" if not vector["enabled"] or vector["available"] else vector["status"],
            "documents": len(load_documents()),
            "embeddings": "active" if vector["available"] else "not_configured",
            "vector_database": "FAISS active" if vector["available"] else "not_configured",
            "embedding_status": vector["status"],
        },
        "preferred_provider": os.getenv("AI_PREFERRED_PROVIDER", "").strip() or None,
        "fallback_providers": [
            item.strip().lower()
            for item in os.getenv("AI_FALLBACK_PROVIDERS", "").split(",")
            if item.strip()
        ],
    }


def load_knowledge_base():
    with KNOWLEDGE_BASE.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list) or not all(
        isinstance(record, dict)
        and all(isinstance(record.get(key), str) for key in ("title", "text", "intent"))
        for record in records
    ):
        raise ValueError(f"Unexpected knowledge-base format in {KNOWLEDGE_BASE}")
    return records


def load_translations():
    with TRANSLATIONS.open(encoding="utf-8") as file:
        translations = json.load(file)
    if not isinstance(translations, dict):
        raise ValueError(f"Unexpected translation format in {TRANSLATIONS}")
    return translations


def initialize_history_database():
    HISTORY_DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(HISTORY_DATABASE)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transcript TEXT NOT NULL,
                language TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                voice_metrics TEXT,
                audio_filename TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(analyses)").fetchall()
        }
        if "audio_filename" not in columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN audio_filename TEXT")
        connection.commit()


def validate_voice_metrics(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Voice measurements must be an object.")
    metrics = {}
    for field, bounds in VOICE_METRIC_FIELDS.items():
        if field not in value or value[field] is None:
            continue
        measurement = value[field]
        if isinstance(measurement, bool) or not isinstance(measurement, (int, float)):
            raise ValueError(f"{field} must be a number.")
        if not math.isfinite(measurement) or not bounds[0] <= measurement <= bounds[1]:
            raise ValueError(f"{field} is outside the supported range.")
        metrics[field] = round(float(measurement), 2)
    return metrics


def save_analysis(transcript, language, answer, source, category, voice_metrics, audio_filename):
    initialize_history_database()
    with closing(sqlite3.connect(HISTORY_DATABASE)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO analyses (transcript, language, answer, source, category, voice_metrics, audio_filename)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transcript,
                language,
                answer,
                source,
                category,
                json.dumps(voice_metrics, ensure_ascii=False) if voice_metrics else None,
                audio_filename,
            ),
        )
        connection.commit()
        return cursor.lastrowid


def list_analyses(limit=MAX_HISTORY_RECORDS):
    initialize_history_database()
    with closing(sqlite3.connect(HISTORY_DATABASE)) as connection, connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, transcript, language, answer, source, category, voice_metrics, audio_filename, created_at
            FROM analyses ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            **dict(row),
            "voice_metrics": json.loads(row["voice_metrics"]) if row["voice_metrics"] else None,
        }
        for row in rows
    ]


def dashboard_data():
    initialize_history_database()
    with closing(sqlite3.connect(HISTORY_DATABASE)) as connection, connection:
        total_analyses = connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
        topic_counts = connection.execute(
            "SELECT category, COUNT(*) FROM analyses WHERE category != '' GROUP BY category"
        ).fetchall()
    most_frequent_topic = max(topic_counts, key=lambda row: row[1])[0] if topic_counts else None
    return {
        "total_analyses": total_analyses,
        "most_frequent_topic": most_frequent_topic,
        "supported_languages": sorted(SUPPORTED_LANGUAGES),
        "recent_analyses": list_analyses(5),
    }


def tokenize(text):
    punctuation = ".,!?;:()[]{}\"'“”‘’।"
    return [
        word for raw_word in text.casefold().split()
        if (word := raw_word.strip(punctuation)) and word not in STOP_WORDS
    ]


def search_records(records, query, category="", language="en-IN", translations=None):
    translations = translations if translations is not None else load_translations()
    terms = set(tokenize(query))
    matches = []
    for record in records:
        if category and record["intent"] != category:
            continue
        variants = [record]
        variants.extend(
            translation[record["id"]]
            for translation in translations.values()
            if record["id"] in translation
        )
        title_terms = set().union(*(set(tokenize(item["title"])) for item in variants))
        text_terms = set().union(*(set(tokenize(item["text"])) for item in variants))
        overlap = terms & (title_terms | text_terms)
        phrase_match = any(query.casefold() in item["title"].casefold() for item in variants)
        if terms and not overlap and not phrase_match:
            continue

        score = (len(terms & title_terms) * 3) + len(terms & text_terms)
        if phrase_match:
            score += 5
        localized = translations.get(language, {}).get(record["id"], record)
        matches.append((score, record, localized))

    matches.sort(key=lambda result: (-result[0], result[2]["title"]))
    return [
        {
            "title": localized["title"],
            "text": localized["text"],
            "category": record["intent"],
            "language": language if language in translations else "en-IN",
        }
        for _, record, localized in matches[:MAX_RESULTS]
    ]


class CulturalAIHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404, "File not found")
            return
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".png": "image/png",
        }.get(path.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            try:
                record_count = len(load_knowledge_base())
                initialize_history_database()
            except (OSError, sqlite3.Error, json.JSONDecodeError, ValueError) as error:
                self.send_json(500, {"error": f"Could not load cultural knowledge dataset: {error}"})
                return
            self.send_json(200, {
                "status": "ok",
                "dataset_entries": record_count,
                "speech_to_text": "browser",
                "local_whisper": whisper_configuration(),
                "text_to_speech": "browser",
                "translation_languages": sorted(SUPPORTED_LANGUAGES),
                "emotion_model": None,
                "configured_llm_providers": len(configured_provider_ids()),
            })
            return
        if parsed.path == "/api/models":
            try:
                self.send_json(200, models_status())
            except (OSError, json.JSONDecodeError, ValueError) as error:
                self.send_json(500, {"error": f"Could not load model and retrieval status: {error}"})
            return
        if parsed.path == "/api/history":
            try:
                self.send_json(200, {"analyses": list_analyses()})
            except sqlite3.Error as error:
                self.send_json(500, {"error": f"Could not read local analysis history: {error}"})
            return
        if parsed.path == "/api/dashboard":
            try:
                self.send_json(200, dashboard_data())
            except sqlite3.Error as error:
                self.send_json(500, {"error": f"Could not read local analysis history: {error}"})
            return

        try:
            records = load_knowledge_base()
            translations = load_translations()
        except (OSError, json.JSONDecodeError, ValueError) as error:
            self.send_json(500, {"error": f"Could not load cultural data: {error}"})
            return

        if parsed.path == "/api/categories":
            categories = sorted({record["intent"] for record in records})
            self.send_json(200, {"categories": categories, "record_count": len(records)})
            return

        if parsed.path == "/api/search":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0].strip()
            category = params.get("category", [""])[0].strip()
            language = params.get("language", ["en-IN"])[0].strip()
            if len(query) > MAX_QUERY_LENGTH:
                self.send_json(400, {"error": f"Search text must be {MAX_QUERY_LENGTH} characters or fewer."})
                return
            if language not in SUPPORTED_LANGUAGES:
                self.send_json(400, {"error": "Choose a supported response language."})
                return
            if category and category not in {record["intent"] for record in records}:
                self.send_json(400, {"error": "Choose a category from the available list."})
                return
            results = search_records(records, query, category, language, translations)
            self.send_json(200, {"query": query, "results": results})
            return

        if parsed.path in ("/", "/index.html"):
            self.send_file(WEB_ROOT / "index.html")
            return
        if parsed.path in ("/outputs/fig_intent_comparison.png", "/outputs/fig_pipeline_scores.png"):
            self.send_file(ROOT / unquote(parsed.path).lstrip("/"))
            return
        self.send_error(404, "Page not found")

    def do_POST(self):
        request_path = urlparse(self.path).path
        if request_path == "/api/transcribe":
            self.handle_transcription()
            return
        if request_path not in {"/api/ask", "/api/compare"}:
            self.send_error(404, "Page not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid request length."})
            return
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self.send_json(400, {"error": "Question request is empty or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_json(400, {"error": "Request must contain valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("question"), str):
            self.send_json(400, {"error": "Provide the transcribed question as text."})
            return

        question = payload["question"].strip()
        if not question or len(question) > MAX_QUERY_LENGTH:
            self.send_json(400, {"error": f"Question must be between 1 and {MAX_QUERY_LENGTH} characters."})
            return
        language = payload.get("language", "en-IN")
        if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
            self.send_json(400, {"error": "Choose a supported response language."})
            return
        if request_path == "/api/compare":
            selected = payload.get("providers")
            valid_provider_ids = set(PROVIDER_SPECS)
            if payload.get("allow_external") is not True:
                self.send_json(400, {"error": "Confirm that the question may be sent to the selected model providers."})
                return
            if (
                not isinstance(selected, list)
                or not selected
                or len(selected) > len(valid_provider_ids)
                or any(not isinstance(provider, str) or provider not in valid_provider_ids for provider in selected)
                or len(set(selected)) != len(selected)
            ):
                self.send_json(400, {"error": "Choose one or more distinct supported providers."})
                return
            try:
                retrieved = retrieve(question)
                grounded_prompt = build_grounded_prompt(question, language, retrieved)
                results = compare_providers(selected, grounded_prompt)
                successful = [item for item in results if item.get("status") == "success"]
                synthesis = None
                if successful:
                    synthesizer = successful[0]
                    source_outputs = "\n\n".join(
                        f'{item["name"]} ({item["model"]}):\n{item["response"][:2500]}'
                        for item in successful
                    )
                    synthesis_prompt = (
                        f"{grounded_prompt}\n\n"
                        "The following are responses from models that processed this input. "
                        "Synthesize a cautious final answer: point out uncertainty or disagreement, "
                        "and do not add cultural facts unsupported by the retrieved passages.\n\n"
                        f"{source_outputs}"
                    )
                    synthesis_result = run_provider(synthesizer["provider"], synthesis_prompt)
                    synthesis = {
                        "provider": synthesizer["provider"],
                        "name": synthesizer["name"],
                        "model": synthesizer["model"],
                        "status": synthesis_result.get("status"),
                        "latency_ms": synthesis_result.get("latency_ms"),
                    }
                    if synthesis_result.get("status") == "success":
                        synthesis["response"] = synthesis_result["response"]
                    else:
                        synthesis["error"] = synthesis_result.get("error", "Synthesis request failed.")
                self.send_json(200, {
                    "question": question,
                    "language": language,
                    "results": results,
                    "synthesis": synthesis,
                    "retrieved_sources": [item["source"] for item in retrieved],
                })
            except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as error:
                self.send_json(500, {"error": f"Could not prepare model comparison: {error}"})
            return

        try:
            voice_metrics = validate_voice_metrics(payload.get("voice_metrics"))
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        audio_filename = payload.get("audio_filename")
        if audio_filename is not None:
            if not isinstance(audio_filename, str) or len(audio_filename) > 255 or Path(audio_filename).name != audio_filename:
                self.send_json(400, {"error": "Audio filename must be a plain name no longer than 255 characters."})
                return
        use_llm = payload.get("use_llm", False)
        if not isinstance(use_llm, bool):
            self.send_json(400, {"error": "use_llm must be a boolean."})
            return
        requested_provider = payload.get("provider")
        if requested_provider is not None and (
            not isinstance(requested_provider, str) or requested_provider not in PROVIDER_SPECS
        ):
            self.send_json(400, {"error": "Choose a supported provider."})
            return
        if use_llm and payload.get("allow_external") is not True:
            self.send_json(400, {"error": "Confirm that the question may be sent to the selected model provider."})
            return

        try:
            records = load_knowledge_base()
            translations = load_translations()
            retrieved = retrieve(question)
        except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as error:
            self.send_json(500, {"error": f"Could not load cultural data: {error}"})
            return

        results = search_records(records, question, language=language, translations=translations)
        if results:
            best = results[0]
            answer = f'{best["title"]}: {best["text"]}'
            source = best["title"]
            category = best["category"]
        else:
            if retrieved:
                answer = retrieved[0]["text"]
                source = retrieved[0]["source"]
                category = ""
            else:
                answer = FALLBACK_LANGUAGE.get(
                    language,
                    "I couldn't find a matching answer in the cultural knowledge dataset. Try asking about a festival, food, clothing, music, dance, greeting or heritage site.",
                )
                source = ""
                category = ""
        ai_result = None
        if use_llm:
            ai_result = choose_llm_response(question, language, retrieved, requested_provider)
            if ai_result["status"] == "success":
                answer = ai_result["answer"]
                source = ", ".join(item["source"] for item in retrieved) if retrieved else "No relevant local passage retrieved"
        try:
            analysis_id = save_analysis(
                question, language, answer, source, category, voice_metrics, audio_filename
            )
        except sqlite3.Error as error:
            self.send_json(500, {"error": f"Could not save this analysis to local history: {error}"})
            return
        self.send_json(200, {
            "id": analysis_id,
            "transcript": question,
            "answer": answer,
            "source": source,
            "category": category,
            "language": language,
            "voice_metrics": voice_metrics,
            "audio_filename": audio_filename,
            "ai": ai_result or {"status": "not_requested"},
            "retrieved_sources": [item["source"] for item in retrieved],
            "emotion": {"status": "unavailable", "reason": "No validated speech-emotion model is installed."},
            "sarcasm": {"status": "not_assessed", "reason": "No validated sarcasm model is installed."},
            "humour": {"status": "not_assessed", "reason": "No validated humour model is installed."},
        })

    def handle_transcription(self):
        configuration = whisper_configuration()
        if not configuration["available"]:
            self.send_json(503, {
                "error": (
                    "Local Whisper is not available. Install Faster Whisper and set "
                    "AI_ENABLE_WHISPER=true in .env, then restart the server."
                ),
                "status": configuration["status"],
            })
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid audio request length."})
            return
        if content_length <= 0 or content_length > MAX_AUDIO_UPLOAD_BYTES:
            self.send_json(400, {"error": "Choose a non-empty audio file smaller than 20 MB."})
            return
        content_type = self.headers.get("Content-Type", "").lower()
        if not content_type.startswith("audio/") and content_type != "application/octet-stream":
            self.send_json(415, {"error": "Send an audio file using an audio content type."})
            return
        extension = self.headers.get("X-Audio-Extension", "").lower()
        if extension not in SUPPORTED_AUDIO_EXTENSIONS:
            self.send_json(400, {"error": "Use a WAV, MP3, M4A, OGG, WebM, or FLAC audio file."})
            return
        language = parse_qs(urlparse(self.path).query).get("language", ["en-IN"])[0]
        if language not in SUPPORTED_LANGUAGES:
            self.send_json(400, {"error": "Choose a supported speech language."})
            return
        audio_bytes = self.rfile.read(content_length)
        if len(audio_bytes) != content_length:
            self.send_json(400, {"error": "The audio upload was incomplete."})
            return
        try:
            result = transcribe_audio(audio_bytes, extension, language)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        except (RuntimeError, OSError) as error:
            self.send_json(503, {"error": f"Local Whisper transcription failed: {error}"})
            return
        self.send_json(200, {"status": "success", **result})

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/history":
            self.send_error(404, "Page not found")
            return
        try:
            payload_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid request length."})
            return
        if payload_length <= 0 or payload_length > MAX_REQUEST_BYTES:
            self.send_json(400, {"error": "Provide the analysis ID to delete."})
            return
        try:
            payload = json.loads(self.rfile.read(payload_length).decode("utf-8"))
            analysis_id = payload.get("id") if isinstance(payload, dict) else None
            if isinstance(analysis_id, bool) or not isinstance(analysis_id, int) or analysis_id <= 0:
                raise ValueError("Analysis ID must be a positive integer.")
            initialize_history_database()
            with closing(sqlite3.connect(HISTORY_DATABASE)) as connection, connection:
                cursor = connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
                connection.commit()
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self.send_json(400, {"error": f"Invalid history delete request: {error}"})
            return
        except sqlite3.Error as error:
            self.send_json(500, {"error": f"Could not delete the analysis: {error}"})
            return
        if cursor.rowcount == 0:
            self.send_json(404, {"error": "Analysis was not found in local history."})
            return
        self.send_json(200, {"deleted": analysis_id})

    def log_message(self, format_string, *args):
        print(f"{self.address_string()} - {format_string % args}")


def main():
    if not (WEB_ROOT / "index.html").is_file():
        raise FileNotFoundError(f"Website page not found: {WEB_ROOT / 'index.html'}")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), CulturalAIHandler)
    print(f"Website running at http://127.0.0.1:{PORT}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping website.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
