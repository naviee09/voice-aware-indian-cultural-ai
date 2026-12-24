import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("voice_web_app", ROOT / "src" / "web_app.py")
web_app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(web_app)
from ai import providers, rag


class VoiceAssistantApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_directory = tempfile.TemporaryDirectory()
        cls.original_database = web_app.HISTORY_DATABASE
        web_app.HISTORY_DATABASE = Path(cls.temp_directory.name) / "history.sqlite3"
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.CulturalAIHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server_thread.join()
        web_app.HISTORY_DATABASE = cls.original_database
        cls.temp_directory.cleanup()

    def request_json(self, path, method="GET", payload=None):
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8") if payload is not None else None
        request = Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"} if body else {},
            method=method,
        )
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))
        with response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def request_raw(self, path, body, headers, method="POST"):
        request = Request(self.base_url + path, data=body, headers=headers, method=method)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))
        with response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def test_native_script_search_returns_localized_answer(self):
        status, response = self.request_json(
            "/api/ask",
            "POST",
            {"question": "தீபாவளி", "language": "ta-IN"},
        )
        self.assertEqual(status, 200)
        self.assertIn("தீபாவளி", response["answer"])
        self.assertEqual(response["language"], "ta-IN")
        self.assertEqual(response["emotion"]["status"], "unavailable")

    def test_analysis_history_persists_metrics_and_supports_delete(self):
        status, saved = self.request_json(
            "/api/ask",
            "POST",
            {
                "question": "What is Diwali?",
                "language": "en-IN",
                "audio_filename": "question.webm",
                "voice_metrics": {
                    "duration_s": 2.5,
                    "pace_words_per_minute": 48,
                    "average_pitch_hz": 165,
                    "rms_dbfs": -18.4,
                },
            },
        )
        self.assertEqual(status, 200)
        status, history = self.request_json("/api/history")
        self.assertEqual(status, 200)
        self.assertEqual(history["analyses"][0]["id"], saved["id"])
        self.assertEqual(history["analyses"][0]["audio_filename"], "question.webm")
        self.assertEqual(history["analyses"][0]["voice_metrics"]["average_pitch_hz"], 165.0)
        status, dashboard = self.request_json("/api/dashboard")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(dashboard["total_analyses"], 1)
        status, deleted = self.request_json(
            "/api/history",
            "DELETE",
            {"id": saved["id"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(deleted["deleted"], saved["id"])

    def test_rejects_invalid_metrics_and_path_like_audio_filename(self):
        status, _ = self.request_json(
            "/api/ask",
            "POST",
            {"question": "Diwali", "voice_metrics": {"rms_dbfs": 20}},
        )
        self.assertEqual(status, 400)
        status, _ = self.request_json(
            "/api/ask",
            "POST",
            {"question": "Diwali", "audio_filename": "..\\private.wav"},
        )
        self.assertEqual(status, 400)

    def test_model_status_exposes_local_retrieval_without_secrets(self):
        status, response = self.request_json("/api/models")
        self.assertEqual(status, 200)
        self.assertEqual(response["retrieval"]["status"], "active")
        self.assertGreater(response["retrieval"]["documents"], 0)
        self.assertEqual(response["retrieval"]["embeddings"], "not_configured")
        self.assertNotIn("test-key-not-a-secret", json.dumps(response))

    def test_local_whisper_transcription_requires_configuration(self):
        with patch.object(web_app, "whisper_configuration", return_value={
            "enabled": False,
            "installed": True,
            "model": "small",
            "available": False,
            "status": "disabled",
        }):
            status, response = self.request_raw(
                "/api/transcribe?language=en-IN",
                b"audio",
                {
                    "Content-Type": "audio/wav",
                    "X-Audio-Extension": ".wav",
                },
            )
        self.assertEqual(status, 503)
        self.assertIn("Local Whisper is not available", response["error"])

    def test_local_whisper_transcription_returns_only_inference_result(self):
        configuration = {
            "enabled": True,
            "installed": True,
            "model": "small",
            "available": True,
            "status": "configured",
        }
        transcription = {
            "transcript": "Namaskaram",
            "model": "small",
            "language": "te",
            "language_probability": 0.94,
        }
        with patch.object(web_app, "whisper_configuration", return_value=configuration), patch.object(
            web_app, "transcribe_audio", return_value=transcription
        ) as transcribe:
            status, response = self.request_raw(
                "/api/transcribe?language=te-IN",
                b"audio",
                {
                    "Content-Type": "audio/wav",
                    "X-Audio-Extension": ".wav",
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["transcript"], "Namaskaram")
        self.assertEqual(transcribe.call_args.args[0], b"audio")
        self.assertEqual(transcribe.call_args.args[2], "te-IN")

    def test_rag_retrieves_telugu_expression_from_local_context(self):
        results = rag.retrieve("What does బాగుంది mean in Telugu?")
        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "te_expression_baagundi")

    def test_requested_vector_rag_does_not_silently_fall_back_without_packages(self):
        configuration = {
            "enabled": True,
            "installed": False,
            "model": "multilingual-test",
            "available": False,
            "status": "dependencies_missing",
        }
        with patch.dict(os.environ, {"AI_ENABLE_VECTOR_RAG": "true"}), patch.object(
            rag, "vector_rag_configuration", return_value=configuration
        ):
            with self.assertRaisesRegex(RuntimeError, "Sentence Transformers and FAISS"):
                rag.retrieve("greeting")

    def test_llm_request_requires_explicit_external_consent(self):
        status, response = self.request_json(
            "/api/ask",
            "POST",
            {"question": "What is Diwali?", "use_llm": True},
        )
        self.assertEqual(status, 400)
        self.assertIn("Confirm", response["error"])

    def test_consented_llm_request_returns_only_the_real_provider_response(self):
        settings = {
            "AI_ENABLE_OPENAI": "true",
            "OPENAI_API_KEY": "test-key-not-a-secret",
        }
        successful_call = {
            "provider": "openai",
            "name": "OpenAI GPT",
            "model": "gpt-test",
            "status": "success",
            "response": "A real mocked provider response.",
            "latency_ms": 12,
        }
        with patch.dict(os.environ, settings), patch.object(
            web_app, "run_provider", return_value=successful_call
        ):
            status, response = self.request_json(
                "/api/ask",
                "POST",
                {
                    "question": "What is Diwali?",
                    "language": "en-IN",
                    "use_llm": True,
                    "provider": "openai",
                    "allow_external": True,
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(response["ai"]["status"], "success")
        self.assertEqual(response["answer"], successful_call["response"])
        self.assertIn("provider", response["ai"])

    def test_comparison_uses_selected_providers_and_actual_synthesis_status(self):
        settings = {
            "AI_ENABLE_GEMINI": "true",
            "GEMINI_API_KEY": "test-key-not-a-secret",
        }
        model_results = [{
            "provider": "gemini",
            "name": "Google Gemini",
            "model": "gemini-test",
            "status": "success",
            "response": "Provider result.",
            "latency_ms": 20,
        }]
        synthesis_result = {
            "provider": "gemini",
            "name": "Google Gemini",
            "model": "gemini-test",
            "status": "success",
            "response": "Synthesized provider result.",
            "latency_ms": 15,
        }
        with patch.dict(os.environ, settings), patch.object(
            web_app, "compare_providers", return_value=model_results
        ) as compare, patch.object(web_app, "run_provider", return_value=synthesis_result):
            status, response = self.request_json(
                "/api/compare",
                "POST",
                {
                    "question": "What is Diwali?",
                    "language": "en-IN",
                    "providers": ["gemini"],
                    "allow_external": True,
                },
            )
        self.assertEqual(status, 200)
        compare.assert_called_once()
        self.assertEqual(compare.call_args.args[0], ["gemini"])
        self.assertEqual(response["results"][0]["response"], "Provider result.")
        self.assertEqual(response["synthesis"]["response"], "Synthesized provider result.")


class ProviderAdapterTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _limit):
            return self.payload

    def test_openai_adapter_parses_real_chat_completion_shape(self):
        payload = json.dumps({
            "choices": [{"message": {"content": "A response from the mocked API."}}],
        }).encode("utf-8")
        settings = {
            "AI_ENABLE_OPENAI": "true",
            "OPENAI_API_KEY": "test-key-not-a-secret",
            "OPENAI_MODEL": "gpt-test",
        }
        with patch.dict(os.environ, settings), patch(
            "ai.providers.urlopen",
            return_value=self.FakeResponse(payload),
        ) as request:
            result = providers.run_provider("openai", "Explain a greeting.")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["response"], "A response from the mocked API.")
        sent_request = request.call_args.args[0]
        self.assertIn("Bearer test-key-not-a-secret", sent_request.get_header("Authorization"))
        request_payload = json.loads(sent_request.data.decode("utf-8"))
        self.assertEqual(request_payload["model"], "gpt-test")

    def test_all_provider_adapters_parse_their_response_shapes(self):
        cases = [
            (
                "gemini",
                {"AI_ENABLE_GEMINI": "true", "GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test"},
                {"candidates": [{"content": {"parts": [{"text": "Gemini response."}]}}]},
                "Gemini response.",
            ),
            (
                "claude",
                {"AI_ENABLE_CLAUDE": "true", "ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_MODEL": "claude-test"},
                {"content": [{"type": "text", "text": "Claude response."}]},
                "Claude response.",
            ),
            (
                "mistral",
                {"AI_ENABLE_MISTRAL": "true", "MISTRAL_API_KEY": "test-key", "MISTRAL_MODEL": "mistral-test"},
                {"choices": [{"message": {"content": "Mistral response."}}]},
                "Mistral response.",
            ),
            (
                "ollama",
                {"AI_ENABLE_OLLAMA": "true", "OLLAMA_MODEL": "llama-test"},
                {"message": {"content": "Local Llama response."}},
                "Local Llama response.",
            ),
        ]
        for provider, settings, response_payload, expected in cases:
            with self.subTest(provider=provider), patch.dict(os.environ, settings), patch(
                "ai.providers.urlopen",
                return_value=self.FakeResponse(json.dumps(response_payload).encode("utf-8")),
            ):
                result = providers.run_provider(provider, "Explain the phrase.")
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["response"], expected)

    def test_orchestrator_uses_configured_fallback_only_after_primary_fails(self):
        settings = {
            "AI_ENABLE_OPENAI": "true",
            "OPENAI_API_KEY": "test-key",
            "AI_ENABLE_MISTRAL": "true",
            "MISTRAL_API_KEY": "test-key",
            "AI_PREFERRED_PROVIDER": "openai",
            "AI_FALLBACK_PROVIDERS": "mistral",
        }
        failed = {"provider": "openai", "status": "error", "error": "rate limited"}
        successful = {
            "provider": "mistral",
            "model": "mistral-test",
            "latency_ms": 8,
            "status": "success",
            "response": "Fallback response.",
        }
        with patch.dict(os.environ, settings), patch.object(
            web_app, "run_provider", side_effect=[failed, successful]
        ) as call:
            result = web_app.choose_llm_response("What is Diwali?", "en-IN", [])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["provider"], "mistral")
        self.assertEqual([item.args[0] for item in call.call_args_list], ["openai", "mistral"])


if __name__ == "__main__":
    unittest.main()
