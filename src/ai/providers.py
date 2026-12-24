from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


PROVIDER_SPECS = {
    "openai": {
        "label": "OpenAI GPT",
        "key_env": "OPENAI_API_KEY",
        "enabled_env": "AI_ENABLE_OPENAI",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-4.1-mini",
    },
    "gemini": {
        "label": "Google Gemini",
        "key_env": "GEMINI_API_KEY",
        "enabled_env": "AI_ENABLE_GEMINI",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-2.5-flash",
    },
    "claude": {
        "label": "Anthropic Claude",
        "key_env": "ANTHROPIC_API_KEY",
        "enabled_env": "AI_ENABLE_CLAUDE",
        "model_env": "ANTHROPIC_MODEL",
        "default_model": "claude-sonnet-4-20250514",
    },
    "mistral": {
        "label": "Mistral",
        "key_env": "MISTRAL_API_KEY",
        "enabled_env": "AI_ENABLE_MISTRAL",
        "model_env": "MISTRAL_MODEL",
        "default_model": "mistral-small-latest",
    },
    "ollama": {
        "label": "Meta Llama via Ollama",
        "key_env": "",
        "enabled_env": "AI_ENABLE_OLLAMA",
        "model_env": "OLLAMA_MODEL",
        "default_model": "llama3.2",
    },
}

BASE_URL_ENV = {
    "openai": "OPENAI_BASE_URL",
    "gemini": "GEMINI_BASE_URL",
    "claude": "ANTHROPIC_BASE_URL",
    "mistral": "MISTRAL_BASE_URL",
    "ollama": "OLLAMA_HOST",
}

DEFAULT_BASE_URL = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "claude": "https://api.anthropic.com",
    "mistral": "https://api.mistral.ai/v1",
    "ollama": "http://127.0.0.1:11434",
}

SYSTEM_INSTRUCTION = (
    "You are a careful Indian cultural assistant. Answer in the requested output language. "
    "Use only the supplied retrieved cultural passages for cultural facts; do not invent "
    "customs or claim unsupported meanings. Say when the context is insufficient. Distinguish "
    "literal meaning from a possible contextual meaning. Do not diagnose emotion from voice "
    "measurements. Do not claim sarcasm, humour, or emotion unless a validated model supplied "
    "that result. Keep the answer concise and identify retrieved sources."
)
REQUEST_TIMEOUT_SECONDS = 35
MAX_RESPONSE_BYTES = 1_000_000


def _post_json(url, payload, headers):
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError("Provider response exceeded the size limit.")
            return json.loads(body.decode("utf-8"))
    except HTTPError as error:
        try:
            response_body = error.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")
            details = json.loads(response_body)
            message = details.get("error", {}).get("message") or details.get("message")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            message = None
        raise RuntimeError(str(message)[:400] if message else f"Provider returned HTTP {error.code}.") from None
    except URLError as error:
        raise RuntimeError(f"Could not reach provider: {error.reason}") from None
    except (TimeoutError, OSError) as error:
        raise RuntimeError(f"Provider request failed: {error}") from None
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Provider returned invalid JSON: {error}") from None


def provider_configuration():
    configuration = []
    for provider, spec in PROVIDER_SPECS.items():
        enabled = os.getenv(spec["enabled_env"], "").strip().lower() in {"1", "true", "yes", "on"}
        has_credentials = not spec["key_env"] or bool(os.getenv(spec["key_env"], "").strip())
        model = os.getenv(spec["model_env"], spec["default_model"]).strip()
        configured = enabled and has_credentials and bool(model)
        configuration.append({
            "id": provider,
            "name": spec["label"],
            "model": model,
            "credential_variable": spec["key_env"] or None,
            "enable_variable": spec["enabled_env"],
            "enabled": enabled,
            "credentials_configured": has_credentials,
            "available": configured,
            "status": "configured" if configured else (
                "credentials_missing" if enabled and not has_credentials else
                "disabled" if not enabled else "model_missing"
            ),
        })
    return configuration


def configured_provider_ids():
    return [provider["id"] for provider in provider_configuration() if provider["available"]]


def _provider_url(provider):
    base = os.getenv(BASE_URL_ENV[provider], DEFAULT_BASE_URL[provider]).rstrip("/")
    if provider == "gemini":
        model = os.getenv(PROVIDER_SPECS[provider]["model_env"], PROVIDER_SPECS[provider]["default_model"])
        return f"{base}/models/{quote(model, safe='.-')}:generateContent"
    if provider == "claude":
        return f"{base}/v1/messages"
    if provider == "ollama":
        return f"{base}/api/chat"
    return f"{base}/chat/completions"


def _request_provider(provider, prompt):
    spec = PROVIDER_SPECS[provider]
    model = os.getenv(spec["model_env"], spec["default_model"]).strip()
    user_message = {"role": "user", "content": prompt}
    if provider == "openai":
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                user_message,
            ],
            "temperature": 0.2,
            "max_completion_tokens": 500,
        }
        headers = {
            "Authorization": f"Bearer {os.environ[spec['key_env']]}",
            "Content-Type": "application/json",
        }
    elif provider == "gemini":
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 500},
        }
        url = f"{_provider_url(provider)}?key={quote(os.environ[spec['key_env']], safe='')}"
        result = _post_json(url, payload, {"Content-Type": "application/json"})
        candidates = result.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "\n".join(part.get("text", "") for part in parts if isinstance(part.get("text"), str)).strip()
        if not text:
            raise RuntimeError("Gemini returned no text candidate.")
        return text
    elif provider == "claude":
        payload = {
            "model": model,
            "max_tokens": 500,
            "system": SYSTEM_INSTRUCTION,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "x-api-key": os.environ[spec["key_env"]],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
    elif provider == "ollama":
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                user_message,
            ],
            "options": {"temperature": 0.2},
        }
        headers = {"Content-Type": "application/json"}
    else:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                user_message,
            ],
            "temperature": 0.2,
            "max_tokens": 500,
        }
        headers = {
            "Authorization": f"Bearer {os.environ[spec['key_env']]}",
            "Content-Type": "application/json",
        }

    result = _post_json(_provider_url(provider), payload, headers)
    if provider == "claude":
        content = result.get("content", [])
        text = "\n".join(block.get("text", "") for block in content if block.get("type") == "text").strip()
    elif provider == "ollama":
        text = result.get("message", {}).get("content", "").strip()
    else:
        choices = result.get("choices", [])
        text = choices[0].get("message", {}).get("content", "").strip() if choices else ""
    if not text:
        raise RuntimeError(f"{spec['label']} returned no text.")
    return text


def run_provider(provider, prompt):
    spec = PROVIDER_SPECS.get(provider)
    if not spec:
        return {"provider": provider, "status": "not_supported", "error": "Provider is not supported."}
    config = next(item for item in provider_configuration() if item["id"] == provider)
    if not config["available"]:
        reason = "Provider is disabled." if not config["enabled"] else "Provider credentials are not configured."
        return {
            "provider": provider,
            "name": spec["label"],
            "model": config["model"],
            "status": "not_configured",
            "error": reason,
        }
    started = time.perf_counter()
    try:
        response = _request_provider(provider, prompt)
    except (RuntimeError, ValueError, KeyError) as error:
        return {
            "provider": provider,
            "name": spec["label"],
            "model": config["model"],
            "status": "error",
            "error": str(error)[:500],
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
    return {
        "provider": provider,
        "name": spec["label"],
        "model": config["model"],
        "status": "success",
        "response": response,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }


def compare_providers(providers, prompt):
    results = {}
    with ThreadPoolExecutor(max_workers=min(len(providers), 5)) as executor:
        futures = {executor.submit(run_provider, provider, prompt): provider for provider in providers}
        for future in as_completed(futures):
            provider = futures[future]
            try:
                results[provider] = future.result()
            except Exception as error:
                results[provider] = {
                    "provider": provider,
                    "name": PROVIDER_SPECS.get(provider, {}).get("label", provider),
                    "status": "error",
                    "error": str(error)[:500],
                }
    return [results[provider] for provider in providers]
