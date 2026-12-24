# Voice-Aware Indian Cultural AI — Reproducible Implementation

## What this package does
This is a lightweight, fully reproducible research prototype for a voice-aware Indian cultural assistant. It contains:
1. a multilingual-aware routing layer,
2. a text intent classifier,
3. a TF-IDF cultural knowledge retriever,
4. a dependency-light voice front-end that extracts audio statistics when a WAV file is supplied,
5. deterministic benchmark data,
6. scripts that regenerate the exact graphs and metrics reported in the paper.

The default benchmark does **not** require a GPU, external API, proprietary model, or paid service.

## Environment
Python 3.10+ is recommended.

## First run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/pipeline.py
```

Expected results are deterministic up to tiny floating-point differences. The script writes:
- `outputs/metrics.csv`
- `outputs/fig_intent_comparison.png`
- `outputs/fig_pipeline_scores.png`

## Run the voice assistant website
The app is a Python-standard-library backend with a responsive browser frontend. It provides browser speech recognition/synthesis, dataset-backed cultural answers, curated response translations for English, Hindi, Tamil, Telugu, Kannada and Bengali, local audio-file measurements, a same-words recording comparison, dashboard and persistent SQLite history. Optional Faster Whisper local transcription and LLM API providers require explicit configuration; the default site works without installing them.

From the project folder, run:
```bash
python src/web_app.py
```
Then open `http://127.0.0.1:8000` in a current version of Chrome or Edge. Keep the terminal window open while using the site; press `Ctrl+C` there to stop the server. Allow microphone access, choose the language you will speak, then tap **Speak**. The browser returns a transcript; the local backend searches the cultural knowledge base and returns a curated answer in the chosen language; the browser reads the answer aloud if a matching speech voice is installed. You can also type or edit a transcript.

Browser speech recognition may use that browser's online service. If it reports a network error and local Whisper is configured, the microphone button switches to a local recording; tap **Stop** when finished to transcribe through Whisper on this computer. If browser recognition is unavailable, the microphone can start local Whisper recording directly. This recording is sent only to the local backend for inference and is not saved or sent to an LLM provider. Select the input language before recording; script detection can adjust the answer language after transcription but cannot make speech recognition language-independent. Translations are curated for the finite dataset, not open-ended machine translation. Microphone recordings are held temporarily in the browser for playback/comparison and are not stored in SQLite. Audio files are decoded locally by the browser; WAV, MP3, WebM, OGG, M4A and FLAC support depends on that browser's decoder. Optional Faster Whisper transcription sends a selected audio file only to the local backend after the user clicks its button; the temporary server file is deleted after inference. History stores only the transcript, answer, selected language, topic, optional audio filename and measured voice metrics.

The app measures speaking pace, average pitch and RMS recording level from actual microphone or selected audio samples. These measurements are not emotion recognition. Emotion, sarcasm, humour, and politeness classification remain unavailable/not assessed: no validated model for them is wired in. Do not treat acoustic measurements as psychological conclusions.

### Browser/app features
- Dashboard with saved analysis count, frequent dataset topic and recent history.
- Voice analysis with editable text fallback, local audio playback, response translation and browser text-to-speech.
- Optional local Whisper transcription of selected audio, only when Faster Whisper is installed and explicitly enabled.
- Local audio measurement for browser-decodable files (up to 20 MB and 10 minutes).
- Same Words, Different Feelings comparison for the last two live recordings, including side-by-side playback and measured cue differences.
- SQLite analysis history with per-entry deletion.
- About page listing implemented and unavailable model-based capabilities.

Run the backend API and history tests with:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Data
`data/benchmark_queries.csv` is a small reproducible benchmark created from transparent templates. It is bundled so the package runs immediately.

`data/cultural_kb.json` is a curated, non-sensitive cultural knowledge base used for retrieval evaluation.

For a research-scale extension, use:
- IndicSUPERB / Kathbath for Indian-language speech evaluation.
- FLEURS for multilingual ASR/LID evaluation.
- Bhasha-Abhijnaanam for native and Romanized Indic language identification.
- Dakshina for Romanized/native-script handling.
- IndicVoices for larger Indian speech experiments.

The public datasets are not redistributed in this ZIP. Download them from their official project pages and adapt the loaders as described in `DATASETS.md`.

## Optional multi-model AI and cultural retrieval

The website keeps the browser speech workflow and adds an opt-in model lab. Provider adapters use the providers' HTTPS APIs from the Python backend; API keys are never sent to the browser. All providers default to disabled. Configure one or more providers, select the model in the UI, and affirm the per-request consent before any transcript or retrieved cultural passages are sent outside your computer. Audio recordings and voice measurements are not sent to these APIs.

1. Copy `.env.example` to `.env` in the project folder.
2. Set the API key for the provider you intend to use, set its `AI_ENABLE_...=true`, and optionally override its model ID.
3. Optionally set `AI_PREFERRED_PROVIDER` and a comma-separated `AI_FALLBACK_PROVIDERS` list. Fallbacks are tried in that order; an explicitly selected provider in Voice Analysis is not silently replaced.
4. Restart `python src/web_app.py`, open the **Model lab** page, and verify that the provider is shown as configured. Configuration is not proof of API connectivity: a model is shown as successful only after it returns a response.

Example PowerShell setup for one provider (edit `.env`; do not commit it):

```text
AI_ENABLE_OPENAI=true
OPENAI_API_KEY=your-provider-key
AI_PREFERRED_PROVIDER=openai
```

`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `MISTRAL_API_KEY` are the corresponding secrets. The API adapters and defaults are:

| Provider shown in the app | Key / enable flag | Default model | Actual call |
|---|---|---|---|
| OpenAI GPT | `OPENAI_API_KEY` / `AI_ENABLE_OPENAI` | `gpt-4.1-mini` | OpenAI chat completions |
| Google Gemini | `GEMINI_API_KEY` / `AI_ENABLE_GEMINI` | `gemini-2.5-flash` | Gemini `generateContent` |
| Anthropic Claude | `ANTHROPIC_API_KEY` / `AI_ENABLE_CLAUDE` | `claude-sonnet-4-20250514` | Anthropic Messages |
| Mistral | `MISTRAL_API_KEY` / `AI_ENABLE_MISTRAL` | `mistral-small-latest` | Mistral chat completions |
| Meta Llama via Ollama | Ollama server / `AI_ENABLE_OLLAMA` | `llama3.2` | Local Ollama `/api/chat` |

Model IDs can change or vary by account; override `OPENAI_MODEL`, `GEMINI_MODEL`, `ANTHROPIC_MODEL`, `MISTRAL_MODEL`, or `OLLAMA_MODEL` as needed. API errors, including invalid model IDs, authentication failures, and rate limits, are shown as failures; they are not replaced with invented model answers. For local Llama, install Ollama separately, run `ollama pull llama3.2`, set `AI_ENABLE_OLLAMA=true`, and keep Ollama running at `OLLAMA_HOST` (defaults to `http://127.0.0.1:11434`).

**Model lab comparison:** select the providers to compare and grant consent. Only checked, configured providers are called; unavailable ones are disabled in the selector. Each successful provider displays its actual name, model, response, and latency. If at least one succeeds, the first successful selected provider receives one additional synthesis request for the combined interpretation. This may incur provider charges. Emotion, sarcasm, humour, and translation quality are not assigned fabricated scores.

**Optional local Whisper:** install `.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt`, set `AI_ENABLE_WHISPER=true` in `.env`, then restart the web server. The first transcription downloads the configured multilingual model weights (default `WHISPER_MODEL=small`) if they are not cached. In Voice Analysis, choose a local audio file and click **Transcribe with local Whisper**; the file goes to the local backend only and is removed after inference. This is separate from the browser speech recognition API.

**RAG scope:** by default, retrieval runs locally using BM25 over the bundled cultural knowledge base, its curated translations, and the Telugu/Indian phrase notes in `data/cultural_context.json`. Optionally, install `.\.venv\Scripts\python.exe -m pip install -r requirements-vector.txt`, set `AI_ENABLE_VECTOR_RAG=true`, and restart to use a multilingual Sentence Transformers checkpoint with a FAISS exact-cosine index. `RAG_EMBEDDING_MODEL` selects the checkpoint; the default is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. The first vector query downloads the checkpoint if it is not cached. If vector retrieval is requested but dependencies are missing, the API reports a configuration error rather than silently pretending BM25 ran. In either mode, the top passages are included in opted-in LLM prompts and the system instruction asks the LLM to stay grounded and express uncertainty. Orchestration is implemented directly in this small project, not through LangChain/LlamaIndex.

**Not integrated as model inference:** wav2vec2, HuBERT, BERT, IndicBERT, XLM-RoBERTa, emotion/sarcasm/humour classifiers, and general-purpose machine translation do not currently have inference pipelines in this project. Faster Whisper and Sentence Transformers + FAISS are optional real local pipelines; both are disabled by default and require optional packages and model weights. The Model lab reports package/configuration status separately from a successful inference; installing a Python package alone does not activate a model. Browser speech recognition and synthesis remain browser features, not these local models.

## File map
- `src/pipeline.py` — complete benchmark and graph generator.
- `src/web_app.py` — local web server, dataset search, model status, and explicit-consent APIs.
- `src/ai/providers.py` — optional server-side LLM API adapters and task-based routing.
- `src/ai/rag.py` — local BM25 retrieval and grounded prompt assembly.
- `src/ai/speech.py` — optional local Faster Whisper transcription pipeline.
- `requirements-models.txt` — opt-in Faster Whisper dependency; not installed by the default setup.
- `requirements-vector.txt` — opt-in Sentence Transformers and FAISS dependencies for semantic RAG.
- `web/index.html` — responsive voice frontend, provider management, and model comparison dashboard.
- `outputs/voice_history.sqlite3` — created on first app run; local transcripts and analysis metadata.
- `data/benchmark_queries.csv` — reproducible evaluation set.
- `data/cultural_kb.json` — cultural retrieval corpus.
- `data/cultural_kb_translations.json` — curated Hindi, Tamil, Telugu, Kannada and Bengali answer translations.
- `data/cultural_context.json` — curated Telugu expression and Indian greeting context notes.
- `outputs/` — generated paper figures and metrics.
- `tests/test_web_app.py` — API, translation, validation and SQLite history tests.
- `DATASETS.md` — public dataset sources and recommended usage.
- `LICENSE` — MIT license for the implementation.

## Reproducibility note
The paper reports results from the exact deterministic benchmark shipped in this package. No result is presented as a result on an external public dataset unless explicitly labelled as a literature comparison.
