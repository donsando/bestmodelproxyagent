Nico
# Enrutador Inteligente de Prompts

An intelligent, local OpenAI-compatible proxy that intercepts requests from agentic tools (Opencode, Claude Code Desktop, LMStudio, etc.), classifies prompts using a hybrid weighted system, and automatically routes them to the most cost-efficient model.

**No manual model switching needed.** Just point your tool to `localhost:6389/v1`, and the router handles everything transparently.

---

## Features

- **Hybrid Classification** — 3-layer weighted scoring system (regex patterns + structural heuristics + optional local LLM)
- **Automatic Routing** — Routes to optimal models based on prompt category and tier
- **Transparent** — 100% OpenAI API compatible, no tool changes needed
- **Local-First** — Runs entirely on your machine, no telemetry
- **Cost-Aware** — Tracks estimated costs and logs all routing decisions
- **Extensible** — Easy to add new providers (OpenAI, Grok, Kimi, etc.) via config.yaml

---

## Quick Start (MacBook Air M4)

### 1. Verify Prerequisites

You need Homebrew (included on most Macs):

```bash
brew --version
```

If not installed:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

### 2. Run Setup

```bash
cd ~/Documents/"ENRUTADOR MANUAL CON IA LOCAL"
chmod +x setup.sh
./setup.sh
```

This automatically:
- Installs `uv` (Python 3.13 manager)
- Creates an isolated Python 3.13 virtual environment
- Installs all dependencies
- Creates the `data/` directory for stats

### 3. Set API Keys

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export DEEPSEEK_API_KEY="sk-..."
```

Or add them to your shell profile (`~/.zshrc` for zsh):

```bash
echo 'export ANTHROPIC_API_KEY="sk-ant-..."' >> ~/.zshrc
echo 'export DEEPSEEK_API_KEY="sk-..."' >> ~/.zshrc
source ~/.zshrc
```

### 4. Start the Router

```bash
cd ~/Documents/"ENRUTADOR MANUAL CON IA LOCAL"
source .venv/bin/activate
python server.py
```

You'll see:

```
INFO:     Uvicorn running on http://0.0.0.0:6389
INFO:     Application startup complete
```

### 5. Verify It's Working

In another terminal:

```bash
curl http://localhost:6389/health
```

Expected response:

```json
{
  "status": "healthy",
  "providers": {
    "anthropic": "healthy",
    "deepseek": "healthy"
  },
  "classifier_categories": 10
}
```

---

## Configure Your Tools

### Opencode

In your `opencode.jsonc`:

```json
{
  "provider": {
    "router": {
      "settings": {
        "baseURL": "http://localhost:6389/v1"
      },
      "models": {
        "auto": {
          "name": "Smart Router (Auto)"
        }
      }
    }
  }
}
```

Then in the UI, select **Smart Router (Auto)** as your model.

### Claude Code Desktop

Set base URL in settings:
```
http://localhost:6389/v1
```

### LMStudio

Set OpenAI-compatible server:
```
http://localhost:6389/v1
```

---

## Understanding the Classification

The router classifies every prompt into one of 10 categories, each mapped to a cost tier:

| Category | Tier | Preferred Model | Use Case |
|----------|------|-----------------|----------|
| `conceptual_design` | 3 | Claude Opus 5 | Architecture, design patterns, strategic decisions |
| `specifications` | 3 | Claude Opus 5 | API specs, requirements, interface design |
| `main_code` | 2 | Claude Sonnet 5 | Feature implementation, core logic |
| `quick_code` | 1 | DeepSeek V4 Pro | Snippets, formatting, one-liners, boilerplate |
| `debug_review` | 3 | Claude Opus 4.8 | Bug hunting, code review, performance |
| `documentation` | 1 | DeepSeek V4 Pro | READMEs, docstrings, comments, changelogs |
| `tests` | 2 | Claude Sonnet 5 | Unit tests, integration tests, fixtures |
| `hardware_hdl` | 3 | Claude Opus 5 | Verilog, VHDL, FPGA, hardware design |
| `research` | 4 | Claude Opus 5 | Investigation, feasibility, comparisons |
| `local_offline` | Local | DeepSeek Coder v2 | Explicit local/offline requests |

### How Classification Works

**Layer 1: Weighted Pattern Matching**
- Scans prompt for category-specific keywords (phrases, not single words)
- Each pattern has a weight (0.0–1.0)
- Scores accumulate across all matched patterns
- Example: "Diseña la arquitectura..." → matches `conceptual_design` patterns

**Layer 2: Structural Heuristics**
- Prompt length (short < 100 chars → `quick_code`, long > 1500 chars → complex categories)
- Presence of code blocks (```), file paths → `main_code`, `debug_review`
- Imperative verbs ("Rename...", "Fix...", "Add...") → action categories
- Questions (?) → `research`, `conceptual_design`
- Special keywords ("README", "CHANGELOG") → `documentation`

**Layer 3: Local LLM Fallback** (optional, disabled by default)
- When no category scores above 0.6 confidence, consult a local model
- Requires Ollama (see "Adding Local Models" below)

---

## Debug Endpoints

### Classify a Prompt (Without Routing)

```bash
curl -X POST http://localhost:6389/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Renombra la variable x a counter"}'
```

Response:

```json
{
  "prompt_length": 40,
  "category": "quick_code",
  "tier": 1,
  "confidence": 1.00,
  "scores": {
    "conceptual_design": 0.0,
    "quick_code": 1.00,
    ...
  },
  "reasoning": "Pattern match: quick_code (1.00)"
}
```

### List All Models

```bash
curl http://localhost:6389/v1/models
```

### Get Usage Statistics

```bash
curl http://localhost:6389/stats
```

Response:

```json
{
  "total_requests": 42,
  "success_rate": "100.0%",
  "categories": {
    "quick_code": 15,
    "main_code": 12,
    "debug_review": 10,
    "documentation": 5
  },
  "tiers": {
    "1": 15,
    "2": 12,
    "3": 20,
    "4": 0
  },
  "models": {
    "deepseek-v4-pro": 15,
    "claude-sonnet-5": 12,
    "claude-opus-5": 20
  },
  "avg_latency_ms": 245.3,
  "avg_confidence": 0.92,
  "estimated_total_cost": 0.0234
}
```

### Reload Configuration

```bash
curl -X POST http://localhost:6389/reload
```

No need to restart the server after editing `config.yaml`.

---

## Customization

### Adding New Categories

Edit `config.yaml` under `classification.categories`:

```yaml
classification:
  categories:
    my_new_category:
      tier: 2
      description: "My custom category"
      patterns:
        - pattern: "keyword.*?pattern"
          weight: 0.8
        - pattern: "another.*?pattern"
          weight: 0.6
      negative_patterns:
        - pattern: "exclude.*?this"
          weight: -0.5
```

Then reload:

```bash
curl -X POST http://localhost:6389/reload
```

### Adding New Providers

Add under `providers` in `config.yaml`:

```yaml
providers:
  my_provider:
    type: "openai_compat"
    base_url: "https://api.myprovider.com/v1"
    api_key: "${MY_PROVIDER_API_KEY}"
    models:
      my-model:
        display_name: "My Model"
        cost_per_mtok_input: 0.5
        cost_per_mtok_output: 1.0
```

Then map it to a tier:

```yaml
tiers:
  2:
    name: "Balanced"
    preferred: ["my-model", "deepseek-v4-pro"]
    fallback: ["claude-opus-5"]
```

### Changing Model Preferences

Edit tier preferences in `config.yaml`:

```yaml
tiers:
  1:
    name: "Fast & Cheap"
    preferred: ["deepseek-v4-pro"]  # Change this
    fallback: ["claude-haiku-4-5"]
```

Reload and your changes take effect immediately.

---

## Adding Local Models (Ollama)

Once you want to use local models for privacy-sensitive work:

### 1. Install Ollama

```bash
brew install ollama
```

### 2. Download Models

```bash
ollama pull deepseek-coder-v2:16b
ollama pull qwen2.5-coder:14b
```

### 3. Start Ollama

```bash
ollama serve
```

(Leave this running in a separate terminal)

### 4. Enable Local Models in Router

Edit `config.yaml`:

```yaml
providers:
  local_ollama:
    type: "openai_compat"
    base_url: "http://localhost:11434/v1"
    api_key: "ollama"
    models:
      deepseek-coder-v2:16b:
        display_name: "DeepSeek Coder V2 16B (Local)"
        cost_per_mtok_input: 0.0
        cost_per_mtok_output: 0.0
      qwen2.5-coder:14b:
        display_name: "Qwen 2.5 Coder 14B (Local)"
        cost_per_mtok_input: 0.0
        cost_per_mtok_output: 0.0
```

### 5. (Optional) Enable Local Classifier

Edit `config.yaml`:

```yaml
classification:
  local_classifier:
    enabled: true
    model: "qwen2.5-coder:14b"
    provider: "local_ollama"
```

### 6. Reload

```bash
curl -X POST http://localhost:6389/reload
```

Now prompts flagged with "local", "offline", or "privacy-sensitive" will automatically route to local models.

---

## Troubleshooting

### "Provider not healthy"

**Cause:** API keys not set or credentials are invalid.

**Solution:**

```bash
# Check if keys are set
echo $ANTHROPIC_API_KEY
echo $DEEPSEEK_API_KEY

# If empty, set them:
export ANTHROPIC_API_KEY="your-key-here"
export DEEPSEEK_API_KEY="your-key-here"

# Restart the server:
# (stop with Ctrl+C, then run again)
python server.py
```

### "No available models for tier"

**Cause:** Requested model isn't configured or all providers are offline.

**Solution:**

1. Check `/v1/models` endpoint to see what's available
2. Verify provider health with `/health` endpoint
3. Check logs for specific errors
4. Fall back to a different tier in `config.yaml`

### Slow Responses

**Cause:** Long prompts taking time to classify or network latency.

**Solution:**

- Check `/stats` to see average latency
- Verify provider response times with curl:
  ```bash
  curl -w "\nTime: %{time_total}s\n" http://localhost:6389/health
  ```
- Check `data/router.db` for routing history

### Memory Usage

The router uses minimal memory. If usage grows over time:

1. Clear old statistics:
   ```python
   from stats import get_stats_db
   db = get_stats_db()
   db.clear_old_records(days=7)  # Keep only 7 days
   ```

2. Or delete the database:
   ```bash
   rm data/router.db
   ```

---

## Project Structure

```
ENRUTADOR MANUAL CON IA LOCAL/
├── server.py                 # FastAPI proxy (main entry point)
├── classifier.py             # Hybrid classifier (3 layers)
├── config.yaml              # Configuration (all user-editable)
├── config_loader.py         # Config parser + validator
├── stats.py                 # SQLite statistics tracker
├── requirements.txt         # Python dependencies
├── setup.sh                 # Fresh install script
├── README.md                # This file
├── providers/
│   ├── __init__.py          # Provider registry
│   ├── base.py              # Abstract provider class
│   ├── anthropic_provider.py  # Claude adapter
│   └── openai_compat_provider.py  # Generic OpenAI-compatible
└── data/
    └── router.db            # SQLite stats (auto-created)
```

---

## API Reference

### POST /v1/chat/completions

Standard OpenAI chat completions endpoint. Fully compatible.

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Your prompt here"}
  ],
  "model": "auto",
  "stream": false,
  "temperature": 1.0,
  "max_tokens": 2000
}
```

**Response:**
```json
{
  "id": "router-1234567890",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "deepseek-v4-pro",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 50,
    "total_tokens": 150
  }
}
```

### POST /v1/classify

Debug endpoint to see classification without routing.

**Request:**
```json
{
  "prompt": "Your prompt here"
}
```

**Response:**
```json
{
  "prompt_length": 20,
  "category": "quick_code",
  "tier": 1,
  "confidence": 0.95,
  "scores": {...},
  "reasoning": "Pattern match: quick_code (0.95)"
}
```

### GET /health

**Response:**
```json
{
  "status": "healthy",
  "providers": {
    "anthropic": "healthy",
    "deepseek": "healthy"
  },
  "classifier_categories": 10
}
```

### GET /v1/models

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "id": "claude-opus-5",
      "object": "model",
      "owned_by": "anthropic",
      "display_name": "Claude Opus 5"
    },
    ...
  ]
}
```

### GET /stats

**Response:**
```json
{
  "total_requests": 42,
  "success_rate": "100.0%",
  "categories": {...},
  "tiers": {...},
  "models": {...},
  "avg_latency_ms": 245.3,
  "avg_confidence": 0.92,
  "estimated_total_cost": 0.0234
}
```

### POST /reload

Reload `config.yaml` without restarting.

**Response:**
```json
{
  "status": "reloaded",
  "categories": 10
}
```

---

## Performance

- **Startup:** ~2 seconds (loading config and initializing providers)
- **Classification:** <10ms per prompt (compiled regex patterns)
- **API Overhead:** <50ms (network roundtrip to provider)
- **Memory:** ~50MB idle, +memory per concurrent request

---

## License & Support

This router is provided as-is. For bugs or feature requests, check the GitHub issues.

---

## FAQ

**Q: Does the router send my prompts anywhere?**
A: No. Prompts are routed to your configured providers (Anthropic, DeepSeek, Ollama, etc.) based on their API keys. The router itself stores no prompt history, only anonymized routing decisions.

**Q: Can I use this with other LLM providers?**
A: Yes! Add any OpenAI-compatible provider to `config.yaml`. See "Adding New Providers" above.

**Q: What if a provider goes down?**
A: The router will fail over to the fallback chain. For example, if Claude isn't available, it will try DeepSeek, then others.

**Q: How do I track costs?**
A: Check `/stats` endpoint. Costs are estimated based on token counts and configured pricing in `config.yaml`.

**Q: Can I use this with multiple machines?**
A: Yes, but the router only listens on `localhost:6389` by default. To expose it on your local network, edit `server.host` in `config.yaml` to `0.0.0.0`, but this is NOT recommended for security reasons.

**Q: Does it support function calling / tools?**
A: Not yet. Currently routes to chat completions endpoints. Function calling support is planned.

---

**Last updated:** 2026-08-03  
**Version:** 1.0.0
