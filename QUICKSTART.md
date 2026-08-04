# Quick Start Guide

## 5-Minute Setup (if dependencies already installed)

### 1. Activate Environment
```bash
cd ~/Documents/"ENRUTADOR MANUAL CON IA LOCAL"
source .venv/bin/activate
```

### 2. Set API Keys
```bash
export ANTHROPIC_API_KEY="your-key-here"
export DEEPSEEK_API_KEY="your-key-here"
```

### 3. Start Router
```bash
python server.py
```

You'll see:
```
INFO:     Application startup complete [uvicorn]
INFO:     Uvicorn running on http://0.0.0.0:6389 (Press CTRL+C to quit)
```

### 4. Test It
In another terminal:
```bash
curl http://localhost:6389/health
```

### 5. Configure Opencode
Point to: `http://localhost:6389/v1`

Done! Your prompts are now being intelligently routed.

---

## First-Time Setup (Fresh MacBook)

```bash
# 1. Navigate to project
cd ~/Documents/"ENRUTADOR MANUAL CON IA LOCAL"

# 2. Run setup (installs Python 3.13, dependencies, etc.)
chmod +x setup.sh
./setup.sh

# 3. Set API keys in terminal
export ANTHROPIC_API_KEY="sk-ant-..."
export DEEPSEEK_API_KEY="sk-..."

# 4. Start the router
source .venv/bin/activate
python server.py
```

Full details in [README.md](README.md)

---

## Useful Commands

### See Classification Results (Debug)
```bash
curl -X POST http://localhost:6389/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Renombra x a counter"}'
```

### Get Usage Statistics
```bash
curl http://localhost:6389/stats | python -m json.tool
```

### Reload Config After Changes
```bash
curl -X POST http://localhost:6389/reload
```

### Run Classifier Tests
```bash
python test_classifier.py
```

---

## What's Inside

| File | Purpose |
|------|---------|
| `server.py` | FastAPI proxy on port 6389 |
| `classifier.py` | Hybrid 3-layer prompt classifier (97% accuracy) |
| `config.yaml` | All configuration (categories, patterns, models, tiers) |
| `providers/` | Adapters for Anthropic, DeepSeek, OpenAI-compatible |
| `stats.py` | SQLite tracking of routing decisions |
| `README.md` | Full documentation |

---

## Common Issues

**"Provider not healthy"**
→ Check API keys are set: `echo $ANTHROPIC_API_KEY`

**"Connection refused on port 6389"**
→ Server not running. Run `python server.py`

**"Model not found"**
→ Check `/v1/models` endpoint to see available models

See README.md for full troubleshooting.
