# Distributed LLM Inference Platform

This is my senior project. A master server takes chat requests and sends them
to a group of worker processes, each one running an LLM. If every worker is
busy, requests wait in a queue, and the master can start more workers when
traffic picks up. Everything runs on one machine, and there's a small web page
for chatting with it and watching what the workers are doing.

## Setup

You'll need Python 3.11. Install the dependencies:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

If you want to use real models, you'll also need Ollama (I installed it with
Homebrew on a Mac). The three models together are about 3.3 GB:

```
brew install ollama
brew services start ollama
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```

## Running it

To run with the real models:

```
./scripts/run_tiers.sh
```

If you don't want to download anything, run this instead. It starts fake
workers that just echo your message back, so pick `mock-model` in the dropdown:

```
./scripts/run_local.sh
```

To see autoscaling, start this:

```
./scripts/run_autoscale.sh
```

and then send it some traffic from another terminal:

```
.venv/bin/python scripts/load.py
```

Whichever one you start, go to http://localhost:8000 to use the UI. Ctrl-C
stops everything.

## Tests

```
.venv/bin/pytest -q
```
