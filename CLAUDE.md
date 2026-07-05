# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A from-scratch nanoGPT implementation with a FastAPI backend serving text generation and a Vite + React frontend (currently unmodified boilerplate from the Vite template).

Live backend endpoint: `GET http://localhost:8010/generate` returns 100 tokens of generated text from the bigram model.

## Commands

### Frontend

```bash
npm run dev        # Vite dev server (default http://localhost:5173)
npm run build      # tsc -b && vite build
npm run lint       # oxlint (react + typescript + oxc plugins)
npm run preview    # serve the production build
```

Dependencies are already installed (`node_modules/` is committed-adjacent but gitignored — reinstall only if missing).

### Backend

Run from `backend/` with the project venv (`backend/venv/`):

```bash
# Windows
venv\Scripts\activate
python main.py          # uvicorn on port 8010 with reload

python training/train.py                       # train single-head attention model (10k steps)
python attention/single_head/biModel.py        # run single-head model forward pass + generate
python attention/multi_head/Multihead-attention.py  # multi-head variant
python module/bigramModel.py                   # vanilla bigram model (no attention)
```

The venv at `backend/venv/` already has torch, fastapi, uvicorn, numpy, etc. installed. No requirements.txt exists — do not create one unless asked.

## Architecture

### Data Flow (important — understand before editing)

`backend/dataset/input.txt` (~1 MB text corpus) is the single source of truth. Everything downstream depends on module-level globals computed at import time:

1. `config/tokenizer.py` reads `input.txt` at import, calls `clean()` to build `chars` (sorted unique characters → vocabulary), then computes **module-level globals** `vocab_size`, `xb`, `yb`, `decoder`, `encoder`. There is no class — these are just top-level variables.
2. Every model file imports those names directly: `from config.tokenizer import vocab_size, xb, yb, decoder`. This means the data pipeline runs at **import time** — importing any model triggers a full dataset read.
3. `config/preprocessing.py` only exposes `clean()`; tokenizer.py orchestrates the rest.

### Model Hierarchy

Three model variants, all named `bigramModel` (inherit from `nn.Module`):

| File | Attention | Embedding dim | Used by |
|---|---|---|---|
| `module/bigramModel.py` | None (vanilla) | vocab_size (identity) | `main.py` (FastAPI) / `/generate` |
| `attention/single_head/biModel.py` | 1 head, causal mask | 32 | `training/train.py` |
| `attention/multi_head/Multihead-attention.py` | Multi-head, causal mask | 32 | standalone |

Each variant adds to the previous:
- **Vanilla**: token embedding → logits (embedding table is vocab_size × vocab_size identity-ish)
- **Single-head**: token embedding + position embedding → self-attention head → linear → logits
- **Multi-head**: same but with parallel heads

All use `block_size=8` context window, `torch.manual_seed(1337)`, and multinomial sampling for generation.

### Training

`training/train.py` hardcodes: AdamW, lr=1e-3, batch_size=32, 10,000 steps. It imports the **single-head** model specifically. Loss print every step (very verbose).

### Module Resolution

All Python imports use **package-style absolute imports** (`from config.tokenizer import ...`) — files are run as modules from `backend/`, not as plain scripts. Running a file directly from a subdirectory (e.g. `python backend/config/tokenizer.py`) will break imports. Always run from `backend/` with `python -m ...` or cd there first.

## Frontend Notes

The frontend (`src/`) is default Vite + React boilerplate. No backend integration exists yet — App.tsx only has a counter button and static docs links. If connecting to `/generate`, the API is at `http://localhost:8010`.

## TypeScript / Lint

- TypeScript 6, React 19, strict mode via `tsconfig.app.json`
- `verbatimModuleSyntax: true` → must use `import type` for type-only imports
- `noUnusedLocals`, `noUnusedParameters: true` → unused vars break the build
- oxlint enforces `react/rules-of-hooks` (error) and `react/only-export-components` (warn)
- Target: ES2023, DOM lib, react-jsx transform
