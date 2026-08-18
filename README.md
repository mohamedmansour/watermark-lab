# Watermark Lab

A local, end-to-end educational demo of key-based statistical LLM text
watermarking. It uses `distilgpt2`, FastAPI, compiled HTML templates, native
Web Components, and a high-performance native server-side renderer.

> This project demonstrates the public green/red-list technique described by
> Kirchenbauer et al. and the general statistical ideas associated with
> SynthID-Text. It is not Anthropic's or Google's proprietary production
> implementation, and it should not be presented as an exact reproduction of
> a private system.

## How it works (plain English)

The watermark is an **invisible statistical pattern in the model's token
choices**. It does not add hidden characters, metadata, or a visible signature
to the text.

1. **A secret key creates a private pattern.** Before choosing each new token,
   the key and the previous token are combined to create a repeatable random
   split of the model's vocabulary.
2. **Some tokens are temporarily preferred.** About one quarter of the
   vocabulary is placed on a "green list." The model gives those tokens a
   small probability boost, but it can still choose other tokens.
3. **The writing remains random and natural.** Temperature and top-p sampling
   still work, so the same prompt and key can produce different answers. The
   green-list preference is too subtle to identify by reading the text.
4. **Detection recreates the pattern.** Given the same key, the detector
   rebuilds the green list for every token and counts how often the generated
   text chose green tokens.
5. **A statistical test measures the evidence.** Normal text should land on
   the green list roughly 25% of the time. Watermarked text should land there
   more often. The longer the text, the stronger and more reliable that signal
   usually becomes.

The detector needs the **same secret key, tokenizer, and watermark settings**,
but it does not need to run the original language model. Editing, shortening,
or paraphrasing the text can weaken the signal.

## Technical details

For each generated token:

1. SHA-256 derives key material from the secret.
2. BLAKE2b hashes that key material with the previous token ID to seed a
   deterministic PRNG.
3. A seeded vocabulary permutation selects exactly 25% of tokens as the
   context-specific green list.
4. Green-token logits receive a `+2.0` bias before temperature and top-p
   sampling.

Candidates that would change token boundaries after decoding and re-tokenizing
are resampled. This keeps the public text's canonical token sequence identical
to the sequence that received the watermark, so detection does not depend on
hidden generation metadata.

Generation remains stochastic. Detection reconstructs the same green lists and
computes

```text
z = (green_count - n * gamma) / sqrt(n * gamma * (1 - gamma))
```

with a one-sided normal p-value. Here `gamma=0.25` is the green-list fraction;
the logit bias is conventionally called `delta`.

## Run the published container

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  -v watermark-models:/models/huggingface \
  ghcr.io/mohamedmansour/watermark-lab:latest
```

Open <http://localhost:8000>. The named volume keeps the model cache between
container runs.

## Build locally with Docker

```bash
docker compose up --build
```

Open <http://localhost:8000>. The first build compiles the native renderer and
downloads `distilgpt2`.

## Local setup

Prerequisites:

- Python 3.11+
- Node.js 20+
- Rust/Cargo (to compile the native rendering library)

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
npm install
npm run build
```

Build the native rendering library:

```powershell
.\scripts\build-webui-ffi.ps1
```

or:

```bash
./scripts/build-webui-ffi.sh
```

Start FastAPI:

```bash
uvicorn backend.main:app --reload
```

The model stays loaded in memory for repeated generation and detection.

## Frontend build

Templates live in `frontend/src` and are compiled to
`frontend/dist/protocol.bin`:

```bash
npm run build
npm run inspect
```

The client build compiles the interactive Web Components, while the protocol
build compiles the HTML templates into `protocol.bin`. FastAPI loads that
protocol once and streams `/` and `/detect` through native progressive
rendering sessions.

## API

### `POST /generate`

```json
{
  "prompt": "Trustworthy AI systems should",
  "secret_key": "demo-secret",
  "max_tokens": 96,
  "temperature": 0.8,
  "top_p": 0.95
}
```

### `POST /detect`

```json
{
  "text": "Text to analyze",
  "secret_key": "demo-secret"
}
```

The response includes the z-score, p-value, confidence, observed/expected
green-token ratios, and token-level classifications.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `MODEL_NAME` | `distilgpt2` | Hugging Face causal language model |
| `MODEL_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `WATERMARK_GREEN_FRACTION` | `0.25` | Expected green-list fraction |
| `WATERMARK_LOGIT_BIAS` | `2.0` | Added green-token logit bias |
| `WATERMARK_Z_THRESHOLD` | `4.0` | Detection threshold |
| `WEBUI_FFI_LIBRARY` | auto-discovered | Native WebUI FFI library path |
| `WEBUI_PROTOCOL_PATH` | `frontend/dist/protocol.bin` | Compiled protocol |

To swap models, set `MODEL_NAME` to another Hugging Face causal LM with a
compatible tokenizer. Memory and latency scale with model size.

## Tests

```bash
pytest
```

Tests cover deterministic keyed partitions, exact green-list size, top-p
filtering, parameter validation, and the reference z-score calculation.

## Publish the container manually

Authenticate Docker with a GitHub personal access token that has
`write:packages`, then build and push:

```bash
docker login ghcr.io -u mohamedmansour
docker build -t ghcr.io/mohamedmansour/watermark-lab:latest .
docker push ghcr.io/mohamedmansour/watermark-lab:latest
```

The image includes an OCI source label that links the package to this GitHub
repository. Package visibility can be changed from the package settings on
GitHub.
