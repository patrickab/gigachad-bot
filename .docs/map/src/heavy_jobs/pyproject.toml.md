# `src/heavy_jobs/pyproject.toml`

Declares the separate Python environment of the PDF parsing program, so its pins never hold the app back.

The parser is MinerU, which pins many libraries, so this folder is not a member of the root's uv workspace. Install it from the repository's root with `uv sync --locked --project src/heavy_jobs`.

Consumes:
- MinerU 4, which parses on the GPU through ONNX (WebGPU) and llama.cpp (Vulkan)

Provides:
- The dependencies of the programs in this folder

Invariants:
- It stays outside the root's workspace
- No torch or vLLM extra is needed

Facts:
- uv older than 0.13 is refused because it would rewrite uv.lock to an older revision
- Only releases at least 7 days old are resolved, against supply-chain attacks

## Directory

- [`src/heavy_jobs/`](../heavy_jobs.md)
