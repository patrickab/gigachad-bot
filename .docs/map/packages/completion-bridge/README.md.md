# `packages/completion-bridge/README.md`

Guide to the completion-bridge package: its entries and how to call a bridge.

Read it before changing the package or its use in genai-host, the service that serves the app's model calls over HTTP.

Provides:
- The rules of which entry may import the Pi SDK, and which concerns (HTTP, SSE, tokens, the preview model pin) stay in genai-host
- What a caller of a bridge can rely on: lazy start, how failures surface and that only the abort signal cancels a call
- The reason the Pi packages are declared as `*`: a pinned version could nest a second copy that reads the shared `auth.json` with another Pi version

Invariants:
- completion-bridge and harness-bridge never import each other

## Directory

- [`packages/completion-bridge/`](../completion-bridge.md)
