# `packages/completion-bridge/README.md`

Guide to the completion-bridge package: its entries, how to call a bridge and how to add an adapter.

Read it before changing the package or its use in genai-host, the service that serves the app's model calls over HTTP.

Provides:
- The rules of which entry may import the Pi SDK, and which concerns (HTTP, SSE, tokens, the preview model pin) stay in genai-host
- The steps for a new adapter and what its stubbed test subject has to do
- The reason the Pi packages are declared as `*`: a pinned version could nest a second copy that reads the shared `auth.json` with another Pi version

Invariants:
- completion-bridge and harness-bridge never import each other

Facts:
- A new adapter is not used in production until genai-host's `completionBridge.ts` creates it

## Directory

- [`packages/completion-bridge/`](../completion-bridge.md)
