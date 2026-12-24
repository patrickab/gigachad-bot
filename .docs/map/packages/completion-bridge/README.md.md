# `packages/completion-bridge/README.md`

Guide to the completion-bridge package: its entries, routing, how the two adapters differ and how to add one.

Read it before changing the package or its use in genai-host, the service that serves the app's model calls over HTTP. It owns the comparison of the Pi and OMP adapters, the OMP environment variables and the steps for a new adapter.

Provides:
- The rules of which entry may import the Pi SDK, and which concerns (HTTP, SSE, tokens, the preview model pin) stay in genai-host
- The reason the Pi packages are declared as `*`: a pinned version could nest a second copy that reads the shared `auth.json` with another Pi version

Invariants:
- completion-bridge and harness-bridge never import each other

Facts:
- A new adapter has no effect in production until the router accepts it and genai-host's `completionBridge.ts` creates it

## Directory

- [`packages/completion-bridge/`](../completion-bridge.md)
