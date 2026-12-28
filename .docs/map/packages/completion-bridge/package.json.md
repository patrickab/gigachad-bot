# `packages/completion-bridge/package.json`

Package manifest of completion-bridge: its three public entries, dependencies and check scripts.

Consumes:
- The Pi SDK packages as `*`, so that they resolve to the one copy the repository's workspace installs

Provides:
- The entries `.`, `./pi` and `./api-credits-extension`; consumers compile the TypeScript sources directly, there is no build
- The scripts `types` and `test`

Invariants:
- The Pi packages stay unpinned: a pinned version could nest a second copy that reads the shared `auth.json` with another Pi version

Facts:
- `pi-usage-meters` is pinned to an exact version; its types are declared by hand in `src/pi/pi-usage-meters.d.ts`

## Directory

- [`packages/completion-bridge/`](../completion-bridge.md)
