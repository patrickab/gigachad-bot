# `pi-host/package.json`

Manifest of pi-host, a member of the root bun workspace.

Names pi-host's scripts and dependencies; harness-bridge and memory-store resolve as `workspace:*` from packages/. Lockfile and node_modules live at the repository root, pi-host has none of its own.

Consumes:
- Root package.json workspaces (`pi-host`, `packages/*`) and root bun.lock

Provides:
- Dependency set of pi-host: Pi SDK (`@earendil-works/pi-ai`, `pi-coding-agent`), pi-usage-meters, harness-bridge, memory-store, linkedom, @mozilla/readability, turndown, photon-node

Invariants:
- Every listed runtime dependency is imported from pi-host/src, pi-host/extensions or pi-extensions

Facts:
- The Pi SDK is installed at the version of the installed `pi` by run-pi-host.sh (`bun add --no-save --exact`)

## Directory

- [`pi-host/`](../pi-host.md)
