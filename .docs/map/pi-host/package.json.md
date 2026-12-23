# `pi-host/package.json`

Manifest of pi-host, a member of the root bun workspace.

Names pi-host's scripts and dependencies; completion-bridge, harness-bridge and memory-store resolve as `workspace:*` from packages/. Lockfile and node_modules live at the repository root, pi-host has none of its own.

Consumes:
- Root package.json workspaces (`pi-host`, `packages/*`) and root bun.lock

Provides:
- Dependency set of pi-host: Pi SDK (`@earendil-works/pi-ai`, `pi-coding-agent`), completion-bridge, harness-bridge, memory-store, linkedom, @mozilla/readability, turndown, photon-node

Facts:
- The Pi SDK is installed at the version of the installed `pi` by run-pi-host.sh (`bun add --no-save --exact`), in pi-host/: that is why it stays declared here although only pi-host's extensions and tests import it
- packages/completion-bridge declares the Pi SDK as `*` too, so that replacement leaves one hoisted copy both resolve to

## Directory

- [`pi-host/`](../pi-host.md)
