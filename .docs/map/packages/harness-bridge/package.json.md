# `packages/harness-bridge/package.json`

Package manifest of harness-bridge: its four public entries, check scripts and dependencies.

Consumes:
- The MCP SDK (Model Context Protocol, the protocol agents call tools over), its only runtime dependency

Provides:
- Four import paths for other packages: the main contract, the Pi engine, the conformance suite and the tool server kit
- The scripts `types` and `test`, which check the package

Invariants:
- A module outside the four entries cannot be imported by package name: a new public surface needs its own line in `exports`

Facts:
- The entries point at TypeScript source and there is no build script: consumers compile or run the source itself
- It has no dependency on Pi's npm package: the engine runs the installed `pi` program instead (reasons in `docs/pi-engine-audit.md`)

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
