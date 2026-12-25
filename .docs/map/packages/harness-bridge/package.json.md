# `packages/harness-bridge/package.json`

Package manifest of harness-bridge: its five public entries, check scripts and dependencies.

Consumes:
- The MCP SDK (Model Context Protocol, the protocol agents call tools over), for the tool server and for checking JSON answers against a schema
- Pi's own packages `pi-ai` and `pi-coding-agent`, whose types and functions the engine's Pi extension uses
- Pi's schema library `pi-schema`, which the `schema` entry re-exports

Provides:
- Five import paths for other packages: the main contract, the Pi engine, the conformance suite, the tool server kit and the schema library
- The scripts `types` and `test`, which check the package

Invariants:
- A module outside the five entries cannot be imported by package name: a new public surface needs its own line in `exports`

Facts:
- The entries point at TypeScript source and there is no build script: consumers compile or run the source itself
- Pi's packages are listed with version `*`, so this manifest does not say which Pi version the engine needs
- Despite those dependencies the engine runs the installed `pi` program as a child process, not Pi's SDK (reasons in `docs/pi-engine-audit.md`)

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
