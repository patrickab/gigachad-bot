# `packages/agent-factory/AGENTS.md`

The rules every change to the agent factory keeps: design, safety, simplicity, tests and where code belongs.

What the factory is and how it works is in the package's README; this file is for whoever changes it. It also documents how an app's preview (a sandbox with scratch state) may call the real factory without starting background work for it.

Provides:
- The design rules, the list of decision gates (where a model, tier, thinking level or stage is chosen) and the test rules
- The area table: which directory under src/ holds what, and the one direction areas import in
- Calls from a sandbox: what FACTORY_SANDBOX_ENV holds and what a call under it leaves undone

Invariants:
- The import order of the areas matches the tier table in src/area-order.test.ts, which enforces it

Facts:
- README.md has a size limit of 12288 bytes checked by the package's readme-size script; this file has none there

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
