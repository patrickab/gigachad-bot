# `packages/harness-bridge/AGENTS.md`

Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine.

States the package's one design principle: the external API says what an operation means, and each adapter (the code for one agent program, today Pi) decides how it is done. It sends the reader to the README before that API is changed.

Consumes:
- The section "Principle: a versatile adapter" of the package's README, which holds the full rule and its checks

Provides:
- The boundary rule for consumers: gigachad-bot and agent-factory import no engine types, this package's contract holds what they need; to connect, both import `connectPi` from `harness-bridge/pi`
- The check command for the package: `factory/gates.sh packages` runs its types and tests

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
