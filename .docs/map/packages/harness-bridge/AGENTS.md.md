# `packages/harness-bridge/AGENTS.md`

Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine.

States the package's main design principle: the external API says what an operation means, and each adapter (the code for one agent program, today Pi) decides how it is done. It sends the reader to the README before that API is changed. It also says what the Pi adapter's client and its background service may share.

Consumes:
- The section "Principle: a versatile adapter" of the package's README, which holds the full rule and its checks

Provides:
- The boundary rule for consumers: gigachad-bot and agent-factory import no engine types, this package's contract holds what they need
- The boundary rule inside the Pi adapter: client and service share only `src/pi/wire/`, where operations are declared, and client files import nothing of `service/`, except that `src/pi/extraModules.ts` takes types from it
- The check command for the package: `factory/gates.sh packages` runs its types and tests
- The rule to read `.docs/message-pools.md` before changing the message pools and to keep it current

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
