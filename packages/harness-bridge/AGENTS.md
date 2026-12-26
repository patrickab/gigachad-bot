# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (the Pi engine, `harness-bridge/pi`).

- Package of gigachad-bot (`packages/harness-bridge`): `factory/gates.sh packages` runs its types and tests.
- Consumers never import engine types: everything they need is in this package's contract.
- The Pi client and its background service share only `src/pi/wire/`: an operation's name, input, output and capability are declared in `wire/operations.ts`, its handler lies in `src/pi/service/`. Client files import nothing of `service/`, neither values nor types: every program that connects would load it. The one exception is `src/pi/extraModules.ts`, which takes only types from it.
- Message pools: `.docs/message-pools.md`. Read it before a change to `src/messagePools/`, and keep it current with one.
- harness-bridge stays a versatile adapter: the external API says what an operation means, each adapter decides how its harness does it. Use what a harness offers inside its adapter; nothing of it reaches the external API. Read "Principle: a versatile adapter" in `README.md` before you change that API.
