# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (today the private t3code fork `~/git/gigachad-t3code`).

- `bun run types` and `bun test` are the gates.
- `t3-fork.pin` is the fork commit the t3 test rig runs: bump it deliberately, together with the fork version production runs.
- Consumers never import engine types: everything they need is in this package's contract.
- harness-bridge stays a versatile adapter, glued to no harness, engine or consumer. Use what a harness offers inside its adapter, and never let its types, formats or quirks into the external API: see "Principle: a versatile adapter" in `README.md` before you change that API.
