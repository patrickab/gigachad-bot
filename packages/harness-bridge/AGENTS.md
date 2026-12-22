# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (today the private t3code fork `~/git/gigachad-t3code`).

- Package of gigachad-bot (`packages/harness-bridge`): `factory/gates.sh packages` runs its types and tests.
- `t3-fork.pin` is the fork commit the t3 test rig runs: bump it deliberately, together with the fork version production runs.
- Consumers never import engine types: everything they need is in this package's contract.
- harness-bridge stays a versatile adapter: the external API says what an operation means, each adapter decides how its harness does it. Use what a harness offers inside its adapter; nothing of it reaches the external API. Read "Principle: a versatile adapter" in `README.md` before you change that API.
