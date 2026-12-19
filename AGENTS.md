# harness-bridge

The only seam between gigachad-bot / agent-factory and an agent engine (today the private t3code fork `~/git/gigachad-t3code`).

- `bun run types` and `bun test` are the gates.
- Consumers never import engine types: everything they need is in this package's contract.
