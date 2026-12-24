# `factory.yaml`

Tells the agent factory how to handle this repository: hooks, checks, previews and the apps agents can claim.

The agent factory runs coding agents in worktrees and merges their work. This file is where the repository states which checks block a turn, a landing or a merge, what happens once work has landed, and how to start a running copy of the app for a person, a reviewer or an agent.

Consumes:
- Worktrees made by `agent-worktree`, which share the main checkout's Python environment and copy its node_modules
- factory/gates.sh for every check and factory/preview.sh for review previews and app slots
- redeploy.sh of the checkout at ~/git/gigachad-bot, called after a plan has landed

Provides:
- Three check stages: quick lint and types after each coder turn, affected tests before a landing, every suite before a wave merges
- The processes, ports and environment of a preview, a workspace's live preview and the claimable `main` app
- The models of the factory's tiers for this repository: one model for all four

Invariants:
- The factory reads it from the default branch, so an edit takes effect only once merged there
- Preview processes listen on loopback only, because they run agent-written code; browsers reach them through the preview gate
- `GIGACHAD_PREVIEW_MODEL` under `live.env` stays a quoted empty string: a bare name is YAML null and invalidates the whole preview section
- Previews keep their own memory store, plugins folder, tokens and tool state in the data directory, so they never touch the host's

Facts:
- The after_land hook names ~/git/gigachad-bot literally: with the main checkout elsewhere no landing is pushed or deployed
- Every model named under `settings` must also be on the machine's own list (`models.yaml` in the factory home), else work is refused
- after_merge installs in place and never uses `npm ci`: dev servers can be running from that checkout and `npm ci` deletes node_modules first
- Never run `uv sync` in a worktree: it turns the overlay environment into a full one
- Exit 75 of the gates blocks a task as an infrastructure problem instead of costing it a round
- `bun --watch` needs the absolute working directory in the live preview: a relative one breaks on the first reload
- A live preview works on a copy of the development database without the assets rows and uses real models; a review preview pins one small model

## Directory

- [`.`](../module-map.md)
