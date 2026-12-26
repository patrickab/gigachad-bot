# `factory.yaml`

Tells the agent factory how to handle this repository: hooks, checks, protected files, previews and claimable apps.

The agent factory runs coding agents in worktrees and merges their work. This file is where the repository states which models the agents use, which checks block a turn, a landing or a merge, which files a task may not change, what happens once work has landed, and how to start a running copy of the app for a person, a reviewer or an agent.

Consumes:
- Worktrees made by `agent-worktree`, which share the main checkout's Python environment and copy its node_modules; for worktrees the factory adds itself, the after_create hook copies node_modules
- factory/gates.sh for every check and factory/preview.sh for review previews and app slots
- redeploy.sh of the checkout at ~/git/gigachad-bot, called after a plan, a task outside a wave or a session on the default branch has landed

Provides:
- Three check stages: quick lint and types after each coder turn in a wave, type checks and affected tests before a session lands, every suite before a wave merges and in the background after a session landed
- Protection of this file and `.factory/**`: a task whose change touches them gets a round to restore them
- The processes, ports and environment of a preview, a workspace's live preview and the claimable `main` app
- The models of the factory's tiers for this repository: a Mistral-hosted DeepSeek flash model for mini, Sonnet for small, Opus for big and huge; scouts use small, architects huge, and a coder task names big or the default small
- The categories agents and chats may report findings under, replacing the built-in ones

Invariants:
- The factory reads only the `settings` section from the default branch; hooks, checks and the protected list come from a commit of the branch at hand, such as a task's base commit or a plan's tip
- `protected` replaces the factory's default list (`.factory/**` alone), so it must name `.factory/**` as well as this file
- Preview processes listen on loopback only, because they run agent-written code; browsers reach them through a preview gate, the shared one or, for review previews and app slots, one of their own
- `GIGACHAD_PREVIEW_MODEL` is a YAML alias of the mini tier's model (`&mini_model`): changing the mini tier also changes the model previews run on, and removing the anchor breaks the file
- Previews keep their own memory store, plugins folder, tokens and tool state in the data directory, so they do not touch the host's

Facts:
- merge_gates run with --reuse: a step that passed on the same inputs within 7 days is skipped there too, so the full stage does not run every suite again
- The coder tiers are also told to the orchestrator by PROMPT_CODER_TIERS in packages/agent-factory/src/agents/prompts.ts: the two are changed together
- The protected list binds a task only when the task's base commit already holds it
- Previews still share the host's one Pi engine service; a live preview therefore gets an own-threads file that limits it to changing threads it created
- The after_land hook names ~/git/gigachad-bot literally: with the main checkout elsewhere a landing is not deployed, though the factory itself still pushes it
- Starting a wave or a task is refused when the model of its coder, reviewer or orchestrator is not on the machine's own list (`models.yaml` in the factory home)
- after_merge runs when a merge changed a lockfile and moved the branch the main checkout is on, installs in place and avoids `npm ci`: dev servers can be running from that checkout and `npm ci` deletes node_modules first
- Never run `uv sync` in a worktree: it turns the overlay environment into a full one
- A task inside a wave merges into the wave's branch on the test files it changed alone; the full suites run once for the wave
- Exit 75 of the gates blocks a task as an infrastructure problem instead of costing it a round
- `bun --watch` needs the absolute working directory in the live preview: a relative one breaks on the first reload
- A live preview works on a copy of the development database without the assets rows; `live.env` does not override the preview model, which is set in `preview.env`

## Directory

- [`.`](../module-map.md)
