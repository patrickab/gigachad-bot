# `factory.yaml`

Tells the agent factory how to handle this repository: hooks, checks, protected files, previews and claimable apps.

The agent factory runs coding agents in worktrees and merges their work. This file is where the repository states which models the agents use, which checks block a turn, a landing or a merge, which files a task may not change, what happens once work has landed, and how to start a running copy of the app for a person, a reviewer or an agent.

Consumes:
- Worktrees made by `agent-worktree`, which share the main checkout's Python environment and copy its node_modules; for worktrees the factory adds itself, the after_create hook copies node_modules
- factory/gates.sh for every check and factory/preview.sh for review previews and app slots
- redeploy.sh of the checkout at ~/git/gigachad-bot, called after a landing

Provides:
- Three check stages: quick lint and types after each coder turn, type checks and affected tests before a session lands, every suite before a wave merges
- Protection of this file and `.factory/**` against tasks
- The processes, ports and environment of a preview, a workspace's live preview and the claimable `main` app
- The models of the factory's tiers, and one changelog entry per merge into the default branch

Invariants:
- The factory reads only the `settings` section from the default branch; hooks, checks and the protected list come from a commit of the branch at hand
- `protected` replaces the factory's default list, so it must name `.factory/**` as well as this file
- Preview processes listen on loopback only, because they run agent-written code
- `GIGACHAD_PREVIEW_MODEL` is a YAML alias of the `cheap` tier (`&cheap_model`): removing the anchor breaks the file
- Previews keep their own memory store, zettelkasten, plugins folder, tokens and tool state in the data directory

Facts:
- The coder tiers are also told to the orchestrator by PROMPT_CODER_TIERS in packages/agent-factory/src/agents/prompts.ts: the two are changed together
- The after_land hook names ~/git/gigachad-bot literally
- after_merge installs in place under `.git/packages.lock` and avoids `npm ci`, since dev servers can run from that checkout; the existence of that lock file also makes the factory run installs in each prepared slot folder
- Never run `uv sync` in a worktree: it turns the overlay environment into a full one
- A live preview works on a copy of the development database without uploaded files
- `bun --watch` needs the absolute working directory in the live preview

## Directory

- [`.`](../module-map.md)
