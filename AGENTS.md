## Dev server

- A session with its own worktree edits only there, never in the main checkout, and looks at its changes in its own preview.
- The user's running instance (frontend `localhost:2999`, backend `127.0.0.1:8001`) hot-reloads from the main checkout: it shows a worktree's work only once merged. Never start a second copy.
- Task previews (ports 8100-8299) are started by the backend, never by you.

## Testing

- `factory/gates.sh [lint|types|python|frontend|genai-host|packages|openapi|c4]` is the one pipeline: local runs, factory gates (`factory.yaml`) and before a redeploy. Exit 75 means a broken environment, not a failed test.
- A backend change that alters the API schema needs `npm --prefix src/frontend run openapi:generate`: the `openapi` step fails while `src/frontend/lib/client/generated/openapi.ts` lags behind. The pre-commit hook `.githooks/pre-commit` refuses such a commit; `run.sh` activates it, by hand: `git config core.hooksPath .githooks`.
- A change of what `packages/agent-factory` publishes (answer types, sample answers, actions) or of an `answer-schemas.ts` needs `scripts/sync-factory-answers.sh`: the `openapi` step fails while a copy in `src/frontend/lib/factory-answers/`, a `src/lib/<name>/generated_models.py` or the factory's `generated-answers.ts` lags behind. Never edit these or write a second model of a schema by hand.
- Python tests lie in `tests/` and in `src/lib/<name>/tests/` (where which: "Packages").
- A test that reaches the agent engine (`lib.threads.engine` or `repository_index`, also through the backend or a helper) imports both automatic stubs: `from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401`.
- One test: `factory/gates.sh tests/test_x.py::test_name` (a pytest node id, or a test file under `tests/`, `src/lib/<name>/tests/`, `src/frontend/`, `genai-host/`, `packages/` or `src/c4/`), same hermetic run and throwaway database.
  - One case of a bun or vitest file: `'FILE::CASE'`, CASE being its title or `describe title > title`, taken literally.
  - `--timeout SECONDS` before the tests limits each of them.
  - Named tests run once, without a retry. A failed call runs again only after a change of any file, or with `--again`.
  - The script books its cores itself: no `factory slot` before it.
- One script of a package: `factory/gates.sh packages/harness-bridge:types`.
- A `skipped:` line below a step names the tests that did not run and why: they prove nothing.
- A failed run ends with a `rerun: factory/gates.sh ...` line per failed step: run it as printed to repeat only what failed.
- A run owns its temp folder, processes and PostgreSQL container (in RAM, from `compose.yaml`'s image) and removes them however it ends, also when killed. Without Docker or the image the Postgres-backed tests skip; it never touches the dev or production server.
- It is hermetic (`env -i`). Never rely on variables from your shell in tests: `tests/__init__.py` strips the host's `GIGACHAD_*`, `PI_*` and similar for plain `pytest` too.
- Tests never reach the network or a real model: stub `completions`, genai-host and the engine.
- `lint` runs ruff on Python files changed since `origin/master`: fix what ruff reports in a file you touch.
- `ty-baseline.json` holds the known type errors of `src/lib` and `src/backend` and only shrinks: fix a new error, never add it; after fixing a known one, run the ty command of `factory/gates.sh --dry-run types` with `--update-baseline`.

## Packages

- Python: a package is a folder `src/lib/<name>/` with its own `pyproject.toml` (a uv workspace member), an empty `__init__.py`, its modules (`lib.<name>.<module>`) and its `tests/`.
  - The packages and the imports allowed between them stand only in `pyproject.toml` under `[tool.importlinter]`: a new module or cross-package import must fit it, or `factory/gates.sh types` fails.
  - A test goes into the package's `tests/` when all it imports of the app belongs to that package or to packages it may import, else into `tests/`; shared helpers and fixtures lie in `tests/support/`.
  - A dependency is declared in the manifest of the member that imports it (tests only: the root's `dev` group), checked by `tests/test_package_manifests.py`.
  - `src/heavy_jobs/` (PDF parsing) is no member: it has its own `pyproject.toml`, `uv.lock` and environment.
- The code of the agent factory, harness-bridge, memory-store and repo-map (`packages/memory-store/ts/repo_map`) lives only in `packages/`. Their former repositories are archived: never clone or edit them.
- `src/frontend/lib/repo-map/` (the map's canvas, file tree and search), `src/frontend/lib/wheelGestures.ts` and `src/frontend/lib/twoFingerGesture.ts` are shared with the repo-map explorer, which imports them from there: the frontend's bundler loads no code from outside `src/frontend`. The other way only types cross, in its `types.ts`. Nothing the agent factory loads may import it, as a release holds no frontend.
- `packages/completion-bridge` runs genai-host's chat completions, model catalogue and provider quota over Pi's SDK; genai-host keeps only the HTTP routes. Read its README before changing either side.
- `packages/merge-queue` owns how merges into one branch take turns, share check runs and move it; what the checks are and what lands stay with its caller. Read its README before changing either side.
- The root `package.json` is a bun workspace of `agents`, `genai-host`, `packages/*`, `perf` and `src/c4`: one `bun.lock` and one `node_modules` at the root (`bun install` there). A package under `packages/` keeps its own README, types and tests; genai-host imports it as `workspace:*`. `agents/` (the agent definitions) is a member so that the factory depends on it and its release holds it. `src/c4` still runs under Node. `overrides` count only in the root manifest.
- `src/frontend` stays outside that workspace on purpose, with npm and its own `package-lock.json`: production's genai-host and Pi engine run from the root `node_modules`, which the frontend's packages would grow from 291 MB to 2.2 GB and tie to the UI build, for about 10 s saved per fresh install (a trial on 2026-12-26 showed that joining is technically possible).
- `packages/machine-settings` is the home of every value that differs per machine: its README describes the one optional file, `scripts/machine-settings.sh` prints the effective settings. Never repeat a default or read the file elsewhere.
- Two TypeScripts, on purpose: type checks run 7 as `node_modules/typescript-7/bin/tsc`; `next build` checks none. `typescript` stays 5.9 for ESLint, `openapi-typescript` and tests that need the compiler API 7 lacks. Never call plain `tsc`: which version it is depends on the install order.
- Keep the `package.json` overrides `@jupyter/web-components` and `@jupyter/react-components` at `^0.17.1`: without them the page freezes.
- No patch-package: production installs with `npm ci --ignore-scripts`. Library fixes go into the `turbopack` block of `next.config.mjs`.

## Documentation

- Document only what brings value to a reader or a future agent: what the code cannot say for itself.
- Keep it on high-level concepts, as one-line bullets. Technical detail belongs in the code, or in the one runbook that needs it.
- Read a document only when the task touches its topic:

| Document | Read it for |
|---|---|
| `.docs/system-overview.md` | What the app does: concepts and workflows |
| `.docs/zettelkasten.md` | User guide of the zettelkasten: writing, searching and editing notes, use with Obsidian and Notion. Keep it current when these change |
| `.docs/architecture.md` | Implementation contracts per subsystem, among them the Jupyter rules |
| `.docs/module-map.md` | Which file owns what |
| `.docs/ui.md` | Any change the user sees: UI style and hints |
| `src/frontend/components/ui/snap-view/README.md` | Content that floats and snaps into the sidebar, side panel or a tab (`SnapView`): use it for any new such view, keep it current with that folder |
| `.docs/deployment.md` | Production: deploy, identity, services, verification, rollback |
| `.docs/gigachad-network.md` | The user's machines as one network: switching hosts, host access, jobs on other machines; keep it current when these change |
| `.docs/remote-inference.md` | Remote OCR and Ollama: SSH tunnels, environment |
| `.docs/desktop.md` | The app for Linux, Windows and Android (`src/desktop/`, Tauri): build, run, updates, hand checks, WebKitGTK issues |
| `.docs/agent-factory.md` | Factory tasks, `src/lib/factory_client/`, `src/frontend/features/factory/`, `factory.yaml` |
| `packages/agent-factory/.docs/planning.md` | How the factory's plans, goals, links and waves work together: what waits for what, who decides what, a worked example. Before planning work with the factory or changing how waves and plans start, wait, merge or land; keep it current with that code |
| `packages/agent-factory/README.md` | What the agent factory is: its architecture in one picture, its features with their documents, terms, `factory.yaml` keys, state on disk. First, when you are new to the factory |
| `packages/agent-factory/.docs/initial_context.md` | What each agent of the factory starts with of the repository's map, and how a handover names it (`reads`). Before changing a brief's map parts, `src/agents/context-map.ts` or the `reads` field; keep it current with that code |
| `packages/agent-factory/.docs/central-worktree.md` | Central branches and worktrees, target sync, workspaces, and how plans, waves and workspaces differ. Before changing `src/central-worktree/` or `src/workspace/` of the factory; keep it current with that code |
| `packages/merge-queue/README.md` | Merging into a branch: the queue per target, batches, the guarded move, state shared with older releases |
| `packages/harness-bridge/.docs/message-pools.md` | How agents message each other: pools, members, inboxes, delivery and its guarantees, what a host provides. Before changing `src/messagePools/` of harness-bridge or the intercom, or giving other agents a pool; keep it current with that code |
| `packages/agent-catalogues/README.md` | The store's sources of agents, skills and connectors: adding a marketplace, a connector or another kind of source |
| `perf/README.md` | Performance records: what is recorded and never, storage and retention, factory records (location, export, reading, growth), finding a bottleneck, benchmarks, adding a measurement. Before measuring or changing `perf/`; keep it current with that code |
| `.docs/evaluation.md` | What every evaluation shares: terms, the form and place of open measurements, the duties of a round. Before evaluating an area or writing an `analyze-*` skill; keep it current with those skills |
| `.docs/pi-migration.md` | genai-host's completion gateway, lasting Pi decisions, the Pi extensions gigachad relies on |
| `templates/latex/AGENTS.md` | The LaTeX presentation template sets |

- `system-overview.md` and `architecture.md` are refreshed or regenerated through `/repomix`.
- `module-map.md` and `map/` are rendered by `repo-map render <repository>`: never edit them.
- The others are maintained by hand.
