# Module map

GigaChad Bot: a self-hosted personal workspace joining AI chats, coding agents and document editors in one app.

The app is built for one keyboard-first power user on a personal Linux machine, who reaches it in a browser, in its native app on Linux, Windows or Android, or on the phone. Beside the app, the repository holds the agent factory, which has coding agents build changes in the background and merges them; the factory also works on this repository itself. The general prompt and built-in tools of each of the factory's agents lie in `agents/`, apart from the factory's own code; `perf/` records how long the app's work takes and reports where time goes, and keeps the factory's figures and reviews for good.

One command, `run.sh`, starts the development stack; production runs from a git worktree of its own as system services, with the web frontend built as static files. The Pi engine, which holds the running agent threads (one agent conversation each), starts first, then genai-host, the local service for models and agent tools, then the Python backend with its database and helper services. The frontend gets its data from the backend, which stores most user data in PostgreSQL (workbench documents are files on disk) and passes chat completions and agent threads on to genai-host. The engine is a service apart from genai-host, so a restart of genai-host or the backend does not end running threads; the exception is development without the engine's systemd unit, where `run.sh` starts the engine itself and stops the one it started when the backend ends. When factory work lands on the default branch, `redeploy.sh` moves production to it and restarts the services the change affects, unless the change touches only files those services do not run, such as the frontend, docs or tests; a full deploy from the app's deploy button restarts the backend also when nothing changed.

## Boundaries

- The web frontend is not part of the root bun workspace, which joins agents, genai-host, packages/*, perf and src/c4; it has its own npm install
- The root launchers (run.sh and run-*.sh) take shell helpers or service addresses from deploy/, in development too
- Packages under packages/ are developed only here; genai-host imports the ones it uses from the workspace, not as published versions
- Development, production and previews share the host's one Pi engine service, so a change to it reaches all of them

## Where to change

- Add or change a screen together with the data behind it: `src/backend/routes`, `src/frontend/features`, `src/lib`
- Give the app's agents a new tool, or a kind of thread different tools and instructions: `genai-host/src/tools`, `roles`
- Change which checks block an agent's change, or how a preview of the app starts: `factory`, `factory.yaml`
- Add, remove or reorder a service of the app, or change its port, in development and production: `deploy`, `redeploy.sh`, `run-backend.sh`, `run-genai-host.sh`, `run-preview-gate.sh`, `run.sh`
- Add a Python dependency (in the manifest of the package that imports it) or change lint, test and package import settings: `pyproject.toml`, `src/heavy_jobs`, `src/lib`
- Change the rules coding agents follow in this repository, or what the factory's agents are told in general: `.agents`, `.factory`, `AGENTS.md`, `agents`

## Tree

```text
.
├── .agents/                                      The repository's own addition to the setup of every agent thread that works in it: the project rules.
│   └── place.md                                  Sets what every agent thread working in this repository gets as context, whatever its role: AGENTS.md.
├── .factory/                                     What this repository adds to the agent factory, which has agents code changes in the background and merges them.
│   ├── .gitignore                                Keeps the factory folder's output directory `out/` out of git.
│   └── agents/                                   This repository's own instructions for the agent factory's coding and reviewing agents.
│       ├── coder.md                              Instructions for the coding agent that implements a factory task in this repository.
│       └── reviewer.md                           Instructions for the agent that reviews a factory task's change in this repository, read-only.
├── .gitattributes                                The Windows app build runs these from its checkout, where Git would turn the line ends into CRLF
├── .githooks/                                    Git hooks of the repository: stops a commit whose generated frontend API types lag behind the backend.
│   └── pre-commit                                Git hook that refuses a commit whose generated frontend API types lag behind the backend's API schema.
├── .github/                                      GitHub's settings for this repository: publishing the app for Linux, Windows and Android and dependency updates.
│   ├── actions/                                  ?
│   │   └── app-toolchain/                        ?
│   │       └── action.yml                        Sets up one app build: system packages, Rust and the Tauri CLI as src/desktop/mise.toml pins them, the crate cache and…
│   ├── dependabot.yml                            Schedules weekly dependency update pull requests for the Python projects, the frontend and the bun workspace.
│   ├── scripts/                                  ?
│   │   └── publish-app.sh                        Publishes one built app and its system's update manifest to the rolling release, then removes that system's older…
│   └── workflows/                                GitHub automation that builds the app for Linux, Windows and Android and publishes the updates installed apps fetch.
│       └── desktop.yml                           Builds the desktop and phone apps for Linux, Windows and Android and publishes them as updates for installed apps.
├── .gitignore                                    Lists what git leaves out: local data, credentials, dependencies, build output and tool state.
├── .gitmodules                                   Declares the repository's one git submodule: the ambient backdrop package the frontend uses.
├── .python-version                               Pins the Python version used for the repository's virtual environment to 3.12.
├── .repomixignore                                Lists committed files left out when the repository is packed into one text for an agent (repomix).
├── .vscode/                                      Launch configuration for developers who open this repository in the Visual Studio Code editor.
│   └── launch.json                               Debugger launch settings for Visual Studio Code: run the open test file, or a Streamlit app.
├── AGENTS.md                                     The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
├── CHANGELOG.md                                  Written on every merge: do not edit by hand.
├── CONTEXT.md                                    The project's glossary: what memory, sessions, branches and worktrees mean, and which words to avoid.
├── DECISIONS.md                                  Generated log of the decisions behind the agent factory, memory store and repository map, with their reasons.
├── PRODUCT.md                                    Product brief: who the app is for, what it should feel like, and the design principles its interface follows.
├── README.md                                     Public introduction: what GigaChad Bot can do, how to run it locally, and where the deeper documents are.
├── agents/                                       ?
│   ├── architect.md                              General prompt and built-in tools of the architect agent, which writes the contracts between parts of a plan.
│   ├── coder.md                                  General prompt and built-in tools of the coder agent, which builds one described change with its tests.
│   ├── committer.md                              General prompt and read-only tools of the committer agent, which writes the commit message of a finished change.
│   ├── contracts/                                ?
│   │   ├── architect-done.ts                     What the architect ends its turn with: its decisions and, per specification of the plan, the contracts it provides and…
│   │   ├── code-findings.ts                      What an exploring scout answers with: the findings about the code it wants recorded.
│   │   ├── coder-done.ts                         What a coder or documenter ends its work with: what it did and what is left, for its orchestrator, code and the next…
│   │   ├── commit-message.ts                     The commit message of a change, as its coder or a committer hands it over, with the limits its receiver holds it to.
│   │   ├── contract.ts                           What a contract of an agent's hand-over is and how a value is held against it: strictly when an agent wrote it…
│   │   ├── finding-outcomes.ts                   What an explainer answers with: what became of each finding it checked, with its rating and explanation.
│   │   ├── finding-translation.ts                What the cheap model hands over when it puts a review's findings into plain language for the user.
│   │   ├── index.ts                              The contracts agents hand over their results with and the shapes others share with them, each defined once: TypeScript…
│   │   ├── orchestration-done.ts                 What a wave's orchestrator closes a turn with: what the wave builds, the decisions that changed and what the owner…
│   │   ├── page-verdicts.ts                      What a scout that checks pages of the repository's map answers with: its verdict on each page, the wrong documentation…
│   │   ├── planner-done.ts                       What the planner ends its run with: what it did about the links between open plans, for the session that asked and the…
│   │   ├── rule-on-findings.ts                   What a wave's orchestrator decides on review findings whose rejection the reviewer did not accept.
│   │   ├── shapes.ts                             The shapes several contracts and the factory's answers use, each defined here once.
│   │   ├── submit-report.ts                      What a scout or an explainer ends its run with: its report.
│   │   ├── submit-verdict.ts                     What a reviewer ends its review with: the findings that decide over the change, what became of earlier ones, its checks…
│   │   ├── wave-changelog.ts                     What a wave's orchestrator hands over once the wave is reviewed: its changelog entry and its summary for the user.
│   │   └── workflow-list.ts                      What the scout that lists a repository's workflows answers with.
│   ├── documenter.md                             General prompt and built-in tools of the documenter agent, which writes documentation, prompts and other text.
│   ├── explainer.md                              General prompt and read-only tools of the explainer agent, which answers its brief in the form the brief asks for.
│   ├── orchestrator.md                           General prompt of the orchestrator agent: how to cut a goal into contracts, tasks and tests for parallel coders.
│   ├── package.json                              Makes the agent definitions and their hand-over contracts a workspace package that the factory depends on.
│   ├── planner.md                                General prompt and read-only tools of the planner agent, which reduces the dependencies between open plans.
│   ├── reviewer.md                               General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds.
│   └── scout.md                                  General prompt and read-only tools of the scout agent, which answers one concern about a codebase with a report.
├── bunfig.toml                                   Rules for bun installs of the workspace, and the test preload of a bun test run started at the root.
├── compose.yaml                                  Defines the PostgreSQL 17 container that holds the app's database, for development and production alike.
├── conftest.py                                   What every test gets without asking: a stripped environment, scratch folders and a database per xdist worker.
├── db/                                           Definition of the app's PostgreSQL database, which holds user content, settings and records about agent threads.
│   └── schema/                                   The PostgreSQL schema of the app's database, as numbered SQL steps that build on one another.
│       ├── 0001_postgres_storage.sql             Creates the base tables: users, devices, documents, binary assets, vault folders and the change log.
│       ├── 0002_change_notify.sql                Announces every new change-log row over PostgreSQL notifications, so devices sync without polling.
│       ├── 0003_sandbox_asset_kind.sql           Allows files produced by the code sandbox to be stored as assets.
│       ├── 0004_canvas_mutation_log.sql          Adds the ordered log of single canvas edits that lets several devices draw on one canvas together.
│       ├── 0005_canvas_shares.sql                Superseded table for edit links to single canvases; share links replaced it.
│       ├── 0007_model_reasoning_levels.sql       Superseded table that cached which reasoning levels each model offers; a later step drops it.
│       ├── 0008_project_rename_events.sql        Superseded step that let project renames be written to the change log; the next step takes it back.
│       ├── 0009_drop_project_rename_events.sql   Removes project renames from the change log again and restores its three allowed resource kinds.
│       ├── 0010_memory_topics.sql                Rewrites stored memory files from `category` to `topic`: file names and JSON fields.
│       ├── 0011_document_meta_and_hash.sql       Stores derived data beside documents, a content hash and chat tree details, so frequent reads stay cheap.
│       ├── 0013_prune_superseded_changes.sql     Trims the change log to the latest entry per resource and adds the index that keeps it trimmed.
│       ├── 0014_change_moved_to.sql              Records where a renamed resource went, so devices that show the old name follow it.
│       ├── 0015_change_operation.sql             Adds the kind of operation to change notifications, so devices can tell a deletion from an edit.
│       ├── 0016_drop_model_reasoning_levels.sql  Drops the stored cache of model reasoning levels.
│       ├── 0017_factory_tasks.sql                Creates the first tables for the agent factory's repositories and tasks, which no code reads any more.
│       ├── 0018_repositories.sql                 Creates the cached list of code folders on the host in which an agent session can start.
│       ├── 0019_user_animated_background.sql     Superseded column for one user preference, the animated background; general user settings replaced it.
│       ├── 0020_factory_rows_migrated.sql        Marks which old factory rows have moved from the database into the factory's own store.
│       ├── 0020_share_links.sql                  Creates revocable links that give whoever holds the secret access to one document or asset.
│       ├── 0021_share_links_derived_access.sql   Stops storing whether a share link allows viewing or editing; the kind of resource decides it.
│       ├── 0022_agent_threads.sql                Records which user owns each agent thread, which the engine that runs the threads does not know.
│       ├── 0022_decision_asks.sql                Stores questions agents put to the owner, decisions they took for the owner, and the owner's overrules.
│       ├── 0023_imported_threads.sql             Records which agent threads were imported from old Pi or OMP session files, and whether they can go on.
│       ├── 0023_thread_secret_requests.sql       Stores the secrets an agent thread asked the user for, as password-manager references, never as values.
│       ├── 0024_thread_secret_values.sql         Lets the user answer an agent's secret request with a typed value, of which only the fact is recorded.
│       ├── 0025_thread_ui_parts.sql              Stores output of agent threads that is shown to people beside the conversation, such as long tool output.
│       ├── 0026_thread_side_questions.sql        Marks the hidden threads behind side questions, which a user asks beside a running agent thread (/btw).
│       ├── 0027_thread_tool_status.sql           Stores the status lines tool servers show on an agent thread, only the latest text of each.
│       ├── 0027_user_settings.sql                Gives each user one flexible settings record that holds only what the user changed.
│       ├── 0028_thread_factory_sessions.sql      Marks threads imported from the factory's own agents, kept for later analysis and hidden from the lists.
│       ├── 0029_usage_records.sql                Stores token and cost usage of the coding agents on the host, as the data behind the usage dashboard.
│       ├── 0030_imported_threads_synced.sql      Records how far an imported agent thread has caught up with its original session file.
│       ├── 0031_thread_configs.sql               Stores each agent thread's role and the settings in which it deviates from the defaults.
│       ├── 0032_thread_workspaces.sql            Links each agent thread to the factory workspace (a branch in its own worktree) it works in.
│       ├── 0033_adopted_threads.sql              Marks agent threads that had no owner in the engine and were given to the host's owner login.
│       ├── 0034_thread_workspace_follow_ups.sql  Stores what the backend still has to do by itself after a review or merge of a thread's workspace was asked for.
│       ├── 0035_thread_workspace_continuation.sql  Remembers that a thread moved to a fresh workspace and its agent has not been told yet.
│       ├── 0036_thread_workspace_review_rounds.sql  Counts the reviews an agent started on its own, so a review and fix loop always returns to the user.
│       ├── 0037_thread_workspace_merge_call_off.sql  Unused column for a merge the user called off before the thread's agent was told of it.
│       ├── 0038_thread_workspace_worktree_request.sql  Database step that stores a read-only agent's pending request for a worktree of its own to make changes in.
│       ├── 0039_change_commit_order.sql          Number a user's changes in the order they become visible, so a device that reads on from the last `seq` it saw misses…
│       ├── 0040_removed_mounts.sql               Folders the user unmounted, which listing threads must not mount again; mounting one by hand deletes its row. Apart…
│       ├── 0041_canvas_mutation_retention.sql    Schema step that marks which rows of the canvas edit log may be pruned later.
│       ├── 0041_setting_changes.sql              When each synced setting last changed, for the exchange between the user's hosts (`lib/settings_sync.py`, the only…
│       ├── 0042_usage_hosts.sql                  Usage of every host of the network: each host keeps a copy of the others' records (`lib/usage_sync.py`), so a request…
│       ├── 0043_login_changes.sql                When each synced Pi login of this machine last changed (`lib/login_sync.py`): the newest wins on every host. digest: of…
│       ├── 0044_usage_daily_host.sql             Schema step that records on which host each daily usage sum was used.
│       ├── 0045_login_choices.sql                When the owner last switched the Claude account Pi uses (`lib/login_sync.py`), NULL when never: the latest switch…
│       ├── 0045_scheduled_tasks.sql              Prompts the backend sends to agent threads on a schedule (lib.threads.scheduled_tasks), and their runs…
│       ├── 0046_thread_agents.sql                The agent a thread runs as on top of its role (contract thread-agents), fixed when the thread starts: `{"id",…
│       ├── 0047_thread_workspace_told_reading.sql  What a thread's agent was last told of reading the main checkout (contract reading-session): the workspace and how its…
│       ├── 0048_thread_spares.sql                Threads prepared ahead of use, so that a new one starts at once. Written only by `lib/threads/spare_threads.py` and…
│       ├── 0049_thread_spare_start.sql           What a ready spare's process was started with (`lib/threads/spare_threads.py`): a claim compares it with now.
│       ├── 0050_scheduled_tasks_biweekly.sql     A weekly cron schedule that skips every other week (`lib/threads/scheduled_tasks.py`), which cron itself cannot say.
│       ├── 0051_workspace_reviews.sql            Every review of a workspace with what its agent made of the findings (contract workspace-reviews): the factory keeps…
│       ├── 0052_claude_api_keys.sql              API keys of the owner's Claude accounts, whose credits pay once every subscription is used up, and what they paid for.…
│       ├── 0053_claude_limit_finding.sql         ?
│       ├── 0054_claude_switching_host.sql        Whether this host may switch the Claude accounts, as its last look found: if not, a refused call asks the other hosts.
│       ├── 0055_workspace_review_failure.sql     Why a review failed, so that nothing was judged (contract review-findings): such a round has no verdict and no…
│       ├── 0056_workspace_review_translation.sql  A review in plain language for the user (contract finding-translation).
│       └── 0057_workspace_review_rulings.sql     What became of a review's findings, by their ids (contract finding-answers). `findings` holds all that are open after…
├── deploy/                                       Runs the app in production: its system services, their launch scripts and access over the private network.
│   ├── addresses.json                            The one list of local addresses and ports of the app's services, for development, production and shared ones.
│   ├── gigachad-bot-backup.service               Backs production's database up; started by its timer
│   ├── gigachad-bot-backup.timer                 ?
│   ├── gigachad-bot-catch-up.service             One-shot systemd service that deploys on this host what other hosts landed.
│   ├── gigachad-bot-catch-up.timer               systemd user timer that regularly has this host deploy what other hosts landed.
│   ├── gigachad-bot-dev.service                  The development stack of the main checkout. Only `install-systemd-service.sh --development` installs it: a production…
│   ├── gigachad-bot-genai-host.service           Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools.
│   ├── gigachad-bot-pi-engine.service            Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run.
│   ├── gigachad-bot-preview-gate.service         Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews.
│   ├── gigachad-bot.service                      Systemd user unit that keeps the production backend running and points it at production's genai-host.
│   ├── install-systemd-service.sh                Installs and enables the production system services, or on request the development one, without starting them.
│   ├── lib.sh                                    Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, addresses.
│   ├── load-env.sh                               Loads gigachad's environment file into the script that sources it, without overriding variables already set.
│   ├── run-production-genai-host.sh              Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher.
│   └── tailscale-serve.sh                        Opens a local port to the private Tailnet over HTTPS, for the backend or the preview gate.
├── explorations/                                 ?
│   ├── code-cleanup-factory.md                   ?
│   └── test-and-merge-cost/                      ?
│       └── .memory_store                         ?
├── factory.yaml                                  Tells the agent factory how to handle this repository: hooks, checks, protected files, previews and claimable apps.
├── factory/                                      Scripts that check a change to this repository and start a preview of it, for developers and the agent factory.
│   ├── gates.sh                                  The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
│   ├── import_packages.py                        Custom import rule that checks the Python library's packages only import what their declared list allows.
│   ├── preview.sh                                Starts and stops the app copy the factory's final review checks, and feeds previews with plans and sample findings.
│   ├── preview_factory.py                        Stand-in for the factory command inside a preview, so that it can change only the data fed into that preview.
│   ├── preview_findings.ts                       Writes made-up findings into a running preview so that its Findings panel can be judged on realistic entries.
│   ├── preview_sample_plan.py                    Gives a claimed app a made-up factory plan of its sample repository, so that its factory views have content.
│   ├── preview_sample_plan.ts                    Writes the records of a sample plan with a merged, a running and a blocked wave, for a claimed app to show.
│   ├── preview_samples/                          Made-up sample files that a claimed app holds, so that agents can check how the app shows each kind of file.
│   │   ├── conversion-analysis.ipynb             ?
│   │   ├── temperature-handbook.md               ?
│   │   └── temperature-scales.tex                ?
│   ├── preview_seed.py                           Fills a claimed app with sample content before it starts, so that a UI check finds one example of each kind.
│   └── suite_times.py                            Measures how long each test suite of a check run takes and prints a report of the slowest tests and files.
├── genai-host/                                   The local service that gives the Python backend language models, agent threads, agent tools and user memory.
│   ├── bunfig.toml                               A temp folder of the run's own, removed with it.
│   ├── extensions/                               Add-ons loaded into the app's agent threads for language models, what is remembered about the user, and notes.
│   │   ├── gateway-provider.ts                   Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys.
│   │   ├── user-memory.ts                        Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt.
│   │   └── zettelkasten.ts                       Pi extension that lets an agent's file tools open note paths and marks notes the agent changed as unread.
│   ├── package.json                              Package manifest of genai-host: its dependencies and its start, test and type-check commands.
│   ├── src/                                      Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory.
│   │   ├── answer-schemas.ts                     The shapes of the answers genai-host gives the backend. `PYTHON_MODELS` names those the backend's Python models are…
│   │   ├── auth.ts                               Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them.
│   │   ├── engine/                               Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events.
│   │   │   ├── agents.ts                         Sets up which agents a thread can be: the registry over the user's own agent files and the installed library.
│   │   │   ├── factoryGrants.ts                  Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted.
│   │   │   ├── index.ts                          Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills.
│   │   │   ├── modelAliases.ts                   Turns the model name an agent file uses, such as `sonnet`, into a model the engine lists.
│   │   │   ├── ownThreads.ts                     Keeps a workspace's live preview from changing the user's real threads: it may change only threads it created.
│   │   │   ├── piService.ts                      Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
│   │   │   ├── piThreads.ts                      Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id.
│   │   │   ├── roleDefinition.ts                 Works out the full setup of an agent thread from its role, its agent, user and project settings and its own changes.
│   │   │   ├── threadSetup.ts                    Updates an existing agent thread to the current settings of its role and agent just before its next turn starts.
│   │   │   └── threadsStore.ts                   Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest.
│   │   ├── explainers.ts                         Lets genai-host wake the agent factory's finding explainer or request a clean-up of a repository's findings.
│   │   ├── explorations.ts                       HTTP routes of the app's Findings panel, answered from memory-store's exploration library.
│   │   ├── factoryCli.ts                         Runs actions of the agent factory through its command line, for factory grants and finding explainers.
│   │   ├── gateway/                              Serves language models to the app through an OpenAI-style HTTP API: chat completions, model list and provider quota.
│   │   │   ├── cheapModel.ts                     Asks a cheap language model one question, for small chores that need no agent.
│   │   │   ├── completionBridge.ts               Builds the one completion backend of this genai-host, which runs model calls through Pi.
│   │   │   ├── extension.ts                      Locates the Pi extension that offers a Pi child process this genai-host's models for providers it has no login for.
│   │   │   ├── index.ts                          Serves genai-host's OpenAI-style HTTP routes for chat completions and the model list, plus provider quota.
│   │   │   └── previewModel.ts                   Pins a genai-host's chat completions and agent threads to one model from the environment, so review previews stay cheap.
│   │   ├── json.ts                               Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk.
│   │   ├── library.ts                            Serves the store over HTTP: searches, installs and removes agents, skills and connectors.
│   │   ├── logins.ts                             HTTP routes that list, sign in to and sign out of everything that needs a login, through one flow of questions.
│   │   ├── memory/                               HTTP access for the app's Memory window, where the user browses and edits what the assistant remembers about them.
│   │   │   └── routes.ts                         HTTP routes of the app's Memory window: browse, read and edit the user's long-term memory topics.
│   │   ├── server.ts                             Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory.
│   │   ├── tools/                                The tools gigachad gives its agents (browser, terminal, web search, notes, memory and more) and the server for them.
│   │   │   ├── backend.ts                        The one authenticated request function by which genai-host calls the Python backend, and the store of typed-in secrets.
│   │   │   ├── browser.ts                        The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots.
│   │   │   ├── browserSessions.ts                Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up.
│   │   │   ├── browserStream.ts                  WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back.
│   │   │   ├── chatTools.ts                      Lets chat completions call a small set of the app's agent tools without an agent thread.
│   │   │   ├── childEnv.ts                       Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own.
│   │   │   ├── deps.ts                           Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend.
│   │   │   ├── edits.ts                          Exact text replacements by which an agent changes a text it wrote before instead of sending it again.
│   │   │   ├── findings.ts                       The agent tool by which a thread's agent reports a problem it noticed, stored with the repository's findings.
│   │   │   ├── host.ts                           Starts the MCP tool server that gives agent threads gigachad's own tools, and runs the tools' lifecycle hooks.
│   │   │   ├── index.ts                          The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool.
│   │   │   ├── intercom.ts                       Decides which agent sessions can message each other through the `intercom` tool, and opens the store of their messages.
│   │   │   ├── memory.ts                         The agent tools for the user's long-term memory: browse, read, remember and edit topics.
│   │   │   ├── plot.ts                           The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user.
│   │   │   ├── plugins.ts                        The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use.
│   │   │   ├── preview.ts                        The agent tool that opens a file of the thread's working directory in the user's file panel.
│   │   │   ├── process.ts                        The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.
│   │   │   ├── publicFetch.ts                    A GET that reaches public internet addresses only, on every redirect hop, for callers who may not read what this host…
│   │   │   ├── runners.ts                        The agent tools that reserve a place for a job on one of the user's machines and tell the agent how to run it there.
│   │   │   ├── schedule.ts                       The agent tools that create, list and delete the user's scheduled tasks, which the backend keeps and runs.
│   │   │   ├── secrets.ts                        The agent tools that ask the user for a secret and list the secret names a role may use, never showing values.
│   │   │   ├── web.ts                            The agent tools for searching the web and reading a web page as Markdown.
│   │   │   ├── widget.ts                         The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it.
│   │   │   ├── workspace.ts                      The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in.
│   │   │   └── zettelkasten.ts                   The agent tools that search the user's notes (zettelkasten) and write new ones.
│   │   └── zettelkasten/                         Stores and searches the user's notes (zettelkasten), Markdown files on disk, and serves them to the app.
│   │       ├── matchNotes.ts                     A separate program that matches notes against search terms, so a runaway search expression cannot block genai-host.
│   │       ├── noteFile.ts                       Where the zettelkasten lies and how a note's file holds its header and its unread mark.
│   │       ├── routes.ts                         The HTTP routes under `/zettelkasten/`, through which the app lists, searches, reads and changes notes, folders and…
│   │       ├── sortNote.ts                       Picks folder and tags for a new zettelkasten note by asking the cheap model and reading its text answer.
│   │       ├── store.ts                          Reads, searches and changes the user's zettelkasten, Markdown notes in one level of folders.
│   │       └── writeRequest.ts                   Words the request for a new zettelkasten note to a thread's model and splits its Markdown answer into the note.
│   └── tsconfig.json                             TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled.
├── package.json                                  Joins the agent definitions, genai-host, packages/, perf and the diagram service src/c4 into one bun workspace.
├── packages/                                     Self-contained packages the app builds on: agent factory and control, model calls, merging, stored knowledge and more.
│   ├── agent-catalogues/                         ?
│   │   ├── README.md                             ?
│   │   ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│   │   ├── package.json                          ?
│   │   ├── src/                                  ?
│   │   │   ├── index.ts                          The entry of agent-catalogues: finds and downloads the agents, skills and connectors the store offers, ready to be…
│   │   │   ├── marketplaces.ts                   The agent and skill catalogues read from marketplace repositories on GitHub. `load` delivers the content as the…
│   │   │   ├── marketplaces/                     ?
│   │   │   │   ├── download.ts                   Puts an offered agent or skill into a temp folder for the library, refusing what is incomplete or unsafe.
│   │   │   │   ├── git.ts                        Runs git on repositories of strangers, cut off from the user's and machine's settings and limited to https.
│   │   │   │   ├── marketplace.ts                Reads a marketplace repository's plugin list into the agents and skills it offers, refusing unusable ones.
│   │   │   │   └── repositoryCache.ts            Keeps a local copy of a GitHub repository's present state, shared by all processes using one cache folder.
│   │   │   ├── mcpRegistry.ts                    The searchable catalogue of connectors from the public MCP registry.
│   │   │   ├── types.ts                          The public types of agent-catalogues: a source of the store, what it offers and the content it delivers. The two kinds…
│   │   │   └── vendorConnectors.ts               The hand-picked catalogue of connectors: remote MCP servers that the vendor of a service runs itself and that programs…
│   │   └── tsconfig.json                         ?
│   ├── agent-factory/                            The agent factory: runs coding agents in the background, checks their work and merges it into a repository.
│   │   ├── .docs/                                Hand-written explanations of the agent factory's large features: planning, and the branches where work collects.
│   │   │   ├── central-worktree.md               Explains where factory work collects before it lands: central branches, their worktrees, syncs and workspaces.
│   │   │   └── planning.md                       ?
│   │   ├── .gitignore                            Keeps installed packages and local run output of the agent factory package out of git.
│   │   ├── AGENTS.md                             The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats.
│   │   ├── README.md                             Explains what the agent factory is: architecture in one picture, features, terms, settings, installation, stored state.
│   │   ├── VIEWS.md                              Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards.
│   │   ├── bunfig.toml                           Configures the Bun test runner to load the factory's shared test setup before every test file.
│   │   ├── defaults.yaml                         Sets the default AI model of each tier, and the tier each factory agent role runs on.
│   │   ├── package.json                          Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies.
│   │   ├── protocol/                             ?
│   │   │   ├── architect.md                      ?
│   │   │   ├── asking.md                         ?
│   │   │   ├── coder.md                          ?
│   │   │   ├── committer.md                      ?
│   │   │   ├── contracts.md                      ?
│   │   │   ├── effort.md                         ?
│   │   │   ├── every-task.md                     ?
│   │   │   ├── explainer.md                      ?
│   │   │   ├── fast-lane.md                      ?
│   │   │   ├── goal-links.md                     ?
│   │   │   ├── hand-over.md                      ?
│   │   │   ├── map.md                            ?
│   │   │   ├── orchestrator.md                   ?
│   │   │   ├── planner.md                        ?
│   │   │   ├── read-only-shell.md                Shared prompt fragment telling agents that may only read how they are allowed to use their shell.
│   │   │   ├── reviewer.md                       ?
│   │   │   ├── scout.md                          ?
│   │   │   ├── task-agent.md                     ?
│   │   │   └── test-suites.md                    ?
│   │   ├── scripts/                              Developer commands of the agent factory: sample answers and generated models, costs, measurements, trials, data moves.
│   │   │   ├── answer-samples.ts                 Regenerates the published sample answers of the factory and the record of their shapes.
│   │   │   ├── compare-ways.ts                   Trial script that runs one plan with its agents as engine threads on real models and checks how they did.
│   │   │   ├── generate-models.ts                Generates the Python models and the published TypeScript types from the schemas of the `answer-schemas.ts` files and of…
│   │   │   ├── import-feedback.ts                One-time command that turns stored brainstorm feedback records into findings.
│   │   │   ├── measure-follow.ts                 Benchmark of what following an agent thread costs per new transcript entry as the transcript grows.
│   │   │   ├── measure-looks.ts                  Benchmark of what a supervising session costs with a factory of real size, or with one running task when idle.
│   │   │   ├── migrate-task-starts.ts            One-time script that moves the start commands of old task records into files of their own.
│   │   │   ├── quality-baseline.ts               Prints the quality figures of the factory's work in a time window, each with the number of cases it rests on: releases,…
│   │   │   └── tool-sizes.ts                     Prints how much text each agent role's tool definitions take up, as a markdown report.
│   │   ├── src/                                  Source of the agent factory, which has coding agents build changes in the background, checks them and merges them.
│   │   │   ├── actions/                          Defines the agent factory's commands and the tools through which agents call them and do their work.
│   │   │   │   ├── action-loading.ts             Loads a factory action by name and runs it with its parameters checked against the action's schema.
│   │   │   │   ├── action.ts                     Defines what a factory action is, plus the parameter schemas, helpers and help text all actions share
│   │   │   │   ├── actions-brainstorm.ts         Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications
│   │   │   │   ├── actions-contexts.ts           Action that shows what an agent was given at each launch: its first context, part by part, and its cache share
│   │   │   │   ├── actions-contracts.ts          Action that changes one part of a plan's contract and tells the waves that work by it
│   │   │   │   ├── actions-decisions.ts          Actions to list a session's decisions and to record one the supervisor took on the owner's behalf
│   │   │   │   ├── actions-explainers.ts         The explainers namespace: `explainers.wake`, `explainers.cleanUp` and `explainers.get` over the explainer of a…
│   │   │   │   ├── actions-figures.ts            The figures namespace: `figures.export`, the factory's figures as rows for programs (`stats/figures-export.ts`,…
│   │   │   │   ├── actions-gates.ts              Action that runs a branch's merge checks in the background, and the notice of how that run ended
│   │   │   │   ├── actions-grants.ts             Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants
│   │   │   │   ├── actions-graph.ts              The graph namespace (contracts graph-action and graph-agents), the graph of waves of a repository's open plans:…
│   │   │   │   ├── actions-help.ts               Action that explains the factory's actions: a one-line list of all of them, or one in full
│   │   │   │   ├── actions-insights.ts           Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends
│   │   │   │   ├── actions-map.ts                Action that previews which parts of a repository's map an agent role gets, with token estimates
│   │   │   │   ├── actions-notices.ts            Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones
│   │   │   │   ├── actions-planner.ts            The planner namespace (contract planner-run): `planner.start` runs the optional planner of a repository in the…
│   │   │   │   ├── actions-plans.ts              Actions to start approved plans, land a finished one, read its state and cost report, and settle its open points
│   │   │   │   ├── actions-release.ts            Actions to check whether the factory's own installed release is out of date and to promote a newer one
│   │   │   │   ├── actions-reviews.ts            The reviews namespace: `reviews.findings` and `reviews.texts`, the factory's reviews for programs that keep them…
│   │   │   │   ├── actions-scouts.ts             Actions to send a read-only agent (scout or explainer) that does one task, and to read its report
│   │   │   │   ├── actions-settings.ts           Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml
│   │   │   │   ├── actions-tasks.ts              Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them
│   │   │   │   ├── actions-test-kit.ts           Test helpers that start and read tasks and waves through actions, or stand in for the process running a task
│   │   │   │   ├── actions-waves.ts              Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel
│   │   │   │   ├── actions-workspaces.ts         Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release
│   │   │   │   ├── agent-tools.ts                The table of factory tools an agent thread can call, with each tool's parameter schema and what it does.
│   │   │   │   ├── brainstorm-session.ts         The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is…
│   │   │   │   ├── calling-agent.ts              Who calls a graph action and which brainstorm the call is about (contract graph-agents), from the agent values or the…
│   │   │   │   ├── factory-call.ts               The calls behind the `factory` tool, Pi-free: every core action for an agent, one tool call per action.…
│   │   │   │   ├── factory-tool.ts               Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer
│   │   │   │   ├── git-tool.ts                   A scout's read-only `git` tool: runs `git <args>` without a shell, for the history the read tools cannot see.
│   │   │   │   ├── hand-over-tool.ts             The tools an agent thread hands over its result with, one per contract of `agent-definitions/contracts`, and what only…
│   │   │   │   ├── map-tools.ts                  The map tools of every agent over the `repo-map` package: `map_read` and `map_write`.
│   │   │   │   ├── namespaces.ts                 Builds the complete table of factory actions with its types, loading every group of actions at once.
│   │   │   │   ├── notifier.ts                   Watches for news of background factory work and delivers it as notices into the session that supervises it.
│   │   │   │   ├── spawn-subagent-tool.ts        The `spawn_subagent` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait.…
│   │   │   │   └── thread-supervisors.ts         Delivers factory notices to engine threads from outside their Pi process, as context added to the thread
│   │   │   ├── agent-call.ts                     Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result.
│   │   │   ├── agents/                           Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost.
│   │   │   │   ├── agent-contexts.ts             Records what text each agent session was given as context at launch, and how much of its first request hit the cache.
│   │   │   │   ├── agent-definitions.ts          The definitions of the factory's agents: `agents/<role>.md` at the root of the repository or release this module runs…
│   │   │   │   ├── agent-roles.ts                Defines for each agent role its prompt parts and its allowed tools and factory actions.
│   │   │   │   ├── agent-runs.ts                 Logs every agent launch and finds an agent's session files and engine threads from those records.
│   │   │   │   ├── context-launcher.ts           Builds every agent's system prompt and first message from its role's definition and declared parts.
│   │   │   │   ├── context-map.ts                Renders the parts of the repository map that go into an agent's first context, chosen by its goal or its files.
│   │   │   │   ├── explainer-queue.ts            Decides which findings the next explainer run gets and records what its answer does to them.
│   │   │   │   ├── explainer-runner.ts           `bun explainer-runner.ts <explainer dir>`: the detached job of one repository's explainer (`explainers.ts` starts it…
│   │   │   │   ├── explainers.ts                 Starts and reports the background job that lets explainer agents work through a repository's reported findings.
│   │   │   │   ├── hand-over.ts                  The hand-over an agent's turn expects and what the agent handed over, kept with its factory session, so that any…
│   │   │   │   ├── map-use.ts                    Logs, per plan, how agents were given, read and wrote the repository map, and keeps the plan's map report.
│   │   │   │   ├── message-client.ts             How every process of the factory reads and writes pool messages (contract factory-pools, "The client"): each call is a…
│   │   │   │   ├── message-host.ts               The one holder of the machine's pool messages (contracts factory-pools and pools-build): harness-bridge's message pools…
│   │   │   │   ├── messages.ts                   Defines the names of the factory's message pools and addresses, and reads the factory's data of a pool message.
│   │   │   │   ├── metrics.ts                    Computes the costs, times and counts the factory shows about its agent runs, tasks, waves and plans.
│   │   │   │   ├── prompts.ts                    Loads the factory's own prompt texts for its agent roles and declares the scout's report format.
│   │   │   │   ├── rate-limit-wait.ts            The wait before an agent's rerun after the provider's rate limit, for the two places that rerun one: the role children…
│   │   │   │   ├── role-child.ts                 Runs the factory's read-only agents, such as reviewers and scouts, as threads of the agent engine.
│   │   │   │   ├── scout-runner.ts               Background process that carries out one scout: waits its turn, runs the agent and saves its report.
│   │   │   │   ├── scout-test-kit.ts             Test helper that fakes scouts, the factory's read-only exploring agents, without starting a real agent
│   │   │   │   ├── scouts.ts                     Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map.
│   │   │   │   ├── session-figures.ts            Counts what an agent's session used and did: tokens, turns, tool calls, failures, and where its time and rounds went.
│   │   │   │   ├── subagents.ts                  Defines each subagent type (scout, explainer): its parameters and the text of the tool that starts one.
│   │   │   │   ├── thread-agent.ts               Turns a factory role and launch into what an engine thread starts with: model, prompt, tools and settings.
│   │   │   │   ├── thread-launch.ts              Starts a factory agent as an engine thread and records its launch, for every launch point: the read-only roles and…
│   │   │   │   ├── thread-transcript.ts          Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way.
│   │   │   │   ├── tool-failures.ts              Tool calls that ended in an error, recorded by `recordToolFailure` for an engine thread by its follower…
│   │   │   │   ├── tool-server-runner.ts         Background process, one per machine, that serves the factory's tools to agent threads and holds their messages.
│   │   │   │   ├── tool-server.ts                Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.
│   │   │   │   └── wave-flow.ts                  Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time.
│   │   │   ├── answer-samples.ts                 Generated sample answers of the factory's published read actions, type-checked against the answer contract.
│   │   │   ├── answer-schemas.ts                 The factory's answers as schemas, one per answer shape: the factory's own code uses their `Static` type.…
│   │   │   ├── answer-shapes.json                Committed JSON shape of each versioned answer the factory publishes to clients, to notice breaking changes.
│   │   │   ├── answers.ts                        Defines the data types of the factory's published answers: tasks, waves, plans, brainstorms, scouts, releases and more
│   │   │   ├── base/                             Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts.
│   │   │   │   ├── agent-values.ts               The names of the values the factory hands to an agent's tools, hooks and shell, and their readers: from the file…
│   │   │   │   ├── base-test-kit.ts              The helpers any layer's tests share: it imports base/ alone, so a test that needs nothing above base/ is not picked for…
│   │   │   │   ├── card.ts                       Defines the card: the one data shape in which every factory event is shown to people and clients.
│   │   │   │   ├── config.ts                     Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.
│   │   │   │   ├── control-group.ts              Reads from Linux control groups how much CPU and memory the factory's processes use, and names those groups
│   │   │   │   ├── decision-ask.ts               Defines how an agent asks its supervisor for a decision: the fields, their validation and the plain-text form.
│   │   │   │   ├── dependency-checkouts.ts       Gives a wave's worktrees read-only checkouts of the other repositories its plan depends on.
│   │   │   │   ├── draft.ts                      Drafts a first factory.yaml for a repository from the shipped template.
│   │   │   │   ├── engine.ts                     Connects a factory process to the machine's Pi engine, the service that runs agent threads.
│   │   │   │   ├── factory.template.yaml         Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings.
│   │   │   │   ├── git-rules.ts                  Which `git` calls the `git` tool (`actions/git-tool.ts`) runs: read-only subcommands alone, with no argument that…
│   │   │   │   ├── git.ts                        The factory's git layer: reads branches, diffs and task state, snapshots work and removes worktrees.
│   │   │   │   ├── home.ts                       Where the factory keeps its machine state: its home, the folders and lock paths in it that several areas share, and the…
│   │   │   │   ├── job.ts                        The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end.
│   │   │   │   ├── lock.ts                       Pid locks of the factory's background runners and the one way such a runner is started.
│   │   │   │   ├── machine-sampler-runner.ts     Background process that records the machine's load at a fixed interval while the factory works
│   │   │   │   ├── machine-sampler.ts            Defines what a sample of the machine's load holds and starts the one background process that takes them
│   │   │   │   ├── machine-usage.ts              Runs a heavy command such as a test run and records how much CPU time and memory it used
│   │   │   │   ├── models.ts                     Keeps the user's list of models the factory may use, and the /factory models command that edits it.
│   │   │   │   ├── pi-events.ts                  The events of an agent's run in Pi's shapes, and what they say of the run's answers.
│   │   │   │   ├── read-only-view.ts             The way out of a session's read-only view of its workspace, for the factory's own work.
│   │   │   │   ├── release-call.ts               Runs a factory action in a fresh process with the code of a chosen factory release
│   │   │   │   ├── release-roots.ts              Which release of the factory runs: the release links, the factory roots runners start from, the release that holds a…
│   │   │   │   ├── release-users.ts              Tracks which running processes use which published release of the factory, so none in use is deleted
│   │   │   │   ├── run-facts.ts                  Records and reads the measurements of factory runs: launches, prompts, gates, waits, merges and machine use.
│   │   │   │   ├── run.ts                        Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment.
│   │   │   │   ├── session-move.ts               Lets a Pi agent session resume in another work folder without losing its prompt cache.
│   │   │   │   ├── settings.ts                   Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents.
│   │   │   │   ├── spawn.ts                      Starts and stops the factory's background processes so that they survive their caller, and limits its browsers' CPU use.
│   │   │   │   ├── store-test-kit.ts             Test helper that fills and reads memory stores directly on disk.
│   │   │   │   ├── store.ts                      The factory's access to memory stores, where plans, briefs and their facts are kept.
│   │   │   │   ├── thread-record.ts              Where the record of an engine thread lies (contract factory-thread-agents) and the variable naming it to the thread's…
│   │   │   │   └── util.ts                       Small helpers shared by the whole factory: its error type, undo reporting, id lookup, text formats and usage sums.
│   │   │   ├── central-worktree/                 ?
│   │   │   │   ├── central-test-kit.ts           Makes a central branch of any kind in a test's temporary repository, for rule cases that run against all three…
│   │   │   │   ├── central.ts                    Defines what a central branch is and how the kinds that use one (plan, wave, chat workspace) differ.
│   │   │   │   ├── fork.ts                       Creates and cleans up a central branch with its worktree, as plans, waves and workspaces need it.
│   │   │   │   ├── land.ts                       Lands a central branch on its target (contract central-branch), and does what follows a landing: tells what lands on…
│   │   │   │   ├── proof.ts                      The gate proof of a central branch or a target: `merge_gates` of the branch's `factory.yaml` run on its tip in a…
│   │   │   │   └── sync.ts                       How a central branch follows its target and its sources (contracts central-branch, central-sources and target-sync),…
│   │   │   ├── cli.ts                            The `factory` command: runs any factory action from the shell and answers as text or JSON.
│   │   │   ├── core.ts                           The factory's public programming interface: the package's main export, for running factory actions from code.
│   │   │   ├── detail-text.ts                    `agent-factory/detail-text`: the markdown a person reads about a task's messages, a wave's orchestrator, its reviews…
│   │   │   ├── figures-export-sample.json        ?
│   │   │   ├── generated-answers.ts              Generated by scripts/sync-factory-answers.sh from packages/agent-factory/src/answer-schemas.ts: do not edit, rerun the…
│   │   │   ├── notify/                           Decides what news of background factory work each supervising session is told, and claims the pool messages sent to it.
│   │   │   │   ├── decisions.ts                  Logs the decisions of a supervisor and its waves' orchestrators and finds the open notice each one answers.
│   │   │   │   ├── notice-look.ts                Answers a Pi session's regular check for news: what to tell it, retry, draw and watch.
│   │   │   │   ├── notified.ts                   Remembers which notices were sent, so none is sent twice, even with several sessions or restarts.
│   │   │   │   ├── notify.ts                     Decides which events of tasks and waves a supervising session is told about, and how each notice reads.
│   │   │   │   ├── older-plan-messages.ts        Takeover of the messages that processes of an older release stored by plan name (`messages.send`): each one no…
│   │   │   │   ├── planner-report.ts             Tells each supervisor of the plans a planner run changed what changed there, why and how to object (contracts…
│   │   │   │   └── supervisor-inbox.ts           The pool messages waiting for supervisors (contract pool-inboxes, "Supervisor"): which session gets those of a post…
│   │   │   ├── pi/                               Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions.
│   │   │   │   ├── brainstorm-session.ts         Gives a marked supervisor's Pi session the tool to read and write its brainstorm records.
│   │   │   │   ├── cards-tui.ts                  Draws factory notices and factory tool results as readable cards in the Pi terminal
│   │   │   │   ├── cli-test-kit.ts               Test helper that speeds up tests of the Pi extension by reading its tool descriptions once per test file
│   │   │   │   ├── defaults-command.ts           The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from
│   │   │   │   ├── index.ts                      The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks
│   │   │   │   ├── map-tools.ts                  Offers a Pi session the tools that read and write the repository's map.
│   │   │   │   ├── pool-tool.ts                  Registers the factory's `intercom` in a user's Pi session, a supervisor's or a coder's: the pool tool the factory's…
│   │   │   │   ├── register-factory-tool.ts      Registers the `factory` tool in a Pi session, with the schema of the caller's role and cards for its results.
│   │   │   │   ├── session-messages.ts           Adds pool messages to the user's Pi session and tells when each one is safe there: once the stored session holds it.
│   │   │   │   ├── spawn-subagent-tool.ts        Registers the `spawn_subagent` tool (`actions/spawn-subagent-tool.ts`) in a supervisor's Pi session.
│   │   │   │   ├── supervisor-session.ts         What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm
│   │   │   │   ├── task-detail-tui.ts            The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail
│   │   │   │   ├── task-session.ts               Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge
│   │   │   │   ├── test-preload.ts               Makes tests start faster by loading a few large libraries only when one of their functions is called
│   │   │   │   ├── thread-shell.ts               Hands the shell commands of a read-only agent's engine thread the agent's values.
│   │   │   │   ├── tool-failures.ts              Records the failed tool calls of a Pi session in the factory's failure log (`agents/tool-failures.ts`).
│   │   │   │   └── workspace-session.ts          Hooks of a Pi session in a factory workspace: syncs its worktree and keeps runs out while it lands
│   │   │   ├── plan/                             Carries a plan from its brainstorm through approval and building to landing on the repository's target branch.
│   │   │   │   ├── architect-runner.ts           Background process that runs one architect turn for a plan, then lets the plan's waiting waves start.
│   │   │   │   ├── architect.ts                  Runs a plan's architect, the read-only agent that links its goals and writes contracts between them, and logs its turns.
│   │   │   │   ├── architecture-result.ts        Checks what a plan's architect hands over: its decisions and that every contract it names exists.
│   │   │   │   ├── brainstorm-graph.ts           Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item.
│   │   │   │   ├── brainstorm.ts                 Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications and points.
│   │   │   │   ├── coder-kind.ts                 Who is in the message pools of the coders (contract coder-pools): a task's coder, a documenter included, and its…
│   │   │   │   ├── feedback.ts                   Defines the old `feedback` tool of factory agents and the shape in which a piece of feedback becomes a finding.
│   │   │   │   ├── graph-apply.ts                Changes the graph of the open plans in one batch, completely or not at all (contracts graph-action, graph-batch): links…
│   │   │   │   ├── graph.ts                      Reads the goals of a brainstorm, each joined with its current wave. Reads only.
│   │   │   │   ├── link-changes.ts               What follows a change of links between goals, or of the plan a goal belongs to (contract wave-links): the factory acts…
│   │   │   │   ├── message-kinds.ts              Who is in the factory's message pools `repository`, `plan` and `orchestrator` (contracts factory-pools, pool-inboxes…
│   │   │   │   ├── owner-notes.ts                Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide.
│   │   │   │   ├── plan-approval.ts              Turns an approved plan into work: its stores, a wave per specification and changed goals.
│   │   │   │   ├── plan-due.ts                   Starts every approved plan that has not started, resumes what a dead process left and wakes waves that may go on.
│   │   │   │   ├── plan-fix-waves.ts             The fix waves `<plan name>/fix-<n>` of a plan, and the one that resolves a conflict of its central branch with its…
│   │   │   │   ├── plan-landing.ts               Lands a finished plan: merges its branch into the target once its checks pass, or starts a wave to fix what stops it.
│   │   │   │   ├── plan-links.ts                 Turns links between plans, written before links named goals, into links between the plans' goals.
│   │   │   │   ├── plan-points.ts                Keeps a plan's list of open review remarks and hands the minor findings to tasks that fix them.
│   │   │   │   ├── plan-stage.ts                 What happens to a plan when one of its waves ends: start what became possible, or land the finished plan.
│   │   │   │   ├── plan-standing.ts              Decides where each plan stands: draft, parked, waiting, ready, running, landed, cancelled or stuck, and why
│   │   │   │   ├── plan-startable.ts             Checks whether an approved plan may start, and says why not before anything is created for it
│   │   │   │   ├── plan-state.ts                 Records what happened to a plan (declared, landed, failed to land) and answers its current state.
│   │   │   │   ├── plan-store.ts                 Creates and reads a plan's store, branch and specifications, and brings the target into the plan's branch on demand.
│   │   │   │   ├── plan-supervisors.ts           Which session supervises a plan, a wave or a private message pool, which plans are live, and what a session is for the…
│   │   │   │   ├── plan-views.ts                 Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost.
│   │   │   │   ├── planner-runner.ts             `bun planner-runner.ts <primary checkout>`: the planner's detached runner, the main of its job (`plannerJob`,…
│   │   │   │   ├── planner.ts                    Runs a repository's planner, the read-only agent that reduces the links between open plans, and records its runs.
│   │   │   │   ├── report-finding.ts             Stores what factory agents report through the `report_finding` tool, stamped with their task, wave, plan and commit.
│   │   │   │   ├── run-kinds.ts                  Who is in the message pools of agents that live for one run: `wave/<wave>`, where the reviewers, coders and the…
│   │   │   │   ├── sync-facts.ts                 Tells branch and worktree syncs what only plan and wave records know: open plan branches, landings, conflict tasks.
│   │   │   │   └── work-graph.ts                 Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress
│   │   │   ├── pool/                             Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps.
│   │   │   │   ├── agent-usage.ts                Measures how much CPU, memory and processes one agent launch uses, and marks the agent as running meanwhile.
│   │   │   │   ├── app-claims.ts                 Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool.
│   │   │   │   ├── borrowed-folder.ts            Lends agents that only read a work folder with installed dependencies, for one command or one preview.
│   │   │   │   ├── core-budget.ts                Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked.
│   │   │   │   ├── core-sizes.ts                 Works out how many processor cores a check or test probe should reserve, from what its recent runs used.
│   │   │   │   ├── launch-record.ts              What one launch of an agent is made of and records.
│   │   │   │   ├── pi-slots-folder.ts            Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies.
│   │   │   │   ├── pi-slots.ts                   Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.
│   │   │   │   ├── reading-folders.ts            Hands out bare work folders to agents that only read code, apart from the folders coders work in.
│   │   │   │   └── test-streaks.ts               Which tests a task is stuck on (contract test-runs): run again and again, slowly, without a pass.
│   │   │   ├── release.ts                        Promotes, rolls back and reports releases: which built version of the factory this machine actually runs.
│   │   │   ├── review-findings-sample.json       ?
│   │   │   ├── review-texts-sample.json          ?
│   │   │   ├── scenarios/                        Test support for running the whole agent factory end to end with real git and Pi, and the language model faked.
│   │   │   │   └── scenario-kit.ts               Test kit that runs the whole factory end to end in a temporary folder, with the language model faked.
│   │   │   ├── stats/                            Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports.
│   │   │   │   ├── cold-resumes.ts               Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost.
│   │   │   │   ├── figures-export.ts             The `figures.export` answer (contracts factory-figures-answer and review-records): one row per finished wave, its…
│   │   │   │   ├── insights-card.ts              The card of the `insights` answer (`insights.ts`, action `actions/actions-insights.ts`): totals and roles, then a block…
│   │   │   │   ├── insights-comparison.ts        The `measures` and `comparison` sections of the `insights` answer (contract insights-comparison): per wave its time…
│   │   │   │   ├── insights-errors.ts            Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents.
│   │   │   │   ├── insights-hand-overs.ts        The `handOvers` section of `insights`: the recorded hand-over turns of a scope counted per role and path (contract…
│   │   │   │   ├── insights-machine.ts           Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled.
│   │   │   │   ├── insights-roles.ts             Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting.
│   │   │   │   ├── insights-runtime.ts           Splits each wave's elapsed time into agents, checks, landing, and the waits in queues, for reviews and for answers.
│   │   │   │   ├── insights-specs.ts             Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration.
│   │   │   │   ├── insights-standstills.ts       The `standstills` section of the `insights` answer (contract standstill): how often and how long waves stood still, per…
│   │   │   │   ├── insights-summary.ts           Words what stands out in the factory's recent waves against the weeks before, plus a daily trend and outliers.
│   │   │   │   ├── insights-task-times.ts        Computes where each task's time went (queue, model, tools, tests, review) and how much of its work was discarded.
│   │   │   │   ├── insights.ts                   Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan.
│   │   │   │   ├── message-rows.ts               The messages of `figures.export`: one row per message the factory's pools still store, without what it says.
│   │   │   │   ├── plan-report.ts                Builds a plan's report: cost, time and reviews per wave and task, with failures, machine use and a closing summary.
│   │   │   │   └── reviews-export.ts             The `reviews.findings` and `reviews.texts` answers (contract review-records): what reviews of waves and workspaces…
│   │   │   ├── task/                             Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch.
│   │   │   │   ├── after-merge.ts                `hooks.after_merge` in the primary checkout: which changed files need them, running them, whether a run is owed.…
│   │   │   │   ├── coder-hand-over.ts            How a coder or documenter hands over its rounds with `coder_done` and its commit message with `commit_message`, for…
│   │   │   │   ├── coder-inbox.ts                Fetches a coder's messages from its pool, gives them to the coder and tells which of its questions pauses the task.
│   │   │   │   ├── coder-messages.ts             What a pool message does to the task of its coder (contracts coder-pools and coder-build), pure and without I/O.
│   │   │   │   ├── coder-tools.ts                The declarations of the retired `factory_ask_supervisor` and `factory_note`, which only coder and documenter threads of…
│   │   │   │   ├── commit-writer.ts              Runs a read-only agent that writes the commit message for a change no factory coder made, from its diff.
│   │   │   │   ├── commitmsg.ts                  Defines the rules for the factory's commit messages and changelog entries: limits, checks, prompts and fallback.
│   │   │   │   ├── core-test-kit.ts              Shared test kit for the factory's process tests: temporary git repos, factory homes and helpers.
│   │   │   │   ├── diff-pages.ts                 A diff or another long text as an agent reads it: numbered parts, each below what one tool answer may hold.
│   │   │   │   ├── findings.ts                   The factory's one home for review findings: gives them their ids, reads recorded ones of any form into `Finding` and…
│   │   │   │   ├── gate-progress.ts              How far the gates of a landing are, while they run (contract gate-progress).
│   │   │   │   ├── gates.ts                      Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail.
│   │   │   │   ├── hand-over-text.ts             What a coder handed over (contract coder-hand-over) as its readers take it from the task's log: the stored value, its…
│   │   │   │   ├── land-hook.ts                  Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands.
│   │   │   │   ├── landing-commit.ts             Builds the commit a landing puts on the target from the gated head: a branch's merge commit or its one commit, with the…
│   │   │   │   ├── launch.ts                     Starts factory tasks in the background, sends messages to their agents, and stops or deletes them.
│   │   │   │   ├── map-gaps.ts                   Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes.
│   │   │   │   ├── merge.ts                      Hands a landing to the merge queue and turns its answer into a result: merged, failed, conflict, gate failure and more.
│   │   │   │   ├── ops.ts                        Carries out what happens to one factory task: start, retry, cancel, take a message, end a round, merge.
│   │   │   │   ├── output-limits.ts              Decides when an agent has written too much output: a task's agent must report or stop, an orchestrator is reminded.
│   │   │   │   ├── pipeline.ts                   Decides what follows a coder's turn: gates, change checks, feedback round, review or merge.
│   │   │   │   ├── prepare-branch.ts             Prepares a branch for landing in its worktree: commits it, squashes it onto its base, brings the target in, drops…
│   │   │   │   ├── review-browser.ts             Runs the reviewer's browser commands, confined to the preview of the change under review.
│   │   │   │   ├── reviewer.ts                   Runs the reviewer agent on a diff and turns the verdict it hands over into the review's result.
│   │   │   │   ├── runner.ts                     Background process that runs a task's agent for one command in a leased worktree until the task rests.
│   │   │   │   ├── session-inbox.ts              Reads a task's session log from outside and keeps the file queue of factory commands for its runner.
│   │   │   │   ├── state.ts                      Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback.
│   │   │   │   ├── task-shape.ts                 Defines, validates and renders what a task asks for: one text, or change, contracts and tests.
│   │   │   │   ├── task-steps.ts                 Task steps that need no wave: its diff, a command to a resting task, and the work a removal would drop.
│   │   │   │   ├── task-views.ts                 Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now.
│   │   │   │   ├── tasks.ts                      Stores the factory's list of tasks, one JSON record per task, and each task's start command, lock and markers.
│   │   │   │   ├── thread-task.ts                Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.
│   │   │   │   ├── tool-outbox.ts                Posts what older releases wrote for or by a coder into the message pools, and checks old ask and note calls.
│   │   │   │   ├── upstream-runner.ts            `bun upstream-runner.ts <repo> <branch>`: brings what other hosts landed into the local branch (`upstream.ts`) and…
│   │   │   │   ├── upstream.ts                   A target branch and its upstream, which other hosts land on too: first come, first served.
│   │   │   │   └── worktree-sync.ts              Decides when a running coder's worktree gets its moved target, and refuses its file tools' writes outside that worktree.
│   │   │   ├── test-preload.ts                   Test setup loaded before every test file of the factory: keeps tests off the machine's real factory.
│   │   │   ├── views/                            Turns the factory's recorded state into what people and agents see: answers, cards, the work tree and agents table.
│   │   │   │   ├── agent-view.ts                 Cleans paths and long ids out of text shown to agents and words factory errors with a way out.
│   │   │   │   ├── brainstorm-answer.ts          Builds the brainstorm answer: its records, what each led to as a graph, and the state of its plans, waves and tasks.
│   │   │   │   ├── brainstorm-settled.ts         Splits the brainstorm answer into what is live and one part per ended plan, loaded only when a view opens it.
│   │   │   │   ├── cards.ts                      Builds the cards of tasks, waves and other factory events, and the text and notices an agent reads from them.
│   │   │   │   ├── plan-answer.ts                Builds the answer to "show me this plan": where it stands, its waves, tasks and what each specification cost.
│   │   │   │   ├── plan-card.ts                  Builds the short card that tells the supervisor a plan has landed on its target branch.
│   │   │   │   ├── session-widget.ts             Lays out the factory panel above the Pi editor: tree of work, agents table, clicks, sorting and scrolling.
│   │   │   │   ├── task-detail.ts                Writes the readable markdown page of one task, or of a wave's orchestrator or reviewer, or a plan's architect.
│   │   │   │   ├── tree-input.ts                 Gathers from the factory's state everything the work tree and agents table show, and what notifications judge.
│   │   │   │   ├── view-fixtures.ts              Ready-made example data for the factory's tests, and the sample answers that guard its published answer format.
│   │   │   │   ├── view-rows.ts                  Turns the factory's state into the work tree (now, plans, history) and agents table of the wave listing and Pi panel.
│   │   │   │   └── wave-answers.ts               Builds the answers to "list the waves" and "show this wave", with plans, agents, tree and brainstorm joined in.
│   │   │   ├── wave-graph/                       Decides, on values alone, how goals of the factory's plans wait for each other through links and why a wave waits.
│   │   │   │   ├── goal-batch.ts                 The pure rules of a batch of graph changes (contract graph-batch): which record writes lead to its end state, and why…
│   │   │   │   ├── goal-links.ts                 The pure rules of links between goals (contract wave-links): goal A needs the result of goal B. A goal is a…
│   │   │   │   ├── links-of-plans.ts             The pure rules that turn links between plans, which a plan record's `after` held before links named goals, into links…
│   │   │   │   ├── upstreams.ts                  The pure rules of goals and links joined with waves (contract wave-links): which wave of a goal is its current one,…
│   │   │   │   └── waiting.ts                    The pure rules of what waits and what is stuck (contracts work-graph and wave-links): how both follow along what a node…
│   │   │   ├── wave/                             Runs waves: groups of coding tasks that share one central branch and are planned, built, reviewed and landed together.
│   │   │   │   ├── coder-delivery.ts             Puts what is said to a coder into its message pool and gets the coder's task to take it up.
│   │   │   │   ├── coder-seat.ts                 Where a task's coder sits in the message pools: its pool, its address and its partner's (contract coder-build).
│   │   │   │   ├── contracts.ts                  Reads and changes the contracts a wave's tasks work by, and tells the affected coders and orchestrators of each change.
│   │   │   │   ├── finding-rulings.ts            What the rulings of a wave's orchestrator on disputed findings make of the wave's reviews: which findings it still has…
│   │   │   │   ├── gates-prove-runner.ts         The background process that runs one gate proof, a check of a branch's tip, and wakes whoever waits for its result.
│   │   │   │   ├── in-process-agents-test-kit.ts  Test helper that plays the factory's read-only agents as threads on a stand-in engine in the test process.
│   │   │   │   ├── older-coders.ts               The switch to the message pools for coders whose runner is of a release that fetches no pool message (contract…
│   │   │   │   ├── older-messages.ts             The switch to the message pools for a wave whose live runner is of a release without them (contract pools-build, "Older…
│   │   │   │   ├── orchestration-closing.ts      Checks the closing an orchestrator hands over after a turn and stores its decisions.
│   │   │   │   ├── orchestrator-session.ts       Reads back a wave orchestrator's session: its turns, tool calls, usage, current work and answers to coders' questions.
│   │   │   │   ├── orchestrator.ts               Runs the turns of a wave's orchestrator, the agent that turns the wave's goal into tasks and steers its coders.
│   │   │   │   ├── release-promotion.ts          Shows how far the running factory release lags behind master and promotes master to the new release in the background.
│   │   │   │   ├── review-each.ts                Runs a wave's code reviews, per task and of the whole wave at the end, and hands each verdict to its task.
│   │   │   │   ├── review-preview.ts             Starts a running preview of the app around a wave's final review so the reviewer can check the UI in a browser.
│   │   │   │   ├── role-figures.ts               Computes per agent role how a wave went: lines changed, review time, tasks cut, review findings, tokens per report.
│   │   │   │   ├── scout-caller.ts               Finds out on whose behalf a scout (a read-only exploring agent) is started: a wave, a plan, a task or a plain session.
│   │   │   │   ├── stand-in-runners-test-kit.ts  Test helper that replaces the factory's background wave and task processes with cheap shell loops that do no work.
│   │   │   │   ├── wave-build.ts                 Drives a running wave while its tasks are written and built: starts tasks, runs reviews and orchestrator turns.
│   │   │   │   ├── wave-cancel.ts                Cancels a wave and cleans up after it: its scouts, its tasks, and a branch a conflict fix had moved
│   │   │   │   ├── wave-declare.ts               Creates a new wave of coding tasks with its branch, and adds or replaces tasks in an existing one
│   │   │   │   ├── wave-fixes.ts                 Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings
│   │   │   │   ├── wave-kept.ts                  Saves a finished wave's agent runs, task facts and result table in its log, so later views need not recompute them
│   │   │   │   ├── wave-links.ts                 Looks up which waves a wave or plan waits for and which wait for it, and how far each of them is.
│   │   │   │   ├── wave-map-update.ts            Sends scouts to bring the repository map up to date with what a wave under review changed.
│   │   │   │   ├── wave-message.ts               Delivers what the owner or a supervisor says to a wave's orchestrator, answering its open question if it has one
│   │   │   │   ├── wave-process.ts               Shared state and tools of the wave runner process: stop signal, stage changes, review worktree, background jobs
│   │   │   │   ├── wave-proof-gate.ts            Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks
│   │   │   │   ├── wave-questions.ts             Tells which questions of a wave's orchestrator and of its coders are open, and which messages wake the orchestrator
│   │   │   │   ├── wave-queue.ts                 Handles what a wave waits for and builds on: when it leaves the queue, whose commits it takes in, who is told
│   │   │   │   ├── wave-record.ts                Defines a wave's event log and how its current state is computed from it, with the rules of each stage.
│   │   │   │   ├── wave-remove.ts                Deletes waves: one with its tasks on request, or never-started ones silently while their goals are being changed
│   │   │   │   ├── wave-retry.ts                 Restarts a blocked or interrupted wave at the right stage, by request or once its target branch passes checks again
│   │   │   │   ├── wave-review.ts                Takes a built wave through its final checks and review and lands it on the target branch as one merge commit.
│   │   │   │   ├── wave-runner.ts                The background process that drives one wave, stage by stage, until nothing is left to do or someone must decide.
│   │   │   │   ├── wave-store.ts                 Stores waves on disk: each wave's event log and state, the index of recent waves, and the poke that wakes its runner.
│   │   │   │   ├── wave-sync.ts                  What waves hand in for the syncs of their central branches (`central-worktree/sync.ts`; contracts target-sync and…
│   │   │   │   ├── wave-table.ts                 Computes a wave's statistics table: tokens, time and cost of every agent, sums per role, and how the work flowed.
│   │   │   │   ├── wave-task-start.ts            Launches the tasks of a wave that are ready to start, on the right base commit, and records each start.
│   │   │   │   ├── wave-task-steps.ts            Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove.
│   │   │   │   ├── wave-tasks.ts                 Decides which tasks of a wave may start or are finished, whether the wave stands still, and validates added tasks.
│   │   │   │   ├── wave-test-kit.ts              Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions.
│   │   │   │   ├── wave-update.ts                Changes a declared wave or its tasks and answers what a task's run takes from its wave.
│   │   │   │   ├── wave-views.ts                 Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention.
│   │   │   │   └── wave-wait.ts                  Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention.
│   │   │   └── workspace/                        Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it.
│   │   │       ├── config-form.ts                The setup form of a repository's `factory.yaml`: what it shows (`readForm`) and what saving does (`saveForm`).
│   │   │       ├── runner-test-kit.ts            Test helper that runs the factory's background processes inside the test process, so tests need not boot them.
│   │   │       ├── target-moved-runner.ts        Background process started when a branch moved; syncs the plans, waves and workspaces that build on it.
│   │   │       ├── workspace-full-run.ts         Runs the repository's full checks after a workspace landed and starts a repair task when they fail.
│   │   │       ├── workspace-land-runner.ts      Background process that lands one workspace on its target branch and then follows the full checks to their end.
│   │   │       ├── workspace-land.ts             Lands a workspace's work on its target branch: checks, commit message, merge, push and release.
│   │   │       ├── workspace-review-log.ts       The review log of a workspace (contract `review-records`): one line per review whose reviewer ran to its end, the only…
│   │   │       ├── workspace-review-runner.ts    Background process that lets the factory's reviewer agent judge one workspace's changes and records the outcome.
│   │   │       ├── workspace-review.ts           Starts and resumes the review of a workspace's changes by the factory's reviewer agent.
│   │   │       ├── workspace-sync.ts             Merges new commits of the target branch into a workspace's worktree without disturbing a running agent.
│   │   │       ├── workspace-turns.ts            Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them.
│   │   │       └── workspaces.ts                 Stores, opens, renames and releases workspaces: long-lived worktrees for agents outside the factory.
│   │   └── tsconfig.json                         TypeScript settings for type-checking the agent factory's source, its scripts and the code in the root's `agents/`.
│   ├── completion-bridge/                        Package that runs the app's chat completions, model list and provider quota through Pi's model library and logins.
│   │   ├── README.md                             Guide to the completion-bridge package: its entries, how to call a bridge and how to add an adapter.
│   │   ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│   │   ├── package.json                          Package manifest of completion-bridge: its three public entries, dependencies and check scripts.
│   │   ├── src/                                  Runs chat completions for genai-host behind one interface, through Pi's model library and logins.
│   │   │   ├── conformance/                      Shared test suite that every chat-completion adapter must pass, so that adapters stay interchangeable.
│   │   │   │   ├── index.ts                      Shared test suite that every chat-completion adapter must pass, run against a scripted fake provider.
│   │   │   │   └── subject.ts                    Defines the fake-provider setup an adapter must supply to run the shared adapter test suite.
│   │   │   ├── contract.ts                       Defines what a chat-completion adapter must offer: request and answer shapes, operations and the error type.
│   │   │   ├── index.ts                          Main entry of completion-bridge: passes on the engine-neutral contract of chat completions and nothing else.
│   │   │   └── pi/                               Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins.
│   │   │       ├── apiCreditsExtension.ts        Pi extension: a call refused for its limit goes on, on another Claude account, an API key's credits or Mistral's API…
│   │   │       ├── completions.ts                Runs one chat completion, streamed or whole, through Pi's model library and repeats it past a used-up allowance.
│   │   │       ├── index.ts                      Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins.
│   │   │       ├── models.ts                     Lists and looks up the models the app may use through Pi, limited to the allowed providers.
│   │   │       ├── pi-usage-meters.d.ts          Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters.
│   │   │       ├── relief.ts                     How a call goes on whose allowance is used up: another Claude account, an API key's credits, or Mistral's API budget.
│   │   │       ├── request.ts                    Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects.
│   │   │       ├── response.ts                   Translates the answers of Pi's model library into OpenAI-style completions and stream chunks.
│   │   │       ├── runtime.ts                    Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk.
│   │   │       └── usage.ts                      Reads how much of the Anthropic and Mistral subscription quotas is used and redeems Anthropic's banked resets.
│   │   └── tsconfig.json                         TypeScript settings for type-checking the completion-bridge package and its tests.
│   ├── harness-bridge/                           Package through which apps configure, run and follow coding agents without depending on one agent program.
│   │   ├── .docs/                                Hand-written explanation of how agents message each other through harness-bridge's message pools.
│   │   │   └── message-pools.md                  Explains message pools: how agents that work together message each other, what is guaranteed, what a host provides.
│   │   ├── .gitignore                            Keeps the installed dependencies of the harness-bridge package out of git.
│   │   ├── AGENTS.md                             Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine.
│   │   ├── README.md                             Manual of harness-bridge: how apps run agents through it, configure roles, places and agents, and serve tools to them.
│   │   ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│   │   ├── docs/                                 Background reading on harness-bridge's Pi engine: why it is built as it is and which Pi behaviour it depends on.
│   │   │   └── pi-engine-audit.md                Audit of the Pi engine against Pi 1.11.0: why it runs Pi as child processes and which Pi behaviour it relies on.
│   │   ├── package.json                          Package manifest of harness-bridge: its seven public entries, check scripts and dependencies.
│   │   ├── src/                                  Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work.
│   │   │   ├── agents/                           Defines who an agent thread is: reads agents and their optional settings and turns them into settings for a thread.
│   │   │   │   ├── agentRole.ts                  Makes a role that runs one agent without a base role below it.
│   │   │   │   ├── layerKinds.ts                 Checks an agent's definition and turns its model, thinking, prompts, tools and skills into thread settings.
│   │   │   │   ├── ownAgentSource.ts             Reads the owner's agent files, one markdown file per agent, and offers them as a source of agents.
│   │   │   │   ├── registry.ts                   The registry of agents: lists those of all sources and resolves one into the settings it adds to a thread.
│   │   │   │   └── types.ts                      Public types of agents: an agent's data, agent sources, kinds of layer and the registry.
│   │   │   ├── conformance/                      Shared test kit that every engine adapter must pass to prove it runs coding agents as harness-bridge promises.
│   │   │   │   ├── btw.ts                        Conformance tests that asking an agent a side question or for a handoff leaves its conversation unchanged.
│   │   │   │   ├── capabilities.ts               Conformance tests that operations a harness does not support are refused as unsupported, naming the capability.
│   │   │   │   ├── checkpoints.ts                Conformance tests for checkpoints: listing them, rewinding a session to one, and forking a session.
│   │   │   │   ├── commands.ts                   Conformance tests for listing and running a harness's own slash commands in a session.
│   │   │   │   ├── contextBreakdown.ts           Conformance tests for how a session's used context tokens are split into prompt, tools, skills and conversation.
│   │   │   │   ├── contextEdits.ts               Conformance tests for transcript entries recording that a harness folded or pruned its context.
│   │   │   │   ├── contextUsage.ts               Conformance tests for how many context tokens a session uses, read on demand and announced live.
│   │   │   │   ├── definitions.ts                Conformance tests that a session's harness starts with the agent definition it was created from.
│   │   │   │   ├── dialogs.ts                    Conformance tests for questions a harness extension asks the user: asking, answering, cancelling, replaying.
│   │   │   │   ├── events.ts                     Conformance tests for the live event stream: order, resuming from a cursor, and ending cleanly.
│   │   │   │   ├── harnesses.ts                  Conformance tests for the engine's list of available harnesses, their models and capabilities.
│   │   │   │   ├── index.ts                      The conformance test kit: registers every test suite an engine adapter must pass to count as compatible.
│   │   │   │   ├── injectedContext.ts            Conformance tests for adding context to a session's agent that is not a user message.
│   │   │   │   ├── modelRequests.ts              Conformance suite of `modelRequests`: every request of a turn, also of a failed or interrupted one.
│   │   │   │   ├── modelSwitch.ts                Conformance tests for changing a session's model and thinking level, also while a turn runs.
│   │   │   │   ├── notices.ts                    Conformance tests that a warning, error or info notice from a harness shows as a notice in the transcript.
│   │   │   │   ├── pendingMessages.ts            Conformance tests for messages waiting to be read: queued follow-ups and steers sent into a running turn.
│   │   │   │   ├── removeTurn.ts                 Conformance tests for removing a turn, and every later one, from a session.
│   │   │   │   ├── resourceUsage.ts              Conformance suite: `resourceUsage` counts a session's own processes. Counting goes unchecked on a machine that cannot…
│   │   │   │   ├── runHooks.ts                   Conformance tests for callbacks on a run: at its end, on token usage and before tool calls that can write.
│   │   │   │   ├── sessionDeletion.ts            Conformance tests for deleting a session while a turn runs, and what must survive the deletion.
│   │   │   │   ├── sessionListing.ts             Conformance tests for finding sessions: listing, paging, filtering, searching, renaming and their flags.
│   │   │   │   ├── setAgent.ts                   Conformance tests for replacing the agent definition of an existing session.
│   │   │   │   ├── statusItems.ts                Conformance tests for the status lines a harness sets, changes and clears in a session.
│   │   │   │   ├── stepHooks.ts                  Conformance tests for the hook that lets a consumer continue or stop an agent after each tool step.
│   │   │   │   ├── structuredOutput.ts           Conformance tests for turns that must answer with JSON matching a given schema.
│   │   │   │   ├── subject.ts                    Defines what an engine adapter must supply to be conformance-tested, plus helpers all the suites share.
│   │   │   │   ├── toolServer.ts                 Conformance tests that tools served by harness-bridge work end to end from inside an agent session.
│   │   │   │   ├── transcript.ts                 Conformance tests for reading a session's stored conversation: order, tool results, ids and paging.
│   │   │   │   ├── turnControl.ts                Conformance tests for controlling turns: interrupting, steering, queueing and sending a message at most once.
│   │   │   │   └── turns.ts                      Conformance tests for turns run to their end: their result, their token usage and the session's state afterwards.
│   │   │   ├── connectors/                       Defines connectors, the MCP servers agents name, and gives them to agent threads and to the sign-in flow.
│   │   │   │   ├── connector.ts                  Defines a connector, an MCP server that agents name, and checks and compares such definitions. A definition holds no…
│   │   │   │   ├── connectorAt.ts                Makes a ready-to-install connector from a server address alone by asking the server how it signs in.
│   │   │   │   ├── connectorKinds.ts             Gives an agent the MCP servers of the connectors it names, and offers their logins to the sign-in flow.
│   │   │   │   ├── connectorLogins.ts            What a harness must offer to keep the logins of connectors.
│   │   │   │   └── serverSignIn.ts               Asks a remote MCP server who it is and whether a client without a login is refused.
│   │   │   ├── contract.ts                       Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions.
│   │   │   ├── index.ts                          Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine.
│   │   │   ├── library/                          Keeps the agents, skills and connectors the owner installed, in every version, and offers them to agent threads.
│   │   │   │   ├── claudeAgentFile.ts            Reads Claude's agent file as a general agent, as leniently as Claude reads its frontmatter.
│   │   │   │   ├── claudeBundle.ts               Reads Claude's plugin bundle as one agent with the skills and connectors it brings.
│   │   │   │   ├── claudeFormats.ts              The outside agent formats the library reads by default: Claude's plugin bundle and Claude's agent file. What they read…
│   │   │   │   ├── claudeMcpServers.ts           Reads the MCP servers of a Claude bundle as connectors.
│   │   │   │   ├── library.ts                    Installs, updates, lists and removes the owner's agents, skills and connectors, and is a source of all three.
│   │   │   │   ├── storage.ts                    The library's files on disk: the index of everything ever installed and the copied content.
│   │   │   │   └── types.ts                      Public types of the library: what the owner installed, the operations on it and the outside agent formats it reads.
│   │   │   ├── logins/                           Defines what anything needing a login must offer, so that one sign-in flow serves model providers, connectors and more.
│   │   │   │   └── logins.ts                     The types by which one sign-in flow reaches everything that needs a login.
│   │   │   ├── messagePools/                     Lets agents that work together message each other: stores the messages, delivers them and gives agents the tool.
│   │   │   │   ├── agentText.ts                  Words a pool message as the text an agent reads and as a one-line summary for people.
│   │   │   │   ├── delivery.ts                   Delivers stored agent-to-agent messages, returns undeliverable ones and runs the owner's reactions.
│   │   │   │   ├── index.ts                      Entry of the message pools: opens them over one store so that agents can message each other.
│   │   │   │   ├── newMessage.ts                 Checks the form of a message the owner's program writes itself.
│   │   │   │   ├── sessionDelivery.ts            Defines how the message pools and the tool server work together to get messages into sessions.
│   │   │   │   ├── store.ts                      The message store of the message pools: one SQLite file with one inbox per address, in the order stored.
│   │   │   │   ├── tool.ts                       The one tool through which agents use their pools.
│   │   │   │   └── types.ts                      Public types of the message pools: what their owner implements and what it gets back.
│   │   │   ├── pi/                               The Pi adapter of harness-bridge: lets a program run, follow and read sessions of the Pi coding agent.
│   │   │   │   ├── agentDir.ts                   Builds a private Pi config directory per session, so Pi loads only what the session's agent definition allows.
│   │   │   │   ├── catalogue.ts                  Index of all Pi sessions on disk: finds each session's file and reads its title, model, times and last turn state.
│   │   │   │   ├── client.ts                     Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events.
│   │   │   │   ├── connectorLogins.ts            Keeps the sign-ins to MCP servers in the login file shared with Pi and sends requests with them.
│   │   │   │   ├── connectorSignIn.ts            Obtains a new login for an MCP server from the owner, by a key or in the browser.
│   │   │   │   ├── contextBreakdown.ts           Splits a session's used context tokens into parts, estimated or as Pi's context-usage extension reports them.
│   │   │   │   ├── contextEdits.ts               Turns Pi's records of folded or pruned context into transcript items that show what was summarized away.
│   │   │   │   ├── definition.ts                 Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs.
│   │   │   │   ├── engine.ts                     The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service.
│   │   │   │   ├── extraModules.ts               Loads the extra modules a service launch names: more service modules and operation groups.
│   │   │   │   ├── files.ts                      File helpers of the Pi engine: atomic writes, reads that tolerate missing files, and detecting changed or grown files.
│   │   │   │   ├── ids.ts                        Encodes and decodes the Pi engine's ids for turns, checkpoints and images, and makes the ids of message items.
│   │   │   │   ├── index.ts                      Public entry of the Pi adapter: connects a program to the Pi service and offers Pi's logins.
│   │   │   │   ├── launch.ts                     Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources.
│   │   │   │   ├── marks.ts                      Stores which Pi sessions are archived, pinned or hidden, in one file of the service's state dir.
│   │   │   │   ├── mcpAuthFile.ts                Reads and writes the file of MCP logins that is shared with every Pi of the user's agent dir.
│   │   │   │   ├── piExtension.ts                Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions.
│   │   │   │   ├── piProcess.ts                  Runs one Pi process: sends it JSON commands, passes on its events, measures its resource use and shuts it down.
│   │   │   │   ├── properLockfile.d.ts           The part of `proper-lockfile` that `mcpAuthFile.ts` uses: the package ships no types.
│   │   │   │   ├── providerLogins.ts             Signs the owner in to Pi's model providers, and to a further Claude subscription whose login goes to the caller.
│   │   │   │   ├── runHooks.ts                   Runs a program's callbacks on a Pi session: at a run's end, as usage grows, before tool calls and between steps.
│   │   │   │   ├── service/                      The background service that runs Pi agent sessions and serves them to applications over a local socket.
│   │   │   │   │   ├── btw.ts                    Asks a Pi session's model a side question with the session's whole context, without adding to its conversation.
│   │   │   │   │   ├── checkpoints.ts            Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn.
│   │   │   │   │   ├── commands.ts               Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name.
│   │   │   │   │   ├── connectorRelay.ts         Lets agent sessions reach MCP servers that need a login without any session holding the login.
│   │   │   │   │   ├── contextUsage.ts           Answers how full a session's context window is and what fills it, and announces changes.
│   │   │   │   │   ├── dialogs.ts                Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers.
│   │   │   │   │   ├── eventLog.ts               Stores the engine's events on disk and delivers them to clients, replaying from where they left off.
│   │   │   │   │   ├── fork.ts                   Creates a new session that continues a copy of an existing one, whole or up to a checkpoint.
│   │   │   │   │   ├── images.ts                 Returns an image of a session's conversation by its id, and declares image support for messages.
│   │   │   │   │   ├── injectedContext.ts        Puts information from outside, such as a finished background process, into a running or idle session.
│   │   │   │   │   ├── lifecycle.ts              Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service.
│   │   │   │   │   ├── liveProgress.ts           Tells clients what a running Pi session is doing right now and shows the output of tools still running.
│   │   │   │   │   ├── liveSession.ts            Runs one session's Pi process: feeds it turns and turns its event stream into transcript events.
│   │   │   │   │   ├── longPoll.ts               The wait behind the Pi service's long polls: a poll sleeps until woken, at most ten seconds.
│   │   │   │   │   ├── main.ts                   Starts the background service that runs Pi sessions, as a process of its own.
│   │   │   │   │   ├── marks.ts                  Archives and pins sessions, or takes the mark off again.
│   │   │   │   │   ├── modelRequests.ts          Pages through the model requests of a session's current conversation, also of turns that ran before this service.
│   │   │   │   │   ├── modelSwitch.ts            Changes a session's model and thinking level, also while a turn runs.
│   │   │   │   │   ├── models.ts                 Knows which models Pi offers, with their context windows and thinking levels.
│   │   │   │   │   ├── moveSession.ts            Moves an idle session to another working folder, writable or read-only.
│   │   │   │   │   ├── outsideWriters.ts         Decides whether a Pi started outside the service, such as one in a terminal, has a session open.
│   │   │   │   │   ├── recordedChange.ts         Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file.
│   │   │   │   │   ├── rename.ts                 Renames a session as Pi's own `/name` does: line breaks become spaces, and a blank name rejects `invalid_input`.
│   │   │   │   │   ├── resourceUsage.ts          What a session's running Pi process and the processes it started used; `null` while the session has none.
│   │   │   │   │   ├── runUsage.ts               Reports the tokens and cost of a running turn while it runs.
│   │   │   │   │   ├── search.ts                 Finds the sessions whose conversation contains a text, newest first.
│   │   │   │   │   ├── sendOnce.ts               Sends a message to a Pi session at most once per caller's key, and answers which turn holds a key.
│   │   │   │   │   ├── server.ts                 Serves the Pi service's clients over a local socket and gives session code its shared basics.
│   │   │   │   │   ├── sessionDeletion.ts        Deletes a session and what the service keeps for it, or only answers whether that deletion would be refused.
│   │   │   │   │   ├── sessionFiles.ts           Caches parsed session files so that long conversations are not read from disk again each time.
│   │   │   │   │   ├── sessionMethods.ts         Assembles the Pi service's session features and registers the methods clients can call.
│   │   │   │   │   ├── sessions.ts               Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes.
│   │   │   │   │   ├── setAgent.ts               Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on.
│   │   │   │   │   ├── stepHooks.ts              Holds an agent's run after each tool step until a connected client decides whether it continues or stops.
│   │   │   │   │   ├── toolHooks.ts              Holds an agent's tool calls until a client allows or denies them.
│   │   │   │   │   ├── toolLimit.ts              Takes the sessions and setups whose agent definition limits its tools.
│   │   │   │   │   ├── turnControl.ts            Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.
│   │   │   │   │   ├── visibility.ts             Sets a session's visibility, and creates, forks and lists sessions with one.
│   │   │   │   │   └── writerLock.ts             Makes those who write a session file under its lock take turns and refuses sessions open in another Pi.
│   │   │   │   ├── sessionFile.ts                Parses a Pi session file into its header and entries and picks out the conversation branch that is active.
│   │   │   │   ├── shellDescriptionExtension.ts  Adds a short description input to the shell tool of engine sessions, so clients can title each command.
│   │   │   │   ├── structuredOutput.ts           Lets a program get JSON of a given schema from a Pi agent: writes the request into the prompt and checks the answer.
│   │   │   │   ├── toolHookExtension.ts          Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook.
│   │   │   │   ├── transcriptItems.ts            Turns a Pi conversation into turns, transcript items and model requests, alike for stored files and live streaming.
│   │   │   │   ├── turnEnd.ts                    The one rule for how a turn of a Pi conversation ended.
│   │   │   │   └── wire/                         What the Pi client and the background Pi service agree on: operations, message format, socket path and launch settings.
│   │   │   │       ├── operations.ts             Declares every method the Pi service answers, with its input, output and the abilities it gives.
│   │   │   │       ├── paths.ts                  Where the Pi service keeps its files and where its socket lies.
│   │   │   │       ├── protocol.ts               Defines the message format between the background Pi service and its clients: one JSON frame per line on a socket.
│   │   │   │       ├── serviceLaunch.ts          The settings a client passes to start a Pi service.
│   │   │   │       └── sourceFingerprint.ts      Fingerprints the sources a Pi service runs, to tell a service from other sources apart.
│   │   │   ├── places/                           Works out an agent thread's full setup by merging global, role, project, agent and per-thread settings.
│   │   │   │   ├── expandHome.ts                 Expands a leading `~` in a path to the home directory.
│   │   │   │   ├── frontmatter.ts                Splits a Markdown file into its YAML frontmatter and body, by one rule for every file format of the package.
│   │   │   │   ├── layer.ts                      Defines the common in-memory shape every source of agent settings is read into before the sources are merged.
│   │   │   │   ├── layerFile.ts                  Reads and validates place files and role files, including the base roles a role file includes.
│   │   │   │   ├── merge.ts                      Merges the layered agent settings into one agent definition and records which layer set each value.
│   │   │   │   ├── ownerFolders.ts               Names the folders where the owner keeps agents, prompts and skills, used when a caller names no other.
│   │   │   │   ├── piAgentDir.ts                 Finds the user's Pi agent folder, where Pi keeps its settings, extensions and prompts.
│   │   │   │   ├── piExtras.ts                   Turns the Pi settings written in place and role files into what the Pi engine accepts.
│   │   │   │   ├── projectFile.ts                Finds the project's agent settings file for a folder and reads it as committed on the default branch.
│   │   │   │   ├── resolvePlace.ts               Works out the full agent setup for a folder from the global, role, project, agent and per-thread settings.
│   │   │   │   └── types.ts                      Public types of layered agent settings: a thread's deviations, the resolved result, its origins and errors.
│   │   │   ├── roles/                            Loads reusable agent descriptions (roles) from files and runs them as agent sessions that return a result.
│   │   │   │   ├── loadRole.ts                   Loads an agent role file, with the base roles it includes, into one ready-to-run role.
│   │   │   │   ├── role.ts                       Types and errors of agent roles: a loaded role, the input for running it and the run's result.
│   │   │   │   └── runRole.ts                    Starts an agent session from a role, sends its task and returns the role's structured result.
│   │   │   ├── schema/                           Passes Pi's schema library on to consumers whose own code is to name no Pi package.
│   │   │   │   └── index.ts                      Passes Pi's schema library on to packages whose code is to name no Pi package.
│   │   │   ├── skills/                           Looks up the user's personal skills on disk, so a person can list them and call one by name.
│   │   │   │   └── skills.ts                     Lists the user's personal skills on disk and reads one by name.
│   │   │   ├── tools/                            The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP.
│   │   │   │   ├── callOrder.ts                  Runs a thread's calls of order-sensitive tools one after another, although they arrive in any order.
│   │   │   │   ├── failedBrowserCommand.ts       Words what an agent reads after a browser command that failed on the page: the error and the page as it is now.
│   │   │   │   ├── index.ts                      Package entry of the tool server kit, which serves a consumer's own tools to agent threads.
│   │   │   │   ├── mcp.ts                        Answers the MCP requests with which agent threads list and call the consumer's tools.
│   │   │   │   ├── sessionEvents.ts              Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine.
│   │   │   │   ├── tokenStore.ts                 Keeps the access tokens of the tool server and says which session, role and tools each one stands for.
│   │   │   │   ├── toolServer.ts                 Runs the local HTTP server through which every agent thread reaches the consumer's own tools.
│   │   │   │   └── types.ts                      Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access.
│   │   │   └── values.ts                         Small shared helpers of harness-bridge: checking values, lenient JSON parsing and paging through lists.
│   │   └── tsconfig.json                         TypeScript settings for type-checking harness-bridge's source and tests.
│   ├── machine-settings/                         Package that answers what differs per machine, such as its core limits, and whether it is short of CPU or memory.
│   │   ├── README.md                             ?
│   │   ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│   │   ├── package.json                          ?
│   │   ├── src/                                  Source of the machine settings reader, its scarcity rule, the limits of agents' browsers and a bun test preload.
│   │   │   ├── browser-scope.ts                  Defines the systemd slice and CPU limit under which agents' browsers run, shared by genai-host and the agent factory.
│   │   │   ├── command.ts                        The command shell and Python callers use to read this machine's settings and whether it is scarce.
│   │   │   ├── entries.ts                        Declares every setting of the machine file: what it accepts and its value when the file leaves it out.
│   │   │   ├── index.ts                          This machine's settings for TypeScript: values, their sources, the error of a refused file and whether it is scarce.
│   │   │   ├── reader.ts                         Reads the machine file and answers every entry's effective value and source. A change of the file acts at the next…
│   │   │   ├── scarcity.ts                       The one rule for when this machine is scarce of CPU or memory, so that unused things get ended.
│   │   │   └── test-run-folder.ts                Preload of `bun test` that gives each run its own temp folder and removes it with the processes left behind.
│   │   └── tsconfig.json                         ?
│   ├── memory-store/                             Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings.
│   │   ├── .gitignore                            Keeps run output and installed dependencies of the memory-store package out of git.
│   │   ├── README.md                             Guide to memory-store, the file-based memory for agents: terms, command line, library and the plugins built on it.
│   │   ├── apps/                                 Holds the desktop application of the memory-store package: a Linux window for browsing repository maps.
│   │   │   └── repo-map-explorer/                Linux desktop app that shows the repository map explorer of a chosen server in a window of its own.
│   │   │       ├── .gitignore                    Keeps the explorer desktop app's build output and generated files out of git.
│   │   │       ├── Cargo.toml                    Rust package manifest of the repo-map explorer, the Linux desktop app around the explorer page.
│   │   │       ├── build.rs                      Build step of the explorer desktop app: embeds its configuration and declares the commands pages may call.
│   │   │       ├── capabilities/                 Permissions of the explorer desktop app: which app commands its own bundled page may call.
│   │   │       │   └── default.json              Lists which app commands the explorer desktop app's own page may call.
│   │   │       ├── mise.toml                     Toolchain versions and the build-and-install command of the explorer desktop app.
│   │   │       ├── page/                         Web code bundled into the explorer desktop app: its server address page and the zoom script for every page.
│   │   │       │   ├── address.ts                Turns a server address as the user pasted it into the exact page address the explorer app opens.
│   │   │       │   ├── index.html                The explorer desktop app's own page, where the user enters the address of the repo-map server.
│   │   │       │   ├── main.ts                   Script of the explorer app's start page: asks for the server address, stores it and opens the explorer.
│   │   │       │   ├── shell.ts                  Script the explorer app runs in every page it shows, giving the window its zoom keys and Ctrl+wheel zoom.
│   │   │       │   └── zoom.ts                   Decides which page zoom a key press or Ctrl+wheel step asks for in the explorer desktop app.
│   │   │       ├── src/                          The native program of the explorer desktop app: its window, its settings and the guard over which pages it shows.
│   │   │       │   └── main.rs                   The explorer desktop app itself: opens its one window, guards which pages it shows and keeps its settings.
│   │   │       └── tauri.conf.json               Tauri configuration of the explorer desktop app: identity, page bundle, content security and packaging.
│   │   ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│   │   ├── package.json                          Package manifest of memory-store: its two commands, seven library entries, scripts and dependencies.
│   │   ├── ts/                                   Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it.
│   │   │   ├── agent-answers.ts                  Reads what an agent answered by its contract: the typed value of the factory, else the last fenced `json` block of the…
│   │   │   ├── changelog/                        Changelog library: records what landed on a repository's default branch, as a log and as a markdown file.
│   │   │   │   └── index.ts                      Changelog library: records what each merge into a repository changed, as a log and as a markdown file.
│   │   │   ├── cli/                              The `memory-store` command line tool, with which agents create, list, read and change their file-based memory.
│   │   │   │   └── main.ts                       The `memory-store` command, with which agents create, list, read and change their file-based memory.
│   │   │   ├── exploration/                      Lets many agents record, check and explain problems they find in a repository, and shows them as a report or a panel.
│   │   │   │   ├── cli.ts                        The `memory-store exploration` command: record problems found in a repository, explain, settle and report them.
│   │   │   │   ├── explainer.ts                  Words the request to the explainer agent, reads its answer and decides what that does to the findings.
│   │   │   │   ├── index.ts                      Library through which many agents record, check and resolve problems found in one repository, and get a report of them.
│   │   │   │   ├── panel.ts                      Decides what the Findings panel shows of a repository's recorded problems, and dismisses findings.
│   │   │   │   ├── records.ts                    Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep.
│   │   │   │   ├── report-tool.ts                Defines the `report_finding` tool: its categories, parameter schema and the checks of a call's arguments.
│   │   │   │   ├── report.ts                     Renders the findings of a repository search as a Markdown report and as a short overview to decide from.
│   │   │   │   └── reported.ts                   Decides what a finding reported during other work does to those already held, and which findings are outdated.
│   │   │   ├── index.ts                          Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks.
│   │   │   ├── lock.ts                           File locks that let only one process at a time write to a memory store or log.
│   │   │   ├── log/                              Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state.
│   │   │   │   ├── index.ts                      Entry of the append-only log part of memory-store.
│   │   │   │   └── records.ts                    Append-only logs of typed records: changes are kept as lines and the current state is replayed from them.
│   │   │   ├── plugin-kit.ts                     The only door through which the repository map, user memory, changelog and exploration may use the memory-store core.
│   │   │   ├── render/                           Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync.
│   │   │   │   ├── sync.ts                       Makes a folder hold exactly a given set of generated pages, writing changed ones and removing leftovers.
│   │   │   │   └── tree.ts                       Renders a tree of paths as nested bullets with a one-line description each.
│   │   │   ├── repo_map/                         The repository map: describes what each file and directory of a repository is for, as a library, command and viewer.
│   │   │   │   ├── DECISIONS.md                  Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons.
│   │   │   │   ├── README.md                     Reference manual of the repository map: storage, note and overview rules, library, commands, viewer and setup.
│   │   │   │   ├── affected-tests.ts             Decides which test files a set of changed files can affect, or answers that all tests must run and why.
│   │   │   │   ├── analysis/                     Source code analysis of repo-map: finds what each file defines, what it imports and which files those imports mean.
│   │   │   │   │   ├── cache.ts                  On-disk cache of what parsing a source file yielded, so an unchanged file is not parsed again while its entry is kept.
│   │   │   │   │   ├── extract.ts                Parses one source file and lifts out its definitions, imports and how often each imported name is used.
│   │   │   │   │   ├── grammars.ts               Loads the tree-sitter parser and its language grammars, and hands out syntax trees and compiled queries.
│   │   │   │   │   ├── index.ts                  Front door of source analysis: turns file contents into each file's imports, definitions and parse outcome.
│   │   │   │   │   ├── languages/                Per-language rules by which repo-map finds definitions, imports and doc comments in Python, Rust and TypeScript.
│   │   │   │   │   │   ├── comments.ts           Turns the doc comments directly above a definition into plain documentation text.
│   │   │   │   │   │   ├── index.ts              Lists the programming languages repo-map can analyse and picks the right one for a file by its extension.
│   │   │   │   │   │   ├── python.ts             Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup.
│   │   │   │   │   │   ├── rust.ts               Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup.
│   │   │   │   │   │   ├── typescript.ts         Teaches source analysis to read TypeScript and JavaScript, with JSX: exports, imports, doc comments, path aliases.
│   │   │   │   │   │   └── unit.ts               The contract a programming language must fulfil so that source analysis can read its files.
│   │   │   │   │   ├── pool.ts                   Spreads the parsing of many files over worker threads, falling back to the calling thread.
│   │   │   │   │   ├── resolve.ts                Maps the imports found in a file to files of the repository and builds the file's final analysis.
│   │   │   │   │   ├── types.ts                  Defines the data shapes in which source analysis reports a file's imports, definitions and uses.
│   │   │   │   │   └── worker.ts                 The program each parsing worker thread runs: it parses the files the pool sends and returns the results.
│   │   │   │   ├── checks/                       Has agents check the map's notes and overviews against the source, and remembers what they checked and corrected.
│   │   │   │   │   ├── check-pass.ts             Has agents that did not write the map's notes and overviews check them against the source and correct them.
│   │   │   │   │   ├── records.ts                Remembers which pages of the repository map were checked, with which text and source, and which checks are still open.
│   │   │   │   │   ├── types.ts                  Shared data shapes for checking the repository map's pages: page states, verdicts, corrections, options and outcomes.
│   │   │   │   │   └── verdicts.ts               Reads a checking agent's answer on map pages into typed verdicts and refuses a malformed one.
│   │   │   │   ├── cli.ts                        Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer.
│   │   │   │   ├── cli/                          The subcommands of the `repo-map` command line tool: view, render and populate a map, or list affected tests.
│   │   │   │   │   ├── affected-tests.ts         The `repo-map affected-tests` command: prints which test files a set of changed files can affect.
│   │   │   │   │   ├── guidance.ts               The `repo-map guidance` command: prints the instructions someone writing map notes for a repository receives.
│   │   │   │   │   ├── populate.ts               The `repo-map populate` command: has agents write and check the map's pages and, on request, explore the code.
│   │   │   │   │   ├── render.ts                 The `repo-map render` command: writes a repository's map as markdown files.
│   │   │   │   │   ├── repository.ts             Decides which repository a repo-map command means when given a name or a path.
│   │   │   │   │   ├── test-support.ts           Test helpers that run the `repo-map` command, as a separate process or inside the test, and capture its output.
│   │   │   │   │   └── visualize.ts              The default `repo-map` command: serves the map viewer in the browser or exports it as a static copy.
│   │   │   │   ├── deploy/                       Service and launch script that keep the map viewer running permanently on a host, reachable over Tailscale.
│   │   │   │   │   ├── repo-map-explorer.service  systemd user service that keeps the map viewer running for access over the Tailscale network.
│   │   │   │   │   └── run-repo-map-explorer.sh  Runs the repo-map explorer with the given options. It also answers REPO_MAP_ALLOW_HOST, else `<name>.<tailnet>` of the…
│   │   │   │   ├── explore/                      Runs agents that explore a repository for problems and check what was found, and remembers their jobs across aborts.
│   │   │   │   │   ├── coupling.ts               Computes how a repository's folders depend on each other, from imports and from files that change together in git.
│   │   │   │   │   ├── decoupling-pass.ts        Has agents examine a repository's folders for mixed concerns and missing boundaries, and records what they find.
│   │   │   │   │   ├── explain-pass.ts           The exploring pass that has explainer agents judge each due finding against the source and rate or close it.
│   │   │   │   │   ├── findings.ts               The rules agents get for reporting problems in the code, the check of their findings, and where these are stored.
│   │   │   │   │   ├── index.ts                  The exploring passes of `repo-map populate` in the order they run: the one list a new pass is added to.
│   │   │   │   │   ├── recorded-jobs.ts          Runs exploring agents so that their work survives an aborted run: a later run collects what was left open.
│   │   │   │   │   ├── records.ts                Remembers which agent explored what in a repository, so later runs skip finished work and collect open work.
│   │   │   │   │   ├── types.ts                  Shared data shapes for exploring a repository with agents: what a pass is, its plan and result, and recorded jobs.
│   │   │   │   │   └── workflow-pass.ts          Has agents list a repository's main workflows and follow each through all modules, recording problems they find.
│   │   │   │   ├── file-reads.ts                 Records which files a piece of work reads, so that its result can be kept until one of them changes.
│   │   │   │   ├── git.ts                        All git access of the repository map: lists files, reads them at a commit and finds what changed.
│   │   │   │   ├── index.ts                      Public library surface of the repository map: what other packages can import from it.
│   │   │   │   ├── module-map/                   Decides which files belong to a repository's map and reads the comment line at the top of each.
│   │   │   │   │   ├── default.repomapignore     Default list of files left out of every repository's map, such as lockfiles, generated code and images.
│   │   │   │   │   ├── module-lines.ts           Reads the comment at the top of a file and shortens it to the one line the map shows.
│   │   │   │   │   ├── test-support.ts           Test helpers for repo-map: throwaway git repositories, temporary directories and commands played within the test.
│   │   │   │   │   └── tree.ts                   Decides which files and folders of a repository belong to its map and which are left out.
│   │   │   │   ├── notes/                        Reads, checks and stores the notes that describe each file of a repository, and decides whether a note is still valid.
│   │   │   │   │   ├── guidance.ts               The instruction texts that tell agents how to write and read file notes and directory overviews.
│   │   │   │   │   ├── interfaces.ts             Works out which names each file offers to others, who imports each one and how often it is used.
│   │   │   │   │   ├── kept-snapshot.ts          Keeps each repository's last read map in memory and reads it again only when something on disk changed.
│   │   │   │   │   ├── read.ts                   Reads files of the map with their notes, freshness state and import links, from the working tree or a commit.
│   │   │   │   │   ├── render.ts                 Turns a file note into compact markdown for agents and for the rendered map pages people read.
│   │   │   │   │   ├── snapshot.ts               Reads the whole map of a repository in one call, or only its directories with their overviews.
│   │   │   │   │   ├── status.ts                 Decides whether a file's own note is current, stale, to be checked or missing; a moved file's note skips this rule.
│   │   │   │   │   ├── types.ts                  The data shapes of file notes: states, notes, file views, interface rows, whole-map snapshots and write requests.
│   │   │   │   │   ├── versions.ts               Stores every version of each file's note in an append-only log per file, and picks the one that fits a file's content.
│   │   │   │   │   └── write.ts                  Checks and stores new file notes, one or many per call, and confirms existing ones against a file's present content.
│   │   │   │   ├── pages/                        Checks and stores the overview of each directory, and decides which version is shown and when it is out of date.
│   │   │   │   │   ├── overviews.ts              Stores every version of each directory's overview in an append-only log per directory, and picks the one that fits.
│   │   │   │   │   ├── page.ts                   Checks and stores new directory overviews, and decides which stored version a tree shows and why it is stale.
│   │   │   │   │   └── staleness.ts              The one rule that decides whether a directory's overview is out of date, and why.
│   │   │   │   ├── populate/                     The `repo-map populate` command: has agents write and check a repository's map and, on request, explore its code.
│   │   │   │   │   ├── fan-out.ts                Chooses the files that need a note and has scouts (read-only agents) write the notes, one scout per group of files.
│   │   │   │   │   ├── overview-pass.ts          Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up.
│   │   │   │   │   ├── populate.ts               Runs `repo-map populate`: has a map's pages written and checked, the code explored on request, and the map rendered.
│   │   │   │   │   ├── report.ts                 Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run.
│   │   │   │   │   ├── test-support.ts           Test helpers that play the agent factory and Repomix, and the agents that write and check a map.
│   │   │   │   │   └── types.ts                  The data shapes only the steps of a populate run share: the outcome of a notes group and the names of the passes.
│   │   │   │   ├── render/                       Writes a repository's map as linked markdown pages, by default into its `.docs` folder.
│   │   │   │   │   ├── pages.ts                  Builds the text of every markdown page of a repository's rendered map: the module map, one per directory and file.
│   │   │   │   │   └── render.ts                 Writes a repository's map as markdown files into an output directory, by default the repository's `.docs`.
│   │   │   │   ├── scouting/                     The shared kit for giving work to scouts, the read-only agents that write, check and explore a repository's map.
│   │   │   │   │   ├── directory-views.ts        Prepares what a scout that writes or checks overviews is shown of each directory, and groups directories by size.
│   │   │   │   │   ├── job-log.ts                The append-only log of agent jobs in a map's store, each open until its result is filled in.
│   │   │   │   │   ├── measure.ts                Measures how many tokens each file takes, to group files for scouts, and applies a run's path scope.
│   │   │   │   │   ├── pack.ts                   Writes the files a scout (read-only agent) is to read as parts small enough for one read each.
│   │   │   │   │   ├── report-lines.ts           The lines the scouting passes word alike in a dry run's listing and in a run's report.
│   │   │   │   │   ├── scout-rounds.ts           Starts the factory's scouts for a pass, waits for them, checks what each did and retries missed work once.
│   │   │   │   │   ├── split.ts                  Splits measured files into scout groups near a token target, keeping files of a directory together.
│   │   │   │   │   └── types.ts                  Types of the measured files, their groups and packs, and the run of a scout.
│   │   │   │   ├── store.ts                      Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely.
│   │   │   │   ├── test-setups.ts                The files the bun and vitest configurations of an import graph name for a test run, added to the graph for…
│   │   │   │   ├── types.ts                      Shared data shapes of directory overviews, and the repository map's own error type with its codes.
│   │   │   │   ├── views/                        Computes what the map shows for the whole repository, a directory or a file, and formats it as text.
│   │   │   │   │   ├── render.ts                 Turns the repository index, directory and file views and single overviews into compact markdown for agents and people.
│   │   │   │   │   ├── types.ts                  Defines the data shapes of the map's index and of directory and file views at each detail level.
│   │   │   │   │   └── views.ts                  Computes what the map shows for the repository index and for a directory or file at each detail level.
│   │   │   │   └── visualize/                    The map viewer: a web page for browsing repository maps, served locally or saved as a copy that opens from disk.
│   │   │   │       ├── assets.ts                 Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory.
│   │   │   │       ├── client-lib.ts             Shared pure helpers of the map viewer: URL fragments, state colours, escaping, start page summaries and entries.
│   │   │   │       ├── client.ts                 Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages.
│   │   │   │       ├── client/                   Browser code of the map explorer, the web page for browsing a repository's map as a picture, a file tree and pages.
│   │   │   │       │   ├── app.ts                The map explorer page's central store: shown repository, selection, theme, URL navigation and live graph reload.
│   │   │   │       │   ├── canvas-lib.ts         Computes the explorer canvas's circle layout, folding, import neighbourhoods and label choice, without a browser.
│   │   │   │       │   ├── canvas.css            Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint.
│   │   │   │       │   ├── canvas.ts             The explorer's centre canvas: draws the repository as zoomable nested circles with imports, legend and focus mode.
│   │   │   │       │   ├── data.ts               Loads the explorer's data, from the document embedded in a static copy or from the server's API.
│   │   │   │       │   ├── dom.ts                Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it.
│   │   │   │       │   ├── palette-lib.ts        Ranks files and directories for a search query in the explorer and builds the result rows with matches marked.
│   │   │   │       │   ├── palette.css           Styles the explorer's search overlay: backdrop, card, search field, result rows and status line.
│   │   │   │       │   ├── palette.ts            The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one.
│   │   │   │       │   ├── shell.ts              The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel.
│   │   │   │       │   ├── sidebar-lib.ts        Turns a repository graph into the explorer sidebar's file tree and the rows visible for a set of open directories.
│   │   │   │       │   ├── sidebar.css           Styles the explorer's sidebar: repository switcher, search button and file tree.
│   │   │   │       │   ├── sidebar.ts            The explorer's left sidebar: repository switcher, search button and the repository's file tree.
│   │   │   │       │   ├── test-fixtures.ts      Sample graph nodes, a small graph and a file note for the tests of the explorer's browser logic.
│   │   │   │       │   ├── wiki-lib.ts           Builds the HTML of a file's or directory's page in the explorer: state, note or overview, imports and interfaces.
│   │   │   │       │   ├── wiki.css              Styles the explorer's page panel: page head, sections, path lists, interface rows and rendered markdown.
│   │   │   │       │   └── wiki.ts               The explorer's right panel: loads and shows the map's page of the selected file or directory.
│   │   │   │       ├── export.ts                 Writes a static copy of the map viewer to a directory, so a map can be opened from disk without a server.
│   │   │   │       ├── graph.ts                  Builds the map viewer's data: a repository's graph and summary, each file's or directory's page, and the search index.
│   │   │   │       ├── page.ts                   The map viewer's HTML page, in a served and a static variant, with its content security policy.
│   │   │   │       ├── server.ts                 The map viewer's local web server: serves the page, its assets and the map data of every known, available repository.
│   │   │   │       ├── styles.css                The map viewer's base stylesheet: light and dark design tokens, page layout, top bar, start page and messages.
│   │   │   │       └── types.ts                  Defines the data shapes the map viewer's server, static copy and browser code exchange.
│   │   │   ├── slot-pool.ts                      A queue through which processes share a limited number of slots, coordinated by files in one folder.
│   │   │   ├── store/                            Library that keeps agents' memories as files on disk: finds, checks, reads and changes them safely.
│   │   │   │   ├── index.ts                      Public surface of the memory store: which reading, listing and writing operations the rest of the package may use.
│   │   │   │   ├── memory.ts                     Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and which facts are live.
│   │   │   │   ├── paths.ts                      Decides which paths in the memory store are valid and where they lie on disk, and keeps access inside the root.
│   │   │   │   ├── read.ts                       Lists and reads memory stores: their memories, documents and logs, as data or as text for agents.
│   │   │   │   └── write.ts                      Changes memory stores: creates them and applies batches of fact and document edits under one lock.
│   │   │   ├── user_memory/                      Long-term memory about the user: a tree of topics with lasting facts that agents read and edit through tools.
│   │   │   │   ├── edit.ts                       Applies every change to user memory: creates, describes and moves topics, and adds, changes, moves and erases facts.
│   │   │   │   ├── index.ts                      Library entry of the user memory: the reads, edits, agent tools and prompt block other packages may import.
│   │   │   │   ├── lines.ts                      Formats what agents see of the user memory: the topic tree, a topic's facts and the result line of each edit.
│   │   │   │   ├── prompt.ts                     Holds the rules telling agents when and how to remember, and builds the memory part of a thread's prompt.
│   │   │   │   ├── tools.ts                      Defines the four tools through which agents list, read, save and edit the user memory, and runs their calls.
│   │   │   │   └── topics.ts                     Defines what a user memory topic is, where it lies on disk and how it is read from its log.
│   │   │   └── util.ts                           Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes.
│   │   └── tsconfig.json                         Type-check settings for memory-store and the web page of its explorer app.
│   └── merge-queue/                              ?
│       ├── README.md                             ?
│       ├── bunfig.toml                           A temp folder of the run's own, removed with it.
│       ├── package.json                          Package manifest of merge-queue: its single public entry, check scripts and its dependency on memory-store.
│       ├── src/                                  ?
│       │   ├── batch.ts                          Lets queued merges share one check run: the next in line are tested as one stack and each still lands in its own turn.…
│       │   ├── commands.ts                       The shape of the command runner a caller hands to the merge queue, and the git call made through it.
│       │   ├── index.ts                          Lands work on a branch of a git repository, through a merge queue with shared check runs or by moving it directly.
│       │   ├── move-target.sh                    Fast-forwards a branch to a commit, taking a checkout of it along with its uncommitted changes. Arguments: $1 primary…
│       │   ├── move.ts                           Moves a branch or a checkout's HEAD commit under the repository's merge lock, without a turn in any queue.
│       │   └── queue.ts                          Merges a branch into its target: waits for its turn in the target's queue, then prepares, checks, seals and lands it.…
│       └── tsconfig.json                         ?
├── perf/                                         Records the app's timings and machine state, and reports and benchmarks where time goes.
│   ├── README.md                                 Explains the performance records and factory records: what is kept, where it lies, how to read, report and measure.
│   ├── bench/                                    Commands that measure one user-visible wait or size each on demand, to compare commits and instances.
│   │   ├── bundle_size.py                        Measures the script bytes each page of an existing static build of the web frontend loads at first.
│   │   ├── common.py                             What the benchmarks share: the backend they measure, timed reads of it, and their results as records and a table.
│   │   ├── factory_views.py                      Measures the first read of what the factory's Plans view and its task board load for a repository.
│   │   ├── open_session.py                       Benchmarks how long opening a long agent session takes and how many bytes it moves.
│   │   ├── page.py                               Measures what a user waits for in the web app: a headless browser goes through it on desktop and phone size.
│   │   ├── search.py                             Measures the search over all sessions of the user, for words that many, few and no sessions hold.
│   │   └── session_start.py                      Benchmarks how long a new agent session takes until it is ready, with and without a spare thread to take over.
│   ├── browser_report.py                         Answer what the user felt: `uv run python -m perf.report --browser` shows the web page's waits, traffic, smoothness and…
│   ├── compact.py                                Turn every finished day of raw performance records into Parquet and limit how much detail is kept.
│   ├── factory_export.py                         `python -m perf.factory_export [--all]` brings the tables of `perf.factory_records` and `perf.review_records` up to…
│   ├── factory_records.py                        Keeps records of the agent factory for good, one table per kind of record, and reads them as polars frames.
│   ├── follow.py                                 Follow one figure over time and name the commits where it jumped: `uv run python -m perf.follow --area A --name N`.
│   ├── moment_report.py                          Answer what the machine was doing at a time: at a moment (`--at`) or at the end of the slowest events (`--slowest`).
│   ├── package.json                              ?
│   ├── record-cases.json                         ?
│   ├── recorder.py                               Records what the app's Python processes measure, one `PerfRecord` per JSON line.
│   ├── recorder.ts                               Records what the app's TypeScript processes measure, one `PerfRecord` per JSON line.
│   ├── report.py                                 Answer where the app's time goes: `uv run python -m perf.report` ranks what took the most time among the recorded…
│   ├── report_parts.py                           What the reports over performance records share: which records they take and compare, their figures, texts and tables.
│   ├── reports/                                  ?
│   │   ├── 2026-12-27-1332-analysis.md           First performance report: the baseline figures of the app's key waits on dev that later rounds compare with.
│   │   ├── 2026-12-27-1523-analysis.md           ?
│   │   ├── 2026-12-27-1523-optimization.md       ?
│   │   └── factory/                              ?
│   │       ├── 2026-12-28-0805-analysis.md       ?
│   │       └── 2026-12-28-0805-optimization.md   ?
│   ├── review_records.py                         Keeps the agent factory's reviews and the app's translations of them, so that they can be judged and run again.
│   ├── store.py                                  Read performance records and daily summaries as polars frames with the columns of `RECORD_SCHEMA` and `SUMMARY_SCHEMA`.
│   └── tsconfig.json                             ?
├── pi-extensions/                                Add-ons for Pi, the coding agent program: open files an agent changed, and wake terminal Pi on tool events.
│   ├── README.md                                 Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server.
│   ├── files.ts                                  Pi extension adding `/files`: pick a file the agent changed in this session and open it.
│   ├── tool-server-wake.ts                       Pi extension that brings terminal Pi what gigachad's tool server has for it: process news and other agents' messages.
│   └── tsconfig.json                             TypeScript settings for checking the Pi extensions, based on those of genai-host.
├── pyproject.toml                                The Python project definition: backend dependencies, tool settings, and the list of src/lib packages and their borders.
├── redeploy.sh                                   The one way to deploy production: updates its checkout, takes dependencies and restarts the services.
├── roles/                                        Defines the kinds of agent threads the app can start, each with its model, tools, skills and instructions.
│   ├── coding.role.md                            Role of the Pi tab's coding threads: adds an own workspace with review and merge tools, user memory and notes.
│   ├── supervisor.role.md                        Role of threads that drive agent-factory tasks: every thread's setup plus the factory, brainstorm and message tools.
│   ├── thread.role.md                            Base role that every other role includes: the model, tools, skills and extensions each interactive agent thread gets.
│   ├── workbench-canvas.role.md                  Role of the chat beside a canvas: the setup every thread gets, with the canvas instructions added.
│   ├── workbench-latex.role.md                   Role of the chat beside a LaTeX project: the setup every thread gets, with the LaTeX instructions added.
│   ├── workbench-markdown.role.md                Role of the chat beside a Markdown file: the setup every thread gets, with the Markdown instructions added.
│   ├── workbench-notebook.role.md                Role of the chat beside a notebook: the setup every thread gets, with the notebook instructions added.
│   └── workbench-pdf.role.md                     Role of the chat beside a PDF document: the setup every thread gets, with the PDF instructions added.
├── run-backend.sh                                Starts the backend together with its database, architecture, Jupyter and plugin services, for dev or production.
├── run-frontend.sh                               Starts the web frontend's development server after installing its dependencies.
├── run-genai-host.sh                             Starts genai-host, the service through which the backend reaches models, usage data and agent threads.
├── run-pi-engine.sh                              Starts the Pi engine: the long-lived service that holds the running coding-agent process of every thread.
├── run-preview-gate.sh                           Starts the shared preview gate, through which a browser reaches the app previews of factory tasks and sessions.
├── run.sh                                        Starts the whole development stack with one command: agent engine, genai-host, preview gate, backend, frontend.
├── scripts/                                      Maintenance and helper scripts: databases, machine settings and jobs, the web UI and types generated from schemas.
│   ├── backup-production-database.sh             Backs production's database up into ~/backups/gigachad and keeps the newest three backups. An older one is deleted only…
│   ├── compact_stored_data.py                    Shrinks what older versions stored: `compact_stored_data.py [--apply --backup <fresh dump>]`, once per database.
│   ├── compress_ui.py                            Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it.
│   ├── dev-db-from-prod.sh                       Replaces the development database with a copy of production's, to try things on real data.
│   ├── machine-job.sh                            Runs a project's long job in a reserved terminal session on this or another machine and follows its log.
│   ├── machine-sessions.sh                       shellcheck shell=bash Finds the `tmux` and `screen` sessions gigachad reserves for jobs. `machine-job.sh` and…
│   ├── machine-settings.sh                       Shell entry that prints this machine's settings, or whether it is short of CPU or memory, for other programs.
│   ├── setup-postgres.sh                         Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker.
│   └── sync-factory-answers.sh                   Writes the files generated from the factory's and genai-host's answer sources, or checks that they are current.
├── skills/                                       Skills shipped in this repository: instructions agents load when a task calls for them.
│   ├── analyze-factory/                          ?
│   │   ├── SKILL.md                              ?
│   │   ├── frames.py                             The stored factory records as polars frames for the commands of the skill analyze-factory.
│   │   ├── open-measurements.md                  ?
│   │   └── sections/                             ?
│   │       ├── context.md                        ?
│   │       ├── cost.md                           ?
│   │       ├── messages.md                       ?
│   │       ├── orchestration.md                  ?
│   │       ├── planning.md                       ?
│   │       ├── reviews.md                        ?
│   │       ├── rework.md                         ?
│   │       ├── tools.md                          ?
│   │       └── waiting.md                        ?
│   ├── analyze-performance/                      ?
│   │   ├── SKILL.md                              ?
│   │   ├── open-measurements.md                  ?
│   │   └── sections/                             ?
│   │       ├── backend.md                        ?
│   │       ├── bundle.md                         ?
│   │       ├── conversation.md                   ?
│   │       ├── data-transfer.md                  ?
│   │       ├── factory.md                        ?
│   │       ├── search.md                         ?
│   │       └── session-start.md                  ?
│   ├── gigachad-latex/                           ?
│   │   └── SKILL.md                              ?
│   └── gigachad-plugin/                          Skill that teaches coding agents to write a gigachad plugin: a page with live data for one project.
│       └── SKILL.md                              Instructions for agents on writing a gigachad plugin: a page with live data for one project.
├── src/                                          The app's source: Python backend and its libraries, web frontend, native app and the diagram service.
│   ├── backend/                                  The Python web server behind the app: its web API, access checks, live sync and helper processes.
│   │   ├── __init__.py                           Empty file that makes the backend folder an importable Python package.
│   │   ├── http_plumbing.py                      Shared HTTP helpers of the backend: error mapping, event streams, image decoding, content policy, caching, compression.
│   │   ├── identity.py                           Works out who sends a request and whether they may act on the host machine.
│   │   ├── install_deps.py                       Installs Node.js and the locked frontend packages, and repairs outdated lock files in development.
│   │   ├── jupyter_service.py                    Separate process that runs the Jupyter Server and its notebook kernels for all backend workers.
│   │   ├── machine_samples.py                    Records regularly what the whole machine was doing, so that a slow moment can be explained by it.
│   │   ├── plugin_service.py                     Separate process that runs the servers of project plugins for all backend workers.
│   │   ├── preview_gate.py                       Access gate in front of factory previews: lets only logins with host access reach a preview's running app.
│   │   ├── request_records.py                    Records how the backend performs (requests, socket messages, event loop lag) and starts the jobs on stored records.
│   │   ├── reverse_proxy.py                      Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser.
│   │   ├── routes/                               The backend's web API: HTTP, live-stream and WebSocket addresses the app calls, one file per topic.
│   │   │   ├── __init__.py                       Empty package marker that makes the route modules importable as backend.routes.
│   │   │   ├── architecture.py                   HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language.
│   │   │   ├── assets.py                         Serves the bytes of a user's stored binary files, such as images, by their storage path.
│   │   │   ├── canvases.py                       HTTP and WebSocket API for collaborative canvases: submit edits, read a snapshot, follow new edits.
│   │   │   ├── chat.py                           Streams one reply of the app's plain model chat, with or without the built-in tools.
│   │   │   ├── config.py                         Tells the browser its model defaults and allowed host features, and reads, changes and syncs the user's settings.
│   │   │   ├── decisions.py                      HTTP API for questions agents ask the user and for decisions agents took on the user's behalf.
│   │   │   ├── deploy.py                         Lets a login with host access redeploy the running app from the browser.
│   │   │   ├── deps.py                           Shared building blocks of the routes: per-user stores and services, and the access checks on threads and files.
│   │   │   ├── dictation.py                      Turns a voice recording from the browser into text, using the speech tool installed on the backend host.
│   │   │   ├── documents.py                      HTTP API for the documents of projects and for loose notes: list, write, upload, move, rename and remove.
│   │   │   ├── factory.py                        HTTP access to the agent factory, which runs coding agents in the background: actions, task diffs, images, changes.
│   │   │   ├── factory_preview.py                Starts, reads and stops a running preview of a factory task's code, so its changes can be tried before merging.
│   │   │   ├── file_attach.py                    Attaches files from mounted host folders to chats and projects, and stored project PDFs to chats, as live references.
│   │   │   ├── file_git.py                       Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone.
│   │   │   ├── file_roots.py                     HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files.
│   │   │   ├── file_watch.py                     WebSocket that tells the browser when files, folders or git checkouts it shows change on disk.
│   │   │   ├── files.py                          HTTP API for files uploaded into a chat: store one, parse them for the model, delete one.
│   │   │   ├── fileviewer.py                     Serves any file the app can preview, as text or raw bytes, and finds the canvas with a PDF's annotations.
│   │   │   ├── histories.py                      HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete.
│   │   │   ├── jupyter.py                        Lets the browser run notebooks: starts and stops a notebook's kernel and relays traffic to the Jupyter server.
│   │   │   ├── latex.py                          HTTP API for LaTeX work: build a PDF, jump between source and PDF, find project roots, offer slide templates.
│   │   │   ├── library.py                        The store of agents, skills and connectors, relayed from genai-host. Host access only.
│   │   │   ├── logins.py                         `/api/logins`: signing in to and out of everything that needs a login, through genai-host. Host access only.
│   │   │   ├── machines.py                       HTTP API of the user's machines and hosts: list and probe them for the UI, and answer what other hosts ask of this one.
│   │   │   ├── models.py                         HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts.
│   │   │   ├── neovim.py                         WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection.
│   │   │   ├── ocr.py                            Streams the text and LaTeX formulas a vision model reads out of an image.
│   │   │   ├── perf.py                           Adds what a page measured to the machine's performance records.
│   │   │   ├── pi.py                             Supporting HTTP API of the agent chat tab: start folders, file mentions, videos, packages, findings, memory and notes.
│   │   │   ├── plugins.py                        HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions.
│   │   │   ├── projects.py                       HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.
│   │   │   ├── repo_map.py                       Shows the machine's repository map viewer inside the app, as a read-only proxy on the backend.
│   │   │   ├── scheduled_tasks.py                `/api/scheduled-tasks`: lists, changes and runs the user's scheduled tasks. Host access only.
│   │   │   ├── schemas.py                        Request and response shapes that several backend route files share: acknowledgements, chats, file listings and canvases.
│   │   │   ├── share_links.py                    HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login.
│   │   │   ├── sync.py                           Live stream that tells a user's open devices which of their documents and other resources changed.
│   │   │   ├── terminal.py                       WebSocket that runs a login shell on the host for the app's terminal, or shows an agent thread's running processes.
│   │   │   ├── theme.py                          Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme.
│   │   │   ├── thread_workspace.py               HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.
│   │   │   ├── threads.py                        The web app's API for agent chats: create, list, send to, fork and delete threads, and follow them live over a socket.
│   │   │   ├── tool_server.py                    Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins.
│   │   │   ├── upstream.py                       Turns failures of previews and of services the backend uses into HTTP errors, for routes that let them escape.
│   │   │   └── workbench.py                      HTTP routes of the workbench: open LaTeX, Markdown and PDF files, create the first two, each with its own agent chats.
│   │   ├── server.py                             The backend application: puts together all routes, browser access rules, background services and the built web app.
│   │   ├── sync.py                               Passes database change notifications on to each user's open browser tabs, so devices stay in sync.
│   │   ├── thread_feed.py                        Serves the page's agent-thread socket: live events of subscribed threads and notices that threads or decisions changed.
│   │   ├── ui.py                                 Serves the built web app's static files from the backend's own address and sets how long browsers keep them.
│   │   └── websocket_origin.py                   Decides under which host names the backend answers and which web pages may reach it, to stop hostile sites.
│   ├── c4/                                       The diagram service: parses, lays out and edits architecture diagrams for the Python backend.
│   │   ├── ast.ts                                Node types and checks of LikeC4's syntax tree, for the code that edits diagram source text.
│   │   ├── fqn.ts                                Helpers for dotted element names such as `shop.api.db`: parent, last name, ancestry and renaming.
│   │   ├── layout.ts                             Reads and writes hand-arranged diagram positions and merges them over LikeC4's automatic layout.
│   │   ├── ops/                                  Turns edits a user makes in an architecture diagram into changes of the diagram's LikeC4 source text.
│   │   │   ├── apply.ts                          Runs a batch of diagram edits all or nothing, re-parsing and checking the sources after each change of their text.
│   │   │   ├── context.ts                        Shared toolkit of the diagram edit planners: finds elements and builds text edits that fit the source's layout.
│   │   │   ├── ids.ts                            Derives identifiers for new diagram elements, views and files from their titles and makes them unique.
│   │   │   ├── operation.ts                      Defines the structured diagram edits the service applies, what planning one yields and what an edit request answers.
│   │   │   ├── pins.ts                           Updates saved diagram positions when elements are renamed or moved and when the user arranges a view.
│   │   │   ├── plan-delete.ts                    Plans deletions in a diagram, taking connections, scoped views, extend blocks and view entries of the element along.
│   │   │   ├── plan-elements.ts                  Plans adding elements and connections to a diagram and editing their title, description, kind or label.
│   │   │   ├── plan-files.ts                     Plans new diagram files: a system in its own folder, a module beside it, a saved view, or a file's own view.
│   │   │   ├── plan-move.ts                      Plans moving a diagram element under another parent, rewriting every reference to it and its children.
│   │   │   ├── plan-views.ts                     Plans showing or hiding elements in a diagram view by editing the view's include and exclude rules.
│   │   │   ├── plan.ts                           Routes each requested diagram edit to the planner that works out its source and position changes.
│   │   │   └── text.ts                           Text helpers for editing diagram source: applying edits, indentation, quoting and block building.
│   │   ├── package.json                          Package manifest of the diagram service: its Node version, run, test and type-check commands and LikeC4 dependencies.
│   │   ├── payload.ts                            Turns a parsed diagram workspace into the JSON the backend and UI use to draw views and list files.
│   │   ├── server.ts                             The diagram service's HTTP server: parses, lays out and edits LikeC4 sources for the Python backend.
│   │   ├── tsconfig.json                         TypeScript settings of the diagram service, type-check only since Node runs the sources directly.
│   │   └── workspace.ts                          Loads a diagram workspace from in-memory sources and links each element and view to its place in the source.
│   ├── config.py                                 Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys.
│   ├── desktop/                                  The app for Linux, Windows and Android: a native window around the web frontend, with notifications and self-updates.
│   │   ├── .gitignore                            Keeps the desktop app's build output and generated Tauri schemas and permissions out of git.
│   │   ├── Cargo.toml                            Rust package manifest of the app for Linux, Windows and Android: Tauri, its plugins and the release profile.
│   │   ├── build-appimage.sh                     Builds the AppImage with the GStreamer plugins WebKitGTK needs: build-appimage.sh <tauri CLI command> mise exec --…
│   │   ├── build.rs                              Build step of the Tauri app: embeds its configuration and puts its own commands under access control.
│   │   ├── capabilities/                         Permissions of the Linux desktop app: which native functions its own bundled page may call.
│   │   │   └── default.json                      Grants the desktop app's bundled page the native functions it may call, such as notifications and updates.
│   │   ├── gen/                                  ?
│   │   │   └── android/                          ?
│   │   │       ├── .editorconfig                 EditorConfig is awesome: https://EditorConfig.org
│   │   │       ├── .gitignore                    ?
│   │   │       ├── app/                          ?
│   │   │       │   ├── .gitignore                ?
│   │   │       │   ├── build.gradle.kts          ?
│   │   │       │   ├── proguard-rules.pro        ?
│   │   │       │   └── src/                      ?
│   │   │       │       └── main/                 ?
│   │   │       │           ├── AndroidManifest.xml  ?
│   │   │       │           ├── java/             ?
│   │   │       │           │   └── dev/          ?
│   │   │       │           │       └── gigachadbot/  ?
│   │   │       │           │           └── app/  ?
│   │   │       │           │               ├── AppPlugin.kt  What the app needs from Android itself: a restart and its own updates. Android refuses an update signed with another…
│   │   │       │           │               └── MainActivity.kt  The app's one screen: draws edge to edge and keeps the page above the keyboard.
│   │   │       │           └── res/              ?
│   │   │       │               ├── layout/       ?
│   │   │       │               │   └── activity_main.xml  ?
│   │   │       │               ├── mipmap-anydpi-v26/  ?
│   │   │       │               │   └── ic_launcher.xml  ?
│   │   │       │               ├── values-night/  ?
│   │   │       │               │   └── themes.xml  ?
│   │   │       │               ├── values/       ?
│   │   │       │               │   ├── colors.xml  ?
│   │   │       │               │   ├── ic_launcher_background.xml  ?
│   │   │       │               │   ├── strings.xml  ?
│   │   │       │               │   └── themes.xml  ?
│   │   │       │               └── xml/          ?
│   │   │       │                   └── file_paths.xml  ?
│   │   │       ├── build.gradle.kts              ?
│   │   │       ├── buildSrc/                     ?
│   │   │       │   ├── build.gradle.kts          ?
│   │   │       │   └── src/                      ?
│   │   │       │       └── main/                 ?
│   │   │       │           └── java/             ?
│   │   │       │               └── dev/          ?
│   │   │       │                   └── gigachadbot/  ?
│   │   │       │                       └── app/  ?
│   │   │       │                           └── kotlin/  ?
│   │   │       │                               ├── BuildTask.kt  ?
│   │   │       │                               └── RustPlugin.kt  ?
│   │   │       ├── gradle.properties             ?
│   │   │       ├── gradle/                       ?
│   │   │       │   └── wrapper/                  ?
│   │   │       │       ├── gradle-wrapper.jar    ?
│   │   │       │       └── gradle-wrapper.properties  ?
│   │   │       ├── gradlew                       Copyright © 2015 the original authors.
│   │   │       ├── gradlew.bat                   ?
│   │   │       └── settings.gradle               ?
│   │   ├── mise.toml                             Pins the Rust and Tauri CLI versions the desktop app is built with, installed by `mise install`.
│   │   ├── src/                                  The native program of the app for Linux, Windows and Android: one window around the web frontend, with app updates.
│   │   │   ├── android.rs                        ! What only Android's own side can do: restart the app, find and install an update. ! The webview cannot reach the…
│   │   │   ├── dev_mode.rs                       ! Dev mode's window (desktop only): loads the server's live page, or an error view when the server fails a probe. ! A…
│   │   │   ├── lib.rs                            ! The app on Linux, Windows and Android: opens its one window in the stored mode and registers the plugins and app !…
│   │   │   ├── main.rs                           Entry point of the app's desktop program, which only starts the app defined in the crate's library.
│   │   │   ├── mode.rs                           Stores whether the app shows its bundled frontend or a server's live page, and opens its window accordingly.
│   │   │   └── updates.rs                        Lets the app check for a newer release and install it, on request of the frontend.
│   │   ├── tauri.android.conf.json               ?
│   │   ├── tauri.conf.json                       Main configuration of the desktop app: window, bundled frontend, update source and Linux packages.
│   │   └── tauri.windows.conf.json               ?
│   ├── frontend/                                 The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files.
│   │   ├── .npmrc                                npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old.
│   │   ├── AGENTS.md                             Tells coding agents to read the installed Next.js version's own docs before writing frontend code.
│   │   ├── CLAUDE.md                             Points Claude at the frontend's shared agent instructions in AGENTS.md.
│   │   ├── app/                                  The web frontend's pages by address: the main app, the phone UI, the presentation window and share links.
│   │   │   ├── _components/                      The desktop app's shell: starts the app and joins sidebar, tabs, chats and editors into one window.
│   │   │   │   ├── App.tsx                       The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects.
│   │   │   │   ├── AppChrome.tsx                 The frame shown once around all tabs: the sidebar, the pickers, the prompt editor, the store and the machines window.
│   │   │   │   ├── AppEntry.dev.tsx              Development stand-in for the app entry that renders the app in the browser only.
│   │   │   │   ├── AppEntry.tsx                  Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt.
│   │   │   │   ├── AppShell.tsx                  The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers.
│   │   │   │   ├── AppSidebar.tsx                Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it.
│   │   │   │   ├── FloatViewButton.tsx           The buttons that take what a tab shows out into a floating window.
│   │   │   │   ├── TabContent.tsx                The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.
│   │   │   │   ├── WorkspaceSurface.tsx          Picks what a tab shows (chat, agent, canvas, document, workbench, factory or plugin) and the top bar to match.
│   │   │   │   ├── deepLink.ts                   Reads the `?open=` link parameter that tells the app which chat or workspace item to show at startup.
│   │   │   │   ├── useTabChat.ts                 Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts.
│   │   │   │   └── useTabRecording.ts            Tells the performance records what the tab in front shows, and once the first tab's content is there, that the app is…
│   │   │   ├── globals.css                       The app's global stylesheet: colour tokens for dark and light, glass mode, and the styling of shared surfaces.
│   │   │   ├── layout.tsx                        The HTML shell around every page: fonts, metadata and the small scripts that must run before the app starts.
│   │   │   ├── m/                                The web addresses of the phone UI under `/m`: one page per phone screen, installable to the home screen.
│   │   │   │   ├── canvas/                       The phone page `/m/canvas`: shows one drawing canvas full screen, read-only.
│   │   │   │   │   └── page.tsx                  The phone page `/m/canvas` that shows one canvas full screen, read-only.
│   │   │   │   ├── canvases/                     The phone page `/m/canvases`: lists the global drawing canvases and those of active projects to open.
│   │   │   │   │   └── page.tsx                  The phone page `/m/canvases` that lists the global and per-project canvases to open.
│   │   │   │   ├── chat/                         The phone page `/m/chat`: shows one saved chat as a conversation.
│   │   │   │   │   └── page.tsx                  The phone page `/m/chat` that shows one saved chat as a conversation.
│   │   │   │   ├── document/                     The phone page `/m/document`: shows one Markdown or LaTeX document rendered, together with its chat.
│   │   │   │   │   └── page.tsx                  The phone page `/m/document` that shows one Markdown or LaTeX document rendered, with its chat.
│   │   │   │   ├── factory/                      ?
│   │   │   │   │   └── page.tsx                  The phone's factory page, `/m/factory`.
│   │   │   │   ├── file/                         The phone page `/m/file`: shows one file full screen, a canvas attachment or a file of a mounted folder.
│   │   │   │   │   └── page.tsx                  The phone page `/m/file` that shows one file full screen: a canvas attachment or a file of a mounted folder
│   │   │   │   ├── files/                        ?
│   │   │   │   │   └── page.tsx                  The phone's files page: the mounted folders and projects, one folder or one project's documents
│   │   │   │   ├── layout.tsx                    The frame of the phone UI under `/m`: an edge-to-edge viewport and what installs it to the home screen.
│   │   │   │   ├── new/                          ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/new` that starts a new agent session, chat or factory task.
│   │   │   │   ├── page.tsx                      The phone UI's start page `/m`, which forwards to the list of sessions.
│   │   │   │   ├── sessions/                     The phone page `/m/sessions`: the phone UI's start screen, listing agent sessions and chats together, with search.
│   │   │   │   │   └── page.tsx                  The phone page `/m/sessions` that lists agent sessions and chats together, with search.
│   │   │   │   ├── task/                         ?
│   │   │   │   │   └── page.tsx                  The phone page that shows one factory task
│   │   │   │   ├── thread/                       The phone page `/m/thread`: shows one agent session as a live conversation.
│   │   │   │   │   └── page.tsx                  The phone page `/m/thread` that shows one agent session as a live conversation.
│   │   │   │   ├── wave/                         ?
│   │   │   │   │   └── page.tsx                  The phone page that shows one factory wave
│   │   │   │   └── workbench/                    The phone page `/m/workbench`: lists each active project's Markdown and LaTeX documents to open.
│   │   │   │       └── page.tsx                  The phone page `/m/workbench` that lists each project's Markdown and LaTeX documents to open.
│   │   │   ├── page.tsx                          The main page `/`: connects the frontend to its backend and shows the whole app.
│   │   │   ├── present/                          The presentation window `/present`: shows a PDF slide deck to the audience or in the presenter's view.
│   │   │   │   └── page.tsx                      The presentation window `/present`: shows a PDF's slides to the audience or in the presenter's view.
│   │   │   └── share/                            The page behind a share link: shows the one canvas or file the link grants, without the app around it.
│   │   │       └── page.tsx                      The page behind a share link: shows the one canvas or file the link grants, full screen.
│   │   ├── components/                           Building blocks shared by all screens of the web app: general interface parts, content viewers and diagram parts.
│   │   │   ├── content/                          Shared viewers for content anywhere in the app: markdown, PDFs, untrusted HTML, charts and a small assistant chat.
│   │   │   │   ├── AppPreviewFrame.tsx           Frames a running preview of an app, filling the column it stands in.
│   │   │   │   ├── AssistantChat.tsx             Reusable small assistant chat: streams model replies and shows the message list with a composer.
│   │   │   │   ├── HtmlFrame.tsx                 Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs.
│   │   │   │   ├── LaTeXMarkdown.tsx             The app's markdown component: every surface renders markdown through it, loading the real renderer on first use.
│   │   │   │   ├── LazyPdfViewer.tsx             Loads the PDF viewer and the PDF page preview on demand, in the browser only.
│   │   │   │   ├── MissingFile.tsx               The shared "File missing" placeholder, with image and video elements that fall back to it.
│   │   │   │   ├── PdfViewer.tsx                 The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF.
│   │   │   │   ├── PlotDraft.tsx                 A plot draft as the image the model saw, kept small; a click opens the full image in a new tab.
│   │   │   │   ├── PlotElement.tsx               Shows a Plotly chart from an agent, notebook or saved figure, with zoom, fullscreen, copy, save and download.
│   │   │   │   ├── VisualActions.tsx             The Copy and Save buttons of a plot or diagram that a chat or agent thread produced.
│   │   │   │   ├── WholeOutput.tsx               Hands the whole text of a shortened tool output to its children, and the shortened one until it arrives or when the…
│   │   │   │   ├── markdown/                     Styles, rendering rules, copying and in-place editing for markdown shown in the app.
│   │   │   │   │   ├── BlockLayer.tsx            Lets the user edit a rendered markdown document in place, one paragraph, heading or list at a time.
│   │   │   │   │   ├── MarkdownRenderer.tsx      Draws the app's markdown with math, code, diagrams and copy as markdown, and makes it editable on request.
│   │   │   │   │   ├── Outline.tsx               Shows a table of contents beside a long markdown text, with a link to each heading.
│   │   │   │   │   ├── SortableTable.tsx         Read-only markdown tables whose rows the reader can sort by clicking a column header.
│   │   │   │   │   ├── TableCellEditor.tsx       Lets the user edit the tables of a rendered markdown document cell by cell and add or remove rows and columns.
│   │   │   │   │   ├── addresses.ts              Blocks links and images in rendered markdown whose address is not known to be safe; safe links open in a new tab.
│   │   │   │   │   ├── anchors.ts                Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it.
│   │   │   │   │   ├── boxGlyphs.ts              Shows box characters such as ☐ and ☑ in model-written markdown as real checkboxes.
│   │   │   │   │   ├── components.tsx            Maps markdown elements to the HTML and components that draw them, including which code blocks become diagrams.
│   │   │   │   │   ├── formulas.tsx              Draws math formulas in rendered markdown with KaTeX and reuses each drawing when the text is parsed again.
│   │   │   │   │   ├── hast.ts                   Describes the parsed markdown tree for the app's own rendering steps, and reads the plain text of a part of it.
│   │   │   │   │   ├── katex.ts                  Loads KaTeX with the first formula, as it is heavy and most texts have none. A failed load is tried again by the next…
│   │   │   │   │   ├── literalTags.ts            Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting.
│   │   │   │   │   ├── loadRenderer.ts           Loads the markdown renderer on demand and names the properties it takes.
│   │   │   │   │   ├── markdown.css              Styles the text of the app's rendered markdown: headings, lists, tables, checkboxes, editing controls and outline.
│   │   │   │   │   ├── markdownTables.ts         Finds the tables in a markdown source and writes edits of a cell, row or column back into it.
│   │   │   │   │   ├── math.ts                   Decides which dollar signs in markdown are math and which are money or shell variables.
│   │   │   │   │   ├── modules.d.ts              Declares the Turndown plugin that ships no types.
│   │   │   │   │   ├── selectionToMarkdown.ts    Turns a selection in rendered markdown back into markdown, with formulas as LaTeX and diagrams as their source.
│   │   │   │   │   └── sourceBlocks.ts           Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back.
│   │   │   │   ├── passages/                     ?
│   │   │   │   │   ├── CommentTray.tsx           The bar of the comments waiting for one recipient: how many, the list on a press, and Send where it is not a composer's.
│   │   │   │   │   ├── PassageActions.tsx        The two buttons at a selected passage: Ask and Comment. Pressing one keeps the selection.
│   │   │   │   │   ├── PassageCards.tsx          The cards at a passage: a note being written or changed, and a question with its answer streaming in.
│   │   │   │   │   ├── Passages.tsx              Lets a user ask about or comment on text selected in rendered content, on any surface.
│   │   │   │   │   ├── commentStore.ts           Keeps the comments on selected passages that wait to be sent, per recipient, across reloads.
│   │   │   │   │   ├── passage.ts                A commented passage: how it is remembered, found again in a changed text, and told to an agent.
│   │   │   │   │   ├── passageText.ts            The selected passage of rendered Markdown as the agent reads it: Markdown, with formulas and code as their source.
│   │   │   │   │   ├── shownText.ts              The text a container shows, without the interface inside it, and the way between its offsets and DOM ranges.
│   │   │   │   │   ├── sourceLines.ts            Finds where the source holds a passage selected in rendered Markdown.
│   │   │   │   │   ├── usePassageMarks.ts        Highlights the commented passages of a container and finds them again when its content changes, leaving its DOM as it…
│   │   │   │   │   └── useSendComments.ts        Sends every waiting comment of a recipient as one message; they wait on until the agent has it.
│   │   │   │   ├── pdf/                          Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview.
│   │   │   │   │   ├── PdfLoadFailure.tsx        What the PDF views show when a document does not load: "File missing" with its name, or a plain error.
│   │   │   │   │   ├── PdfPageSlot.tsx           One page of the PDF viewer: draws it, bridges redraws with an older picture, and tints it to the app's theme.
│   │   │   │   │   ├── PdfPages.tsx              Shows all pages of a PDF stacked at a fixed width, for small read-only previews.
│   │   │   │   │   ├── PdfZoomControls.tsx       The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper.
│   │   │   │   │   ├── pdf.css                   The look of PDF pages: paper and text take the theme's colors, images and presentation slides keep their own. Import it…
│   │   │   │   │   ├── pdfCanvas.ts              Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages.
│   │   │   │   │   ├── pdfLayout.ts              Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area.
│   │   │   │   │   ├── pdfPageRegions.ts         Finds the images and links on a PDF page so theme coloring can spare them.
│   │   │   │   │   ├── pdfPassages.ts            Finds and reads the text passages a user comments on in a PDF, each on one page.
│   │   │   │   │   ├── pdfText.ts                Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands.
│   │   │   │   │   ├── pdfjsWorker.ts            Tells the PDF library where to load its background worker and image decoders from.
│   │   │   │   │   ├── usePdfPageWindow.ts       Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing.
│   │   │   │   │   └── usePdfZoom.ts             Zoom of the PDF viewer by buttons, keeping the view's center in place, or Ctrl/Cmd + wheel, keeping the cursor's point.
│   │   │   │   ├── plotTheme.ts                  Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme.
│   │   │   │   └── visualFiles.ts                Tells saved plots and diagrams from other documents by the ending of their file name.
│   │   │   ├── diagram/                          Shared parts of the app's diagrams: the React Flow canvas, cards and connections, and a frame for drawn pictures.
│   │   │   │   ├── DiagramCard.css               Selection and keyboard focus of a diagram card. In an editable diagram the keyboard focus sits on React Flow's node,…
│   │   │   │   ├── DiagramCard.tsx               The border, fill and state of one card in a diagram; it fills its React Flow node and does not clip its content. Who…
│   │   │   │   ├── DiagramDetails.tsx            Shows a diagram with a details panel for the selection, beside it when wide and as a bottom sheet when narrow.
│   │   │   │   ├── DiagramLine.css               Looks of a diagram's connections: widths, halo, dashes and travelling dots.
│   │   │   │   ├── DiagramLine.tsx               The line of a diagram connection along given points, with its arrow and label, for use inside a React Flow edge type.…
│   │   │   │   ├── DiagramSurface.css            React Flow ships a light palette of its own. Mapped to the app's tokens, so its selection box, handles and connection…
│   │   │   │   ├── DiagramSurface.tsx            The canvas every diagram is drawn on, with React Flow's look, gestures and view controls. Load it lazily: React Flow is…
│   │   │   │   ├── PictureFrame.css              The frame of a drawn diagram and the layer that is panned and zoomed in it.
│   │   │   │   ├── PictureFrame.tsx              Frames a drawn mermaid diagram or mind map so it can be panned, zoomed, copied and saved.
│   │   │   │   ├── PictureHost.tsx               The box around rendered content that decides whether a drawn diagram in it keeps its own height or fills the box.
│   │   │   │   ├── nestedNodes.ts                Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs.
│   │   │   │   ├── useConnectionRoutes.ts        Decides when a diagram's connections are routed around its cards, and what is drawn until the routes arrive
│   │   │   │   ├── useDiagramDetail.ts           How much a diagram card should show at the current zoom.
│   │   │   │   ├── useSurfaceCamera.ts           The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card.
│   │   │   │   └── useUnchangedItems.ts          Keeps the cards and connections of a read-only diagram the same objects while their content is the same: React Flow…
│   │   │   └── ui/                               The web frontend's shared interface parts: buttons, dialogs, popovers, pickers, sidebars, cards and the message editor.
│   │   │       ├── AmbientCopy.tsx               Shows the app's animated background inside a floating window, lined up with the background around it.
│   │   │       ├── ArchitectureIcon.tsx          The icon for architecture views: a gridded plane over two plain ones, drawn in lucide's style.
│   │   │       ├── BoardColumn.tsx               A kanban board column: a framed header with title and count over a scrolling list of cards.
│   │   │       ├── Collapse.tsx                  Wrapper that eases its content open and shut, the app's shared expand/collapse motion.
│   │   │       ├── CommandPicker.tsx             The search-list-and-preview picker behind the app's finders, opened by a button or a shortcut.
│   │   │       ├── Composer.tsx                  The message card users type prompts into, with its dictation and send/stop buttons.
│   │   │       ├── ComposerEditor.tsx            The text editor inside the desktop message composers: a growing markdown field with highlighting and live math.
│   │   │       ├── ComposerMicButton.tsx         The composer's dictation button with its live transcript, usable without loading the draft editor.
│   │   │       ├── ConnectionStatus.tsx          Small status line telling the user the backend connection is connecting, reconnecting or offline.
│   │   │       ├── ContainerCard.tsx             A collapsible card in a board column that groups other cards, with title, progress and meta line.
│   │   │       ├── DataTable.tsx                 Sortable, filterable table over plain records, offered to plugin pages as their table.
│   │   │       ├── Dialog.tsx                    A yes/no question in a small dialog window, asked before a destructive action.
│   │   │       ├── Disclosure.tsx                The app's fold-out row with a chevron, and a static row that lines up with it.
│   │   │       ├── DocumentLoadState.tsx         The loading placeholder and the load error with Retry that document views show.
│   │   │       ├── EditorPage.tsx                The page of one entry that is edited in place, e.g. a scheduled task: title with actions, one line per property,…
│   │   │       ├── ElevatedContainer.tsx         A surface that gets a brighter fill the deeper it is nested, giving cards and panels consistent depth.
│   │   │       ├── ErrorBoundary.tsx             Catches a crash while drawing a part of the app and shows a message with a reload button in its place.
│   │   │       ├── ErrorText.tsx                 Small red line for an error message, announced to screen readers; nothing when there is no error.
│   │   │       ├── Field.tsx                     A form control with a small caption above it, in a regular and a compact spacing.
│   │   │       ├── FindBar.tsx                   The app's find bar on Ctrl/Cmd+F, in place of the browser's, everywhere but in terminals. It paints the hits of the…
│   │   │       ├── FloatingWindow.tsx            The app's modal window with its shared header, and the animated panel that gives floating windows their look.
│   │   │       ├── IconButton.tsx                The app's small square icon-only button with hover, focus and disabled looks.
│   │   │       ├── InlineConfirm.tsx             One-line yes/no question shown in place of a dialog, e.g. before deleting a row.
│   │   │       ├── InlineText.tsx                Text the user edits in place: click to edit, Enter or leaving saves, Escape cancels.
│   │   │       ├── Library.tsx                   The look of a library: a searchable list of entries in sections, and the page of one. It fits the sidebar and a wide…
│   │   │       ├── ListRow.tsx                   One entry of a sidebar list on a line: state dot, title, details, and icon buttons that take the details' place on…
│   │   │       ├── MenuPopover.tsx               A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short.
│   │   │       ├── Meter.tsx                     Hairline bar filled to `percent`, at most to its end.
│   │   │       ├── ModalBackdrop.tsx             The fading, dimmed full-window layer behind dialogs, floating windows and picker previews.
│   │   │       ├── PanelToggleButton.tsx         Icon button that opens or closes a side panel, its icon and name following side and state.
│   │   │       ├── PillPopover.tsx               A pill-shaped button that opens an animated panel above or below it; the base of the app's pickers.
│   │   │       ├── PillTabs.tsx                  A row of pill buttons to choose one option, usable as plain toggles or as accessible tabs.
│   │   │       ├── PopoverSelector.tsx           A dropdown to pick one item from a list, with optional category tabs, footer and a settings view.
│   │   │       ├── SaveAsModal.tsx               Small dialog asking for one name, e.g. to save a chat; Enter submits.
│   │   │       ├── SelectionCard.tsx             A floating card beside the selected text, closed by Escape or a press outside.
│   │   │       ├── SessionCard.tsx               One agent session or chat in a picker: its state and title, with age and place on a second line.
│   │   │       ├── SidePanel.tsx                 The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls.
│   │   │       ├── SidebarTakeover.tsx           Lets the view in front fill the app's left sidebar while it shows, e.g. a diff with its changed files.
│   │   │       ├── Skeleton.tsx                  Shimmering placeholder block shown where content is still loading.
│   │   │       ├── Spinner.tsx                   Centered loading sign for a window's content.
│   │   │       ├── StatusDot.tsx                 The small coloured dot showing whether something is idle, working, waiting on the user, done or failed.
│   │   │       ├── StyledSelect.tsx              The app's own dropdown select, as a boxed form field or as plain inline text.
│   │   │       ├── Switch.tsx                    The app's on/off switch for settings.
│   │   │       ├── ToolbarButtons.tsx            Parts of an icon toolbar: separator, tool button, undo and redo.
│   │   │       ├── TreeGuides.tsx                Drawing parts of the compact tree lists: connecting lines, row marks and aligned value columns.
│   │   │       ├── ViewSwitch.tsx                Segmented switch between a few views or modes, one pressed button per option.
│   │   │       ├── WorktreesIcon.tsx             The icon for git worktrees: one node branching into three, drawn in lucide's style.
│   │   │       ├── columnResize.tsx              Lets the user drag the chat column's width by the side edges of its cards and remembers it.
│   │   │       ├── composerEditor/               Editor extensions for markdown text fields: colours, rendered formulas and typing aids while text is written.
│   │   │       │   ├── composerHighlighting.ts   Colours the message draft as markdown while typing and marks skills, commands and file mentions in it.
│   │   │       │   ├── liveMath.ts               Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them.
│   │   │       │   ├── markdownDraft.ts          The markdown editing setup shared by the message box and the in-place editing of rendered text.
│   │   │       │   ├── markdownEditing.ts        Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences.
│   │   │       │   └── markdownLanguage.ts       The markdown language of the draft fields, which loads the grammar of a code fence or HTML tag only when one appears.
│   │   │       ├── controlClasses.ts             Class strings that give form controls one look.
│   │   │       ├── file-tree/                    The shared tree widget for projects, files, sessions and diffs, with its open branches and in-place renaming.
│   │   │       │   ├── FileTree.tsx              The app's shared tree of projects, files, sessions and diffs, with drag, rename, create and row menus.
│   │   │       │   ├── useFileTree.ts            Remembers which branches of a file tree are open, across tabs and reloads.
│   │   │       │   └── useInlineRename.ts        Tracks which tree row is being renamed in place, one at a time.
│   │   │       ├── pages.ts                      The looks of the pages that editors and rendered documents lie on.
│   │   │       ├── snap-view/                    ?
│   │   │       │   ├── README.md                 ?
│   │   │       │   ├── SidebarView.tsx           Shows the view docked in the left sidebar, under its bar, and lets it be dragged out again.
│   │   │       │   ├── SnapBar.tsx               The bar above a floating or sidebar view: its name, the view's controls, dock buttons and close.
│   │   │       │   ├── SnapContent.tsx           Renders each open view's content once and moves it between window, side panel and sidebar without remounting.
│   │   │       │   ├── SnapWindows.tsx           Draws the floating view windows and handles their dragging, resizing and snapping into docks.
│   │   │       │   ├── TabView.tsx               A view filling a tab: `navigateView` changes what the tab shows, `closeView` gives the tab back to its chat.
│   │   │       │   ├── content.ts                Opens what is picked in an overview beside the tab in front, and tells which of it is on screen.
│   │   │       │   ├── defineSnapView.ts         The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it with…
│   │   │       │   ├── detachDrag.ts             Drags a view out of its tab, side panel or sidebar so that it pops free as a floating window.
│   │   │       │   ├── frame.ts                  The look of a view's frame.
│   │   │       │   ├── magnet.ts                 Where a dragged view lands and how strongly the edges pull at it.
│   │   │       │   ├── openViews.ts              Keeps which views are open beside the tabs, floating or docked, across reloads of the browser tab.
│   │   │       │   └── sidebarTools.ts           The tools of the left sidebar: views with a button in its head, e.g. memory. Each is open at most once, and opens again…
│   │   │       └── top-bar/                      ?
│   │   │           ├── TopBar.tsx                The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation.
│   │   │           ├── TopBarFit.tsx             How a top bar and the page below it share the room: which controls collapse, where the page starts and how it is…
│   │   │           └── TopBarSlots.tsx           Named slots in a top bar, into which the surface under it renders its controls.
│   │   ├── contexts/                             State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions.
│   │   │   ├── HostScaleContext.ts               Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it.
│   │   │   ├── KeyScope.tsx                      Boxes beside the app, such as a canvas window over it, whose keys are their own, portalled menus and dialogs included.…
│   │   │   ├── ProjectContext.tsx                Gives the app its project list and the actions to create, rename, archive and delete projects.
│   │   │   ├── SettingsContext.tsx               Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access.
│   │   │   ├── StartupReadContext.tsx            Limits how long the app's startup reads may take, retries them, and shows failures in one banner.
│   │   │   ├── TabContext.tsx                    Defines what a workspace tab is and can show, and hands the current tab to the components inside it.
│   │   │   ├── UndoDeleteContext.tsx             Lets the user undo a deletion or dismissal for six seconds before it is carried out, with a notice on screen.
│   │   │   └── tabWorkingDirectory.ts            Records which folder each tab is working in, as claimed by the surface the tab shows.
│   │   ├── css-escape.d.ts                       Declares the `css.escape` package, which ships no types.
│   │   ├── eslint.config.mjs                     Lint rules of the web frontend, including which folders may import from which.
│   │   ├── features/                             The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more.
│   │   │   ├── ambient/                          The desktop UI's animated background: a night ocean behind every view, or if off in the dark theme a plain grain.
│   │   │   │   └── AmbientBackdrop.tsx           Draws the animated night ocean behind the desktop UI, or in the dark theme a plain grain where it is not animated.
│   │   │   ├── chat/                             The chat with a language model: conversation view, chat tools, what the model reads of attachments, saved chats.
│   │   │   │   ├── ChatContainer.tsx             The chat view: the conversation's question and answer pairs, the floating composer and attachment previews.
│   │   │   │   ├── ChatPair.tsx                  Draws one question and answer of a chat, open as a full card or collapsed as a short preview.
│   │   │   │   ├── ChatPicker.tsx                The Alt+C picker: finds saved chats by title or content, with a preview, and opens them in the active tab.
│   │   │   │   ├── ChatPreview.tsx               Shows the last turns of a saved chat read-only, as the preview inside the chat picker.
│   │   │   │   ├── ContextUsage.tsx              Shows in the top bar how much of the model's context window the chat's last turn used.
│   │   │   │   ├── ToolsMenu.tsx                 The message box's menu that switches the tab's chat tools on and off; it stays open while toggling.
│   │   │   │   ├── attachToComposer.ts           Attaches an existing file to the chat composer as a live reference to its source.
│   │   │   │   ├── attachments.ts                The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads.
│   │   │   │   ├── chatStore.ts                  Holds one tab's chat messages and usage, and streams the model's reply into them.
│   │   │   │   ├── messages/                     Draws the messages of a chat: questions, answers with their reasoning, and code results.
│   │   │   │   │   ├── ChatMessage.tsx           Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.
│   │   │   │   │   └── SandboxOutputElement.tsx  Shows one result of code the chat's tools ran: an interactive figure, image, text or a download link.
│   │   │   │   ├── tokenPacer.ts                 Smooths streamed reply text, so it appears at a steady pace instead of in bursts.
│   │   │   │   ├── toolRenderers.tsx             Draws a chat's tool call: its row and, below it, the result such as a plot, diagram, sources or files.
│   │   │   │   ├── toolRun.tsx                   Converts a chat's tool call into the form agent sessions use, so both share one tool row.
│   │   │   │   ├── tools.ts                      Defines how chat tools look and start: their labels, icons and whether they are on by default.
│   │   │   │   ├── useChatConfig.ts              Gives every tab the available models and system prompts, and saves changes to the model setup.
│   │   │   │   ├── useChatPersistence.ts         Saves a tab's chat to its history file: save-as, quick save and the save after each turn.
│   │   │   │   ├── useChatPicker.ts              Loads the chat picker's data: the login's listed chats and search hits in their content.
│   │   │   │   ├── useChatSkills.ts              The plain chat's own skills as the composer's `$<name>` suggestions, not the skill library of agent sessions.
│   │   │   │   ├── useChatTurns.ts               Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments.
│   │   │   │   ├── useEnabledTools.ts            Keeps which tools the model may call in each tab's chat, starting new chats with the user's last choice.
│   │   │   │   ├── useFilePicker.ts              Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one.
│   │   │   │   ├── useProjectDocuments.ts        Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message.
│   │   │   │   └── useSeedModel.ts               The model a tab's chat starts with: the user's last used one, none when the catalog does not serve it. Never fall back…
│   │   │   ├── conversation/                     What chats and agent threads share: scrolling turns, tool calls, the message box and attachment views.
│   │   │   │   ├── ComposerDock.tsx              Floats the message box over its conversation: at the bottom, or lifted under a greeting while it is empty.
│   │   │   │   ├── ConversationColumn.tsx        The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads.
│   │   │   │   ├── ConversationTurnCard.tsx      The card of one conversation turn, open or collapsed to a header with a preview.
│   │   │   │   ├── MessageAttachments.tsx        Draws the attachments of a message as small image tiles and file chips, each opening a preview.
│   │   │   │   ├── TurnQuestion.tsx              The question and answer parts of a conversation turn, with their edit, copy and branch actions.
│   │   │   │   ├── TurnRail.tsx                  Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click.
│   │   │   │   ├── WideModeToggle.tsx            The top bar button that switches a conversation between its set column width and the full pane width.
│   │   │   │   ├── answerPassage.ts              The selected passage of an answer in a conversation.
│   │   │   │   ├── attachments.ts                Re-reads an attachment that references a source (`vaultPath`) and saves edits of an attachment's text.
│   │   │   │   ├── composer/                     ?
│   │   │   │   │   ├── AttachmentChip.tsx        The attachment chips above the message box: the draft's own and those of earlier messages, which can be taken out of…
│   │   │   │   │   ├── ChatInput.tsx             The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers.
│   │   │   │   │   ├── CompletionMenu.tsx        The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling.
│   │   │   │   │   ├── ComposerControls.tsx      The composer's "+" menu, and the panel look its action menus share.
│   │   │   │   │   ├── DrawingAttach.tsx         The composer's drawing dialog: a confirmed drawing becomes an attachment, or markdown read from it by the OCR panel.
│   │   │   │   │   ├── DrawingCanvas.tsx         The composer's drawing pad: pen and eraser strokes, confirmed as an uploaded image. A failed confirm says why and keeps…
│   │   │   │   │   ├── LazyDrawingCanvas.ts      The message box's drawing canvas, loaded on demand to keep it out of the start page's bundle.
│   │   │   │   │   ├── TextChip.tsx              One staged text of the message box as a chip: hovering its label peeks at the text, a click edits it.
│   │   │   │   │   ├── composerChips.ts          Composer chips: labeled text staged above a conversation's draft and appended to its next message, e.g. a file…
│   │   │   │   │   ├── draftStore.ts             Stores for what a composer holds unsent, one value per conversation, kept in `localStorage` and shared by every browser…
│   │   │   │   │   ├── useComposerDraft.ts       What a conversation's composer holds unsent, by draft key: its text, and what moves or goes together with it (chips,…
│   │   │   │   │   └── useDraftAttachments.ts    Keeps the files a composer sends along: uploads, references and previews, stored with the conversation's draft.
│   │   │   │   ├── preview/                      ?
│   │   │   │   │   ├── AttachmentHoverCard.tsx   The peek card shown when hovering an attachment: a small scrollable preview above it.
│   │   │   │   │   ├── AttachmentPreview.tsx     Opens the full preview of an attachment: images in a floating window, PDFs and text in the tab's file panel.
│   │   │   │   │   ├── AttachmentView.tsx        The ways an attachment can be drawn: its icon, its text as formatted markdown, or the image, video or PDF itself.
│   │   │   │   │   └── NeovimAttachment.tsx      A text attachment edited in Neovim, stored through the preview's `onContentChange`.
│   │   │   │   ├── tools/                        Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays.
│   │   │   │   │   ├── CodemodeTool.tsx          Shows a codemode call, a script an agent runs, with its script as highlighted JavaScript.
│   │   │   │   │   ├── DiffView.tsx              Draws what an opened tool call shows: a file change, a file's text, a shell command or terminal output.
│   │   │   │   │   ├── ProcessDetails.tsx        The folded "Process details" line that hides an agent turn's reasoning and non-read tool calls behind their counts.
│   │   │   │   │   ├── RowFigures.tsx            Shows the result size and run time at the end of a tool call's row.
│   │   │   │   │   ├── ToolCallRow.tsx           The default row for one tool call in a conversation: status and preview, expandable to its input and output.
│   │   │   │   │   ├── ToolRowFrame.tsx          The shared collapsible frame of a tool call's row, and the one place that reads a run's result text.
│   │   │   │   │   ├── format.ts                 Turns a tool call's name, arguments and run time into the category, preview, command and duration texts its row shows.
│   │   │   │   │   ├── patch.ts                  Parses diff text from tool results into paired left and right lines for the side-by-side diff view.
│   │   │   │   │   ├── renderers.ts              The registry through which a feature gives a tool its own display in chat and agent transcripts.
│   │   │   │   │   ├── terminalText.ts           A tool's output as coloured lines: by its ANSI colours when it has any, else by meaning (errors, passes, paths, diffs).
│   │   │   │   │   ├── tools.css                 Styles for tool call rows, their expanded details and diffs, and the folded "Process details" line.
│   │   │   │   │   └── types.ts                  Defines the shape of a tool call and its result that tool rows in the chat and agent transcripts read.
│   │   │   │   ├── useAttachmentLabel.ts         The name an attachment is shown under, on chips, message tiles and previews.
│   │   │   │   ├── useConversationRecording.ts   Reports the conversation in front to the performance records, including how long a sent message and its answer take.
│   │   │   │   └── useTextHighlights.ts          Highlights search hits in a conversation's rendered text and scrolls to the one being shown.
│   │   │   ├── editor/                           Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals.
│   │   │   │   ├── AssistedConsoleEditor.tsx     Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines.
│   │   │   │   ├── ConsoleEditor.tsx             Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers.
│   │   │   │   ├── DockedViews.tsx               The snap views docked in the enclosing tab, each a tab of its side panel.
│   │   │   │   ├── DocumentEditor.tsx            Picks the right viewer or editor for a document by its path: image, architecture source, canvas or text.
│   │   │   │   ├── DocumentPicker.tsx            Search window to attach a document, listing the current project's documents or those of all projects.
│   │   │   │   ├── EditorShell.tsx               Frame of a document editor: an overlay that fills the pane, with a paper or transparent background.
│   │   │   │   ├── EditorSidebar.tsx             AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection.
│   │   │   │   ├── EditorViewSwitch.tsx          The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts.
│   │   │   │   ├── FilePanel.tsx                 The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.
│   │   │   │   ├── FileViewer.tsx                File finder window: fuzzy search, folder browsing and a preview of the highlighted file.
│   │   │   │   ├── InsertVisual.tsx              The picker of saved plots and diagrams to insert into the edited text: those of its project and the global ones,…
│   │   │   │   ├── LazyDocumentEditor.ts         Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.
│   │   │   │   ├── LazyOCRPanel.ts               Loads the OCR panel on demand, since it opens only after an OCR drawing.
│   │   │   │   ├── NeovimEditor.tsx              Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view.
│   │   │   │   ├── OCRPanel.tsx                  Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat.
│   │   │   │   ├── RawFileView.tsx               Read-only view of an image or PDF file on disk that refreshes when the file changes.
│   │   │   │   ├── RootFileView.tsx              Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file.
│   │   │   │   ├── ShellTerminal.tsx             Floating terminal windows, one per tab, running a login shell on the backend host.
│   │   │   │   ├── TextDocumentEditor.tsx        Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor.
│   │   │   │   ├── architecture/                 The architecture editor: draw, connect and edit a project's software architecture as a diagram or as text.
│   │   │   │   │   ├── ArchitectureDetails.tsx   What the details panel of the architecture diagram says about the selected element or connection. Connections the open…
│   │   │   │   │   ├── ArchitectureDiagramSurface.tsx  The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections.
│   │   │   │   │   ├── ArchitectureEdge.css      The bend handle of a selected connection, whose reach keeps its size on the screen at every zoom. `--line-zoom` comes…
│   │   │   │   │   ├── ArchitectureEdge.tsx      Draws one connection of the architecture diagram and lets the user bend and label it.
│   │   │   │   │   ├── ArchitectureMenu.tsx      The architecture editor's own controls: its popover menu, the row its menus are made of, and its text button.
│   │   │   │   │   ├── ArchitectureNodeCard.css  The text and the controls of an architecture card, whose sizes come as variables from ArchitectureNodeCard.tsx. The…
│   │   │   │   │   ├── ArchitectureNodeCard.tsx  One element card of the architecture diagram: title, kind and description, edited in place, resized and connected.
│   │   │   │   │   ├── ArchitectureTree.tsx      The architecture window's file tree: lists systems, modules and saved views, creates and deletes them.
│   │   │   │   │   ├── ArchitectureViewPicker.tsx  The "Add to view" menu: picks model elements to show in a saved architecture view.
│   │   │   │   │   ├── ArchitectureWindow.tsx    The architecture editor window: file tree beside the diagram or source text of one LikeC4 file.
│   │   │   │   │   ├── LazyArchitectureWindow.ts  Loads the architecture window on demand, so its heavy diagram libraries stay out of other bundles.
│   │   │   │   │   ├── RemoveReferenceDialog.tsx  Dialog asking whether elements just removed from a saved view should be deleted from the model too.
│   │   │   │   │   ├── architectureFlow.ts       Turns the architecture graph into the node and edge form the React Flow library draws, and holds the editor's grid.
│   │   │   │   │   ├── diagramGraph.ts           Defines the graph the architecture editor edits and translates it to and from the LikeC4 model.
│   │   │   │   │   ├── graphEdits.ts             Pure functions for the architecture diagram's edits: patch, duplicate, find a node's place or parent, end a drag.
│   │   │   │   │   ├── useArchitectureView.ts    Loads a project's architecture for one window and saves its edits to the server, one at a time in order.
│   │   │   │   │   ├── useCardFit.ts             Grows an architecture card to the text its user types and sets how small it can be resized.
│   │   │   │   │   ├── useCardText.ts            Text editing inside an architecture card: title and bullet drafts, caret moves and the text to save on leaving.
│   │   │   │   │   ├── useEdgeGeometry.ts        Gives the architecture diagram's connections their routes and edits, including a bend while it is dragged.
│   │   │   │   │   ├── useNodeClipboard.ts       Keyboard copy, paste and duplicate for the selected cards of the architecture diagram.
│   │   │   │   │   ├── useRemoveFromViewOffer.ts  Removes elements from a saved architecture view, then offers to delete them from the model as well.
│   │   │   │   │   └── useSurfaceDrawing.ts      Pen drawing and lasso selection on the architecture diagram: a closed loop becomes a box or a selection.
│   │   │   │   ├── canvas/                       The infinite drawing canvas: handwriting, text notes, pages, images and live document windows, edited together live.
│   │   │   │   │   ├── CanvasDocumentEditor.tsx  Full-screen editor for a canvas stored in the database, synced live with other clients.
│   │   │   │   │   ├── CanvasEditor.tsx          The infinite pan and zoom canvas itself: assembles ink, frames, attachment windows, text notes and toolbar.
│   │   │   │   │   ├── CanvasResizeHandle.tsx    The corner grip that resizes text notes and attachment windows on the canvas.
│   │   │   │   │   ├── CanvasTextNote.tsx        A text note on the canvas: rendered Markdown that turns into its source text while edited.
│   │   │   │   │   ├── CanvasToolbar.tsx         The desktop canvas toolbar: add menu, ink tools, lasso and screenshot selection, undo, redo and zoom.
│   │   │   │   │   ├── CompanionCanvas.tsx       A stored canvas in a window or side panel beside the tab's surface.
│   │   │   │   │   ├── FileCanvasEditor.tsx      Full-screen editor for a canvas kept as a file in a file root, autosaving back to that file.
│   │   │   │   │   ├── LazyCanvas.ts             Loads the canvas editors on demand, so pages that only might show a canvas stay small.
│   │   │   │   │   ├── SharedCanvas.tsx          The canvas a visitor sees and edits after opening a share link.
│   │   │   │   │   ├── attachments/              Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases.
│   │   │   │   │   │   ├── CanvasAddMenu.tsx     The canvas's plus menu: places pages, project files, architecture diagrams and other canvases on it.
│   │   │   │   │   │   ├── CanvasAttachmentWindow.tsx  A live window on the canvas showing a PDF, document, architecture diagram or nested canvas.
│   │   │   │   │   │   ├── CanvasDocumentAttachment.tsx  Shows a Markdown note or a Plotly plot read-only inside a canvas window.
│   │   │   │   │   │   ├── CanvasFrameView.tsx   Draws a page or an image lying on the canvas, with its move, resize and delete controls.
│   │   │   │   │   │   ├── canvasTransfer.ts     Lets selected ink be dragged from one canvas into another, such as into or out of a nested canvas window.
│   │   │   │   │   │   ├── useCanvasAttachments.ts  Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal, their files.
│   │   │   │   │   │   ├── useCanvasInsert.ts    Puts new content on a canvas: pages, images, attachment windows and images pasted from the clipboard.
│   │   │   │   │   │   └── useCanvasScreenshot.ts  Captures a dragged rectangle of the canvas as a PNG, for the clipboard and the canvas's chat.
│   │   │   │   │   ├── camera/                   Pan and zoom of the drawing canvas, with the dotted background grid that moves along.
│   │   │   │   │   │   ├── CanvasDotGrid.tsx     The dotted background grid that moves and scales with the canvas.
│   │   │   │   │   │   ├── liveCamera.ts         The camera as shown in this frame, outside React state, so that only its subscribers render while it moves.
│   │   │   │   │   │   └── useCanvasCamera.ts    Pan and zoom of one desktop canvas by wheel, pointer drag and touch, and conversion from screen to canvas points.
│   │   │   │   │   ├── canvas.css                The infinite canvas: its paper-like surface, with grain and a soft light, and its windows' title bars.
│   │   │   │   │   ├── canvasFailures.tsx        Failed user actions on the canvas: the one failure shown, the place it belongs to, and the line that shows it.
│   │   │   │   │   ├── exportCanvasPdf.ts        Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI.
│   │   │   │   │   ├── ink/                      Handwriting on the canvas: pen settings and controls, pointer input turned into strokes, and drawing the finished ones.
│   │   │   │   │   │   ├── CanvasStrokeLayer.tsx  Draws all finished pen and highlighter strokes of the canvas.
│   │   │   │   │   │   ├── InkTools.tsx          Pen and highlighter settings and their toolbar controls, for the canvas and the PDF viewer.
│   │   │   │   │   │   ├── canvasInk.ts          Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.
│   │   │   │   │   │   └── useInkSurface.ts      Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box.
│   │   │   │   │   ├── oldScratch.ts             Moves the one unsaved canvas older builds kept in `localStorage` into a stored canvas.
│   │   │   │   │   ├── selection/                Selecting, moving and resizing things on the canvas: lasso for ink, drags for frames, windows and text notes.
│   │   │   │   │   │   ├── CanvasSelectionOverlay.tsx  Draws the canvas's selection visuals: lasso outline, copy and delete buttons, and the capture rectangle.
│   │   │   │   │   │   ├── canvasSelection.ts    Geometry of the ink selection: which strokes a lasso catches and how they move and scale.
│   │   │   │   │   │   ├── useCanvasDrag.ts      Moves and resizes frames, windows and text notes on the canvas by dragging, one undo step per drag.
│   │   │   │   │   │   ├── useCanvasSelection.ts  Selects ink strokes with a lasso and moves, scales, copies, deletes or hands them to another canvas.
│   │   │   │   │   │   └── useRubberBand.ts      Switches the canvas between drawing, lasso selection and screenshot, and tracks the shape being dragged.
│   │   │   │   │   ├── useCanvasHistory.ts       Undo and redo for one canvas, built so that undoing spares the edits other people make during or after the step.
│   │   │   │   │   ├── useCanvasPointer.ts       Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools.
│   │   │   │   │   ├── useCanvasTextNotes.ts     Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer.
│   │   │   │   │   └── useCollaborativeCanvas.ts  Keeps one canvas in sync with the server, so several clients can edit it at the same time.
│   │   │   │   ├── clipboardPaste.ts             Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files near them.
│   │   │   │   ├── diff/                         Code review views: show changed files as a diff, take comments on lines and send them as one review.
│   │   │   │   │   ├── BranchDiff.tsx            Diff view of a branch (factory task or thread workspace) with line comments, without file editing
│   │   │   │   │   ├── DiffSurface.tsx           The diff view: the changed files as a tree, in the app's sidebar where there is one, beside one section of diff and…
│   │   │   │   │   ├── DiffViewer.tsx            Folder diff view of a git checkout: live changes, line notes, sending the review, editing a file in Neovim
│   │   │   │   │   ├── FileSection.tsx           Renders one file of a diff, unified or side by side, with its review notes under their lines
│   │   │   │   │   ├── LazyDiffViewer.ts         Loads the code review views (folder diff, branch diff) on demand, in the browser only
│   │   │   │   │   ├── ReviewAnnotations.tsx     Shows review notes and the note editor below a diff line, with edit and delete
│   │   │   │   │   ├── branchPatch.ts            Parses a branch's diff from the backend into files for the diff view
│   │   │   │   │   ├── diffSelection.ts          Turns the browser's text selection in a diff into the anchor of a review note
│   │   │   │   │   ├── diffTree.tsx              The changed-files tree of the diff views, with git status, line counts, note counts, a path filter and totals
│   │   │   │   │   ├── review.ts                 Review notes on diff lines: anchoring, finding the line again after changes, storage and review text
│   │   │   │   │   ├── useBranchDiff.ts          Loads a branch's diff for a view and runs the review comments on it.
│   │   │   │   │   ├── useDiffLayout.ts          Decides whether a diff is shown unified or side by side, from the user's setting and the pane width
│   │   │   │   │   ├── useDiffNeovim.ts          Opens a changed file in Neovim against its committed version, saves it and follows changes on disk
│   │   │   │   │   ├── useDiffScroll.ts          Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes
│   │   │   │   │   ├── useReviewSession.ts       Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard
│   │   │   │   │   └── useRootDiff.ts            Keeps the changed files and patches of a git checkout up to date for the folder diff, without polling while idle
│   │   │   │   ├── neovimDisplay.ts              The xterm terminal that shows a Neovim session: draws its output, resizes without flicker, follows the app's theme and…
│   │   │   │   ├── neovimProtocol.ts             Defines the JSON messages between the browser and a Neovim session on the backend.
│   │   │   │   ├── neovimSession.ts              One live Neovim session in the browser: its socket to the backend and the commands waiting for it.
│   │   │   │   ├── openDocuments.ts              Saves the unsaved text of open document editors. Call `saveOpenDocument` before taking a document out of its tab or…
│   │   │   │   ├── pdf/                          Working with PDFs: drawing and highlighting on the pages, and an AI assistant that answers questions about them.
│   │   │   │   │   ├── AnnotatedPdfViewer.tsx    PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download
│   │   │   │   │   ├── LazyAnnotatedPdfViewer.ts  Loads the annotatable PDF viewer on demand, in the browser only
│   │   │   │   │   ├── LazyPdfAssistant.ts       Loads the PDF assistant on demand, in the browser only
│   │   │   │   │   ├── PdfAssistant.tsx          Adds an AI assistant to a PDF: a side chat, questions about selected text, and the extracted text view
│   │   │   │   │   ├── annotatedPdfExport.ts     Draws the annotations of a PDF into its pages as vector shapes, for the annotated download
│   │   │   │   │   ├── pdfInk.css                Annotation ink over PDF pages. z-index 1 keeps a stroke that spills into the margin or the next page above that page.
│   │   │   │   │   └── pdfInk.ts                 Coordinates of PDF annotations: which page a stroke belongs to and where on that page
│   │   │   │   ├── snapViews.tsx                 The editor's views that float and snap: drawings, C4 diagrams, documents and files on disk. The start page's bundle…
│   │   │   │   ├── terminalSlot.ts               Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell.
│   │   │   │   ├── terminalTheme.ts              Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals.
│   │   │   │   ├── useEditorView.ts              Decides whether a text document opens as source or rendered, and follows file links in a rendered preview.
│   │   │   │   ├── useOcrStream.ts               Streams the LaTeX a model reads from an image into editable text.
│   │   │   │   ├── usePreviewEdits.ts            Stores edits made in the rendered Markdown preview beside Neovim, and says what the preview shows meanwhile.
│   │   │   │   └── useWorkbenchEditor.ts         Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file.
│   │   │   ├── factory/                          Desktop screens of the agent factory: follow, review and steer a repository's background coding tasks and plans.
│   │   │   │   ├── AgentPage.tsx                 The page of one factory agent: its overview, and on request the transcript of one of its sessions
│   │   │   │   ├── AgentPanel.tsx                Side panel of a factory task: what its coding agent did, and a box to send that agent a message
│   │   │   │   ├── ChangelogView.tsx             Shows a repository's changelog: what each factory merge into its default branch changed, newest first.
│   │   │   │   ├── FactoryBoard.tsx              Board of a repository's factory tasks and waves in the columns Working, Merging and Finished
│   │   │   │   ├── FactorySettingsDialog.tsx     Dialog that shows a repository's factory settings read-only and edits the user's list of factory models
│   │   │   │   ├── FactorySurface.tsx            The factory tab of a repository: shows its task board, or one task's screen when the tab names a task
│   │   │   │   ├── LazyFactory.ts                Loads the factory tab, the changelog and the agent window only when first shown, outside the start page's bundle
│   │   │   │   ├── NewTaskDialog.tsx             Dialog that starts a single factory task from a title, a request, images and an optional model
│   │   │   │   ├── PreviewPane.tsx               Pane that starts, stops and shows a running preview of the app as a factory task changed it
│   │   │   │   ├── ReviewStep.tsx                One code review as a timeline row with its findings, plus the row styles the factory timelines share
│   │   │   │   ├── TaskHandoff.tsx               Pane with a coder's closing message on its task and the list of files it changed
│   │   │   │   ├── TaskSession.tsx               Read-only view of a factory agent's session, drawn like a normal chat thread, or a message why it shows none
│   │   │   │   ├── TaskTimeline.tsx              Compact history of a factory task by round: messages, checks, reviews, merge and total cost
│   │   │   │   ├── TaskView.tsx                  Desktop screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside
│   │   │   │   ├── WaveOutcome.tsx               What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range
│   │   │   │   ├── WaveTree.tsx                  Nested containers of a board column: tracks and milestones around waves, waves around their done tasks
│   │   │   │   ├── factoryDetail.ts              Writes the markdown overviews that the agent windows show for orchestrators, reviewers, scouts and plans
│   │   │   │   ├── items.ts                      Defines how a workspace tab names a factory board or one of its tasks, and reads that name back
│   │   │   │   ├── panel/                        ?
│   │   │   │   │   ├── AgentLine.tsx             One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent on click
│   │   │   │   │   ├── BrainstormCards.tsx       Draws the Plans view's idea and plan cards and the editable record pieces that brainstorm documents reuse.
│   │   │   │   │   ├── BrainstormDocument.tsx    Full page for one brainstorm idea or plan, with its texts, questions, specifications and work
│   │   │   │   │   ├── DecideInbox.tsx           Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan.
│   │   │   │   │   ├── DecidedForYou.tsx         List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction.
│   │   │   │   │   ├── FactoryDocs.tsx           The agent docs page: what an agent of the chosen role loads of the repository's map, as a directory tree with token…
│   │   │   │   │   ├── FactoryGraphPage.tsx      The graph of a repository's plans with the links between them, opened from the factory overview's head.
│   │   │   │   │   ├── FactoryItemPage.tsx       The page of one entry of the factory overview, a plan, idea, wave or task: its document and state, or its plan's tree…
│   │   │   │   │   ├── FactoryRelease.tsx        Shows that the running factory is behind its master branch, with a button to promote it
│   │   │   │   │   ├── FactorySidebar.tsx        The factory overview of a session: plans as a list or graph, what to decide and what was decided
│   │   │   │   │   ├── InsightBlockers.tsx       Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log
│   │   │   │   │   ├── InsightCharts.tsx         Small charts of the factory's analytics page: bars, box plots, stacked bars and a trend
│   │   │   │   │   ├── InsightContext.tsx        Analytics views of what fills each agent role's context and what orchestrating the work costs
│   │   │   │   │   ├── InsightHandOvers.tsx      The analytics page's hand-overs (contract hand-over-figures): per role, how the turns that hand over a result went.
│   │   │   │   │   ├── InsightRuntime.tsx        Analytics views of where the factory's running time went and how many agents worked in parallel
│   │   │   │   │   ├── InsightSpecifications.tsx  Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took
│   │   │   │   │   ├── InsightStandstills.tsx    The analytics page's standstills: how long waves stood still while nobody was asked, per week, then per plan and cause.…
│   │   │   │   │   ├── InsightSummary.tsx        The top of the factory's analytics page: what got better or worse in the recent waves
│   │   │   │   │   ├── InsightSwimlanes.tsx      Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role
│   │   │   │   │   ├── PlanTree.tsx              Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline
│   │   │   │   │   ├── UnloadedPlan.tsx          Loads an ended plan once a view opens it, and shows the loading state or the failure in its place
│   │   │   │   │   ├── WaveAnalytics.tsx         The factory's analytics page: where money and time went, for all waves or a single one
│   │   │   │   │   ├── agentWindow.ts            The context through which any view below the app shell opens a factory agent's page
│   │   │   │   │   ├── brainstormDocument.ts     Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists
│   │   │   │   │   ├── brainstormOverview.ts     The model of the factory overview: every idea and plan of a brainstorm as a card in one section
│   │   │   │   │   ├── cardRuns.ts               Runs the owner's changes of a brainstorm card and keeps a failed one's message with the card until dismissed or a later…
│   │   │   │   │   ├── decideInbox.ts            Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar
│   │   │   │   │   ├── decisionsByNodeId.ts      The owner's open decisions by the node of the plan graph they belong to.
│   │   │   │   │   ├── fastLaneCards.ts          Turns factory tasks started outside a plan into cards of the Plans tab's Building and Landed sections
│   │   │   │   │   ├── mapAgentView.ts           Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts
│   │   │   │   │   ├── planGraph/                ?
│   │   │   │   │   │   ├── LazyPlanGraph.ts      Loads the factory panel's plan graph only when it is first shown, and only in the browser.
│   │   │   │   │   │   ├── PlanGraph.tsx         The plan graph of the factory panel: the drawing of plans, waves and tasks with a details panel for the selected card.
│   │   │   │   │   │   ├── PlanGraphCard.tsx     Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures.
│   │   │   │   │   │   ├── PlanGraphDetails.tsx  Everything the plan graph knows of one node, for the page of its card. It offers the node's open decisions, links to…
│   │   │   │   │   │   ├── PlanGraphSurface.tsx  The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on
│   │   │   │   │   │   ├── StateDot.tsx          The state dot in the plan graph's tones: each has a shape or sign besides its colour.
│   │   │   │   │   │   ├── planGraphCrossings.ts  Cuts plan graph connections at the borders of open cards, as routing joins only cards of one frame, and joins the…
│   │   │   │   │   │   ├── planGraphLayout.ts    Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents.
│   │   │   │   │   │   └── planGraphModel.ts     Turns the factory's work graph into the plan graph's cards, connections, facts and words
│   │   │   │   │   ├── planTree.ts               Builds the tree of a plan card from the brainstorm graph: branches, tasks, agents and their figures
│   │   │   │   │   ├── setup/                    ?
│   │   │   │   │   │   ├── FactorySetupDialog.tsx  A repository's `factory.yaml` setup form in a window over the page.
│   │   │   │   │   │   ├── FactorySetupForm.tsx  The form of a repository's `factory.yaml`: the main keys first, the others in collapsed groups; a field's error opens…
│   │   │   │   │   │   ├── commandLines.ts       Turns the commands of `factory.yaml` (argv lists) into lines of text and back. Only quotes and backslashes work as in a…
│   │   │   │   │   │   ├── setupValues.ts        What a field of the setup form shows for the file's value, and what it sends when changed.
│   │   │   │   │   │   └── useSetupQuestion.ts   The setup form as a question before a session starts: `ask` waits until the user saved the form, put it off or closed…
│   │   │   │   │   ├── sortedByValue.ts          Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables.
│   │   │   │   │   ├── useBrainstorm.ts          Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions.
│   │   │   │   │   ├── useFastLaneTasks.ts       Gives the Plans tab a repository's fast-lane factory tasks and the time they were read.
│   │   │   │   │   ├── usePlanPages.ts           What the pages of the factory (./FactoryItemPage, ./FactoryGraphPage) read of a repository's brainstorm: its cards, the…
│   │   │   │   │   ├── useSessionWaves.ts        Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm
│   │   │   │   │   └── waveAnalytics.ts          Defines the columns, cell texts and sorting of the table showing what each agent of a factory wave used and cost.
│   │   │   │   ├── requestImages.tsx             Attaching images to a factory request or message: picking, pasting, listing and sending them
│   │   │   │   ├── snapAgentView.tsx             A factory agent (coder, orchestrator, reviewer, architect, scout, ...) as a page beside the tab in front.
│   │   │   │   ├── states.ts                     Decides which state a factory task shows, its colour and its column on the board
│   │   │   │   ├── taskBrief.ts                  Writes a factory task up as readable text: its request, final message and what was said to and by its coder
│   │   │   │   ├── taskReview.ts                 Holds a factory task's diff and the user's review comments on it, and sends them to its coder as one message
│   │   │   │   ├── usage.ts                      Writes the token and spend lines of factory tasks and waves
│   │   │   │   ├── useFactoryRepos.ts            Finds the factory's registered repository for a folder, registering the folder first when needed
│   │   │   │   ├── useFactoryTasks.ts            Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way
│   │   │   │   ├── useTaskSession.ts             Loads a factory agent's session as a read-only transcript and keeps it current while the agent works
│   │   │   │   ├── useTaskTimeline.ts            Loads a factory task's history piece by piece as it grows, and groups it into rounds
│   │   │   │   └── waveTree.ts                   Decides which board column a factory wave belongs to and nests waves by track and milestone
│   │   │   ├── latex/                            The desktop LaTeX workbench: edit a LaTeX project beside its live-built PDF, add slides and present the deck.
│   │   │   │   ├── AddSlide.tsx                  Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview.
│   │   │   │   ├── DownloadPdfButton.tsx         Button in the LaTeX workbench that saves the built PDF under the document's own name.
│   │   │   │   ├── LatexBuildStatus.tsx          Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click.
│   │   │   │   ├── LatexComments.tsx             Comments and questions on the built PDF of a LaTeX project: they go to the project's chat, named by their source lines.
│   │   │   │   ├── LatexPdfPane.tsx              PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place.
│   │   │   │   ├── LatexRootPicker.tsx           List shown in place of the PDF when a LaTeX file has candidates but no known root document, to choose which file builds.
│   │   │   │   ├── LatexWorkbench.tsx            The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project.
│   │   │   │   ├── LazyLatexWorkbench.ts         Loads the LaTeX workbench on demand so its code stays out of the start page's bundle.
│   │   │   │   ├── present/                      Presents a built LaTeX slide deck: full-screen audience window and presenter view with notes and timer.
│   │   │   │   │   ├── PresentButton.tsx         Button that starts presenting a built PDF by opening the presenter window.
│   │   │   │   │   ├── PresentationWindow.tsx    One window of a PDF presentation, either the audience's full-screen slide or the presenter's view, with its keyboard.
│   │   │   │   │   ├── PresenterView.tsx         The speaker's screen during a presentation: current and next slide, speaker notes, slide count and elapsed time.
│   │   │   │   │   ├── SlideView.tsx             Draws one presentation slide fitted to its box, with live web applets and videos running over it.
│   │   │   │   │   ├── presentParams.ts          Defines the address of a presentation window: which PDF, which role and which sync channel it carries.
│   │   │   │   │   ├── slideEmbeds.ts            Finds the live web applets and videos a presentation PDF links to, and where on each slide they sit.
│   │   │   │   │   ├── slideNotes.ts             Extracts a slide's speaker notes from the PDF page.
│   │   │   │   │   ├── useAudienceWindow.ts      Opens the audience's window from the presenter's and tracks whether it is open, closed or blocked.
│   │   │   │   │   └── useSlidePosition.ts       Keeps every window of a presentation on the same slide.
│   │   │   │   ├── useLatexTemplates.ts          Finds out whether a LaTeX document is a presentation, and which theme and ready-made slides it offers.
│   │   │   │   ├── useSynctex.ts                 Lookups between LaTeX source lines and spots in the built PDF, both ways, plus where to insert the next slide.
│   │   │   │   └── useTexProject.ts              Reads which LaTeX project a file belongs to: its folder, its root document, or the files that could be the root.
│   │   │   ├── memory/                           The Memory window: where the user reads and corrects what the assistant remembers about them, sorted by topic.
│   │   │   │   ├── EditableText.tsx              Text in the Memory window that becomes an input on click and saves in place.
│   │   │   │   ├── MemoryLibrary.tsx             A memory-store plugin as a library: an overview of its topics, and one topic as a page to edit. A source that takes no…
│   │   │   │   ├── memoryUtils.ts                Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting.
│   │   │   │   ├── snapMemoryView.tsx            Makes a memory-store plugin, whose content reads as topics with facts, a tool of the left sidebar, and the user's…
│   │   │   │   └── useMemoryLibrary.ts           State of the Memory window: reads topics and facts and writes the user's hand edits back in order.
│   │   │   ├── mobile/                           The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch.
│   │   │   │   ├── MobileClient.tsx              Sets up the data layer and performance recording of the phone UI
│   │   │   │   ├── MobileComposer.tsx            The phone's message field with attachments, dictation, Send and Stop, shared by every phone screen that sends messages.
│   │   │   │   ├── MobileScreen.tsx              The frame of the phone's screens: header with back link and title, scrolling body and bottom navigation
│   │   │   │   ├── ModelSheet.tsx                The phone's model picker: a button showing the current model that opens a searchable sheet of models.
│   │   │   │   ├── PhoneOffer.tsx                Banner on the desktop start page that offers the phone layout on phone-sized touch screens.
│   │   │   │   ├── canvas/                       Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom.
│   │   │   │   │   ├── CanvasList.tsx            The phone's list of canvases, the global ones first and then each project's.
│   │   │   │   │   ├── CanvasViewer.tsx          Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two.
│   │   │   │   │   ├── canvasGeometry.ts         Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen.
│   │   │   │   │   └── useCanvasDocument.ts      Loads a canvas for the phone's viewer and applies other devices' edits to it live.
│   │   │   │   ├── chat/                         Saved chats on the phone: begin one, read the conversation, continue it with text and files, and choose the model.
│   │   │   │   │   ├── ChatConversation.tsx      A saved chat on the phone: its messages, the message field and the choice of model.
│   │   │   │   │   ├── ChatModelPicker.tsx       Lets the phone user choose which model answers a chat, grouped by provider.
│   │   │   │   │   ├── newChat.ts                Starts a new chat on the phone: saves it empty and leaves its first message for the chat screen to send
│   │   │   │   │   └── useChatSession.ts         Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.
│   │   │   │   ├── composerFiles.ts              Prepares the files of the phone's message box, shrinking large photos before they are sent to an agent.
│   │   │   │   ├── drafts.ts                     Keeps the unsent message of each phone conversation, with its files, model and the one being sent
│   │   │   │   ├── factory/                      ?
│   │   │   │   │   ├── FactoryHome.tsx           The phone's factory page (`/m/factory`) of one repository: what waits for the user or the supervisor, what works, the…
│   │   │   │   │   ├── FactoryRows.tsx           The rows of the phone's factory: a wave with its progress and a task, each leading to its own screen.
│   │   │   │   │   ├── TaskScreen.tsx            One factory task on the phone (`/m/task`): its session, brief, handoff and changes, with the actions the factory…
│   │   │   │   │   └── WaveScreen.tsx            One factory wave on the phone (`/m/wave`): its goal, tasks, reviews and their findings, with the actions the factory…
│   │   │   │   ├── files/                        Files on the phone: browse mounted folders and projects, read a file full screen, and edit text files.
│   │   │   │   │   ├── ArchitectureFileView.tsx  Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button.
│   │   │   │   │   ├── DiskFileScreen.tsx        The phone page for one file of a mounted folder: shows it, edits text files and starts an agent session beside it.
│   │   │   │   │   ├── FileBrowser.tsx           The phone's files screens: mounted folders and projects, one folder's entries, one project's documents, and search.
│   │   │   │   │   ├── FileReader.tsx            Shows a file from disk on the phone, choosing the PDF view or the general file preview by its kind.
│   │   │   │   │   ├── MarkdownFileView.tsx      Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot.
│   │   │   │   │   ├── PdfFileView.tsx           Shows a PDF on the phone at screen width, zoomed by pinch or touch buttons.
│   │   │   │   │   ├── SourceEditor.tsx          Plain text editor for a disk file at phone width, saved by a button.
│   │   │   │   │   ├── ViewControls.tsx          Floating touch buttons, such as zoom and fit, for the phone's file views.
│   │   │   │   │   ├── architectureGeometry.ts   Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes
│   │   │   │   │   └── index.ts                  The phone's full-screen file views offered to its pages: architecture, Markdown and PDF.
│   │   │   │   ├── new/                          ?
│   │   │   │   │   └── NewSession.tsx            The phone screen that starts a new agent session, chat or factory task and sends its first message
│   │   │   │   ├── review/                       ?
│   │   │   │   │   └── DiffView.tsx              A branch's changes at phone width: one card per file that opens to its unified diff, lines wrapped. A tap on a line…
│   │   │   │   ├── routes.ts                     The addresses of the phone UI's pages and the query parameters they carry.
│   │   │   │   ├── screenTrail.ts                Tracks which phone screens were walked through, so Back returns to the previous one.
│   │   │   │   ├── sessions/                     The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row.
│   │   │   │   │   ├── OpenAsks.tsx              Shows the questions agents wait on at the top of the phone's session list, each answered in a bottom sheet.
│   │   │   │   │   ├── SessionActions.tsx        The actions on one session as rows of a bottom sheet. Deleting, and archiving with unmerged work, asks once more and…
│   │   │   │   │   ├── SessionsScreen.tsx        The phone's start screen: agent sessions and chats in one searchable, filterable list.
│   │   │   │   │   └── sessionEntries.ts         Merges agent sessions, chats and search hits into the one list the phone shows.
│   │   │   │   ├── thread/                       One agent session on the phone: its live conversation, the changes of its worktree and the factory work it supervises.
│   │   │   │   │   ├── ShownView.tsx             The phone's full-screen view of a widget, file or app preview that an agent session shows.
│   │   │   │   │   ├── ThreadChanges.tsx         The phone view of an agent thread's worktree: its state, merge and review actions, preview and diff with comments.
│   │   │   │   │   ├── ThreadConversation.tsx    An agent's conversation on the phone: live transcript, notices and questions, message field and model choice
│   │   │   │   │   ├── ThreadFactory.tsx         The phone thread view of the factory work a session supervises: its waves and the agents at work for it.
│   │   │   │   │   ├── ThreadModelPicker.tsx     Lets the phone user choose the model an agent thread runs on, grouped by harness.
│   │   │   │   │   ├── ThreadRequests.tsx        Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets.
│   │   │   │   │   ├── ThreadScreen.tsx          The phone screen of one agent thread, with its chat, its worktree changes and its factory work.
│   │   │   │   │   ├── TranscriptList.tsx        The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items
│   │   │   │   │   ├── shown.tsx                 Opens what a phone agent session shows (widget, file, app preview) above the chat, through the page address
│   │   │   │   │   ├── transcriptParts.tsx       How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.
│   │   │   │   │   └── transcriptRows.ts         Turns a transcript's items into the phone's rows: a run of tool calls and thoughts becomes one row of steps. Items the…
│   │   │   │   ├── ui.tsx                        The phone screens' shared building blocks: sheets, list rows, segmented choices, buttons and performance marks.
│   │   │   │   └── workbench/                    Workbench documents on the phone: a list by project, and a page per document to read, edit its source and ask its agent.
│   │   │   │       ├── DocumentChatSheet.tsx     The agent chat about a workbench document on the phone, as a panel under the document's view.
│   │   │   │       ├── DocumentScreen.tsx        The phone's page for one workbench document: Markdown or the built LaTeX PDF, its source to edit, and its agent chat.
│   │   │   │       ├── WorkbenchList.tsx         The phone's list of workbench documents, Markdown and LaTeX, grouped by project.
│   │   │   │       └── WorkbenchTabs.tsx         The tabs between the phone's lists of documents (`/m/workbench`) and canvases (`/m/canvases`).
│   │   │   ├── navigation/                       The desktop app's navigation: the sidebar tree, the open tabs with their switcher and the usage display.
│   │   │   │   ├── ArchiveSelector.tsx           Sidebar header popover that lists projects and directories and restores archived ones.
│   │   │   │   ├── BranchContext.tsx             Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them.
│   │   │   │   ├── ChatBranchPreview.tsx         Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch.
│   │   │   │   ├── ClaudeAccounts.tsx            The Claude subscriptions of the usage section: a list of which one Pi uses (and so is billed), switching to another,…
│   │   │   │   ├── ClaudeApiKeyDialog.tsx        The API key of one Claude account: entering, replacing and removing it. The stored key itself never comes back.
│   │   │   │   ├── FileMountPicker.tsx           Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link.
│   │   │   │   ├── ProviderUsage.tsx             Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset.
│   │   │   │   ├── Sidebar.tsx                   The app sidebar's always mounted frame: the panel, the file mount dialog and what must run while it is collapsed.
│   │   │   │   ├── SidebarBody.tsx               The open sidebar's content: one tree of projects, chats, files and code folders, plus agent sessions, usage, settings.
│   │   │   │   ├── SidebarContext.tsx            Shares whether the sidebar is open and how wide it is, remembered on this device.
│   │   │   │   ├── TabManager.tsx                Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.
│   │   │   │   ├── TabPicker.tsx                 The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs.
│   │   │   │   ├── UsageDashboard.tsx            Dashboard of token use and cost over time, by provider, model, day and project.
│   │   │   │   ├── formatReset.ts                Shows how long it takes until a usage limit resets.
│   │   │   │   ├── itemKinds.ts                  Defines, for each kind of thing a tab can show, how it is named and whether it counts as an open file.
│   │   │   │   ├── tabs.ts                       The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored.
│   │   │   │   ├── useArchivedDirectories.ts     Remembers which code folders the user archived out of the sidebar, on this device.
│   │   │   │   ├── useCodeMounts.ts              Collects what the sidebar shows about code folders: files, git worktrees, git status and agent sessions.
│   │   │   │   ├── useDeleteChat.ts              Deletes a chat together with all its branches, with time to undo.
│   │   │   │   ├── useGitStatus.ts               Tells the sidebar which files in mounted folders have uncommitted git changes, and which folders contain them.
│   │   │   │   ├── useProjectActions.ts          Renames, archives and deletes projects from their sidebar rows.
│   │   │   │   ├── useWorkspaceDocuments.ts      Lists each project's files and the loose notes for the sidebar, and creates, moves, uploads and deletes them.
│   │   │   │   ├── useWorkspaceSwitch.ts         Keeps the previous tab visible while the tab coming to the front cross-fades over it.
│   │   │   │   ├── useWorktrees.tsx              Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar.
│   │   │   │   └── workspaceTree.ts              Builds the rows of the sidebar's tree: projects with chats, canvases, files and plugins, and code folders with sessions.
│   │   │   ├── notebook/                         The Jupyter notebook editor: edits and runs `.ipynb` files in the app and keeps them in step with disk and Neovim.
│   │   │   │   ├── NotebookDocument.tsx          Mount point of the notebook editor in a tab: loads it on demand and keeps it alive when the file is renamed.
│   │   │   │   ├── NotebookEditor.tsx            The notebook editor: JupyterLab's notebook panel wired to the app's files, kernels, theme and toolbar.
│   │   │   │   ├── NotebookToolbar.tsx           The notebook's controls, in the top bar or file panel header: run, interrupt, restart, add cell, kernel picker.
│   │   │   │   ├── notebook-theme.css            Gives the notebook editor the app's look: maps app colors and fonts onto JupyterLab's and hides unused chrome.
│   │   │   │   ├── notebookSync.ts               Reads and writes notebook file text, and merges a change made on disk into the notebook open in the editor.
│   │   │   │   ├── notebookText.ts               Converts a notebook to one plain text with `# %%` cell markers for Neovim, and applies edited text back.
│   │   │   │   ├── notebookTextStore.ts          Links an open notebook to its Neovim session: pushes the notebook's text out and takes saved text back in.
│   │   │   │   ├── outputRenderers.tsx           Shows Markdown and Plotly output in notebooks with the app's own components instead of JupyterLab's renderers.
│   │   │   │   ├── serviceManager.ts             Connects the Jupyter client library to the backend's Jupyter proxy, for kernels and their sockets.
│   │   │   │   ├── syntaxHighlight.ts            Colors code in notebook cells after the user's Neovim scheme, beyond what JupyterLab's highlighter can tell apart.
│   │   │   │   ├── turbopack/                    Build-time loaders that let Turbopack bundle the Jupyter packages' stylesheets and icons for the notebook editor.
│   │   │   │   │   ├── emptyStylesheetLoader.cjs  Turbopack loader that empties the Jupyter packages' stylesheets the notebook editor does not use.
│   │   │   │   │   ├── stylesheetLoader.cjs      Turbopack loader that turns a Jupyter stylesheet imported as text into a normal stylesheet of the page.
│   │   │   │   │   └── svgMarkupLoader.cjs       Turbopack loader that gives the Jupyter packages' scripts their svg icons as markup text.
│   │   │   │   ├── useKernelShutdown.ts          Has the backend stop a notebook's kernel once its last tab in the app window closes.
│   │   │   │   ├── useNotebookFile.ts            Loads a notebook file, saves the editor's changes to it and merges in changes others write to disk.
│   │   │   │   ├── useNotebookKernel.ts          Has the backend start or reuse the kernel of an open notebook and lets the user switch to another environment.
│   │   │   │   └── webpackGlobals.ts             Declares a webpack global that the notebook library assigns, so it also loads under Turbopack.
│   │   │   ├── pi/                               The coding-agent tab: shows and steers an agent's conversation, with panels such as browser, preview and diff.
│   │   │   │   ├── AgentPicker.tsx               The agent in a composer's row: picked before a thread starts, named once it runs, with its issues. `Coding` stands for…
│   │   │   │   ├── BrainstormDiffNotice.tsx      Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card.
│   │   │   │   ├── BrowserPanel.tsx              File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input.
│   │   │   │   ├── BtwPanel.tsx                  File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed.
│   │   │   │   ├── ContextUsagePopover.tsx       Popover on the top bar's context readout that breaks down what fills a thread's context window.
│   │   │   │   ├── FactoryCard.tsx               Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan.
│   │   │   │   ├── FactoryNoticeRows.tsx         The one transcript row for factory notices that arrived together, opening to what each of them says.
│   │   │   │   ├── FactoryNotices.tsx            Shows the agent factory's notices in a session's transcript, as a factory event card or as plain text.
│   │   │   │   ├── FactoryTool.tsx               Shows an agent's calls to the agent factory in the transcript as readable rows or cards.
│   │   │   │   ├── FoldedContext.tsx             Works out which conversation turns an agent folded out of its context and draws the row that stands in for them
│   │   │   │   ├── HostPicker.tsx                The host button of a new session's composer: opens another host's app with a copy of the draft's text, images stay…
│   │   │   │   ├── InjectedContext.tsx           Draws the thin transcript line for text the system put into an agent's context, such as an ended background process
│   │   │   │   ├── LegacySessionTab.tsx          Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript
│   │   │   │   ├── MemoryTool.tsx                Shows an agent's reads and changes of its long-term memory as readable rows in the transcript
│   │   │   │   ├── PiComposer.tsx                The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions.
│   │   │   │   ├── PiSearchBar.tsx               Small bar above a thread's transcript for stepping through search hits and clearing the search
│   │   │   │   ├── PiSessionPicker.tsx           The Alt+A panel to find, preview, pin, open, archive and delete the user's coding-agent sessions
│   │   │   │   ├── PiTab.tsx                     The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one
│   │   │   │   ├── PiTopBar.tsx                  Header controls of an agent thread: harness, model and thinking pickers, context use, cost and running agents
│   │   │   │   ├── PiWorkspacePicker.tsx         Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread.
│   │   │   │   ├── PreviewAppView.tsx            Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad.
│   │   │   │   ├── PreviewBody.tsx               Draws a session's app preview, as a sandboxed frame or as its starting, stopped or failed state.
│   │   │   │   ├── PrunedContext.tsx             Shows which tool calls were pruned from the model's context and lets the user bring them back into view.
│   │   │   │   ├── RepoWiki.tsx                  Wiki view of a repository's .docs folder: a page tree beside the selected page rendered as markdown.
│   │   │   │   ├── SessionInbox.tsx              The sidebar's inbox: agent sessions that need attention or are recent, grouped, with rename and archive.
│   │   │   │   ├── ShellNotices.tsx              Shows the end of an agent's background shell session as one line in the transcript, and hides successful ones.
│   │   │   │   ├── ShellOutput.tsx               Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output.
│   │   │   │   ├── SubagentMessages.tsx          Shows messages from subagents and other sessions in the transcript as folded one-line cards.
│   │   │   │   ├── ThreadAsk.tsx                 A question about a passage and its answer beside it, given by a hidden thread so that the chat stays untouched.
│   │   │   │   ├── ThreadPlot.tsx                A plot the thread's agent showed (tool `show_plot`), drawn in the transcript under its name.
│   │   │   │   ├── ThreadPreviewPanel.tsx        The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.
│   │   │   │   ├── ThreadTranscript.tsx          Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness.
│   │   │   │   ├── ThreadView.tsx                The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel.
│   │   │   │   ├── ThreadWidgets.tsx             Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel.
│   │   │   │   ├── ThreadWorkspaceControls.tsx   Branch button in a thread's composer row: shows where the session is and how its work gets to the target branch.
│   │   │   │   ├── VideoPreview.tsx              Shows the video frames a model was given for a pasted video, with their times and the file's metadata
│   │   │   │   ├── WorktreeNote.tsx              The note in the composer row that a session works in the main checkout because its repository gives no worktrees. It…
│   │   │   │   ├── ZettelkastenEdit.tsx          Adds a link to the note below a transcript's `edit` or `write` call that changed a zettelkasten note. Importing this…
│   │   │   │   ├── btw.ts                        Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread
│   │   │   │   ├── composerInput.ts              Decides what a message typed to a Pi agent means and suggests `/` commands, `$` skills and `@` files while typing
│   │   │   │   ├── contextUsage.ts               Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar
│   │   │   │   ├── factory/                      ?
│   │   │   │   │   ├── FactoryOverview.tsx       The factory overview for the thread in front: its repository's plans, narrowed to what a planning thread owns. Only…
│   │   │   │   │   ├── ThreadAnalytics.tsx       The factory's analytics with the waves of a thread to pick from.
│   │   │   │   │   ├── ThreadItemPage.tsx        A factory entry's page as its thread sees it: changes run as the thread's session, and selected text is asked about in…
│   │   │   │   │   ├── factoryPaths.ts           The `path` of a factory entry's page: which record or node, of which repository, and the thread it is changed from. The…
│   │   │   │   │   └── snapFactoryView.tsx       Registers the factory's views: the overview in the left sidebar, and its entries, analytics and agent docs beside the…
│   │   │   │   ├── factoryCard.ts                Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs
│   │   │   │   ├── factoryView.tsx               Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card
│   │   │   │   ├── findings/                     The overview and pages of a repository's findings, and what a user does with them: fix, dismiss, reopen, clean up.
│   │   │   │   │   ├── FindingActions.tsx        What a user does with findings, in the overview and on a finding's page: select, fix, dismiss, reopen and clean up. A…
│   │   │   │   │   ├── FindingPage.tsx           One finding to read and act on: what is wrong, what to do about it, and the proof. Evidence opens in the front thread's…
│   │   │   │   │   ├── FindingsOverview.tsx      The findings of the front thread's repository at a glance: how many of which weight, where they lie, and a card for…
│   │   │   │   │   ├── findingLevels.ts          How findings rank: by impact when reported, by expected gain when an exploration searched for them.
│   │   │   │   │   ├── fixMessage.ts             The message that asks the agent to fix findings, for the user to add how and to send. It names only their numbers: the…
│   │   │   │   │   └── snapFindingsView.tsx      The findings of the front thread's repository as an overview in the left sidebar, and each finding as content beside…
│   │   │   │   ├── frontThread.ts                The agent thread in front, for the left sidebar's overviews, which lie outside every tab. Another kind of tab leaves…
│   │   │   │   ├── notifications.ts              Decides when desktop notifications tell the user that an agent thread finished, failed or waits for an answer
│   │   │   │   ├── openFile.tsx                  Opens the file an agent thread's `/files` command picked in the tab's file panel, and shows it as a transcript row
│   │   │   │   ├── piModels.ts                   Translates between the names of one model: the harness's, Pi's `provider` and `id`, and the catalog's selectors.
│   │   │   │   ├── renderers.ts                  Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript.
│   │   │   │   ├── repoWiki.ts                   Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder.
│   │   │   │   ├── searchFocus.ts                Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.
│   │   │   │   ├── types.ts                      Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them.
│   │   │   │   ├── usePiSidebar.tsx              Builds the sidebar's Sessions folders: the rows of a directory's agent sessions, with status, pins and deletes.
│   │   │   │   ├── useSkillCommands.ts           Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library.
│   │   │   │   ├── useThreadBrowser.tsx          Shows the web browser an agent is using as a live panel tab that the user can watch and take control of.
│   │   │   │   ├── useThreadContextBreakdown.ts  Loads what fills an agent thread's context window, for the popover in the top bar.
│   │   │   │   ├── useThreadPreview.tsx          Puts a session's app preview into the agent tab: its panel tab, its buttons and the whole-window view.
│   │   │   │   ├── useThreadSideQuestion.tsx     Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched.
│   │   │   │   ├── useThreadTurnActions.ts       Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again.
│   │   │   │   ├── useThreadWork.ts              The factory work of an agent thread, merged over every id it may be recorded under.
│   │   │   │   ├── useThreadWorkspace.tsx        Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes.
│   │   │   │   ├── useUnmergedConfirmation.tsx   Asks before a session with unmerged work is archived or deleted. Render `dialog` where it stays mounted while the list…
│   │   │   │   └── useWorkspacePreview.ts        Starts, stops and keeps alive the preview of a thread's workspace, for the desktop's agent tab and the phone.
│   │   │   ├── plugins/                          Shows a project's plugins, small apps with a page and backend actions of their own, each in a tab of the app.
│   │   │   │   ├── HtmlPage.tsx                  Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions.
│   │   │   │   ├── LazyPlugin.ts                 Loads the plugin tab only when one is first opened, so its code is not in the start page's bundle.
│   │   │   │   ├── PluginTab.tsx                 The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change.
│   │   │   │   ├── hostApi.ts                    Defines what a plugin's React page can import from the app, and runs the page's compiled code.
│   │   │   │   └── snapPluginView.tsx            A plugin's page as a view that opens in a tab.
│   │   │   ├── projects/                         A project's kanban board in a floating window, with cards in Backlog, Doing and Done.
│   │   │   │   ├── LazyProjectDashboard.ts       Loads the project board only when it is first opened, to keep it out of the start page's bundle.
│   │   │   │   └── ProjectDashboard.tsx          A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done.
│   │   │   ├── schedules/                        ?
│   │   │   │   ├── ScheduledTasks.tsx            The user's scheduled tasks, also those agents made: an overview with a line per task, and one task as a page to edit…
│   │   │   │   ├── TaskForm.tsx                  One scheduled task as a page to edit: when it runs, where, and what the agent is told. Unsaved edits outlive the page;…
│   │   │   │   └── snapScheduleView.tsx          The scheduled tasks as an overview in the left sidebar, and each task as content beside the tab.
│   │   │   ├── settings/                         The app's settings: models, reasoning, providers, system prompts, theme, server address and machines.
│   │   │   │   ├── LazySettings.ts               Loads the prompt editor, model settings, store and machines window on demand, outside the start page's bundle.
│   │   │   │   ├── MachinesWindow.tsx            Window showing the user's network of machines and the settings of each.
│   │   │   │   ├── ModelDropdown.tsx             The model picker: a dropdown with one tab per provider, plus the way into managing providers and default models.
│   │   │   │   ├── ModelSettingsPanel.tsx        The "Manage models" view: model providers and models, Pi picks with their sign-ins, and the default models.
│   │   │   │   ├── NetworkMap.tsx                The gigachad network as a read-only map: this host in the middle, workhorses left of it, other hosts right of it. A…
│   │   │   │   ├── PromptEditor.tsx              Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks.
│   │   │   │   ├── ReasoningSelector.tsx         The control for how much a model should reason, and the rule for which effort level a model actually gets.
│   │   │   │   ├── ServerAddress.tsx             The desktop app's server settings: the first-start prompt for the server address and the rows to change it or dev mode.
│   │   │   │   ├── SettingsMenu.tsx              The settings menu in the sidebar: system prompt, web search guidance, theme, display switches and host actions.
│   │   │   │   ├── ThemeSection.tsx              The settings menu's theme section: presets, accent and surface levels, shown on the whole app while they change. A…
│   │   │   │   ├── ThemeToggle.tsx               The button that switches the app between light and dark theme.
│   │   │   │   └── useModelSettings.tsx          Holds the state of the "Manage models" view and saves its changes, with the line showing a failed save.
│   │   │   ├── sharing/                          Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens.
│   │   │   │   ├── ShareButton.tsx               The share button and panel for one resource: create, copy, replace or revoke its public link.
│   │   │   │   └── useSharedResource.ts          Loads what a share link points to, telling a dead link apart from a failed load.
│   │   │   ├── sign-in/                          The shared sign-in: shows whether something is signed in, and the dialog that signs in to any service.
│   │   │   │   ├── SignInControl.tsx             Shows whether something is signed in and signs in, again and out; callers hand it only the login's id.
│   │   │   │   ├── SignInDialog.tsx              The shared sign-in dialog: shows what a running sign-in asks or reports, for any service.
│   │   │   │   ├── loginsResource.ts             The logins all views share, one resource per kind. No event announces a change: whoever signs in or out refreshes the…
│   │   │   │   └── useSignInFlow.ts              Runs one sign-in from start to end by asking the backend about once a second.
│   │   │   ├── store/                            The store: one window for browsing and installing agents, skills, connectors and Pi packages, each kind in its own tab.
│   │   │   │   ├── AddConnector.tsx              The Connectors tab's control beside the search field: installs an MCP server by its address.
│   │   │   │   ├── LibraryDetail.tsx             The store's detail view of an agent, skill or connector: what it is and brings, with install, update and remove.…
│   │   │   │   ├── StoreDetail.tsx               Shared parts of a store tab's detail view, so all tabs look alike: the entry's header and the titled parts below it.…
│   │   │   │   ├── StoreTabView.tsx              One tab of the store window: a search row, the list of entries and the selected entry's details.
│   │   │   │   ├── StoreWindow.tsx               The store's window: everything that can be browsed and installed, each kind in a tab.
│   │   │   │   ├── defineStoreTab.ts             What a tab of the store window provides: a catalogue to search and a view of one entry. `Detail` and `compare` get the…
│   │   │   │   ├── libraryItems.ts               Details of agents, skills and connectors, and the installs, updates and removals under way. Both outlive the view: an…
│   │   │   │   ├── libraryTabs.tsx               The store's tabs Agents, Skills and Connectors, which share one search and detail view.
│   │   │   │   ├── piPackages.tsx                The store's tab of Pi packages: npm packages with the `pi-package` keyword, with the commands to try and install one.…
│   │   │   │   ├── storeTabs.ts                  The tabs of the store window, in the order shown.
│   │   │   │   └── useCatalogue.ts               Loads the pages of a store tab's search and repeats them after something changed.
│   │   │   ├── threads/                          Gives desktop and phone views the live state of agent threads and the actions a user can take on them.
│   │   │   │   ├── PendingMessages.tsx           The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now.
│   │   │   │   ├── SecretRequestCard.tsx         The card in which a user answers or declines an agent's request for a secret such as a password or token.
│   │   │   │   ├── WorkspaceProgress.tsx         Shows how far a workspace's merge or full run is: the share done, the time left and the list of checks.
│   │   │   │   ├── WorkspaceSteps.tsx            Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone
│   │   │   │   ├── mergeSteps.ts                 Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run
│   │   │   │   ├── renderers.ts                  The registry through which features add their own rendering for special items in an agent thread's transcript.
│   │   │   │   ├── sessionCheckouts.ts           Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone.
│   │   │   │   ├── skillText.ts                  Recognises the skill text a sent message starts with and shows it as the short `/skill:` call the user typed.
│   │   │   │   ├── threadLists.ts                Gives components the catalogue of agent engines and their models.
│   │   │   │   ├── threadSessions.ts             Gives components the live session lists, each session's status dot and the match of a search by title and folder.
│   │   │   │   ├── threadUsage.ts                Gives components an agent thread's token and cost totals, kept current while the thread is shown.
│   │   │   │   ├── threadWorkspace.ts            Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads.
│   │   │   │   ├── useSupervisedWork.ts          Tells the session inbox which supervising sessions have factory waves building, reviewing or merging.
│   │   │   │   ├── useThread.ts                  Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it.
│   │   │   │   ├── useThreadBranches.ts          The branches a new session in a folder can start from, for the desktop's and the phone's start screen.
│   │   │   │   ├── useThreadCommands.ts          The slash commands one agent thread offers, read only when asked for: reading them starts the thread's harness process.
│   │   │   │   ├── useThreadFollowUps.ts         Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end.
│   │   │   │   ├── useThreadSecrets.ts           Keeps the list of secrets an agent thread is asking for and sends the user's answers.
│   │   │   │   └── useThreadShell.ts             Runs a shell command the user typed with `!` or `!!` in an agent thread's folder.
│   │   │   ├── workbench/                        The desktop workspace for editing a file: Neovim, the rendered result and an agent chat side by side.
│   │   │   │   ├── DocumentChat.tsx              The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads.
│   │   │   │   ├── FileChat.tsx                  The agent chat beside a file that is only viewed, such as a PDF or a canvas.
│   │   │   │   ├── InsertIntoDocument.tsx        The workbench's "Insert" control: a saved plot or diagram goes below Neovim's cursor, or into the image placeholder of…
│   │   │   │   ├── LazyWorkbench.ts              Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle.
│   │   │   │   ├── MarkdownWorkbench.tsx         The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side.
│   │   │   │   ├── NotebookWorkbench.tsx         The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat.
│   │   │   │   ├── Workbench.tsx                 The desktop workspace for editing a file or LaTeX project: Neovim, the rendered result and an agent chat.
│   │   │   │   ├── WorkbenchChat.tsx             The chat drawer of a workbench, including putting quoted lines from the editor into the message draft.
│   │   │   │   ├── WorkbenchFrame.tsx            The layout of a workbench: editor page and rendered pane side by side, the chat drawer and the top bar controls.
│   │   │   │   ├── WorkbenchSplit.tsx            Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges.
│   │   │   │   ├── quote.ts                      Turns lines selected in Neovim into a quote for the chat draft, with file name and line range.
│   │   │   │   ├── snapWorkbenchView.tsx         The workbench's document as a view that floats and snaps, while its chat fills the tab.
│   │   │   │   ├── usePreparedWorkbench.ts       Gets a file ready on disk before the workbench opens it, asking the backend only once per file.
│   │   │   │   └── useWorkbenchNotice.ts         Holds the single error notice a workbench shows when something beside the editor fails.
│   │   │   └── zettelkasten/                     ?
│   │   │       ├── MoveMenu.tsx                  Puts a note into another folder, from its card and from its page.
│   │   │       ├── Note.tsx                      One note of the zettelkasten to read or edit, with its tags and the notes that link to it.
│   │   │       ├── NoteEditor.tsx                Edits a note's whole file as text, its YAML header included. Unsaved text outlives the view until the page reloads. A…
│   │   │       ├── NoteGraph.tsx                 The notes as a graph: a dot per note, larger the longer its text, and a line per link. React draws the resting picture;…
│   │   │       ├── Zettelkasten.tsx              The zettelkasten window: notes by folder or as a link graph, a search, and reading or editing one note.
│   │   │       ├── noteLinks.ts                  Turns `[[name]]` links and note images into Markdown the app can draw, and finds which notes link to which.
│   │   │       ├── snapZettelkastenView.tsx      The zettelkasten as an overview in the left sidebar, and each note as content beside the tab.
│   │   │       └── useZettelkasten.ts            Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes.
│   │   ├── hooks/                                Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen
│   │   │   ├── useAsyncAction.ts                 React hook that runs an async action and tracks whether it is pending and why it last failed
│   │   │   ├── useBusyCount.ts                   React hook that reports busy while at least one of several overlapping async tasks is running
│   │   │   ├── useCameraGestures.ts              How a hand moves the camera of a surface that pans and zooms. Wheel, trackpad, two fingers and the find bar's hits are…
│   │   │   ├── useConnectionState.ts             React hooks that tell components how healthy the backend connection is and whether the backend is down
│   │   │   ├── useDebouncedSave.ts               React hooks that delay an action until input goes quiet, and autosave a value on that basis
│   │   │   ├── useDebouncedSearch.ts             React hook that runs a search once typing pauses and returns only the hits of the current query
│   │   │   ├── useDebouncedValue.ts              React hook that returns a value only after it has stayed unchanged for a given delay
│   │   │   ├── useDocumentChat.ts                React hook that opens and tracks the agent chat thread belonging to one file, LaTeX project or canvas
│   │   │   ├── useElementSize.ts                 React hook that measures an element's rendered size and follows its resizes without a stale frame
│   │   │   ├── useEscapeLayer.ts                 React hooks that give the Escape key to the innermost open modal, form, panel or overlay only
│   │   │   ├── useEventListener.ts               React hook that listens to a DOM event on the window, the document or an element while active
│   │   │   ├── useFactoryNotices.ts              Re-runs a view's own read when the agent factory reports a change of its topics, only while visible.
│   │   │   ├── useFactoryRead.ts                 React hook through which a view reads a list of the agent factory and keeps it current while visible
│   │   │   ├── useFollowFiles.ts                 React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents
│   │   │   ├── useIsMounted.ts                   Tells a late answer whether its component is still mounted.
│   │   │   ├── useLatestRequest.ts               React hook that lets only the newest of several overlapping requests deliver its answer
│   │   │   ├── useLatexBuild.ts                  React hook that builds a LaTeX project's PDF on demand and whenever a file in its folder changes
│   │   │   ├── useLoadWhile.ts                   React hook that loads data each time a condition turns true and drops answers that arrive too late
│   │   │   ├── useLoaded.ts                      React hook that loads the value belonging to a key and never shows the value of an earlier key
│   │   │   ├── useModeLabel.ts                   React hook with which an embedded view announces its current mode label to its host
│   │   │   ├── useNowMs.ts                       React hook that returns the current time and renews it at an interval so shown ages stay right
│   │   │   ├── useOpenAsks.ts                    Shares the list of agents' open questions between views and keeps it current while one of them is visible.
│   │   │   ├── useOutgoing.ts                    Holds a message a document sends to its chat until the chat's thread can take it, or gives it back.
│   │   │   ├── useOutsidePress.ts                React hook that calls back when the user presses outside an element, for closing menus and popovers
│   │   │   ├── usePaletteKey.ts                  Lets code that draws with the app's colors itself follow a change of the custom theme.
│   │   │   ├── usePlainKeys.ts                   Shortcuts of a single key without a modifier. They are heard only while the tab is in front and for the caller's own…
│   │   │   ├── usePolling.ts                     React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible
│   │   │   ├── usePreviewModels.ts               The models of a preview, whose calls run on one cheap model until somebody picks another: its menus show what runs…
│   │   │   ├── useRequiredContext.ts             React hook that reads a context and throws a clear message when its provider is missing
│   │   │   ├── useResetOnChange.ts               React hooks that reset a component's state during render when a value changes or a dialog opens
│   │   │   ├── useResource.ts                    React hooks that subscribe components to shared backend data and trigger its first load
│   │   │   ├── useRootFileDocument.ts            React hook that loads, edits, saves and follows one backend-served file for an editor
│   │   │   ├── useSelectionAction.ts             React hooks that track the text selected inside a container, for a floating action beside the selection
│   │   │   ├── useSmoothText.ts                  Makes streamed text grow steadily on screen instead of jumping each time a new piece arrives.
│   │   │   ├── useSpeechInput.ts                 React hook for dictation: records the microphone and turns speech into text in an input field
│   │   │   ├── useStore.ts                       React hook that subscribes a component to a small shared store, or to one part of its value
│   │   │   ├── useStoredJson.ts                  React hook for a validated JSON value kept in browser storage and synced across components and tabs
│   │   │   ├── useStoredString.ts                React hook for a string kept in browser storage and synced across components and tabs
│   │   │   ├── useThemeName.ts                   React hook that tells components whether the light or dark theme is active
│   │   │   ├── useTopLayer.ts                    Lifts an open menu into the browser's top layer so no floating view covers it.
│   │   │   ├── useTwoFingerGesture.ts            React hook for two-finger pinch zoom and pan, shared by the drawing canvas, diagrams, plots and the phone's PDF view
│   │   │   ├── useUndoRedoKeys.ts                React hook that binds the usual undo and redo keyboard shortcuts for a view
│   │   │   ├── useViewportReframe.ts             React hook that keeps a canvas view centred on the same point when its frame resizes or its host zooms
│   │   │   └── useWheelGestures.ts               The wheel of a surface that pans and zooms: a mouse wheel zooms, a trackpad pans.
│   │   ├── lib/                                  The web frontend's shared code below its screens: backend access, data types, settings, file and drawing helpers.
│   │   │   ├── ambientCanvas.ts                  Shares the canvas of the app's animated background with windows that show the same picture
│   │   │   ├── answerSegments.ts                 Splits a stored chat answer into the model's reasoning and its answer text, in the order they were written.
│   │   │   ├── canvasExport.ts                   Draws a canvas's ink, text and images into a PNG or JPEG image for export and screenshots
│   │   │   ├── canvasRender.ts                   Turns a saved canvas document into a JPEG to attach to a chat, and places its images for PDF export and screenshots
│   │   │   ├── chatTurn.ts                       Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns.
│   │   │   ├── client/                           The web frontend's data layer: the shared code through which screens read, change and follow backend data.
│   │   │   │   ├── api/                          The web frontend's typed calls to the backend's HTTP routes, grouped into files by topic.
│   │   │   │   │   ├── architecture.ts           Backend calls that read and edit a project's architecture model (C4 diagrams and their source files).
│   │   │   │   │   ├── canvases.ts               Backend calls that load a drawing canvas, submit its edits and find a PDF's annotation canvas.
│   │   │   │   │   ├── chat.ts                   Backend calls for the plain chat: streaming a reply, saved histories, branches and search.
│   │   │   │   │   ├── decisions.ts              Backend calls for questions agents ask the user and for decisions they took on the user's behalf.
│   │   │   │   │   ├── documents.ts              Backend calls that list, create, move, rename and delete the documents of projects and loose notes.
│   │   │   │   │   ├── factory.ts                Backend calls to the agent factory: run any factory action, control task previews and read task diffs.
│   │   │   │   │   ├── fileroots.ts              Backend calls for folders mounted from the backend's disk: listing, mounting, cloning, reading and writing files.
│   │   │   │   │   ├── findings.ts               Calls to the findings routes: read, dismiss and reopen what agents found in a repository. `repo` is a folder of that…
│   │   │   │   │   ├── git.ts                    Backend calls for git worktrees and uncommitted changes of mounted folders.
│   │   │   │   │   ├── index.ts                  Collects the backend call modules, one per route family, into one import.
│   │   │   │   │   ├── jupyter.ts                Backend calls that list, start and shut down the Jupyter kernel of a notebook.
│   │   │   │   │   ├── latex.ts                  Backend calls that build LaTeX documents, jump between source and PDF, and offer slide templates.
│   │   │   │   │   ├── library.ts                Calls to the store: find, read, install and remove agents, skills and connectors.
│   │   │   │   │   ├── logins.ts                 Calls to sign in to and out of every service that needs a login, for logins with host access. A refusal's text can be…
│   │   │   │   │   ├── memory.ts                 Backend calls that read and edit the memory agents keep about the user.
│   │   │   │   │   ├── models.ts                 Backend calls for the model catalogue, model settings and the system prompts.
│   │   │   │   │   ├── perf.ts                   The call that stores what the page measured about itself.
│   │   │   │   │   ├── pi.ts                     Backend calls that support the agent composer: repositories, agents, file completion, pasted videos and Pi packages.
│   │   │   │   │   ├── plugins.ts                Backend calls that list a project's plugins, load a plugin's page and run its actions.
│   │   │   │   │   ├── projects.ts               Backend calls for projects, their kanban cards and the chats saved inside them.
│   │   │   │   │   ├── references.ts             Attaches any app or disk file to a chat as a live reference and saves text edits back to its source.
│   │   │   │   │   ├── schedules.ts              Calls to the user's scheduled tasks, which run an agent at set times.
│   │   │   │   │   ├── shareLinks.ts             Backend calls to create, check, revoke and open share links for documents and canvases.
│   │   │   │   │   ├── system.ts                 Backend calls for app config, user settings, provider usage, text recognition, dictation and redeploy.
│   │   │   │   │   ├── threadWorkspace.ts        Backend calls to review, land, rename, preview and diff the code workspace of an agent thread.
│   │   │   │   │   ├── threads.ts                Backend calls for agent threads: start, send, interrupt, rewind, fork, read transcripts and answer requests.
│   │   │   │   │   ├── uploads.ts                Uploads, parses and deletes chat attachments, and keeps recent media in memory to avoid downloading it again.
│   │   │   │   │   ├── workbench.ts              Backend calls that prepare a file for the workbench editor and open the agent chat attached to it.
│   │   │   │   │   └── zettelkasten.ts           Calls to the user's zettelkasten, a folder of linked notes on the host.
│   │   │   │   ├── http/                         The frontend's HTTP access to the backend: typed requests, file downloads, streamed replies and the device id.
│   │   │   │   │   ├── bytes.ts                  Downloads the raw bytes behind a URL the backend handed out, such as a PDF, image or attachment.
│   │   │   │   │   ├── deviceId.ts               Creates and keeps the id that identifies this installation to the backend.
│   │   │   │   │   ├── request.ts                The data layer's one HTTP client to the backend, with typed calls, retries while it restarts and uniform errors.
│   │   │   │   │   ├── sse.ts                    Reads a server-sent event stream from a POST request, for chat replies and text recognition.
│   │   │   │   │   └── streaming.ts              Decodes the chat reply stream and keeps the tool calls of the assistant message in step with it.
│   │   │   │   ├── index.ts                      The single public entry through which frontend features read and write backend data.
│   │   │   │   ├── setup.ts                      Defines what the data layer needs from its platform (API address, storage, network signals) and holds the installed one.
│   │   │   │   ├── state/                        Shared in-browser copies of backend data, such as projects, documents and agent threads, kept current for all views.
│   │   │   │   │   ├── brainstormReader.ts       Reads a repository's brainstorm in parts: everything live first, then an ended plan's part when a view asks for it.
│   │   │   │   │   ├── documentChanges.ts        Deletes, renames and moves documents and updates open views and document lists to match.
│   │   │   │   │   ├── factoryReads.ts           Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current.
│   │   │   │   │   ├── factoryViews.ts           Declares what each factory view reads: the action, its parameters, the rest between re-reads and the notice topics.
│   │   │   │   │   ├── fileEvents.ts             Tells editors and lists when a file moved, changed, was deleted or is no longer open, on this or another device.
│   │   │   │   │   ├── liveThread.ts             Keeps one agent thread's transcript, status, notices and connection current for every view showing it.
│   │   │   │   │   ├── resource.ts               The shared cache for a value read from the backend, so many views share one copy and one request.
│   │   │   │   │   ├── resources.ts              Holds the app-wide backend values (models, agents, projects, documents, mounts, chats) and keeps them current.
│   │   │   │   │   ├── sessionRows.ts            Provides the rows of every agent session list, with status dots, unread marks, forks and search.
│   │   │   │   │   ├── threadLists.ts            Shares the catalogue of agent engines and their models with all views, and starts or forks agent threads.
│   │   │   │   │   ├── threadTypes.ts            Defines the thread and transcript shapes every agent view renders, whichever engine runs the thread.
│   │   │   │   │   ├── threadUsage.ts            Shares an agent thread's token and cost sums between views and adds each ended turn to them.
│   │   │   │   │   ├── threadWorkspace.ts        Shares and polls the state of an agent thread's code workspace and preview while a view watches it.
│   │   │   │   │   └── transcript.ts             Turns the agent engine's items and events into the transcript the thread views show.
│   │   │   │   ├── streams/                      The frontend's live connections to the backend, which report changes and agent activity as they happen.
│   │   │   │   │   ├── canvas.ts                 Streams the accepted edits of canvases to their editors, without gaps after a reconnect.
│   │   │   │   │   ├── changes.ts                Streams changes to the user's documents, assets and mounts, so open views follow other devices.
│   │   │   │   │   ├── connection.ts             The shared reconnect logic of the frontend's live streams, and the app-wide connection state.
│   │   │   │   │   ├── factoryChanges.ts         Tells factory views over one WebSocket when the factory's state changed, so they re-read instead of polling.
│   │   │   │   │   ├── fileWatch.ts              Follows disk changes of the files, folders and git checkouts open views show, over one WebSocket.
│   │   │   │   │   ├── pacedRuns.ts              Paces a repeated read that change notices trigger: never two at once, and a rest between them.
│   │   │   │   │   ├── pluginLive.ts             Tells an open plugin page when its data or its files changed, and keeps the plugin's server running.
│   │   │   │   │   ├── threadBrowser.ts          Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it.
│   │   │   │   │   ├── threadSocket.ts           The page's one WebSocket for agent threads, carrying live events of every open thread and change signals.
│   │   │   │   │   └── transports.ts             Opens the WebSockets and EventSources of the stream clients. The performance records see only messages of connections…
│   │   │   │   └── urls.ts                       Builds the backend URLs the frontend uses directly: files, images, embedded pages, event streams and WebSockets.
│   │   │   ├── clientSetup.ts                    Tells the data layer where the backend is and how to reach browser storage and page signals
│   │   │   ├── copyText.ts                       Gives the app's screens the shared way to copy text to the clipboard, which also works over plain http.
│   │   │   ├── diff.ts                           Parses unified patches into numbered lines for every diff view, inline or side by side
│   │   │   ├── domain/                           The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on.
│   │   │   │   ├── architecture.ts               Types of the architecture diagram API: the LikeC4 workspace the frontend reads and the edit operations it may send
│   │   │   │   ├── architecturePaths.ts          Recognises and splits architecture file paths, and picks the diagram a window opens by default
│   │   │   │   ├── brainstorm.ts                 Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited
│   │   │   │   ├── canvasAttachments.ts          Defines how each kind of window on a canvas behaves: its title, default size, resizing and renaming
│   │   │   │   ├── canvasDocument.ts             The canvas document model: what a canvas contains, how it loads, how changes are applied, compared and undone
│   │   │   │   ├── decisions.ts                  Types of the decisions API: questions agents ask the owner, and decisions taken without the owner that can be overruled
│   │   │   │   ├── edgeBend.ts                   Geometry of a connection's bend: the point a bend passes through between two cards, and the bend that reaches a point.…
│   │   │   │   ├── edgeRouting.ts                Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background
│   │   │   │   ├── edgeRoutingWorker.ts          Web worker that answers each routing request with the routes of its connections, in the order the requests come.
│   │   │   │   ├── factory.ts                    Types of everything the agent factory answers, plus the shared figure formats and state words of its views
│   │   │   │   ├── factoryAnswers.ts             Checks the agent factory's answers before views use them, turning an unknown shape into one problem line
│   │   │   │   ├── factoryNotices.ts             Reads the factory's notices out of the text that woke a thread, so people can read them.
│   │   │   │   ├── fileContent.ts                Decides from a text file's path and content what kind of content it is, so that every view treats a file alike.
│   │   │   │   ├── files.ts                      Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing
│   │   │   │   ├── histories.ts                  Types of saved chats and their branches as the chat history API returns them
│   │   │   │   ├── historyFile.ts                Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat
│   │   │   │   ├── jupyter.ts                    Types of the notebook kernel API: the Python environments on offer and the kernel running for a notebook
│   │   │   │   ├── latex.ts                      Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images
│   │   │   │   ├── libavoidRouting.ts            Routes diagram connections with libavoid so that they keep clear of the cards they do not join.
│   │   │   │   ├── memory.ts                     Types of the user memory: topics, the facts stored in them and the edits a person can make
│   │   │   │   ├── memoryTool.ts                 Turns an agent's memory tool call into the readable summary and change lines shown in a transcript
│   │   │   │   ├── pairs.ts                      Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits
│   │   │   │   ├── projects.ts                   Types of projects, their files and kanban cards, and the lookup of a file's display name within a project
│   │   │   │   ├── schedules.ts                  Converts between the choices of the scheduled task form ("Weekdays at 08:00") and the backend's `Schedule`. Times are…
│   │   │   │   ├── severities.ts                 The severities of review findings: their names, their rank, which of them reject, and reading a recorded or received…
│   │   │   │   ├── threads.ts                    Types of agent threads and their live events, plus the agent, model, turn and transcript rules thread views share.
│   │   │   │   ├── types.ts                      Shared types of the chat (messages, attachments, tool calls), the model catalogue and what an agent tab shows
│   │   │   │   ├── usageReport.ts                Types of the usage dashboard's report: cost and tokens by provider, model, day and project
│   │   │   │   ├── viewport.ts                   Camera maths for zoomable, pannable surfaces: converting between screen and world points, zooming and resizing
│   │   │   │   └── workbench.ts                  Decides which files open in the LaTeX and Markdown workbench and updates their paths when a project is renamed
│   │   │   ├── download.ts                       Saves a generated file such as a PDF or Markdown to the user's device, in browser and desktop app
│   │   │   ├── drawing.ts                        Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision
│   │   │   ├── factory-answers/                  The frontend's local copy of what the agent factory publishes: its actions, answer types, sample data and shared texts.
│   │   │   │   ├── action-names.ts               Generated by scripts/sync-factory-answers.sh from `factory actions --json`: do not edit, rerun the script.
│   │   │   │   ├── actions.json                  Catalogue of the actions the agent factory accepts: what each does, its parameters and whether it changes state
│   │   │   │   ├── answer-samples.ts             Generated example of each versioned agent-factory answer, type-checked against the copied answer types.
│   │   │   │   ├── answers.ts                    Generated copy of the agent factory's answer types: the shape of the published factory answers the frontend reads.
│   │   │   │   ├── detail-text.ts                Generated by scripts/sync-factory-answers.sh from packages/agent-factory/src/detail-text.ts: do not edit, rerun the…
│   │   │   │   └── generated-answers.ts          Generated by scripts/sync-factory-answers.sh from packages/agent-factory/src/generated-answers.ts: do not edit, rerun…
│   │   │   ├── fileLinks.ts                      Recognises local file paths in agent answers and turns them into links that open the file
│   │   │   ├── findInPage.ts                     Finds text in what the page shows, area by area, and scrolls to a hit. Hidden text is no hit, except in the collapsed…
│   │   │   ├── fuzzy.ts                          Fuzzy matching and ranking for the file pickers: scores how well a name or path fits typed letters
│   │   │   ├── hostHandoff.ts                    Hands a composer's content to another host's gigachad when the user switches hosts in it. It travels in the address's…
│   │   │   ├── latexBuildQueue.ts                Queue that runs LaTeX builds one at a time and merges requests made meanwhile into one more build
│   │   │   ├── models.ts                         Helpers for model selectors: translate model ids, name models and group the catalog for every model picker.
│   │   │   ├── palette.ts                        Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours
│   │   │   ├── pathTree.ts                       Turns a flat list of file paths into a folder tree that opens where the paths first branch
│   │   │   ├── paths.ts                          Path helpers for the whole frontend: split, shorten, compare and classify file paths.
│   │   │   ├── perf/                             Measures what the user waits for in the web app and sends the timings to the backend as performance records.
│   │   │   │   ├── index.ts                      Records what the user waits for in the page: views import this entry to mark when an interaction starts and what is…
│   │   │   │   ├── interactions.ts               Times user interactions from the input event to the paint of each of their steps.
│   │   │   │   ├── presses.ts                    The user's key presses, clicks and touches: when the last one happened and which one is being handled now.
│   │   │   │   ├── recording.ts                  Whether this page load records performance at all; off until turned on.
│   │   │   │   ├── records.ts                    The bounded buffer of the page's performance records, which wait here to be sent. Import only types of the data layer:…
│   │   │   │   ├── requestHeaders.ts             The two headers that mark every request of the data layer for the performance records. Never import the data layer…
│   │   │   │   ├── requestTimings.ts             Which requests ran under an interaction's trace, and how long: from the browser's resource timing.
│   │   │   │   ├── sending.ts                    Sends the buffered records to the backend: now and then while the page is idle, and at once when it gets hidden. A…
│   │   │   │   ├── smoothness.ts                 Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory.
│   │   │   │   ├── streamMessages.ts             Counts the messages the data layer receives, as one `browser.socket` record per minute, type and cause. Never import…
│   │   │   │   └── view.ts                       What the user has in front, as views report it: surface, size class, device and whether an answer streams.
│   │   │   ├── platform/                         Hides the differences between web browser and Linux desktop app from the rest of the frontend.
│   │   │   │   ├── browser.ts                    The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses.
│   │   │   │   ├── desktop.ts                    The native app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update.
│   │   │   │   └── index.ts                      The frontend's shared entry point for things that differ between the web browser and the Linux desktop app.
│   │   │   ├── pointer.ts                        Helpers that follow a pointer drag until release, on a drag handle or on the whole window
│   │   │   ├── readerScroll.ts                   Scrolling done for the reader where the pointer cannot reach the content, e.g. in a picker's preview. A view that moves…
│   │   │   ├── retryImport.ts                    Retries loading a lazy code chunk, so a rebuild or deploy does not break a page that is open.
│   │   │   ├── settings/                         Defines the app's settings and stores them: per user on the server, or per browser on the device.
│   │   │   │   ├── deviceSettings.ts             Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage.
│   │   │   │   └── userSettings.ts               Registry of the settings that follow the user to every device, such as theme and default model, stored on the server.
│   │   │   ├── storage.ts                        Safe access to browser storage that never throws, even when storage is blocked, full or missing
│   │   │   ├── store.ts                          Minimal shared store: one value outside React that tells its subscribers when it is replaced
│   │   │   ├── theme/                            ?
│   │   │   │   ├── customTheme.ts                The user's own theme: turns one hue, an accent strength, a tint and two surface levels per mode into the app's colors.…
│   │   │   │   └── startupTheme.ts               Shows the user's stored theme before the first paint, as an inline script of the page.
│   │   │   ├── themeTransition.ts                Plays the animated colour change when the theme switches, one switch at a time for the whole page
│   │   │   ├── toolCalls.ts                      Reads a chat's tool calls into the data each renderer shows: sources, plots, diagrams, mind maps
│   │   │   ├── utils.ts                          Small helpers used across the interface: class names, keyboard checks, error texts, elapsed times and short counts
│   │   │   └── workbenchLead.ts                  Writes the opening lines that tell a document chat's agent which file it is about, and when to add them
│   │   ├── mathjax.d.ts                          Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types.
│   │   ├── next.config.mjs                       Build and dev-server configuration of the web frontend, exported as static files without a Node server.
│   │   ├── package.json                          Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands.
│   │   ├── packages/                             Holds the web frontend's libraries: the shared display of conversations with a model and the app's animated background.
│   │   │   └── chat-ui/                          The frontend's shared library `@gigachad/chat-ui` for showing conversations: answer cards, code, diagrams.
│   │   │       ├── package.json                  Package manifest of the frontend's shared chat rendering library, `@gigachad/chat-ui`.
│   │   │       └── src/                          Shared display library for conversations: code blocks, diagrams, answer cards, colors and markdown list typing.
│   │   │           ├── CodeBlock.tsx             Shows a block of code with syntax colors, line numbers, its language and a copy button.
│   │   │           ├── CopyFailedAlert.tsx       Tells screen readers that a copy failed, beside the button whose icon shows it.
│   │   │           ├── MarkmapDiagram.tsx        Draws a markmap code fence as a mind map with foldable branches, in a frame that the host supplies.
│   │   │           ├── MermaidDiagram.tsx        Draws a mermaid code fence as a diagram in the app's colors.
│   │   │           ├── Turn.tsx                  Building blocks of the chat's question-and-answer cards: collapsed preview, expanded view and action buttons.
│   │   │           ├── code.css                  Styles of code blocks, mermaid diagrams and mind maps in chat and documents.
│   │   │           ├── copyText.ts               Copies text to the clipboard, also on pages served over plain http.
│   │   │           ├── diagramFrame.ts           What a diagram hands to the frame its host shows it in, which owns size, pan and zoom.
│   │   │           ├── diagramPrint.ts           Draws a mermaid or markmap fence for paper: as SVG text in the light theme's colors on white, whatever theme is active.
│   │   │           ├── fenceCode.ts              Puts code into a Markdown fence that no backticks in the code can end early.
│   │   │           ├── grammars/                 Syntax-highlighting grammars for code languages that the app's highlighter does not ship itself.
│   │   │           │   └── likec4.tmLanguage.json  Syntax-highlighting grammar for LikeC4, the language of the app's architecture diagrams.
│   │   │           ├── hints.css                 Styles of the letter labels shown on clickable elements for keyboard navigation.
│   │   │           ├── hints.ts                  Keyboard navigation like Vimium: pressing `f` labels the visible, enabled clickables, typing a label activates it.
│   │   │           ├── index.ts                  Public surface of the shared chat rendering library: what the rest of the frontend may import from it.
│   │   │           ├── listEditing.ts            Makes Enter and Tab continue, nest and end markdown lists while the user types.
│   │   │           ├── palette.css               The app's color palette: the values of its role colors, dividers, shadows and overlays for dark and light mode.
│   │   │           ├── previewHead.ts            Cuts a long answer to its beginning for a collapsed chat card, until the reader scrolls or focuses the preview.
│   │   │           ├── scheme.css                Default syntax and markdown accent colors, used when the machine supplies no color scheme of its own.
│   │   │           ├── schemeTheme.ts            The color theme for highlighted code, matching the user's Neovim colors.
│   │   │           ├── shikiBundle.ts            The syntax highlighter's core and the list of languages it can color, each language loaded only when needed.
│   │   │           ├── syntaxHighlighting.ts     Colors source code for display, including code that is still streaming in from a model.
│   │   │           ├── themeColors.ts            Turns CSS colors, the active theme's role colors among them, into RGB for consumers that parse no `oklch()` or `var()`.…
│   │   │           ├── turn.css                  Styles of the chat's question-and-answer cards, collapsed and expanded.
│   │   │           ├── useActionFeedback.ts      What a button shows of its last action, such as a copy: succeeded or failed for a moment, then idle again. Pair the…
│   │   │           └── useHighlightedHtml.ts     React hooks that give components syntax-highlighted code, for finished text and for text still streaming in.
│   │   ├── postcss.config.mjs                    Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin.
│   │   ├── public/                               Static files served as they are: the app's icons and the manifest that installs the phone UI.
│   │   │   └── manifest.webmanifest              Web app manifest that lets a phone install the phone UI to its home screen.
│   │   ├── tsconfig.json                         TypeScript settings of the web frontend, including the import aliases for in-repo packages.
│   │   ├── vitest.config.ts                      Configures the frontend's unit tests: simulated browser, workers shared between test files, compile cache, aliases.
│   │   ├── vitest.runner.ts                      Test runner that lets frontend test files share a worker by undoing what each file changed before the next.
│   │   └── vitest.setup.ts                       Prepares every frontend test: sets up the data layer, refuses connections, settles animations, resets shared state
│   ├── heavy_jobs/                               The PDF parsing program, with a Python environment apart from the app's.
│   │   ├── .python-version                       ?
│   │   ├── parse_pdf.py                          Parses one PDF with MinerU in the heavy jobs' own Python environment.
│   │   └── pyproject.toml                        The environment of the programs in this folder, apart from the app's, so that the pins of MinerU never hold the app's…
│   └── lib/                                      The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents.
│       ├── assistant/                            Gives the plain chat its tools and skills, and draws the plots that chats and agent threads show.
│       │   ├── __init__.py                       ?
│       │   ├── agent_sandbox_adapter.py          Lets async backend code run Python scripts in the blocking native sandbox.
│       │   ├── chat_cleanup.py                   Deletes what deleted chats leave behind: uploads, derived data and sandbox files.
│       │   ├── chat_skills.py                    Defines the `$name` skills of the plain chat and recognises a message that calls one.
│       │   ├── chat_tools.py                     Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling.
│       │   ├── image_paths.py                    Loads the images a user uploaded to a chat so they can be sent along with a prompt.
│       │   ├── non_user_prompts.py               Holds the system prompt that makes a model transcribe an image into Markdown.
│       │   ├── plot_image.py                     Turns a Plotly figure or a drawn diagram into a still PNG or PDF with a headless Chrome.
│       │   ├── plots.py                          Runs a model-written Python script in a sandbox and returns the Plotly figure it makes.
│       │   ├── pyproject.toml                    ?
│       │   ├── sandbox_files.py                  Stores the figures and draft images of a chat's plots and deletes those nothing uses any more.
│       │   └── toolcalling.py                    Runs a chat turn in which the model may call tools, gets their results and finally answers in text.
│       ├── content/                              Manages what users create in the app: projects, chats, documents, canvases, diagrams, attachments and share links.
│       │   ├── __init__.py                       ?
│       │   ├── architecture_service.py           Changes to a project's architecture: validates them, saves the outcome and tries again when another edit came first.
│       │   ├── architecture_workspace.py         Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk.
│       │   ├── attachment_materialize.py         Keeps each user's library of attached PDFs and their extracted markdown and images.
│       │   ├── attachments.py                    Takes chat uploads and references to files and project PDFs, and gives their text for the model.
│       │   ├── c4_service.py                     Client for the local diagram service (`src/c4`), which parses, lays out and edits LikeC4 architecture sources.
│       │   ├── canvas_store.py                   Stores canvases that several pages edit at once: applies their mutations and keeps the log others catch up from.
│       │   ├── chat_store.py                     Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them.
│       │   ├── document_library.py               What the API says about a document by its path alone, and which stored document a path names.
│       │   ├── document_service.py               Creates, writes, moves and renames notes and project documents while keeping every reference to them in step.
│       │   ├── extract_queue.py                  Background queue that extracts attached PDFs to markdown with MinerU, one at a time.
│       │   ├── mineru.py                         Extracts one PDF to markdown and images with MinerU, on this machine or on the server `MINERU_SERVER_URL` names.
│       │   ├── project_rename.py                 Rewrites every stored reference in one transaction when a project is renamed or a document moves.
│       │   ├── project_store.py                  Reads and changes the project catalog and each project's state: cards, chat tabs, referenced files, rename, delete.
│       │   ├── pyproject.toml                    ?
│       │   ├── references.py                     Deletes derived data such as library PDFs, annotation canvases and uploads once no stored item uses them.
│       │   ├── sandbox_store.py                  Reads and deletes the records older chats have of sandbox runs, to know which stored files they use.
│       │   ├── share_links.py                    Share links: a revocable secret granting one stored resource of its owner to whoever holds it.
│       │   ├── workbench.py                      Defines where workbench documents lie on disk and which file endings the workbench edits.
│       │   └── workbench_links.py                Remembers which agent threads belong to each workbench file or LaTeX project folder of a user.
│       ├── factory_client/                       The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.
│       │   ├── __init__.py                       ?
│       │   ├── factory_agent_sessions.py         Finds the files and engine threads the factory recorded for an agent's session. Reads files: call it in a thread.
│       │   ├── factory_changes.py                Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll
│       │   ├── factory_cli.py                    Runs the agent factory's actions for the backend, one `factory` command process per call.
│       │   ├── factory_images.py                 Stores images attached to a factory task or message where the coding agent can open them.
│       │   ├── factory_revert.py                 Reverts a merged factory task's commit in its repository, so deleting the task also removes its code.
│       │   ├── factory_supervisors.py            Finds which sessions started a factory wave or have a factory scout or explainer working for them
│       │   ├── factory_task_code.py              Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree.
│       │   ├── factory_workspaces.py             The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release
│       │   ├── generated_models.py               What the agent factory answers and its agents hand over.
│       │   ├── mounted_repositories.py           Registers the git repositories the user mounted with the factory, so that their setup form and board work at once.
│       │   ├── plan_starts.py                    Background sweep that lets the factory resume missed work: due plans and finding explainers.
│       │   └── pyproject.toml                    ?
│       ├── foundation/                           Small helpers without knowledge of the app: running git, locks, safe file writes, text merging, child processes.
│       │   ├── __init__.py                       ?
│       │   ├── addresses.py                      The app's ports and loopback addresses, as `deploy/addresses.json` of this checkout defines them.
│       │   ├── atomic_write.py                   Replaces a file on disk in one step, so readers never see half-written content.
│       │   ├── background.py                     Periodic background work: how a job repeats, and how all jobs start and stop together.
│       │   ├── clock.py                          Gives the current UTC time as an ISO 8601 text.
│       │   ├── cron.py                           Five-field cron expressions (minute, hour, day of month, month, day of week) as slots on the clocks of a timezone.
│       │   ├── file_lock.py                      Locks that hold across processes, for work the backend's several workers must not do at once.
│       │   ├── git.py                            The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree.
│       │   ├── git_worktree.py                   Manages git clones and their worktrees: clone, list, create, remove, and delete branches.
│       │   ├── heavy_jobs.py                     Runs PDF parsing as separate processes in their own Python environment.
│       │   ├── json_io.py                        Defines how the app writes and parses its stored JSON documents.
│       │   ├── llm_json.py                       Pulls the JSON object out of a model's answer that wraps it in code fences or prose.
│       │   ├── machine_settings.py               This machine's settings (`packages/machine-settings`) for Python code. Needs `bun` on PATH.
│       │   ├── mime.py                           Guesses the content type of a file from its name and lists which file endings count as images.
│       │   ├── naming.py                         Turns titles into short slugs and checks that a name is safe as a single folder or file name.
│       │   ├── perf.py                           Gives app code the performance recorder that lives outside `src/`.
│       │   ├── process_owner.py                  Decides what programs the backend starts for a user inherit from it, and ends those it marked as its own
│       │   ├── pyproject.toml                    ?
│       │   ├── text_merge.py                     Merges two edited versions of a text with their original, and decides what a save made from an older text stores.
│       │   ├── ttl_cache.py                      A small in-memory cache that keeps one computed value for a fixed number of seconds.
│       │   └── upstream.py                       Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer.
│       ├── host_files/                           Reads, lists, watches and writes the host's files and mounted folders, and builds LaTeX projects.
│       │   ├── __init__.py                       ?
│       │   ├── checkout_watch.py                 Watches git checkouts and reports changes of their git state and further saves of changed files.
│       │   ├── disk_files.py                     Writes files in the mounted folders and records each change for the user's other devices.
│       │   ├── file_roots.py                     The mounted host folders of a user: which they are, what lies in them and which paths may be read or written.
│       │   ├── file_roots_repository.py          Stores which folders a user has mounted and which they unmounted, as database rows per user.
│       │   ├── file_search.py                    Fuzzy search over the names and paths of all mounted files, run on the host for clients that cannot rank them all.
│       │   ├── file_walk.py                      Lists a folder's files the way git would ignore them, for the file tree, file lists and search.
│       │   ├── file_watch.py                     Reports changed files live from a set of watched files and folders that the caller can swap at any time.
│       │   ├── git_diff.py                       Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions.
│       │   ├── host_access.py                    Decides which host files privileged logins may open outside their mounted folders: all but secrets and system folders.
│       │   ├── latex.py                          Builds LaTeX documents with latexmk and finds the root document of a LaTeX project.
│       │   ├── latex_references.py               Repoints the references a LaTeX project holds to a file that was renamed.
│       │   ├── latex_templates.py                LaTeX template sets in `templates/latex`: Beamer presentations with ready-made slides, and plain documents such as…
│       │   ├── os_theme.py                       Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours
│       │   ├── project_folder.py                 Which folder on disk is a project's: the one the user linked, else the mount named like the project's slug.
│       │   ├── pyproject.toml                    ?
│       │   ├── synctex.py                        SyncTeX lookups between a built PDF and its LaTeX sources, in both directions.
│       │   ├── tex_source.py                     Plain-text helpers for LaTeX sources: comments, beamer frames, image placeholders and words. Line numbers are 1-based.
│       │   └── wiki_links.py                     Turns Obsidian-style markdown into standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted…
│       ├── host_programs/                        Runs the host programs the browser works with: terminal processes, Neovim, Jupyter and project plugins.
│       │   ├── __init__.py                       ?
│       │   ├── jupyter.py                        Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach.
│       │   ├── jupyter_service.py                Lets every backend worker use the one Jupyter service over its Unix socket.
│       │   ├── neovim_rpc.py                     Minimal client for talking to a running Neovim over its RPC socket, in both directions
│       │   ├── neovim_session.py                 Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app.
│       │   ├── neovim_setup.lua                  Ties the embedded Neovim's saves, yanks, clipboard and keys to the app over an RPC channel. One chunk that reads its…
│       │   ├── plugin_runner.py                  Runs one plugin's `server.py` in its project's Python, and checks a plugin folder from the command line.
│       │   ├── plugin_service.py                 A backend worker's access to the plugin host all workers share, over the plugin service's Unix socket.
│       │   ├── plugins.py                        Finds project plugins and runs each plugin's server as a process while it is in use.
│       │   ├── pty_process.py                    A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.
│       │   └── pyproject.toml                    ?
│       ├── machine_sync/                         Keeps the user's machines in step, manages the Claude accounts Pi uses and chooses a machine for a job.
│       │   ├── __init__.py                       ?
│       │   ├── claude_accounts.py                Switches, adds and removes the owner's Claude subscriptions, of which Pi uses one at a time.
│       │   ├── claude_api_keys.py                API keys of the owner's Claude accounts: their credits pay for calls once every subscription is used up.
│       │   ├── login_sync.py                     Pi's logins, the same on every host of the network: the newest login of a provider wins.
│       │   ├── machines.py                       Knows the user's machines and reserves one of them for a heavy task.
│       │   ├── pyproject.toml                    ?
│       │   ├── settings_sync.py                  Keeps a user's settings, model choices and system prompts the same on every host.
│       │   └── usage_sync.py                     Token usage of the user's other hosts: each host copies the others' records, so the usage dashboard counts them all.
│       ├── model_access/                         The backend's access to language models: model calls, the model catalogue, stored prompts and usage figures.
│       │   ├── __init__.py                       ?
│       │   ├── completions.py                    Runs the backend's model calls through genai-host's OpenAI-compatible gateway and builds their messages and images.
│       │   ├── genai_host.py                     The backend's HTTP client of genai-host: its address and token and its typed calls of genai-host's routes.
│       │   ├── generated_models.py               What genai-host answers.
│       │   ├── model_provider_store.py           Stores a user's model providers, default helper models and the order of the model tabs.
│       │   ├── ollama_models.py                  Makes the installed Ollama chat models known to Pi, whose provider `ollama` then serves them to chats.
│       │   ├── pi_models.py                      Lists the models Pi serves through genai-host and translates stored model ids to theirs.
│       │   ├── pi_models_json.py                 Safely edits the provider list in Pi's model configuration file, `models.json`
│       │   ├── pi_session_files.py               Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts.
│       │   ├── prompt_store.py                   The user's stored chat prompts: Markdown with YAML frontmatter, in which `{{name}}` includes a shared block.
│       │   ├── provider_usage.py                 Answers how much of each model subscription's quota is used, from genai-host.
│       │   ├── pyproject.toml                    ?
│       │   ├── reasoning_levels.py               Which levels of reasoning effort a model accepts, and how a completion asks for one.
│       │   └── usage_report.py                   Counts tokens and cost from every coding harness's session files for the usage dashboard.
│       ├── previews/                             Runs extra copies of the app: previews of factory tasks and workspaces, and warm copies that agents claim.
│       │   ├── __init__.py                       ?
│       │   ├── app_slots.py                      A pool of warm running copies of the app whose code is switched to whichever agent's worktree claims one.
│       │   ├── factory_preview.py                Runs on-demand previews of a factory task's code and of the commit a wave's reviewer looks at.
│       │   ├── preview_cleanup.py                Background sweeps that stop idle previews and drop those of ended workspaces, removed tasks or old age.
│       │   ├── preview_plans.py                  Fills a running preview with a safe copy of the owner's current plans for trying the plan views.
│       │   ├── preview_runtime.py                Starts and stops a preview's processes, ports, database and state, whatever kind of preview it is.
│       │   ├── pyproject.toml                    ?
│       │   └── workspace_preview.py              Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there.
│       ├── storage/                              Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema.
│       │   ├── __init__.py                       ?
│       │   ├── asset_store.py                    Stores the app's binary content (uploads, PDFs, drawings) in PostgreSQL, addressed by a logical path.
│       │   ├── changes.py                        Records what changed in each user's data, so that the user's other devices can catch up.
│       │   ├── data_store.py                     Defines the storage contract for the app's files: what a store must offer, its errors and its key rules.
│       │   ├── database_copy.py                  Copies a PostgreSQL database under a new name on the same server, for previews that work on real data.
│       │   ├── db_schema.py                      Apply checksum-protected PostgreSQL schema steps.
│       │   ├── identity_store.py                 Maps a trusted login name to its database user and keeps track of the user's browser devices.
│       │   ├── json_docs.py                      Reads and writes JSON documents by storage key, with metadata kept beside them.
│       │   ├── postgres_data_store.py            Keeps a user's documents as rows in PostgreSQL, behind the app's storage interface.
│       │   ├── postgres_pool.py                  The process's PostgreSQL connection pool, which records slow statements, and listening to a NOTIFY channel.
│       │   ├── pyproject.toml                    ?
│       │   ├── storage_namespace.py              The storage keys of everything the app keeps in the database: one constant or function per kind of content.
│       │   └── user_settings.py                  The settings that follow a user to every device. Only what the user changed is stored, the frontend knows the defaults.
│       └── threads/                              Manages agent threads: who owns them, how they are started and configured, their workspaces and chats beside files.
│           ├── __init__.py                       ?
│           ├── decision_asks.py                  Stores agents' questions to the owner and decisions taken for them, and delivers answers and corrections back.
│           ├── engine.py                         The backend's one client of the agent engine, which it reaches through genai-host over HTTP.
│           ├── factory_agents_migration.py       One-time migration that hides the factory agents an older factory listed in a file, so they are not adopted as threads.
│           ├── factory_sessions.py               A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app.
│           ├── own_threads.py                    Which threads this backend may change: a preview only those it created.
│           ├── pi_pastes.py                      Stores videos pasted into an agent chat inside the session's folder so the agent can look at them
│           ├── pyproject.toml                    ?
│           ├── repository_index.py               Keeps the list of folders on the host where a coding session may start.
│           ├── review_translations.py            A review's findings in plain language for the user, by the cheap model (contract finding-translation).
│           ├── scheduled_tasks.py                Scheduled tasks: prompts that go to an agent thread on a cron schedule, at an interval or once.
│           ├── secret_allow_list.py              The owner's file of secrets that agents' tools may use by name without asking; an edit applies at once.
│           ├── spare_threads.py                  Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process.
│           ├── task_scheduler.py                 Runs the scheduled tasks: starts what is due and follows each run's turn to its end.
│           ├── thread_configs.py                 Each agent thread's configuration record: its role, its agent and where it deviates from the defaults of its place.
│           ├── thread_imports.py                 Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt.
│           ├── thread_owners.py                  Records which user owns which agent thread and which threads the user's lists show.
│           ├── thread_secrets.py                 Secrets an agent thread asks the user for, answered with a reference into Bitwarden or 1Password or with a value.
│           ├── thread_sends.py                   Sends a user's message or harness command to a thread after everything the app adds before its turn.
│           ├── thread_shell.py                   Shell commands the user runs in an agent thread with `!` or `!!`; the output of `!` goes to the agent with the next…
│           ├── thread_tool_status.py             What tool servers tell the user in an agent thread: status lines, which stay until replaced, and passing notices.
│           ├── thread_ui_parts.py                Output of an agent thread that people see beside its transcript: tool output, plots, widgets and `!` runs.
│           ├── thread_workspaces.py              Ties agent threads to factory workspaces and decides in which folder, and whether, each turn may run.
│           ├── user_threads.py                   Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed.
│           ├── workbench_chats.py                The agent chats beside a workbench file: opens, resumes and lists them, each an agent thread linked to its file.
│           ├── workspace_follow_up_store.py      Stores what the backend still has to do for a thread's workspace, and holds the locks its steps run under.
│           ├── workspace_follow_ups.py           Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones.
│           └── workspace_reviews.py              Keeps every review round of a session's workspace, what became of its findings and their plain-language version
├── templates/                                    Texts and documents the app starts from: LaTeX templates, selectable chat prompts and prompts for document agents.
│   ├── latex/                                    Starting templates for the LaTeX documents users create in the app: draft talks, polished slide decks and letters.
│   │   ├── AGENTS.md                             Rules for changing the LaTeX template sets: what a set contains, how slides are named and what to rebuild.
│   │   ├── draft/                                LaTeX template for drafting a talk: plain slides that settle the content before any design work.
│   │   │   ├── STYLE.md                          Guide for the agent while a slide deck is a draft: settle the story with the user, leave layout alone.
│   │   │   ├── beamerthemedraft.sty              Plain slide theme for drafting a talk, with placeholders for planned visuals and open questions.
│   │   │   ├── skeleton.tex                      Starting document of a new draft slide deck: title, agenda, two chapters and a closing line.
│   │   │   └── template.toml                     Registers the draft slide deck as a template: its name in the app and the theme file a new deck gets.
│   │   ├── letter/                               LaTeX template for German business letters (DIN 5008) with the sender's details already filled in.
│   │   │   ├── layout.lco                        Design of the letter template: one font, sender block at the top right, no fold marks or lines.
│   │   │   ├── sender.lco                        Sender details printed on every new letter: name, address, phone, mail, place and signature.
│   │   │   ├── skeleton.tex                      Starting document of a new German business letter: recipient, subject, greeting, text and closing.
│   │   │   └── template.toml                     Registers the letter as a template: its name in the app and the design and sender files a new letter gets.
│   │   ├── presentation/                         LaTeX template for polished slide decks: the theme, ready-made slide patterns and the guide for using them.
│   │   │   ├── STYLE.md                          Guide for building slides in the presentation theme: which slide pattern to use when, and the design rules.
│   │   │   ├── beamerthemepresentation.sty       The polished slide theme: colours, fonts, agenda and chapter slides, and the macros every slide pattern uses.
│   │   │   ├── example.tex                       Generated example deck that shows every slide pattern of the presentation theme once.
│   │   │   ├── primitives/                       Library of ready-made example slides for LaTeX presentations, grouped by what a slide has to show.
│   │   │   │   ├── figures/                      Ready-made LaTeX slides built around an image or a chart: full-page, annotated, compared or as proof of a claim.
│   │   │   │   │   ├── 01-fullbleed.tex          Slide pattern: one image fills the whole slide, with a short claim on a band at the lower left.
│   │   │   │   │   ├── 02-evidence.tex           Slide pattern: a claim in words on the left, the figure, table or chart that proves it on the right.
│   │   │   │   │   ├── 03-annotated.tex          Slide pattern: numbered markers on a figure with matching notes beside it, revealed one by one.
│   │   │   │   │   ├── 04-chart.tex              Slide pattern: a line chart with labels at the line ends and one series in the accent colour.
│   │   │   │   │   ├── 05-bars.tex               Slide pattern: a few named values as horizontal bars, with one bar in the accent colour.
│   │   │   │   │   └── 06-figrow.tex             Slide pattern: equally sized images side by side for comparison, one caption each.
│   │   │   │   ├── numbers/                      Ready-made LaTeX slides whose message is a number or an equation: key figures, one large value, explained formulas.
│   │   │   │   │   ├── 01-hero.tex               Slide pattern: one very large number with a line saying what it measures.
│   │   │   │   │   ├── 02-keyfigures.tex         Slide pattern: two or three key numbers side by side, optionally with a bar against a reference.
│   │   │   │   │   ├── 03-keyequation.tex        Slide pattern: one large equation with every term named below it and one term highlighted.
│   │   │   │   │   └── 04-equations.tex          Slide pattern: two or three related equations as rows, each with its name on the left.
│   │   │   │   ├── process/                      Ready-made LaTeX slides for things that unfold over time: a sequence of steps and a project timeline.
│   │   │   │   │   ├── 01-steps.tex              Slide pattern: a sequence of numbered steps on one rail, moving on one step per click.
│   │   │   │   │   └── 02-gantt.tex              Slide pattern: a project timeline with task bars, milestones and a mark for today.
│   │   │   │   ├── tables/                       Ready-made LaTeX slides that compare options in a table, by measured values or by ratings against criteria.
│   │   │   │   │   ├── 01-datatable.tex          Slide pattern: a table of options against measured values, with the winning row tinted.
│   │   │   │   │   └── 02-decision.tex           Slide pattern: options rated against criteria with filled circles, ending in when to pick each.
│   │   │   │   └── text/                         Ready-made LaTeX slides that make their point in words: bullet list, idea cards, a single statement, references.
│   │   │   │       ├── 01-bullets.tex            Slide pattern: a short bullet list of causes and their effects.
│   │   │   │       ├── 02-cards.tex              Slide pattern: two to four parallel ideas as cards of equal height, each with a few short points.
│   │   │   │       ├── 03-statement.tex          Slide pattern: one large sentence alone on the slide, for a thesis or a quote.
│   │   │   │       └── 04-references.tex         Slide pattern: the full reference for every source named on the slides, up to six per slide.
│   │   │   ├── skeleton.tex                      Starting document of a new polished slide deck: title, agenda, two placeholder chapters and a closing sentence.
│   │   │   └── template.toml                     Registers the presentation template: its name, theme file, image macro and the groups of slide patterns.
│   │   └── render.py                             Command that builds the example deck and the slide preview images of every presentation template set.
│   ├── prompts/                                  The system prompts a user can choose for a chat, each setting how the model answers: as tutor, critic, article writer.
│   │   ├── _blocks/                              Text passages that chat prompts insert: teaching style, answer format, emoji use and wiki structure.
│   │   │   ├── didactics.md                      Shared prompt text on how to teach: intuition first, core concepts, correct but simple, takeaways at the end.
│   │   │   ├── format-emoji.md                   Shared prompt text that allows a few emojis with fixed meanings in answers.
│   │   │   ├── format-general.md                 Shared prompt text on answer format: Obsidian Markdown, LaTeX for math, no opening phrases.
│   │   │   └── wiki-style.md                     Shared prompt text on wiki structure: overview first, table of contents, then sections that go deeper.
│   │   ├── _order                                Lists the chat's selectable system prompts in their order, one prompt file name per line.
│   │   ├── advisor.md                            Chat prompt "Advisor": a blunt strategic critic that tests ideas and plans against evidence.
│   │   ├── article.md                            Chat prompt "Concept - Article": writes a wiki-style reference article to keep and reread.
│   │   ├── concept-in-depth.md                   Chat prompt "Concept - In-Depth": explains a topic as one continuous lesson from intuition to mastery.
│   │   ├── empty.md                              Chat prompt "<empty prompt>": the choice to chat without instructions from a prompt.
│   │   ├── feynman.md                            Chat prompt "Feynman": plays a sceptical student while the user explains a concept, to expose gaps.
│   │   ├── quick-overview.md                     Chat prompt "Quick Overview": the shortest answer that still gives a correct picture of a topic.
│   │   └── tutor.md                              Chat prompt "Tutor": guides a learner to the answer with one question and one hint per turn.
│   ├── thread/                                   ?
│   │   └── diagrams.md                           ?
│   └── workbench/                                Instructions for the AI agents that work beside an open document in the app, one prompt per document type.
│       ├── canvas.md                             Instructions for the agent that answers questions about a whiteboard canvas beside it.
│       ├── latex.md                              Instructions for the agent that edits a LaTeX project beside its live PDF: papers, slide decks and letters.
│       ├── markdown.md                           Instructions for the agent that edits a Markdown document, Mermaid diagram or mind map beside it.
│       ├── notebook.md                           Instructions for the agent that edits a Jupyter notebook while the user runs it in the browser.
│       └── pdf.md                                Instructions for the agent that answers questions about a PDF from its extracted text.
└── ty-baseline.json                              ?
```

## Entry points

- [`.githooks/pre-commit`](map/.githooks/pre-commit.md) — Git runs it before each commit
- [`.github/workflows/desktop.yml`](map/.github/workflows/desktop.yml.md) — App release builds
- [`AGENTS.md`](map/AGENTS.md.md) — Working rules and documentation index for agents
- [`README.md`](map/README.md.md) — Introduction and local setup for people
- [`deploy/gigachad-bot-genai-host.service`](map/deploy/gigachad-bot-genai-host.service.md) — Production genai-host service
- [`deploy/gigachad-bot-pi-engine.service`](map/deploy/gigachad-bot-pi-engine.service.md) — Pi engine service
- [`deploy/gigachad-bot-preview-gate.service`](map/deploy/gigachad-bot-preview-gate.service.md) — Production preview gate service
- [`deploy/gigachad-bot.service`](map/deploy/gigachad-bot.service.md) — Production backend service
- [`deploy/install-systemd-service.sh`](map/deploy/install-systemd-service.sh.md) — Service installation, run by hand, or by redeploy.sh while genai-host's former unit is still installed
- [`deploy/tailscale-serve.sh`](map/deploy/tailscale-serve.sh.md) — Tailnet access setup, run by hand for production and by run-backend.sh --tailscale in development
- [`factory/gates.sh`](map/factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](map/factory/preview.sh.md) — Review preview of a wave, called by the factory
- [`genai-host/src/engine/piService.ts`](map/genai-host/src/engine/piService.ts.md) — Pi engine keeper process
- [`genai-host/src/server.ts`](map/genai-host/src/server.ts.md) — genai-host service
- [`packages/agent-factory/package.json`](map/packages/agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension
- [`packages/agent-factory/scripts/answer-samples.ts`](map/packages/agent-factory/scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/tool-sizes.ts`](map/packages/agent-factory/scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role
- [`packages/agent-factory/src/actions/factory-tool.ts`](map/packages/agent-factory/src/actions/factory-tool.ts.md) — The `factory` tool call of the supervisor and of every agent role with factory actions, such as coder or orchestrator
- [`packages/agent-factory/src/actions/namespaces.ts`](map/packages/agent-factory/src/actions/namespaces.ts.md) — Every factory action as one table, callable by name with JSON parameters
- [`packages/agent-factory/src/agent-call.ts`](map/packages/agent-factory/src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/agents/scout-runner.ts`](map/packages/agent-factory/src/agents/scout-runner.ts.md) — Detached process of one scout: `bun scout-runner.ts <scout dir>`
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](map/packages/agent-factory/src/agents/tool-server-runner.ts.md) — Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client
- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](map/packages/agent-factory/src/base/machine-sampler-runner.ts.md) — Process of the machine sampler, started with bun by the factory itself
- [`packages/agent-factory/src/cli.ts`](map/packages/agent-factory/src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/pi/index.ts`](map/packages/agent-factory/src/pi/index.ts.md) — The agent factory's extension, loaded by Pi into a session
- [`packages/agent-factory/src/plan/architect-runner.ts`](map/packages/agent-factory/src/plan/architect-runner.ts.md) — Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval
- [`packages/agent-factory/src/release.ts`](map/packages/agent-factory/src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status <repo>`
- [`packages/agent-factory/src/task/runner.ts`](map/packages/agent-factory/src/task/runner.ts.md) — Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`
- [`packages/agent-factory/src/wave/release-promotion.ts`](map/packages/agent-factory/src/wave/release-promotion.ts.md) — Background process that runs one promotion of the factory release
- [`packages/agent-factory/src/wave/wave-runner.ts`](map/packages/agent-factory/src/wave/wave-runner.ts.md) — The wave runner process: `bun wave-runner.ts <wave id>`, spawned detached by a poke of the wave
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](map/packages/agent-factory/src/workspace/target-moved-runner.ts.md) — Detached process that syncs the dependents of a moved target branch
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](map/packages/agent-factory/src/workspace/workspace-land-runner.ts.md) — Detached process of one workspace landing
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](map/packages/agent-factory/src/workspace/workspace-review-runner.ts.md) — Detached process of one workspace review
- [`packages/completion-bridge/src/conformance/index.ts`](map/packages/completion-bridge/src/conformance/index.ts.md) — Package entry `completion-bridge/conformance`: the suite an adapter's tests run
- [`packages/completion-bridge/src/index.ts`](map/packages/completion-bridge/src/index.ts.md) — Package entry `completion-bridge`: the contract
- [`packages/completion-bridge/src/pi/index.ts`](map/packages/completion-bridge/src/pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge
- [`packages/harness-bridge/src/conformance/index.ts`](map/packages/harness-bridge/src/conformance/index.ts.md) — `harness-bridge/conformance`: the test kit an engine adapter's own tests run
- [`packages/harness-bridge/src/index.ts`](map/packages/harness-bridge/src/index.ts.md) — Main entry of the package: engine contract, agents, roles, places, skills, connectors, library and login kinds
- [`packages/harness-bridge/src/messagePools/index.ts`](map/packages/harness-bridge/src/messagePools/index.ts.md) — Agent-to-agent messaging
- [`packages/harness-bridge/src/pi/index.ts`](map/packages/harness-bridge/src/pi/index.ts.md) — Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine
- [`packages/harness-bridge/src/pi/service/main.ts`](map/packages/harness-bridge/src/pi/service/main.ts.md) — Pi service process, launched by the engine's client
- [`packages/harness-bridge/src/tools/index.ts`](map/packages/harness-bridge/src/tools/index.ts.md) — The tool server kit, imported as `harness-bridge/tools`
- [`packages/memory-store/apps/repo-map-explorer/src/main.rs`](map/packages/memory-store/apps/repo-map-explorer/src/main.rs.md) — The repo-map explorer desktop app
- [`packages/memory-store/ts/changelog/index.ts`](map/packages/memory-store/ts/changelog/index.ts.md) — Library import `memory-store/changelog`
- [`packages/memory-store/ts/cli/main.ts`](map/packages/memory-store/ts/cli/main.ts.md) — The `memory-store` command
- [`packages/memory-store/ts/exploration/index.ts`](map/packages/memory-store/ts/exploration/index.ts.md) — Library `memory-store/exploration`
- [`packages/memory-store/ts/index.ts`](map/packages/memory-store/ts/index.ts.md) — The memory-store library, imported as `memory-store`
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](map/packages/memory-store/ts/repo_map/analysis/worker.ts.md) — Parse worker thread, started by the worker pool
- [`packages/memory-store/ts/repo_map/cli.ts`](map/packages/memory-store/ts/repo_map/cli.ts.md) — The `repo-map` command line
- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](map/packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service.md) — Permanent map viewer service
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](map/packages/memory-store/ts/repo_map/visualize/client.ts.md) — Browser client of the map viewer
- [`packages/memory-store/ts/user_memory/index.ts`](map/packages/memory-store/ts/user_memory/index.ts.md) — Library entry `memory-store/user-memory`
- [`pi-extensions/files.ts`](map/pi-extensions/files.ts.md) — Pi command `/files`
- [`pi-extensions/tool-server-wake.ts`](map/pi-extensions/tool-server-wake.ts.md) — Pi extension, installed as a user extension of terminal Pi
- [`redeploy.sh`](map/redeploy.sh.md) — Production deploy
- [`roles/coding.role.md`](map/roles/coding.role.md.md) — Role `coding`, for threads in the Pi tab
- [`roles/supervisor.role.md`](map/roles/supervisor.role.md.md) — Role `supervisor`
- [`roles/workbench-canvas.role.md`](map/roles/workbench-canvas.role.md.md) — Role `workbench-canvas`
- [`roles/workbench-latex.role.md`](map/roles/workbench-latex.role.md.md) — Role `workbench-latex`
- [`roles/workbench-markdown.role.md`](map/roles/workbench-markdown.role.md.md) — Role `workbench-markdown`
- [`roles/workbench-notebook.role.md`](map/roles/workbench-notebook.role.md.md) — Role `workbench-notebook`
- [`roles/workbench-pdf.role.md`](map/roles/workbench-pdf.role.md.md) — Role `workbench-pdf`
- [`run-backend.sh`](map/run-backend.sh.md) — Backend with its helper services
- [`run-frontend.sh`](map/run-frontend.sh.md) — Frontend development server
- [`run-genai-host.sh`](map/run-genai-host.sh.md) — genai-host launcher
- [`run-pi-engine.sh`](map/run-pi-engine.sh.md) — Pi engine launcher
- [`run-preview-gate.sh`](map/run-preview-gate.sh.md) — Preview gate launcher
- [`run.sh`](map/run.sh.md) — Development stack
- [`scripts/dev-db-from-prod.sh`](map/scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](map/scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`
- [`skills/gigachad-plugin/SKILL.md`](map/skills/gigachad-plugin/SKILL.md.md) — Skill `gigachad-plugin`, loaded by the coding role
- [`src/backend/install_deps.py`](map/src/backend/install_deps.py.md) — Command `python src/backend/install_deps.py`
- [`src/backend/jupyter_service.py`](map/src/backend/jupyter_service.py.md) — Jupyter service, started by `run-backend.sh` before the workers
- [`src/backend/plugin_service.py`](map/src/backend/plugin_service.py.md) — Plugin service, started by `run-backend.sh` before the workers
- [`src/backend/preview_gate.py`](map/src/backend/preview_gate.py.md) — Preview gate, run with uvicorn on port 30185
- [`src/backend/server.py`](map/src/backend/server.py.md) — Backend app
- [`src/c4/server.ts`](map/src/c4/server.ts.md) — The diagram service process (`node server.ts`), called by the Python backend
- [`src/desktop/src/main.rs`](map/src/desktop/src/main.rs.md) — The desktop program
- [`src/frontend/app/layout.tsx`](map/src/frontend/app/layout.tsx.md) — Root layout: the document every page of the frontend is rendered into
- [`src/frontend/app/m/canvas/page.tsx`](map/src/frontend/app/m/canvas/page.tsx.md) — Phone canvas page `/m/canvas?key=`
- [`src/frontend/app/m/canvases/page.tsx`](map/src/frontend/app/m/canvases/page.tsx.md) — Phone canvas list `/m/canvases`
- [`src/frontend/app/m/chat/page.tsx`](map/src/frontend/app/m/chat/page.tsx.md) — Phone chat page `/m/chat?file=`
- [`src/frontend/app/m/document/page.tsx`](map/src/frontend/app/m/document/page.tsx.md) — Phone document page `/m/document?path=`
- [`src/frontend/app/m/file/page.tsx`](map/src/frontend/app/m/file/page.tsx.md) — Phone file page `/m/file?kind=&path=`
- [`src/frontend/app/m/page.tsx`](map/src/frontend/app/m/page.tsx.md) — Phone UI start page `/m`
- [`src/frontend/app/m/sessions/page.tsx`](map/src/frontend/app/m/sessions/page.tsx.md) — Phone sessions list `/m/sessions`
- [`src/frontend/app/m/thread/page.tsx`](map/src/frontend/app/m/thread/page.tsx.md) — Phone agent thread page `/m/thread?id=`
- [`src/frontend/app/m/workbench/page.tsx`](map/src/frontend/app/m/workbench/page.tsx.md) — Phone document list `/m/workbench`
- [`src/frontend/app/page.tsx`](map/src/frontend/app/page.tsx.md) — Main app page `/`
- [`src/frontend/app/present/page.tsx`](map/src/frontend/app/present/page.tsx.md) — Presentation window `/present`
- [`src/frontend/app/share/page.tsx`](map/src/frontend/app/share/page.tsx.md) — Share link page `/share#<secret>`
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](map/src/frontend/features/editor/architecture/ArchitectureWindow.tsx.md) — Architecture editor window
- [`src/frontend/features/factory/FactorySurface.tsx`](map/src/frontend/features/factory/FactorySurface.tsx.md) — The factory tab
- [`src/frontend/features/latex/LatexWorkbench.tsx`](map/src/frontend/features/latex/LatexWorkbench.tsx.md) — Desktop LaTeX workbench tab
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](map/src/frontend/features/latex/present/PresentationWindow.tsx.md) — Presentation popup windows
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](map/src/frontend/features/mobile/workbench/DocumentScreen.tsx.md) — Phone page of a workbench document
- [`src/frontend/lib/client/index.ts`](map/src/frontend/lib/client/index.ts.md) — The frontend's data layer, `@/lib/client`
- [`src/frontend/package.json`](map/src/frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation
- [`templates/latex/render.py`](map/templates/latex/render.py.md) — Command `python templates/latex/render.py [set ...]`: rebuilds example decks and slide previews

## Pages

- [`.agents/`](map/.agents.md)
- [`.factory/`](map/.factory.md)
- [`.gitattributes`](map/.gitattributes.md)
- [`.githooks/`](map/.githooks.md)
- [`.github/`](map/.github.md)
- [`.gitignore`](map/.gitignore.md)
- [`.gitmodules`](map/.gitmodules.md)
- [`.python-version`](map/.python-version.md)
- [`.repomixignore`](map/.repomixignore.md)
- [`.vscode/`](map/.vscode.md)
- [`AGENTS.md`](map/AGENTS.md.md)
- [`CHANGELOG.md`](map/CHANGELOG.md.md)
- [`CONTEXT.md`](map/CONTEXT.md.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`PRODUCT.md`](map/PRODUCT.md.md)
- [`README.md`](map/README.md.md)
- [`agents/`](map/agents.md)
- [`bunfig.toml`](map/bunfig.toml.md)
- [`compose.yaml`](map/compose.yaml.md)
- [`conftest.py`](map/conftest.py.md)
- [`db/`](map/db.md)
- [`deploy/`](map/deploy.md)
- [`explorations/`](map/explorations.md)
- [`factory/`](map/factory.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`genai-host/`](map/genai-host.md)
- [`package.json`](map/package.json.md)
- [`packages/`](map/packages.md)
- [`perf/`](map/perf.md)
- [`pi-extensions/`](map/pi-extensions.md)
- [`pyproject.toml`](map/pyproject.toml.md)
- [`redeploy.sh`](map/redeploy.sh.md)
- [`roles/`](map/roles.md)
- [`run-backend.sh`](map/run-backend.sh.md)
- [`run-frontend.sh`](map/run-frontend.sh.md)
- [`run-genai-host.sh`](map/run-genai-host.sh.md)
- [`run-pi-engine.sh`](map/run-pi-engine.sh.md)
- [`run-preview-gate.sh`](map/run-preview-gate.sh.md)
- [`run.sh`](map/run.sh.md)
- [`scripts/`](map/scripts.md)
- [`skills/`](map/skills.md)
- [`src/`](map/src.md)
- [`templates/`](map/templates.md)
- [`ty-baseline.json`](map/ty-baseline.json.md)
