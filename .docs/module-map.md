# Module map

GigaChad Bot: a self-hosted personal workspace joining AI chats, coding agents and document editors in one app.

The app is built for one keyboard-first power user on a personal Linux machine, who reaches it in a browser, in its native app on Linux, Windows or Android, or on the phone. Beside the app, the repository holds the agent factory, which has coding agents build changes in the background and merges them; the factory also works on this repository itself. Its code is a package in `packages/`, while its agents' general prompts and the shapes of their results lie in `agents/`; it runs as an installed command from promoted releases, so a change to it takes effect there only after a promotion. `perf/` records how long the app's work takes and reports where time goes, and keeps the factory's figures and reviews for good.

One command, `run.sh`, starts the development stack; production runs from a git worktree of its own as system services, with the web frontend built as static files. The Pi engine, which holds the running agent threads (one agent conversation each), starts first, then genai-host, the local service for models and agent tools, then the Python backend with its database and helper services. The web frontend gets its data from the backend, which stores most user data in PostgreSQL (workbench documents and mounted folders are files on disk) and passes chat completions and agent threads on to genai-host. The engine is a service apart from genai-host, so a restart of genai-host or the backend does not end running threads; the exception is development without the engine's systemd unit, where `run.sh` starts the engine itself and stops the one it started when the backend ends. After factory work lands on the default branch, or when a timer finds what other hosts landed, `redeploy.sh` moves production to it, rebuilds the web UI where needed and restarts the services the change affects; a full deploy from the app's deploy button restarts the backend also when nothing changed.

## Boundaries

- The web frontend stays outside the root bun workspace (agents, genai-host, packages/*, perf, src/c4) and has its own npm install (package.json, AGENTS.md)
- The root launchers (run.sh and run-*.sh) take shell helpers or service addresses from deploy/, in development too
- The code of the agent factory, harness-bridge, memory-store and repo-map lives only in packages/, never in their archived former repositories (AGENTS.md)
- The Python backend may import src/lib, never the reverse (pyproject.toml)
- Development and production share the host's one Pi engine service, so a change to it reaches both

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
│   └── place.md                                  Sets what every agent thread in this repository gets, whatever its role: AGENTS.md and two analysis skills.
├── .factory/                                     What this repository adds to the agent factory, which has agents code changes in the background and merges them.
│   ├── .gitignore                                Keeps the factory folder's output directory `out/` out of git.
│   └── agents/                                   This repository's own instructions for the agent factory's coding and reviewing agents.
│       ├── coder.md                              Instructions for the coding agent that implements a factory task in this repository.
│       └── reviewer.md                           Instructions for the agent that reviews a factory task's change in this repository, read-only.
├── .gitattributes                                Tells Git to check out the repository's shell scripts with Unix line ends, also on Windows.
├── .githooks/                                    Git hooks of the repository: stops a commit whose generated frontend API types lag behind the backend.
│   └── pre-commit                                Git hook that refuses a commit whose generated frontend API types lag behind the backend's API schema.
├── .github/                                      GitHub's settings for this repository: publishing the app for Linux, Windows and Android and dependency updates.
│   ├── actions/                                  The repository's own GitHub actions: the shared setup of a machine that builds the app.
│   │   └── app-toolchain/                        GitHub action that sets up what one build of the app needs: system packages, Rust, the Tauri CLI and a crate cache.
│   │       └── action.yml                        GitHub action that prepares a runner for one app build: Rust, Tauri CLI, system packages, cache and web export.
│   ├── dependabot.yml                            Schedules weekly dependency update pull requests for the Python projects, the frontend and the bun workspace.
│   ├── scripts/                                  Script that publishes a built app as an update to the rolling GitHub release installed apps fetch from.
│   │   └── publish-app.sh                        Publishes one built app and its update manifest to the rolling GitHub release that installed apps update from.
│   └── workflows/                                GitHub automation that builds the app for Linux, Windows and Android and publishes the updates installed apps fetch.
│       └── desktop.yml                           Builds the desktop and phone apps for Linux, Windows and Android and publishes them as updates for installed apps.
├── .gitignore                                    Lists what git leaves out: local data, credentials, dependencies, build output and tool state.
├── .gitmodules                                   Declares the repository's one git submodule: the ambient backdrop package the frontend uses.
├── .python-version                               Pins the Python version used for the repository's virtual environment to 3.12.
├── .repomixignore                                Lists committed files left out when the repository is packed into one text for an agent (repomix).
├── .vscode/                                      Launch configuration for developers who open this repository in the Visual Studio Code editor.
│   └── launch.json                               Debugger launch settings for Visual Studio Code: run the open test file, or a Streamlit app.
├── AGENTS.md                                     The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
├── CHANGELOG.md                                  Generated log of what landed on the default branch, newest day first, telling what each change means for the user.
├── CONTEXT.md                                    The project's glossary: what memory, sessions, branches and worktrees mean, and which words to avoid.
├── DECISIONS.md                                  Generated log of the decisions behind the agent factory, memory store and repository map, with their reasons.
├── PRODUCT.md                                    Product brief: who the app is for, what it should feel like, and the design principles its interface follows.
├── README.md                                     Public introduction: what GigaChad Bot can do, how to run it locally, and where the deeper documents are.
├── agents/                                       Defines the agent factory's agents by their prompts and tools, and the shapes in which they hand over results.
│   ├── architect.md                              General prompt and built-in tools of the architect agent, which writes a plan's contracts and keeps plan links few.
│   ├── coder.md                                  General prompt and built-in tools of the coder agent, which builds one described change with its tests.
│   ├── contracts/                                Defines once the shapes in which agents hand over their results to the agent factory and other readers.
│   │   ├── architect-done.ts                     Defines what the architect hands over: decisions, contracts and reading per specification, the plan's commit message.
│   │   ├── code-findings.ts                      Defines how an exploring scout hands over the problems in the code that it wants recorded.
│   │   ├── coder-done.ts                         Defines the report a coder or documenter hands over when its work ends or is stopped, its commit message included.
│   │   ├── commit-message.ts                     Defines what agents are told about writing commit messages and changelog entries, with their shapes and size limits.
│   │   ├── contract.ts                           Defines what an agent's hand-over contract is and how a value is checked against it, strictly or tolerantly.
│   │   ├── finding-outcomes.ts                   Defines how a scout that judges recorded findings reports what became of each one it checked in the code.
│   │   ├── finding-translation.ts                Defines how a cheap model hands over a code review's findings in plain language for the user.
│   │   ├── index.ts                              Gathers all agent hand-over contracts, for the factory's tools and for the models Python code reads.
│   │   ├── orchestration-done.ts                 Defines how a wave's orchestrator closes a turn: what the wave builds, its decisions and what the owner meets.
│   │   ├── page-verdicts.ts                      Defines how a scout that checks repository map pages reports its verdict on each page and the errors found.
│   │   ├── rule-on-findings.ts                   Defines how a wave's orchestrator rules on review findings whose rejection the reviewer did not accept.
│   │   ├── shapes.ts                             Defines the shapes several hand-over contracts and factory answers share, such as review findings and severities.
│   │   ├── submit-report.ts                      Defines how a scout agent hands over its report, as one text.
│   │   ├── submit-verdict.ts                     Defines the verdict a reviewer agent hands over: findings, earlier ones settled, UI checks and a user report.
│   │   ├── wave-changelog.ts                     Defines what a wave's orchestrator hands over after review: changelog entry, commit message and summary for the user.
│   │   └── workflow-list.ts                      Defines how a scout hands over the list of a repository's workflows, from what triggers each to its result.
│   ├── documenter.md                             General prompt and built-in tools of the documenter agent, which writes documentation, prompts and other text.
│   ├── orchestrator.md                           General prompt of the orchestrator agent: how to cut a goal into contracts, tasks and tests for parallel coders.
│   ├── package.json                              Makes the agent definitions and their hand-over contracts a workspace package that the factory depends on.
│   ├── reviewer.md                               General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds.
│   └── scout.md                                  General prompt and read-only tools of the scout agent, which answers one concern about a codebase with a report.
├── bunfig.toml                                   Rules for bun installs of the workspace, and the test preload of a bun test run started at the root.
├── compose.yaml                                  Defines the PostgreSQL 17 container that holds the app's database, for development and production alike.
├── conftest.py                                   Shared pytest setup for every Python test: a clean environment, scratch folders and a database per parallel worker.
├── db/                                           Definition of the app's PostgreSQL database, which holds user content, settings and records about agent threads.
│   └── schema/                                   The app's PostgreSQL schema: a base step, then numbered SQL steps that add tables and change them.
│       ├── 0057_schema.sql                       The base of the database schema: creates every table of a new database, grouped by what they serve.
│       ├── 0058_follow_up_field_names.sql        Schema step that renames the fields of threads' stored pending follow-ups and worktree requests.
│       ├── 0059_model_default_keys.sql           Schema step that removes retired keys from each user's stored default models.
│       ├── 0060_drop_decision_asks.sql           Schema step that drops the unused table of agents' questions to the owner, if it holds none.
│       ├── 0061_drop_decided_entries.sql         Schema step that drops the unused table of decisions agents took for the owner, if it holds none.
│       ├── 0062_drop_unused_factory_parts.sql    Schema step that removes unused factory tables, if empty, and database columns nothing reads or writes.
│       ├── 0063_thread_log_entries.sql           What a session's agent told the user about its work, one row per report; the newest row heads the session's briefing.…
│       ├── 0064_claude_account_limits.sql        What the limit watch learned of each Claude account while Pi used it: Anthropic tells only the quota of the account in…
│       ├── 0065_thread_limit_waits.sql           Threads whose last turn failed on a used-up usage limit and that go on by themselves once there is quota again. Written…
│       ├── 0066_child_sessions.sql               Sessions an agent session started to work for it. Written only by `threads/child_sessions.py`.
│       ├── 0067_thread_topics.sql                The history of a session in topics: what the user reads of it once they have seen the reports. The agent rewrites a…
│       ├── 0068_stuck_follow_up_told.sql         The follow-up or worktree request, as it was stored, whose repeated failure the user was told of; NULL once a step…
│       ├── 0069_canvas_diagrams.sql              Canvases hold diagram shapes and the connections between them.
│       ├── 0069_vault_access.sql                 What agents may use from the owner's password managers: only references (`bw://`, `op://`), never a secret itself.…
│       ├── 0070_thread_read_at.sql               When the owner last read the thread: one that changed since is unread, and the inbox keeps a read one for 8 hours from…
│       ├── 0071_setting_changes_sync.sql         The change log also names the user settings that changed, so that open pages read them again. Only widens what is…
│       └── 0072_failed_merge_plan.sql            The turn the agent planned for after a merge that failed (`wake_notes` and `wakes_in_new_worktree` of its `follow_up`),…
├── deploy/                                       Runs the app in production: its system services, their launch scripts and access over the private network.
│   ├── addresses.json                            The one list of local addresses and ports of the app's services, for development, production and shared ones.
│   ├── gigachad-bot-backup.service               systemd service that runs one backup of production's database, started by its weekly timer.
│   ├── gigachad-bot-backup.timer                 systemd timer that starts the backup of production's database every Monday at 04:00.
│   ├── gigachad-bot-catch-up.service             One-shot systemd service that deploys on this host what other hosts landed.
│   ├── gigachad-bot-catch-up.timer               systemd user timer that regularly has this host deploy what other hosts landed.
│   ├── gigachad-bot-dev.service                  systemd user service that keeps the development stack of the main checkout running.
│   ├── gigachad-bot-genai-host.service           Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools.
│   ├── gigachad-bot-pi-engine.service            Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run.
│   ├── gigachad-bot-preview-gate.service         Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews.
│   ├── gigachad-bot.service                      Systemd user unit that keeps the production backend running and points it at production's genai-host.
│   ├── install-systemd-service.sh                Installs and enables the production user services, or on request the development one, without starting them.
│   ├── lib.sh                                    Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, addresses.
│   ├── load-env.sh                               Loads gigachad's environment file into the script that sources it, without overriding variables already set.
│   ├── run-production-genai-host.sh              Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher.
│   └── tailscale-serve.sh                        Opens a local port to the private Tailnet over HTTPS, for the backend or the preview gate.
├── explorations/                                 Keeps exploration material in the repository, among it the stored findings of one on testing and merging cost.
│   ├── code-cleanup-factory.md                   A clean-up plan for the agent factory's code that was set aside unbuilt: its goals, conditions and leads.
│   └── test-and-merge-cost/                      Stored records and findings of one exploration, named for what testing and merging cost.
│       └── .memory_store                         Marker that makes this exploration's folder a store of the memory-store library.
├── factory.yaml                                  Tells the agent factory how to handle this repository: hooks, checks, protected files, previews and claimable apps.
├── factory/                                      Scripts that check a change to this repository and start a preview of it, for developers and the agent factory.
│   ├── gates.sh                                  The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
│   ├── import_packages.py                        Custom import rule that checks the Python library's packages only import what their declared list allows.
│   ├── preview.sh                                Starts and stops the app copy the factory's final review checks, and feeds previews with plans and sample findings.
│   ├── preview_factory.py                        Stand-in for the factory command inside a preview, so that it can change only the data fed into that preview.
│   ├── preview_findings.ts                       Writes made-up findings into a running preview so that its findings overview can be judged on realistic entries.
│   ├── preview_sample_plan.py                    Gives a claimed app a made-up factory plan of its sample repository, so that its factory views have content.
│   ├── preview_sample_plan.ts                    Writes the records of a sample plan with a merged, a running and a blocked wave, for a claimed app to show.
│   ├── preview_samples/                          Made-up sample files that a claimed app holds, so that agents can check how the app shows each kind of file.
│   │   ├── conversion-analysis.ipynb             Made-up notebook on temperature scales that a claimed app holds, to check how the app shows notebooks.
│   │   ├── temperature-handbook.md               Long made-up Markdown document that a claimed app holds, to check how the app shows and scrolls Markdown.
│   │   └── temperature-scales.tex                Small made-up LaTeX article that a claimed app holds, to check the LaTeX view and its PDF build.
│   ├── preview_seed.py                           Fills a claimed app with sample content before it starts, so that a UI check finds one example of each kind.
│   └── suite_times.py                            Measures how long each test suite of a check run takes and prints a report of the slowest tests and files.
├── genai-host/                                   The local service that gives the Python backend language models, agent threads, agent tools and user memory.
│   ├── bunfig.toml                               Bun settings for genai-host that give each test run a temporary folder of its own.
│   ├── extensions/                               Add-ons loaded into the app's agent threads for language models, what is remembered about the user, and notes.
│   │   ├── gateway-provider.ts                   Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys.
│   │   ├── user-memory.ts                        Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt.
│   │   └── zettelkasten.ts                       Pi extension that lets an agent's file tools open note paths and marks notes the agent changed as unread.
│   ├── package.json                              Package manifest of genai-host: its dependencies and its start, test and type-check commands.
│   ├── src/                                      Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory.
│   │   ├── answer-schemas.ts                     The shapes of the answers genai-host gives the backend, from which the backend's Python models are generated.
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
│   │   ├── json.ts                               Shared helpers of genai-host for checking JSON values, naming caught errors and safely keeping small state files.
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
│   │   │   ├── childSessions.ts                  The tools with which a session starts child sessions, messages and lists them; the backend runs them and wakes the…
│   │   │   ├── deps.ts                           Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend.
│   │   │   ├── edits.ts                          Applies an agent's exact text replacements to a text it wrote earlier, so it need not send the whole text again.
│   │   │   ├── findings.ts                       The agent tool by which a thread's agent reports a problem it noticed, stored with the repository's findings.
│   │   │   ├── host.ts                           Starts the MCP tool server that gives agent threads gigachad's own tools, and runs the tools' lifecycle hooks.
│   │   │   ├── htmlToMarkdown.ts                 Worker thread that turns the HTML page it is started with into Markdown of the page's readable content. Posts the…
│   │   │   ├── index.ts                          The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool.
│   │   │   ├── intercom.ts                       Decides which agent sessions can message each other through the `intercom` tool, and opens the store of their messages.
│   │   │   ├── memory.ts                         The agent tools for the user's long-term memory: browse, read, remember and edit topics.
│   │   │   ├── passkeyAuthenticator.ts           Signs in or registers with a passkey in a running Chrome: a virtual authenticator exists only while one button of the…
│   │   │   ├── passkeys.ts                       The `use_passkey` and `create_passkey` tools: the user approves, the thread's browser signs, the agent never gets a key.
│   │   │   ├── plot.ts                           The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user.
│   │   │   ├── plugins.ts                        The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use.
│   │   │   ├── preview.ts                        The agent tool that opens a file of the thread's working directory in the user's file panel.
│   │   │   ├── process.ts                        The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.
│   │   │   ├── publicFetch.ts                    Fetches a URL from public internet addresses only, so a caller cannot reach this machine or its networks through it.
│   │   │   ├── runners.ts                        The agent tools that reserve a place for a job on one of the user's machines and tell the agent how to run it there.
│   │   │   ├── schedule.ts                       The agent tools that create, list and delete the user's scheduled tasks, which the backend keeps and runs.
│   │   │   ├── secrets.ts                        The agent tools that ask the user for a secret and list the secret names a role may use, never showing values.
│   │   │   ├── subagents.ts                      The `spawn_subagent` tool of app threads: a hidden session on the thread's folder for one task, over harness-bridge's…
│   │   │   ├── web.ts                            The agent tools for searching the web and reading a web page as Markdown.
│   │   │   ├── widget.ts                         The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it.
│   │   │   ├── workspace.ts                      The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in.
│   │   │   └── zettelkasten.ts                   The agent tools that search the user's notes (zettelkasten) and write new ones.
│   │   └── zettelkasten/                         Stores and searches the user's notes (zettelkasten), Markdown files on disk, and serves them to the app.
│   │       ├── matchNotes.ts                     A separate program that matches notes against search terms, so a runaway search expression cannot block genai-host.
│   │       ├── noteFile.ts                       Where the zettelkasten lies and how a note's file holds its header and its unread mark.
│   │       ├── routes.ts                         genai-host's HTTP routes for the user's notes: list, search, read and change notes, folders and images.
│   │       ├── sortNote.ts                       Picks folder and tags for a new zettelkasten note by asking the cheap model and reading its text answer.
│   │       ├── store.ts                          Reads, searches and changes the user's zettelkasten, Markdown notes in one level of folders.
│   │       └── writeRequest.ts                   Words the request for a new zettelkasten note to a thread's model and splits its Markdown answer into the note.
│   └── tsconfig.json                             TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled.
├── package.json                                  Joins the agent definitions, genai-host, packages/, perf and the diagram service src/c4 into one bun workspace.
├── packages/                                     Self-contained packages the app builds on: agent factory and control, model calls, merging, stored knowledge and more.
│   ├── agent-catalogues/                         Package that finds and downloads the agents, skills and connectors the app's store offers.
│   │   ├── README.md                             Guide for changing the store's sources of agents, skills and connectors: boundaries, caching, versions and tests.
│   │   ├── bunfig.toml                           Bun test settings of agent-catalogues: gives each test run a temporary folder of its own.
│   │   ├── package.json                          Package manifest of agent-catalogues: its single entry, its type check and test scripts and its dependencies.
│   │   ├── src/                                  Finds and downloads the agents, skills and connectors the store offers, from marketplaces and connector catalogues.
│   │   │   ├── index.ts                          Entry of agent-catalogues: opens every source of agents, skills and connectors that the app's store offers.
│   │   │   ├── marketplaces.ts                   Turns a fixed list of GitHub marketplace repositories into the store's catalogues of agents and skills.
│   │   │   ├── marketplaces/                     Reads plugin marketplaces on GitHub and fetches the agents and skills they offer, distrusting their content.
│   │   │   │   ├── download.ts                   Puts an offered agent or skill into a temp folder for the library, refusing what is incomplete or unsafe.
│   │   │   │   ├── git.ts                        Runs git on repositories of strangers, cut off from the user's and machine's settings and limited to https.
│   │   │   │   ├── marketplace.ts                Reads a marketplace repository's plugin list into the agents and skills it offers, refusing unusable ones.
│   │   │   │   └── repositoryCache.ts            Keeps a local copy of a GitHub repository's present state, shared by all processes using one cache folder.
│   │   │   ├── mcpRegistry.ts                    The searchable catalogue of connectors from the public MCP registry.
│   │   │   ├── types.ts                          Defines what a source of the store is: the entries it offers and the content it delivers for installing.
│   │   │   └── vendorConnectors.ts               The hand-picked list of remote MCP connectors that service vendors run themselves, offered in the store.
│   │   └── tsconfig.json                         TypeScript settings for type-checking agent-catalogues: strict, without output, over its sources and tests.
│   ├── agent-factory/                            The agent factory: runs coding agents in the background, checks their work and merges it into a repository.
│   │   ├── .docs/                                Hand-written explanations of the agent factory's large features: planning, central branches and what agents start with.
│   │   │   ├── central-worktree.md               Explains where factory work collects before it lands: central branches, their worktrees, syncs, landings and workspaces.
│   │   │   ├── initial_context.md                ?
│   │   │   └── planning.md                       Explains how plans, goals, links and waves work together: what waits, what runs by itself and who decides.
│   │   ├── .gitignore                            Keeps installed packages and local run output of the agent factory package out of git.
│   │   ├── AGENTS.md                             The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats.
│   │   ├── README.md                             Explains what the agent factory is: architecture in one picture, features, terms, settings, installation, stored state.
│   │   ├── VIEWS.md                              Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards.
│   │   ├── bunfig.toml                           Configures the Bun test runner to load the factory's shared test setup before every test file.
│   │   ├── defaults.yaml                         Sets the default AI model of each tier, and the tier each factory agent role runs on.
│   │   ├── package.json                          Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies.
│   │   ├── protocol/                             The factory's own rules for its agents as prompt texts, one file per agent role or concern that roles share.
│   │   │   ├── architect.md                      Factory instructions for the architect, who links goals of open plans and writes contracts before building starts.
│   │   │   ├── asking.md                         Factory rules for agents on when and how to ask for a decision instead of settling it themselves.
│   │   │   ├── coder.md                          Factory instructions for coders on tests, gates and where scratch files go.
│   │   │   ├── contracts.md                      Factory rules for handing work over: checks for cross-repository contracts and naming what the receiver reads first.
│   │   │   ├── effort.md                         Factory rule that agents question a requirement whose effort is far out of proportion to its benefit.
│   │   │   ├── every-task.md                     Factory rules for task work on file headers, the hand-over and what the commit is made from.
│   │   │   ├── fast-lane.md                      Factory instructions for a fast-lane edit, which the factory commits and merges without the agent testing it.
│   │   │   ├── goal-links.md                     Tells planning agents when one goal should be linked to another and how to read and change that graph.
│   │   │   ├── hand-over.md                      Factory rule that an agent's result counts only when handed over through the named tool.
│   │   │   ├── map.md                            Tells factory agents how far to trust the repository map and that they load more of it as they need.
│   │   │   ├── orchestrator.md                   Factory instructions for the orchestrator, who cuts a wave's goal into tasks, settles contracts and rules on blocks.
│   │   │   ├── read-only-shell.md                ?
│   │   │   ├── reviewer.md                       Factory instructions for reviewers: what they are given, how to report a verdict and how to check a running app.
│   │   │   ├── scout-notes.md                    ?
│   │   │   ├── scout.md                          Factory instructions for scouts, the read-only agents that answer a question on the code with a report.
│   │   │   ├── task-agent.md                     Factory instructions for an agent working on one task: whom to ask, what to settle itself and which files to touch.
│   │   │   └── test-suites.md                    Factory rule that agents do not run full test suites, because the factory runs them itself.
│   │   ├── scripts/                              Developer commands of the agent factory: sample answers, generated types and answer checks, and work measurements.
│   │   │   ├── answer-samples.ts                 Regenerates the published sample answers and notices of the factory and the record of the answers' shapes.
│   │   │   ├── generate-answer-tables.ts         Generates the tables by which the frontend checks the factory's answers, from the `FactoryAnswers` interface of…
│   │   │   ├── generate-models.ts                Generates Python models and published TypeScript types from the schemas of agent and service answers.
│   │   │   ├── measure-looks.ts                  Benchmark of what a supervising session costs with a factory of real size, or with one running task when idle.
│   │   │   └── quality-baseline.ts               Command that prints the factory's quality figures for a time window: releases, rejections, rounds, cost, hand-overs.
│   │   ├── src/                                  Source of the agent factory, which has coding agents build changes in the background, checks them and merges them.
│   │   │   ├── actions/                          Defines the agent factory's commands and the tools through which agents call them and do their work.
│   │   │   │   ├── action-loading.ts             Loads a factory action by name and runs it with its parameters checked against the action's schema.
│   │   │   │   ├── action.ts                     Defines what a factory action is, plus the parameter schemas, helpers and help text all actions share
│   │   │   │   ├── actions-brainstorm.ts         Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications
│   │   │   │   ├── actions-contexts.ts           Action that shows what an agent was given at each launch: its first context, part by part, and its cache share
│   │   │   │   ├── actions-contracts.ts          Action that changes one part of a plan's contract and tells the waves that work by it
│   │   │   │   ├── actions-decisions.ts          Actions to list a session's decisions and to record one the supervisor took on the owner's behalf
│   │   │   │   ├── actions-explainers.ts         Actions that wake, clean up and query the agent that explains a repository's reported findings
│   │   │   │   ├── actions-figures.ts            Action that exports the factory's figures on finished waves, agents, reviews and gates as rows for programs
│   │   │   │   ├── actions-gates.ts              Action that runs a branch's merge checks in the background, and the notice of how that run ended
│   │   │   │   ├── actions-grants.ts             Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants
│   │   │   │   ├── actions-graph.ts              Agent actions that read and rearrange which goals of a repository's open plans wait for each other
│   │   │   │   ├── actions-help.ts               Action that explains the factory's actions: a one-line list of all of them, or one in full
│   │   │   │   ├── actions-insights.ts           Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends
│   │   │   │   ├── actions-map.ts                Action that previews which parts of a repository's map an agent role gets, with token estimates
│   │   │   │   ├── actions-notices.ts            Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones
│   │   │   │   ├── actions-plans.ts              Actions to start, stop, land and report on approved plans, and to settle their open points
│   │   │   │   ├── actions-release.ts            Actions to check whether the factory's own installed release is out of date and to promote a newer one
│   │   │   │   ├── actions-reviews.ts            Actions that export review findings and review prompts, patches and reports for programs that keep them
│   │   │   │   ├── actions-scouts.ts             Actions to send a scout, a read-only agent that does one task, and to read its report
│   │   │   │   ├── actions-settings.ts           Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml
│   │   │   │   ├── actions-tasks.ts              Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them
│   │   │   │   ├── actions-test-kit.ts           Test helpers that start and read tasks and waves through actions, or stand in for the process running a task
│   │   │   │   ├── actions-waves.ts              Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel
│   │   │   │   ├── actions-workspaces.ts         Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release
│   │   │   │   ├── agent-tools.ts                The table of factory tools an agent thread can call, with each tool's parameter schema and what it does.
│   │   │   │   ├── brainstorm-session.ts         Gives a supervisor session its brainstorm tool and tells it what changed in its records since its last turn
│   │   │   │   ├── calling-agent.ts              Works out who calls a graph action and which repository's brainstorm the call is about
│   │   │   │   ├── factory-call.ts               Runs the factory tool's calls and other factory actions in a child process of the command line
│   │   │   │   ├── factory-tool.ts               Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer
│   │   │   │   ├── git-tool.ts                   The read-only git tool that lets an agent see history its file reading tools cannot
│   │   │   │   ├── hand-over-tool.ts             The tools with which an agent thread hands over its result, such as a verdict or a finished task
│   │   │   │   ├── map-tools.ts                  The tools with which agents read and write the repository map, its notes on files and directory overviews
│   │   │   │   ├── namespaces.ts                 Builds the complete table of factory actions with its types, loading every group of actions at once.
│   │   │   │   ├── notifier.ts                   Watches for news of background factory work and delivers it as notices into the session that supervises it.
│   │   │   │   ├── spawn-subagent-tool.ts        The tool that lets supervisors and factory agents start a read-only subagent and get its report once
│   │   │   │   └── thread-supervisors.ts         Delivers factory notices and waiting agent messages to engine threads from outside their Pi process
│   │   │   ├── agent-call.ts                     Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result.
│   │   │   ├── agents/                           Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost.
│   │   │   │   ├── agent-contexts.ts             Records what text each agent session was given as context at launch, and how much of its first request hit the cache.
│   │   │   │   ├── agent-definitions.ts          Loads and checks the definition file of each factory agent role, which says what that agent is and which tools it has.
│   │   │   │   ├── agent-roles.ts                Defines for each agent role its prompt parts and its allowed tools and factory actions.
│   │   │   │   ├── agent-runs.ts                 Logs every agent launch and finds an agent's session files and engine threads from those records.
│   │   │   │   ├── changed-exports.ts            Adds to a reviewer's map which files and tests outside its diff use the exports the diff changed or removed, as they…
│   │   │   │   ├── context-launcher.ts           Builds every agent's system prompt and first message from its role's definition and declared parts.
│   │   │   │   ├── context-map.ts                Renders the parts of the repository map that go into an agent's first context, chosen by its files, reads or goal.
│   │   │   │   ├── explainer-queue.ts            Decides which findings the next explainer run gets and records what its answer does to them.
│   │   │   │   ├── explainer-runner.ts           Detached background job that works through one repository's queue of explainer requests until none is left.
│   │   │   │   ├── explainers.ts                 Starts and reports the background job that has scouts work through a repository's reported findings.
│   │   │   │   ├── hand-over.ts                  Records what result an agent's turn must hand over and what the agent handed in, checked against a schema.
│   │   │   │   ├── map-use.ts                    Logs how agents were given, read and wrote the repository map, and keeps each plan's map report.
│   │   │   │   ├── message-client.ts             How every factory process sends and reads messages between agents and people, by asking the one process that holds them.
│   │   │   │   ├── message-host.ts               Holds the machine's one store of messages between agents and answers all requests about them.
│   │   │   │   ├── messages.ts                   Defines the names of the factory's message pools and addresses, and reads the factory's data of a pool message.
│   │   │   │   ├── metrics.ts                    Computes the costs, times and counts the factory shows about its agent runs, tasks, waves and plans.
│   │   │   │   ├── prompts.ts                    Loads the factory's own prompt texts for its agent roles and declares the scout's report format.
│   │   │   │   ├── rate-limit-wait.ts            Decides how long an agent waits before running again after a model provider's rate limit, and does the waiting.
│   │   │   │   ├── reads.ts                      Checks the `reads` of a start: refuses blank or repeated paths, and names the paths a commit does not hold, which count…
│   │   │   │   ├── role-child.ts                 Runs the factory's read-only agents, such as reviewers and scouts, as threads of the agent engine.
│   │   │   │   ├── scout-runner.ts               Background process that carries out one scout: waits its turn, runs the agent and saves its report.
│   │   │   │   ├── scout-test-kit.ts             Test helper that fakes scouts, the factory's read-only exploring agents, without starting a real agent
│   │   │   │   ├── scouts.ts                     Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map.
│   │   │   │   ├── session-figures.ts            Counts what an agent's session used and did: tokens, turns, tool calls, failures, and where its time and rounds went.
│   │   │   │   ├── subagents.ts                  Defines each subagent type, today the scout alone: its parameters and the text of the tool that starts one.
│   │   │   │   ├── thread-agent.ts               Turns a factory role and launch into what an engine thread starts with: model, prompt, tools and settings.
│   │   │   │   ├── thread-launch.ts              Starts a factory agent as a thread of the agent engine and records that launch, for every place that launches one.
│   │   │   │   ├── thread-transcript.ts          Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way.
│   │   │   │   ├── tool-failures.ts              Logs the tool calls of agents and supervisors that ended in an error, and reads those logs back.
│   │   │   │   ├── tool-server-runner.ts         Background process, one per machine, that serves the factory's tools to agent threads and holds their messages.
│   │   │   │   ├── tool-server.ts                Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.
│   │   │   │   └── wave-flow.ts                  Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time.
│   │   │   ├── answer-samples.ts                 Generated sample answers of the factory's published read actions and sample notices, for readers of the factory.
│   │   │   ├── answer-schemas.ts                 Schemas of those factory answers that Python code or generated types need, the source both are generated from
│   │   │   ├── answer-shapes.json                Committed JSON shape of each versioned answer the factory publishes to clients, to notice breaking changes.
│   │   │   ├── answers.ts                        Defines the types of the factory's published answers, shared by the factory and outside clients such as the app.
│   │   │   ├── base/                             Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts.
│   │   │   │   ├── agent-values.ts               Names the values the factory gives each agent, such as its role and task, and reads them for tools, hooks and shell.
│   │   │   │   ├── base-test-kit.ts              Test helpers shared by all of the factory's tests: git fixtures, a fake Pi engine, fake releases and fake quota.
│   │   │   │   ├── card.ts                       Defines the card: the one data shape in which every factory event is shown to people and clients.
│   │   │   │   ├── config.ts                     Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.
│   │   │   │   ├── control-group.ts              Reads from Linux control groups how much CPU and memory the factory's processes use, and names those groups
│   │   │   │   ├── decision-ask.ts               Defines the fields of a structured question an agent asks for a decision, and checks them.
│   │   │   │   ├── dependency-checkouts.ts       Gives a wave's worktrees read-only checkouts of the other repositories its plan depends on.
│   │   │   │   ├── draft.ts                      Drafts a first factory.yaml for a repository from the shipped template.
│   │   │   │   ├── engine.ts                     Connects a factory process to the machine's Pi engine, the service that runs agent threads.
│   │   │   │   ├── factory.template.yaml         Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings.
│   │   │   │   ├── git-rules.ts                  Decides which git commands an agent's git tool may run: read-only ones, with no option that writes or starts a program.
│   │   │   │   ├── git.ts                        The factory's git layer: reads branches, diffs and task state, snapshots and merges work and removes worktrees.
│   │   │   │   ├── home.ts                       Says where the factory keeps its state on this machine and records which repositories are registered with it.
│   │   │   │   ├── job.ts                        The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end.
│   │   │   │   ├── landed-commits.ts             The record of landed commits: leads from a commit on a target branch to who made it.
│   │   │   │   ├── lock.ts                       Pid locks of the factory's background runners and the one way such a runner is started.
│   │   │   │   ├── machine-sampler-runner.ts     Background process that records the machine's load at a fixed interval while the factory works
│   │   │   │   ├── machine-sampler.ts            Defines what a sample of the machine's load holds and starts the one background process that takes them
│   │   │   │   ├── machine-usage.ts              Runs a heavy command such as a test run and records how much CPU time and memory it used.
│   │   │   │   ├── models.ts                     Keeps the user's list of models the factory may use, and the /factory models command that edits it.
│   │   │   │   ├── pi-events.ts                  Reads an agent run's event stream to recognise its answers and whether it ended on a provider's rate limit.
│   │   │   │   ├── read-only-view.ts             Lets the factory's own commands leave a session's read-only view of its workspace by running them as a user service.
│   │   │   │   ├── release-call.ts               Runs a factory action in a fresh process with the code of a chosen factory release
│   │   │   │   ├── release-roots.ts              Tells which release of the factory runs, which one new runners start from and which commits it still lacks.
│   │   │   │   ├── release-users.ts              Tracks which running processes use which published release of the factory, so none in use is deleted
│   │   │   │   ├── run-facts.ts                  Records and reads the measurements of factory runs: launches, context sizes, gates, waits and machine use.
│   │   │   │   ├── run.ts                        Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment.
│   │   │   │   ├── session-move.ts               Lets a Pi agent session resume in another work folder without losing its prompt cache.
│   │   │   │   ├── settings.ts                   Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents.
│   │   │   │   ├── spawn.ts                      Starts and stops the factory's background processes so that they survive their caller, and limits its browsers' CPU use.
│   │   │   │   ├── store-test-kit.ts             Test helper that fills and reads memory stores directly on disk and gives a test file a scratch home for them.
│   │   │   │   ├── store.ts                      The factory's access to memory stores, where plans, briefs and their facts are kept.
│   │   │   │   ├── thread-record.ts              Says where an engine thread's record file lies and which environment variable points an agent's commands to it.
│   │   │   │   └── util.ts                       Small helpers shared by the whole factory: its error type, undo reporting, id lookup, text formats and usage sums.
│   │   │   ├── central-worktree/                 Manages the branches where plans, waves and workspaces collect work: creates, updates, tests and lands them.
│   │   │   │   ├── central-test-kit.ts           Test kit that sets up central branches of all three kinds, recorded proofs and checkouts in a temporary repository.
│   │   │   │   ├── central.ts                    Defines what a central branch is and how the kinds that use one (plan, wave, chat workspace) differ.
│   │   │   │   ├── fork.ts                       Creates and cleans up a central branch with its worktree, as plans, waves and workspaces need it.
│   │   │   │   ├── land.ts                       Lands a central branch on its target, then pushes it, starts the after-land hook and updates dependent branches.
│   │   │   │   ├── proof.ts                      Runs a repository's merge gates on a branch tip in the background and records whether that commit is green or red.
│   │   │   │   └── sync.ts                       Keeps central branches up to date with their target and source branches by plain git merges, without a model.
│   │   │   ├── cli.ts                            The `factory` command: runs any factory action from the shell and answers as text or JSON.
│   │   │   ├── core.ts                           The factory core as one module: the package's main export, for running factory actions from code in the same process.
│   │   │   ├── detail-text.ts                    Writes the Markdown a person reads about a task's messages, a wave's orchestrator and reviews, and a plan's stage
│   │   │   ├── figures-export-sample.json        Made-up example answer of the factory's figures export, for readers that are not TypeScript
│   │   │   ├── generated-answers.ts              Generated types of the published factory answers that have a schema, and a limit clients check
│   │   │   ├── notify/                           Decides what news of background factory work each supervising session is told, and claims the pool messages sent to it.
│   │   │   │   ├── architect-report.ts           Tells the supervisor of each other plan whose goals' links an architect's turn changed what changed there, why and how…
│   │   │   │   ├── decisions.ts                  Logs a supervisor's decisions and finds the open notice each one answers.
│   │   │   │   ├── notice-look.ts                Answers a Pi session's regular check for news: what to tell it, retry, draw and watch.
│   │   │   │   ├── notified.ts                   Remembers which notices were sent, so none is sent twice, even with several sessions or restarts.
│   │   │   │   ├── notify.ts                     Decides which events of tasks and waves a supervising session is told about, and how each notice reads.
│   │   │   │   └── supervisor-inbox.ts           Claims the agent messages waiting for a supervising session, so that one process delivers each and none is lost.
│   │   │   ├── pi/                               Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions.
│   │   │   │   ├── brainstorm-session.ts         Gives a marked supervisor's Pi session the tool to read and write its brainstorm records.
│   │   │   │   ├── cards-tui.ts                  Draws factory notices and factory tool results as readable cards in the Pi terminal
│   │   │   │   ├── cli-test-kit.ts               Test helper that speeds up tests of the Pi extension by reading its tool descriptions once per test file
│   │   │   │   ├── defaults-command.ts           The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from
│   │   │   │   ├── extension-test-kit.ts         Stand-in for Pi that loads the factory's Pi extension, so it can be sent events, tool calls and commands.
│   │   │   │   ├── index.ts                      The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks
│   │   │   │   ├── map-tools.ts                  Offers a Pi session the tools that read and write the repository's map.
│   │   │   │   ├── pool-tool.ts                  Adds the factory's messaging tool, the intercom, to a user's Pi session, a supervisor's or a coder's.
│   │   │   │   ├── register-factory-tool.ts      Registers the `factory` tool in a Pi session, with the schema of the caller's role and cards for its results.
│   │   │   │   ├── session-messages.ts           Puts factory notices and messages into the user's Pi session and tells when each one is safely stored there.
│   │   │   │   ├── spawn-subagent-tool.ts        Adds the tool with which a supervisor's Pi session hands a task to a read-only agent.
│   │   │   │   ├── supervisor-session.ts         What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm
│   │   │   │   ├── task-detail-tui.ts            The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail
│   │   │   │   ├── task-session.ts               Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge
│   │   │   │   ├── test-preload.ts               Makes tests start faster by loading a few large libraries only when one of their functions is called
│   │   │   │   ├── thread-shell.ts               Hands the shell commands of a read-only agent's engine thread the agent's values.
│   │   │   │   ├── tool-failures.ts              Records the failed tool calls of a Pi session in the factory's failure log.
│   │   │   │   ├── workspace-session.ts          Hooks of a Pi session in a factory workspace: syncs its worktree and keeps runs out while it lands
│   │   │   │   └── workspace-turn-extension.ts   Pi extension of a session that works in a workspace without the rest of the factory (genai-host's subagents,…
│   │   │   ├── plan/                             Carries a plan from its brainstorm through approval and building to landing on the repository's target branch.
│   │   │   │   ├── architect-runner.ts           Background process that runs one architect turn for a plan, then lets the plan's waiting waves start.
│   │   │   │   ├── architect.ts                  Runs a plan's architect, the read-only agent that links goals and writes contracts between them, and logs its turns.
│   │   │   │   ├── architecture-result.ts        Checks what a plan's architect hands over: decisions, contracts, the plan's commit message, paths and goal conflicts.
│   │   │   │   ├── brainstorm-graph.ts           Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item.
│   │   │   │   ├── brainstorm.ts                 Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications and points.
│   │   │   │   ├── coder-kind.ts                 Decides who can message whom in a coder's private pool: the coder of a task and its orchestrator or supervisor.
│   │   │   │   ├── graph-apply.ts                Applies a batch of changes to plan goals, links and moves between plans, completely or not at all.
│   │   │   │   ├── graph.ts                      Reads the goals of a repository's plans with their links, current waves and contracts, without changing anything.
│   │   │   │   ├── link-changes.ts               Makes the factory act at once when goal links, a goal's plan or a plan's missing commit message change.
│   │   │   │   ├── message-kinds.ts              Decides who can message whom across a repository's plans and between orchestrators and their supervisors.
│   │   │   │   ├── owner-notes.ts                Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide.
│   │   │   │   ├── plan-approval.ts              Turns an approved plan into work: its stores, a wave per specification and changed goals.
│   │   │   │   ├── plan-due.ts                   Starts every approved plan that has not started, resumes what a dead process left and wakes waves that may go on.
│   │   │   │   ├── plan-fix-waves.ts             Numbers a plan's fix waves and declares the one that resolves a conflict between the plan's branch and its target.
│   │   │   │   ├── plan-landing.ts               Lands a finished plan: brings its branch to the target once its checks pass, or starts a wave to fix what stops it.
│   │   │   │   ├── plan-notes.ts                 Makes sure a plan's supervisor is told about the same problem only once.
│   │   │   │   ├── plan-points.ts                Keeps a plan's list of open review remarks and hands the minor findings to tasks that fix them.
│   │   │   │   ├── plan-stage.ts                 What happens to a plan when one of its waves ends: start what became possible, or land the finished plan.
│   │   │   │   ├── plan-standing.ts              Decides where each plan stands: draft, parked, waiting, ready, running, landed, cancelled or stuck, and why
│   │   │   │   ├── plan-startable.ts             Checks whether an approved plan may start, and says why not before anything is created for it
│   │   │   │   ├── plan-state.ts                 Records what happened to a plan (declared, landed, failed to land) and answers its current state.
│   │   │   │   ├── plan-store.ts                 Creates and reads a plan's store, branch and specifications, and brings the target into the plan's branch on demand.
│   │   │   │   ├── plan-supervisors.ts           Answers which session supervises a plan or wave, which plans are live, and what role a session holds for messaging.
│   │   │   │   ├── plan-test-kit.ts              Test helpers that set up a repository for plans and write a started plan by hand.
│   │   │   │   ├── plan-views.ts                 Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost.
│   │   │   │   ├── report-finding.ts             Stores what factory agents report through the `report_finding` tool, stamped with their task, wave, plan and commit.
│   │   │   │   ├── run-kinds.ts                  Decides who can message whom in a wave's shared pool and between a plan's architect and its supervisor.
│   │   │   │   ├── sync-facts.ts                 Tells branch and worktree syncs what only plan and wave records know: open plan branches, landings, conflict tasks.
│   │   │   │   └── work-graph.ts                 Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress
│   │   │   ├── pool/                             Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps.
│   │   │   │   ├── agent-usage.ts                Measures how much CPU, memory and processes one agent launch uses, and marks the agent as running meanwhile.
│   │   │   │   ├── app-claims.ts                 Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool.
│   │   │   │   ├── borrowed-folder.ts            Lends agents that only read a work folder with installed dependencies, for one command or one preview.
│   │   │   │   ├── core-budget.ts                Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked.
│   │   │   │   ├── core-sizes.ts                 Works out how many processor cores a check or test probe should reserve, from what its recent runs used.
│   │   │   │   ├── launch-record.ts              Records the facts of each agent launch: what it ran on, how long it waited and ran, and provider trouble.
│   │   │   │   ├── pi-slots-folder.ts            Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies.
│   │   │   │   ├── pi-slots.ts                   Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.
│   │   │   │   ├── reading-folders.ts            Hands out bare work folders to agents that only read code, apart from the folders coders work in.
│   │   │   │   └── test-streaks.ts               Finds tests a task is stuck on: run again and again, slowly, without passing.
│   │   │   ├── release.ts                        Promotes, rolls back and reports releases: which built version of the factory this machine actually runs
│   │   │   ├── review-findings-sample.json       Made-up example answer of the factory's review findings export, for readers that are not TypeScript
│   │   │   ├── review-texts-sample.json          Made-up example answer of the factory's review texts export, for readers that are not TypeScript
│   │   │   ├── scenarios/                        Test support for running the whole agent factory end to end with real git and Pi, and the language model faked.
│   │   │   │   └── scenario-kit.ts               Test kit that runs the whole factory end to end in a temporary folder, with the language model faked.
│   │   │   ├── stats/                            Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports.
│   │   │   │   ├── cold-resumes.ts               Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost.
│   │   │   │   ├── figures-export.ts             Exports the factory's figures as rows for programs that keep them: waves, tasks, agents, reviews, gates and messages.
│   │   │   │   ├── insights-card.ts              Writes the factory's insights answer as the text card an agent reads: totals, roles and a block per section.
│   │   │   │   ├── insights-comparison.ts        Computes what each wave took and cost, and compares merged waves before and after a time or a factory release.
│   │   │   │   ├── insights-errors.ts            Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents.
│   │   │   │   ├── insights-hand-overs.ts        Counts how well agents handed over their results, per role and per way of handing over (tool call or text).
│   │   │   │   ├── insights-machine.ts           Computes the machine part of the factory's statistics: what commands and agents used, and how long work stalled.
│   │   │   │   ├── insights-roles.ts             Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting.
│   │   │   │   ├── insights-runtime.ts           Splits each wave's elapsed time into agents, checks, landing, and the waits in queues, for reviews and for answers.
│   │   │   │   ├── insights-specs.ts             Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration.
│   │   │   │   ├── insights-standstills.ts       Measures how often and how long waves stood still without meaning to, per plan, week and cause.
│   │   │   │   ├── insights-summary.ts           Words what stands out in the factory's recent waves against the weeks before, plus a daily trend and outliers.
│   │   │   │   ├── insights-task-times.ts        Computes where each task's time went (queue, model, tools, tests, review) and how much of its work was discarded.
│   │   │   │   ├── insights-test-kit.ts          Test builders of empty waves, run facts and agent launches for the tests of the insights sections.
│   │   │   │   ├── insights.ts                   Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan.
│   │   │   │   ├── message-rows.ts               Turns the messages between factory agents into export rows: who wrote whom and how long it took, without the text.
│   │   │   │   ├── plan-report.ts                Builds a plan's report: cost, time and reviews per wave and task, with failures, machine use and a closing summary.
│   │   │   │   └── reviews-export.ts             Exports what reviews found, what became of each finding, and what the reviewers were given.
│   │   │   ├── task/                             Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch.
│   │   │   │   ├── after-merge.ts                Runs a repository's after-merge hooks, such as package installs, in the primary checkout when lockfiles changed.
│   │   │   │   ├── coder-hand-over.ts            Follows how a coder or documenter hands over each round's result and commit message, and logs accepted ones.
│   │   │   │   ├── coder-inbox.ts                Fetches a coder's messages from its pool, gives them to the coder and tells which of its questions pauses the task.
│   │   │   │   ├── coder-messages.ts             Decides whether a message waiting for a resting task's coder starts a new run of that task.
│   │   │   │   ├── commitmsg.ts                  Builds the commit messages of tasks, goals, plans and workspaces and refuses what a commit may not carry
│   │   │   │   ├── core-test-kit.ts              Shared test kit for the factory's process tests: temporary git repos, factory homes and helpers.
│   │   │   │   ├── diff-pages.ts                 Splits a diff or other long text into numbered parts small enough for one tool answer to an agent.
│   │   │   │   ├── findings.ts                   Gives review findings their ids, reads recorded ones of any age and writes them as text for agents and answers.
│   │   │   │   ├── gate-progress.ts              Publishes how far the checks (gates) of a running landing are, so a user can see progress and estimate the rest.
│   │   │   │   ├── gates.ts                      Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail.
│   │   │   │   ├── hand-over-text.ts             Reads a coder's handed-over result from the task log, writes it as Markdown and tells whether something is open.
│   │   │   │   ├── land-hook.ts                  Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands.
│   │   │   │   ├── landing-commit.ts             Builds the commits a landing puts on the target branch, with the module map and changelog rendered into the topmost.
│   │   │   │   ├── launch.ts                     Starts factory tasks in the background, sends messages to their agents, and stops or deletes them.
│   │   │   │   ├── map-gaps.ts                   Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes.
│   │   │   │   ├── merge.ts                      Hands a landing to the merge queue and turns its answer into a result: merged, failed, conflict, gate failure and more.
│   │   │   │   ├── ops.ts                        Carries out what happens to one factory task: start, retry, cancel, take a message, end a round, merge.
│   │   │   │   ├── output-limits.ts              Decides when an agent has written too much output: a task's agent must report or stop, an orchestrator is reminded.
│   │   │   │   ├── pipeline.ts                   Decides what follows a coder's turn: gates, change checks, feedback round, review or merge.
│   │   │   │   ├── prepare-branch.ts             Gets a task's branch ready to land: commits, squashes, brings in the target, and saves the work of dead tasks.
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
│   │   │   │   ├── upstream-runner.ts            Script that brings what other hosts landed into a repository's local branch, for a host catching up.
│   │   │   │   ├── upstream.ts                   Keeps a target branch in step with its remote upstream, which other hosts land work on too.
│   │   │   │   └── worktree-sync.ts              Decides when a running coder's worktree gets its moved target, and refuses its file tools' writes outside that worktree.
│   │   │   ├── test-preload.ts                   Test setup loaded before every test file of the factory: keeps tests off the machine's real factory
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
│   │   │   │   ├── view-fixtures.ts              Ready-made example data for the factory's tests, and the samples that publish its answers and notices to readers.
│   │   │   │   ├── view-rows.ts                  Turns the factory's state into the Pi panel's work tree (now, plans, history) and the agents table.
│   │   │   │   └── wave-answers.ts               Builds the answers to "list the waves" and "show this wave", with plans, agents and brainstorm joined in.
│   │   │   ├── wave-graph/                       Decides, on values alone, how goals of the factory's plans wait for each other through links and why a wave waits.
│   │   │   │   ├── goal-batch.ts                 Rules that turn a batch of changes to the plans' goal graph into record writes, or say why the batch may not happen.
│   │   │   │   ├── goal-links.ts                 Rules of the "goal A needs goal B" links: reading them, refusing loops and saying which ones still hold work back.
│   │   │   │   ├── upstreams.ts                  Rules of the upstreams a wave waits for: which wave stands for a goal, what holds a step back and how it reads.
│   │   │   │   └── waiting.ts                    Rules that decide whether a wave, task or started plan reads as waiting or stuck, and word why.
│   │   │   ├── wave/                             Runs waves: groups of coding tasks that share one central branch and are planned, built, reviewed and landed together.
│   │   │   │   ├── coder-delivery.ts             Puts what is said to a coder into its message pool and gets the coder's task to take it up.
│   │   │   │   ├── coder-seat.ts                 Says where a task's coder sits in the message pools: its pool, its own address and whom it talks with.
│   │   │   │   ├── contracts.ts                  Reads and changes the contracts a wave's tasks work by, and tells the affected coders and orchestrators of each change.
│   │   │   │   ├── finding-rulings.ts            Decides what an orchestrator's rulings on disputed review findings mean for a wave's reviews.
│   │   │   │   ├── gates-prove-runner.ts         The background process that runs one gate proof, a check of a branch's tip, and wakes whoever waits for its result.
│   │   │   │   ├── in-process-agents-test-kit.ts  Test helper that plays the factory's read-only agents as threads on a stand-in engine in the test process.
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
│   │   │   │   ├── wave-cancel.ts                Cancels a wave and cleans up after it: its scouts and its tasks.
│   │   │   │   ├── wave-declare.ts               Creates a new wave of coding tasks with its branch, and adds or replaces tasks in an existing one
│   │   │   │   ├── wave-fixes.ts                 Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings.
│   │   │   │   ├── wave-kept.ts                  Saves a finished wave's agent runs, task facts and result table in its log, so later views need not recompute them
│   │   │   │   ├── wave-links.ts                 Looks up which waves a wave or plan waits for and which wait for it, and how far each of them is.
│   │   │   │   ├── wave-map-update.ts            Sends scouts to bring the repository map up to date with what a wave under review changed.
│   │   │   │   ├── wave-message.ts               Delivers what the owner or a supervisor says to a wave's orchestrator, answering its open question if it has one.
│   │   │   │   ├── wave-process.ts               Shared state and tools of the wave runner process: stop signal, stage changes, review worktree, background jobs
│   │   │   │   ├── wave-proof-gate.ts            Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks
│   │   │   │   ├── wave-questions.ts             Tells which questions of a wave's orchestrator and of its coders are open, and records the orchestrator's.
│   │   │   │   ├── wave-queue.ts                 Handles what a wave waits for and builds on: when it leaves the queue, whose commits it takes in, who is told
│   │   │   │   ├── wave-record.ts                Defines a wave's event log and how its current state is computed from it, with the rules of each stage.
│   │   │   │   ├── wave-remove.ts                Deletes waves: one with its tasks on request, or never-started ones silently while their goals are being changed
│   │   │   │   ├── wave-retry.ts                 Restarts a blocked or interrupted wave at the right stage, by request or once its target branch passes checks again
│   │   │   │   ├── wave-review.ts                Takes a built wave through its final checks and review and lands it on its target branch.
│   │   │   │   ├── wave-runner.ts                The background process that drives one wave, stage by stage, until nothing is left to do or someone must decide.
│   │   │   │   ├── wave-store.ts                 Stores waves on disk: each wave's event log and state, the index of recent waves, and the poke that wakes its runner.
│   │   │   │   ├── wave-sync.ts                  Brings what landed elsewhere into a wave's branch and tells its orchestrator which tasks that affects.
│   │   │   │   ├── wave-table.ts                 Computes a wave's statistics table: tokens, time and cost of every agent, sums per role, and how the work flowed.
│   │   │   │   ├── wave-task-start.ts            Launches the tasks of a wave that are ready to start, on the right base commit, and records each start.
│   │   │   │   ├── wave-task-steps.ts            Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove.
│   │   │   │   ├── wave-tasks.ts                 Decides which tasks of a wave may start or are finished, whether the wave stands still, and validates added tasks.
│   │   │   │   ├── wave-test-kit.ts              Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions.
│   │   │   │   ├── wave-update.ts                Changes a declared wave or its tasks and answers what a task's run takes from its wave.
│   │   │   │   ├── wave-views.ts                 Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention.
│   │   │   │   └── wave-wait.ts                  Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention.
│   │   │   └── workspace/                        Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it.
│   │   │       ├── config-form.ts                The setup form of a repository's `factory.yaml`: what it shows and how saving commits it to the default branch.
│   │   │       ├── runner-test-kit.ts            Test helper that runs the factory's background processes inside the test process, so tests need not boot them.
│   │   │       ├── target-moved-runner.ts        Background process started when a branch moved; syncs the plans, waves and workspaces that build on it.
│   │   │       ├── workspace-full-run.ts         Runs the repository's full checks after a workspace landed and starts a repair task when they fail.
│   │   │       ├── workspace-land-runner.ts      Background process that lands one workspace on its target branch and then follows the full checks to their end.
│   │   │       ├── workspace-land.ts             Lands a workspace's work on its target branch: checks, commit message, merge, push and release.
│   │   │       ├── workspace-records.ts          The records of the workspaces on disk and where their locks lie: read all or one, change one under its lock.
│   │   │       ├── workspace-review-log.ts       Keeps the history of a workspace's code reviews, one line per finished review.
│   │   │       ├── workspace-review-runner.ts    Background process that lets the factory's reviewer agent judge one workspace's changes and records the outcome.
│   │   │       ├── workspace-review.ts           Starts the review of a workspace's changes by the factory's reviewer agent.
│   │   │       ├── workspace-sync.ts             Merges new commits of the target branch into a workspace's worktree without disturbing a running agent.
│   │   │       ├── workspace-turns.ts            Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them.
│   │   │       └── workspaces.ts                 Opens, views, renames and releases workspaces: long-lived worktrees for agents outside the factory.
│   │   └── tsconfig.json                         TypeScript settings for type-checking the agent factory's source, its scripts and the code in the root's `agents/`.
│   ├── completion-bridge/                        Package that runs the app's chat completions, model list and provider quota through Pi's model library and logins.
│   │   ├── README.md                             Guide to the completion-bridge package: its entries and how to call a bridge.
│   │   ├── bunfig.toml                           Gives this package's test runs a temporary folder of their own, removed when the run ends.
│   │   ├── package.json                          Package manifest of completion-bridge: its three public entries, dependencies and check scripts.
│   │   ├── src/                                  Runs chat completions for genai-host behind one interface, through Pi's model library and logins.
│   │   │   ├── contract.ts                       Defines what a chat-completion adapter must offer: request and answer shapes, operations and the error type.
│   │   │   ├── index.ts                          Main entry of completion-bridge: passes on the engine-neutral contract of chat completions and nothing else.
│   │   │   └── pi/                               Adapter that serves chat completions, the model list and subscription quotas through Pi's model library and logins.
│   │   │       ├── apiCreditsExtension.ts        Pi extension that lets a model call refused for its usage limit go on over another account or a paid budget.
│   │   │       ├── completions.ts                Runs one chat completion, streamed or whole, through Pi's model library and repeats it past a used-up allowance.
│   │   │       ├── index.ts                      Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins.
│   │   │       ├── models.ts                     Lists and looks up the models the app may use through Pi, limited to the allowed providers.
│   │   │       ├── pi-usage-meters.d.ts          Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters.
│   │   │       ├── relief.ts                     Decides how a model call goes on once its allowance is used up, and recognises refused Anthropic API keys.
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
│   │   ├── bunfig.toml                           Gives this package's test runs a temporary folder of their own, removed when the run ends.
│   │   ├── docs/                                 Background reading on harness-bridge's Pi engine: why it is built as it is and which Pi behaviour it depends on.
│   │   │   └── pi-engine-audit.md                Audit of the Pi engine against Pi 1.11.0: why it runs Pi as child processes and which Pi behaviour it relies on.
│   │   ├── package.json                          Package manifest of harness-bridge: its nine public entries, check scripts and dependencies.
│   │   ├── src/                                  Lets applications configure, run and follow coding agents through one interface, whichever agent program does the work.
│   │   │   ├── agents/                           Defines who an agent thread is: reads agents and their optional settings and turns them into settings for a thread.
│   │   │   │   ├── agentRole.ts                  Makes a role that runs one agent without a base role below it.
│   │   │   │   ├── layerKinds.ts                 Checks an agent's definition and turns its model, thinking, prompts, tools and skills into thread settings.
│   │   │   │   ├── ownAgentSource.ts             Reads the owner's agent files, one markdown file per agent, and offers them as a source of agents.
│   │   │   │   ├── registry.ts                   The registry of agents: lists those of all sources and resolves one into the settings it adds to a thread.
│   │   │   │   └── types.ts                      Public types of agents: an agent's data, agent sources, kinds of layer and the registry.
│   │   │   ├── conformance/                      Shared test kit that every engine adapter must pass to prove it runs coding agents as harness-bridge promises.
│   │   │   │   ├── btw.ts                        Conformance tests that asking an agent a side question or for a handoff leaves its conversation unchanged.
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
│   │   │   │   ├── modelRequests.ts              Conformance tests that an engine reports every model request of a turn, also of failed and interrupted ones.
│   │   │   │   ├── modelSwitch.ts                Conformance tests for changing a session's model and thinking level, also while a turn runs.
│   │   │   │   ├── notices.ts                    Conformance tests that a warning, error or info notice from a harness shows as a notice in the transcript.
│   │   │   │   ├── pendingMessages.ts            Conformance tests for messages waiting to be read: queued follow-ups and steers sent into a running turn.
│   │   │   │   ├── removeTurn.ts                 Conformance tests for removing a turn, and every later one, from a session.
│   │   │   │   ├── resourceUsage.ts              Conformance tests that an engine counts a session's own processes, the children of its tools included.
│   │   │   │   ├── runHooks.ts                   Conformance tests for the callbacks on a run's end and before tool calls.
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
│   │   │   │   ├── connector.ts                  Defines a connector, an MCP server that agents name, with how to reach it and sign in, and validates definitions.
│   │   │   │   ├── connectorAt.ts                Makes a ready-to-install connector from a server address alone by asking the server how it signs in.
│   │   │   │   ├── connectorKinds.ts             Gives an agent the MCP servers of the connectors it names, and offers their logins to the sign-in flow.
│   │   │   │   ├── connectorLogins.ts            What a harness must offer to keep the logins of connectors.
│   │   │   │   └── serverSignIn.ts               Asks a remote MCP server who it is and whether a client without a login is refused.
│   │   │   ├── contract.ts                       Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions.
│   │   │   ├── files.ts                          File helpers of harness-bridge: replace-by-rename writes, reads that accept a missing file, and change detection.
│   │   │   ├── handedOnEnvironment.json          ?
│   │   │   ├── handedOnEnvironment.ts            The allow-list of environment variables that reach agents' shell commands and the factory's detached runners. A…
│   │   │   ├── index.ts                          Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine.
│   │   │   ├── library/                          Keeps the agents, skills and connectors the owner installed, in every version, and offers them to agent threads.
│   │   │   │   ├── claudeAgentFile.ts            Reads Claude's agent file as a general agent, as leniently as Claude reads its frontmatter.
│   │   │   │   ├── claudeBundle.ts               Reads Claude's plugin bundle as one agent with the skills and connectors it brings.
│   │   │   │   ├── claudeFormats.ts              Lists the outside agent formats the library can read: Claude's plugin bundle and Claude's agent file.
│   │   │   │   ├── claudeMcpServers.ts           Reads the MCP servers of a Claude bundle as connectors.
│   │   │   │   ├── library.ts                    Installs, updates, lists and removes the owner's agents, skills and connectors, and is a source of all three.
│   │   │   │   ├── storage.ts                    The library's files on disk: the index of everything ever installed and the copied content.
│   │   │   │   └── types.ts                      Public types of the library of installed agents, skills and connectors, and of the outside agent formats it reads.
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
│   │   │   │   ├── extraModules.ts               Loads the extra modules a Pi service launch names, which add service methods or operation groups.
│   │   │   │   ├── ids.ts                        Encodes and decodes the Pi engine's ids for turns, checkpoints and images, and makes the ids of message items.
│   │   │   │   ├── index.ts                      Public entry of the Pi adapter: connects a program to the Pi service and offers Pi's logins.
│   │   │   │   ├── launch.ts                     Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources.
│   │   │   │   ├── marks.ts                      Stores which Pi sessions are archived, pinned or hidden, in one file of the service's state dir.
│   │   │   │   ├── mcpAuthFile.ts                Reads and writes the file of MCP logins that is shared with every Pi of the user's agent dir.
│   │   │   │   ├── piExtension.ts                Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions.
│   │   │   │   ├── piProcess.ts                  Runs one Pi process: sends it JSON commands, passes on its events, measures its resource use and shuts it down.
│   │   │   │   ├── properLockfile.d.ts           Type declaration for the file locking library `proper-lockfile`, limited to what the MCP login file needs.
│   │   │   │   ├── providerLogins.ts             Signs the owner in to Pi's model providers, and to a further Claude subscription whose login goes to the caller.
│   │   │   │   ├── runHooks.ts                   Runs a program's callbacks on a Pi session: at a run's end, before tool calls and between steps.
│   │   │   │   ├── service/                      The background service that runs Pi agent sessions and serves them to applications over a local socket.
│   │   │   │   │   ├── btw.ts                    Asks a Pi session's model a side question with the session's whole context, without adding to its conversation.
│   │   │   │   │   ├── checkpoints.ts            Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn.
│   │   │   │   │   ├── commands.ts               Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name.
│   │   │   │   │   ├── connectorRelay.ts         Lets agent sessions reach MCP servers that need a login without any session holding the login.
│   │   │   │   │   ├── contextUsage.ts           Answers how full a session's context window is and what fills it, and announces changes.
│   │   │   │   │   ├── dialogs.ts                Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers.
│   │   │   │   │   ├── eventLog.ts               Keeps the engine's events on disk and delivers them to clients, replaying from where they left off.
│   │   │   │   │   ├── fork.ts                   Creates a new session that continues a copy of an existing one, whole or up to a checkpoint.
│   │   │   │   │   ├── images.ts                 Returns an image of a session's conversation by its id, and declares image support for messages.
│   │   │   │   │   ├── injectedContext.ts        Puts information from outside, such as a finished background process, into a running or idle session.
│   │   │   │   │   ├── lifecycle.ts              Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service.
│   │   │   │   │   ├── liveProgress.ts           Tells clients what a running Pi session is doing right now and shows the output of tools still running.
│   │   │   │   │   ├── liveSession.ts            Runs one session's Pi process: feeds it turns and turns its event stream into transcript events.
│   │   │   │   │   ├── longPoll.ts               The wait behind the Pi service's long polls: a poll sleeps until woken, at most ten seconds.
│   │   │   │   │   ├── main.ts                   Starts the background service that runs Pi sessions, as a process of its own.
│   │   │   │   │   ├── marks.ts                  Archives and pins sessions, or takes the mark off again.
│   │   │   │   │   ├── modelRequests.ts          Operation group of the Pi service that pages through the model requests of a session's current conversation.
│   │   │   │   │   ├── modelSwitch.ts            Changes a session's model and thinking level, also while a turn runs.
│   │   │   │   │   ├── models.ts                 Knows which models Pi offers, with their context windows and thinking levels.
│   │   │   │   │   ├── moveSession.ts            Moves an idle session to another working folder, writable or read-only.
│   │   │   │   │   ├── outsideWriters.ts         Decides whether a Pi started outside the service, such as one in a terminal, has a session open.
│   │   │   │   │   ├── recordedChange.ts         Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file.
│   │   │   │   │   ├── rename.ts                 Operation group of the Pi service that renames a session as Pi's own `/name` command does.
│   │   │   │   │   ├── resourceUsage.ts          Operation group of the Pi service that answers what a session's running Pi process and its children used.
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
│   │   │   │   │   ├── turnControl.ts            Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.
│   │   │   │   │   ├── visibility.ts             Offers the Pi service's method that changes whether an existing session is listed or hidden.
│   │   │   │   │   ├── waitingAsks.ts            Holds the questions a Pi process waits on for one kind of run hook until a client decides them.
│   │   │   │   │   └── writerLock.ts             Makes those who write a session file under its lock take turns and refuses sessions open in another Pi.
│   │   │   │   ├── sessionFile.ts                Parses a Pi session file into its header and entries and picks out the conversation branch that is active.
│   │   │   │   ├── shellDescriptionExtension.ts  Replaces the shell tool of engine sessions: commands get a title input and can be kept from seeing secret variables.
│   │   │   │   ├── structuredOutput.ts           Lets a program get JSON of a given schema from a Pi agent: writes the request into the prompt and checks the answer.
│   │   │   │   ├── toolHookExtension.ts          Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook.
│   │   │   │   ├── transcriptItems.ts            Turns a Pi conversation into turns, transcript items and model requests, alike for stored files and live streaming.
│   │   │   │   ├── turnEnd.ts                    The one rule for how a turn of a Pi conversation ended.
│   │   │   │   └── wire/                         What the Pi client and the background Pi service agree on: operations, message format, socket path and launch settings.
│   │   │   │       ├── operations.ts             Declares the methods the Pi service answers, with their inputs, outputs and the abilities they give.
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
│   │   │   ├── roles/                            Loads reusable agent descriptions (roles) from files and starts agent sessions from them.
│   │   │   │   ├── loadRole.ts                   Loads an agent role file, with the base roles it includes, into one ready-to-run role.
│   │   │   │   ├── role.ts                       Types of agent roles: a loaded role, the input for running it, the run's answer and the role file error.
│   │   │   │   └── runRole.ts                    Starts an agent session from a role, sends its task and answers the first turn's result later.
│   │   │   ├── schema/                           Passes Pi's schema library on to consumers whose own code is to name no Pi package.
│   │   │   │   └── index.ts                      Passes Pi's schema library on to packages whose code is to name no Pi package.
│   │   │   ├── skills/                           Looks up the user's personal skills on disk, so a person can list them and call one by name.
│   │   │   │   └── skills.ts                     Lists the user's personal skills on disk and reads one by name.
│   │   │   ├── subagents/                        ?
│   │   │   │   ├── index.ts                      Package entry `harness-bridge/subagents`: a session starts hidden sessions for one task each. They queue per parent,…
│   │   │   │   ├── report.ts                     What a parent reads of an ended subagent.
│   │   │   │   ├── store.ts                      The subagents' store: one SQLite file. Every write is durable when its call returns, and only one store per file can be…
│   │   │   │   └── types.ts                      Types of the subagents (`harness-bridge/subagents`): hidden sessions a session starts for one task each, which report…
│   │   │   ├── tools/                            The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP.
│   │   │   │   ├── callOrder.ts                  Runs a thread's calls of order-sensitive tools one after another, although they arrive in any order.
│   │   │   │   ├── failedBrowserCommand.ts       Words what an agent reads after a browser command that failed on the page: the error and the page as it is now.
│   │   │   │   ├── index.ts                      Package entry of the tool server kit, which serves a consumer's own tools to agent threads.
│   │   │   │   ├── mcp.ts                        Answers the MCP requests with which agent threads list and call the consumer's tools.
│   │   │   │   ├── sessionEvents.ts              Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine.
│   │   │   │   ├── tokenStore.ts                 Keeps the access tokens of the tool server and says which session, role and tools each one stands for.
│   │   │   │   ├── toolServer.ts                 Runs the local HTTP server through which every agent thread reaches the consumer's own tools.
│   │   │   │   └── types.ts                      Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access.
│   │   │   └── values.ts                         Small shared helpers of harness-bridge: checking values, lenient JSON parsing, error texts and paging through lists.
│   │   └── tsconfig.json                         TypeScript settings for type-checking harness-bridge's source and tests.
│   ├── machine-settings/                         Package that answers what differs per machine, such as its core limits, and whether it is short of CPU or memory.
│   │   ├── README.md                             Documents the per-machine settings file: every entry with its default, the shell command and the TypeScript use.
│   │   ├── bunfig.toml                           Makes this package's `bun test` runs use a temp folder of their own, removed with the run.
│   │   ├── package.json                          Manifest of the machine-settings package: what others may import from it and how it is type-checked and tested.
│   │   ├── src/                                  Source of the machine settings reader, its scarcity rule, the limits of agents' browsers and a bun test preload.
│   │   │   ├── browser-scope.ts                  Defines the systemd slice and CPU limit under which agents' browsers run, shared by genai-host and the agent factory.
│   │   │   ├── command.ts                        The command shell and Python callers use to read this machine's settings and whether it is scarce.
│   │   │   ├── entries.ts                        Declares every setting of the machine file: what it accepts and its value when the file leaves it out.
│   │   │   ├── index.ts                          Public import of the machine settings: their values and sources, the refused-file error and the scarcity check.
│   │   │   ├── reader.ts                         Reads this machine's settings file and gives every setting its effective value and where it came from.
│   │   │   ├── scarcity.ts                       The one rule for when this machine is scarce of CPU or memory, so that unused things get ended.
│   │   │   └── test-run-folder.ts                Preload of `bun test` that gives each run its own temp folder and removes it with the processes left behind.
│   │   └── tsconfig.json                         TypeScript type-check settings of the machine-settings package.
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
│   │   ├── bunfig.toml                           Makes the memory-store package's `bun test` runs use a temp folder of their own, removed with the run.
│   │   ├── package.json                          Package manifest of memory-store: its two commands, seven library entries, scripts and dependencies.
│   │   ├── ts/                                   Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it.
│   │   │   ├── agent-answers.ts                  Reads an agent's answer against its contract and words the request for agents that answer in a JSON block.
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
│   │   │   │   │   │   ├── comments.ts           Turns doc comments into plain documentation text, with the line trimming that other comment readers share.
│   │   │   │   │   │   ├── index.ts              Lists the programming languages repo-map can analyse and picks the right one for a file by its extension.
│   │   │   │   │   │   ├── python.ts             Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup.
│   │   │   │   │   │   ├── rust.ts               Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup.
│   │   │   │   │   │   ├── test-support.ts       Test helpers that analyse one source file and read its imports, used names and definitions for the language tests.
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
│   │   │   │   │   └── run-repo-map-explorer.sh  Launches the repo-map explorer so that it also answers to this machine's tailnet name, not only to loopback.
│   │   │   │   ├── explore/                      Runs agents that explore a repository for problems and check what was found, and remembers their jobs across aborts.
│   │   │   │   │   ├── coupling.ts               Computes how a repository's folders depend on each other, from imports and from files that change together in git.
│   │   │   │   │   ├── decoupling-pass.ts        Has agents examine a repository's folders for mixed concerns and missing boundaries, and records what they find.
│   │   │   │   │   ├── explain-pass.ts           The exploring pass that has explainers, big-tier scouts, judge each due finding against the source and rate or close it.
│   │   │   │   │   ├── findings.ts               The rules agents get for reporting problems in the code, the check of their findings, and where these are stored.
│   │   │   │   │   ├── index.ts                  Lists the code-exploring passes of `repo-map populate` in the order they run.
│   │   │   │   │   ├── recorded-jobs.ts          Runs exploring agents so that their work survives an aborted run: a later run collects what was left open.
│   │   │   │   │   ├── records.ts                Remembers which agent explored what in a repository, so later runs skip finished work and collect open work.
│   │   │   │   │   ├── types.ts                  Shared data shapes for exploring a repository with agents: what a pass is, its plan and result, and recorded jobs.
│   │   │   │   │   └── workflow-pass.ts          Has agents list a repository's main workflows and follow each through all modules, recording problems they find.
│   │   │   │   ├── file-reads.ts                 Records which files a piece of work reads, so that its result can be kept until one of them changes.
│   │   │   │   ├── folder-ids.ts                 Short IDs for directories: the start of the sha256 of a directory's path, one length for all directories of a tree. IDs…
│   │   │   │   ├── folder-moves.ts               Answers from git's history where the files of directories that no longer exist lie now, and which directory a present…
│   │   │   │   ├── git.ts                        All git access of the repository map: lists files, reads them at a commit and finds what changed, moved or vanished.
│   │   │   │   ├── index.ts                      Public library surface of the repository map: what other packages can import from it.
│   │   │   │   ├── map-addresses.ts              Turns what an agent names (a full path, a folder ID or `<folder ID>/<file name>`) into full paths of one tree.
│   │   │   │   ├── module-map/                   Decides which files belong to a repository's map and reads the comment line at the top of each.
│   │   │   │   │   ├── default.repomapignore     Default list of files left out of every repository's map, such as lockfiles, generated code and images.
│   │   │   │   │   ├── module-lines.ts           Reads the comment at the top of a file and shortens it to the one line the map shows.
│   │   │   │   │   ├── test-support.ts           Test helpers for repo-map: throwaway repositories, stored notes and overviews, and commands played within the test.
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
│   │   │   │   │   ├── overviews.ts              Stores every version of each directory's overview in an append-only log per directory, and picks the closest one.
│   │   │   │   │   ├── page.ts                   Checks and stores new directory overviews, and decides which stored version a tree shows and why it is stale.
│   │   │   │   │   └── staleness.ts              The one rule that decides whether a directory's overview is out of date, and why.
│   │   │   │   ├── paths.ts                      Helpers on repository-relative paths: parent and enclosing directories, and an ordering that ignores the locale.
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
│   │   │   │   │   ├── directory-views.ts        Prepares what a scout that writes or checks overviews is shown of each directory, and estimates its size.
│   │   │   │   │   ├── job-log.ts                The append-only log of agent jobs in a map's store, each open until its result is filled in.
│   │   │   │   │   ├── measure.ts                Runs Repomix on a repository's files, counts each file's tokens to group work for scouts, and applies a path scope.
│   │   │   │   │   ├── pack.ts                   Writes the files a scout (read-only agent) is to read as parts small enough for one read each.
│   │   │   │   │   ├── report-lines.ts           Words the report and dry-run lines that repo-map's scout passes share, such as groups, scout counts and cost.
│   │   │   │   │   ├── scout-rounds.ts           Starts the factory's scouts for a pass, waits for them, checks what each did and retries missed work once.
│   │   │   │   │   ├── split.ts                  Splits measured files into scout groups near a token target, keeping the files of a directory together.
│   │   │   │   │   └── types.ts                  Types shared by repo-map's scout passes: measured files, their groups and packs, and the record of a scout run.
│   │   │   │   ├── store.ts                      Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely.
│   │   │   │   ├── test-setups.ts                Finds which files bun and vitest configurations load for a test run and adds them to the import graph.
│   │   │   │   ├── types.ts                      Shared data shapes of directory overviews, and the repository map's own error type with its codes.
│   │   │   │   ├── usage.ts                      Answers who uses a file: its importers, the users of each name it offers and the tests that load it.
│   │   │   │   ├── views/                        Computes what the map shows for the whole repository, a directory, a file or a test path, and formats it as text.
│   │   │   │   │   ├── render.ts                 Turns the map's index, views, overviews and file usages into compact markdown for agents and people.
│   │   │   │   │   ├── types.ts                  Defines the data shapes of the map's index and of directory, file and test views at each detail level.
│   │   │   │   │   └── views.ts                  Computes what the map shows for the repository index and for a directory, file or test path at each detail level.
│   │   │   │   └── visualize/                    The map viewer: a web page for browsing repository maps, served locally or saved as a copy that opens from disk.
│   │   │   │       ├── assets.ts                 Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory.
│   │   │   │       ├── client-lib.ts             Shared pure helpers of the map viewer: node ids, URL fragments, state colours, escaping and start page entries.
│   │   │   │       ├── client.ts                 Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages.
│   │   │   │       ├── client/                   Browser code of the map explorer, the web page for browsing a repository's map as a picture, a file tree and pages.
│   │   │   │       │   ├── app.ts                The map explorer page's central store: shown repository, selection, theme, URL navigation and live graph reload.
│   │   │   │       │   ├── canvas.css            Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint.
│   │   │   │       │   ├── data.ts               Loads the explorer's data, from the document embedded in a static copy or from the server's API.
│   │   │   │       │   ├── palette.css           Styles the explorer's search overlay: backdrop, card, search field, result rows and status line.
│   │   │   │       │   ├── palette.ts            The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one.
│   │   │   │       │   ├── shell.ts              The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel.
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
│   │   │   │   ├── memory.ts                     Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and the order of facts.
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
│   │   │   └── util.ts                           Shared basics of the memory-store library: its error type, value and error checks, JSON lines and safe file writes.
│   │   └── tsconfig.json                         Type-check settings for memory-store and the web page of its explorer app.
│   └── merge-queue/                              Package that merges work into a git branch: merges take turns in a queue and can share one run of the checks.
│       ├── README.md                             Documents how merges into one branch take turns, share check runs and move it, and what the caller must supply.
│       ├── bunfig.toml                           Makes the merge-queue package's `bun test` runs use a temp folder of their own, removed with the run.
│       ├── package.json                          Package manifest of merge-queue: its single public entry, check scripts and its dependency on memory-store.
│       ├── src/                                  Lands a branch on a git target branch: merges take turns in a queue and can share one run of the checks.
│       │   ├── batch.ts                          Lets merges waiting in the queue share one check run by testing them as one stack.
│       │   ├── commands.ts                       The shape of the command runner a caller hands to the merge queue, and the git call made through it.
│       │   ├── index.ts                          Public import of the merge queue: merging through the queue, moving a branch directly and their types.
│       │   ├── move-target.sh                    Shell script that fast-forwards a branch to a commit and takes a checkout of it along, keeping uncommitted changes.
│       │   ├── move.ts                           Moves a branch or a checkout's HEAD under the repository's merge lock, without a turn in any queue.
│       │   └── queue.ts                          Runs one merge: waits its turn for the target branch, then prepares, checks, seals and lands it.
│       └── tsconfig.json                         TypeScript type-check settings of the merge-queue package.
├── perf/                                         Records the app's timings, machine state, factory history and tool calls, and reports and benchmarks where time goes.
│   ├── README.md                                 Explains the performance records and factory records: what is kept, where it lies, how to read, report and measure.
│   ├── bench/                                    Commands that measure user-visible waits and sizes on demand, to compare commits and instances.
│   │   ├── bundle_size.py                        Benchmark of how many script bytes each page of the built web frontend loads at first.
│   │   ├── canvas.py                             Measures how long the drawing canvas keeps a user waiting: opening, drawing, editing and moving it, on desktop and…
│   │   ├── common.py                             Shared base of the benchmarks: finds the backend to measure, times requests and records and prints results.
│   │   ├── factory_views.py                      Measures the first read of what the factory's Plans view and its task board load for a repository.
│   │   ├── open_session.py                       Benchmarks how long opening a long agent session takes and how many bytes it moves.
│   │   ├── page.py                               Benchmark that drives the web app in a headless browser and measures what users wait for, typing included.
│   │   ├── search.py                             Benchmark of the search over all sessions, for words that many, few and no sessions hold.
│   │   ├── session_start.py                      Benchmarks how long a new agent session takes until it is ready, with and without a spare thread to take over.
│   │   └── static_builds.py                      What benchmarks of static frontend exports share: serving and naming the builds, and a browser's input and traces.
│   ├── browser_report.py                         Reports what users felt in the web page: waits split by cause, traffic, smoothness, slow inputs and memory.
│   ├── compact.py                                Turns finished days of raw performance records into Parquet with daily summaries and drops old detail.
│   ├── factory_export.py                         Command that copies the agent factory's figures and reviews and the app's workspace reviews into lasting records.
│   ├── factory_records.py                        Stores records of the agent factory for good in Parquet tables, and reads them back as polars frames.
│   ├── follow.py                                 Command that follows one performance figure over days or weeks and names the commits where it jumped.
│   ├── moment_report.py                          Reports what the machine, its processes and agents were doing at a given time or during the slowest events.
│   ├── package.json                              Makes the TypeScript performance recorder importable as the workspace package `perf`, with its type check.
│   ├── record-cases.json                         Shared test cases that hold the Python and TypeScript performance recorders to the same record line format.
│   ├── recorder.py                               Records timings and sizes measured in the app's Python processes as one JSON line per event.
│   ├── recorder.ts                               Records timings, traces and event loop lag of the app's TypeScript processes as one JSON line per event.
│   ├── report.py                                 Command that reports where the app's time goes, ranking bottlenecks from the performance records.
│   ├── report_parts.py                           Shared rules of the performance reports: which records count, what they are compared with and how they print.
│   ├── reports/                                  Dated written reports of evaluation rounds on the performance of the app and on the agent factory.
│   │   ├── 2026-12-27-1332-analysis.md           First performance report: the baseline figures of the app's key waits on dev that later rounds compare with.
│   │   ├── 2026-12-27-1523-analysis.md           Dated analysis of the app's performance: key waits of the dev instance and the causes found for slow ones.
│   │   ├── 2026-12-27-1523-optimization.md       Dated outcome of a performance round: waits before and after, what was changed, rejected or left to the user.
│   │   ├── 2026-12-31-1712-analysis.md           ?
│   │   ├── 2026-12-31-1712-optimization.md       ?
│   │   ├── 2027-01-01-0251-canvas.md             ?
│   │   ├── 2027-01-01-0836-analysis.md           ?
│   │   ├── 2027-01-01-0836-diff-scroll.md        ?
│   │   ├── 2027-01-01-0836-typing.md             ?
│   │   ├── 2027-01-01-0916-factory-views.md      ?
│   │   ├── 2027-01-01-1135-optimization.md       ?
│   │   └── factory/                              Dated written reports on the agent factory: an analysis report and an optimization report.
│   │       ├── 2026-12-28-0805-analysis.md       Dated analysis of the agent factory's cost, run time and failures, with the faults found and their evidence.
│   │       ├── 2026-12-28-0805-optimization.md   Dated outcome of an agent factory round: the fixes built, the figure each should move and what stays open.
│   │       ├── 2027-01-01-1400-analysis.md       ?
│   │       └── 2027-01-01-1400-optimization.md   ?
│   ├── review_records.py                         Declares the lasting tables of code reviews and their translations, and tells what became of each finding.
│   ├── session_cleanup.py                        `python -m perf.session_cleanup [--delete]` removes old tool output from Pi's session files; without the flag it only…
│   ├── session_links.py                          Tells what a session of the factory's agents belonged to: supervisor, wave, plan, workspace and the factory's commit.
│   ├── store.py                                  Reads the stored performance records and daily summaries as polars frames, raw and compacted alike.
│   ├── tool_calls.py                             Records every tool call of every Pi session for good, so the sessions may lose their tool output later.
│   └── tsconfig.json                             TypeScript type-check settings for the TypeScript files directly in `perf/`.
├── pi-extensions/                                Add-ons for Pi, the coding agent program: open files an agent changed, and wake terminal Pi on tool events.
│   ├── README.md                                 Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server.
│   ├── files.ts                                  Pi extension adding `/files`: pick a file the agent changed in this session and open it.
│   ├── tool-server-wake.ts                       Pi extension that brings terminal Pi what gigachad's tool server has for it: process news and other agents' messages.
│   └── tsconfig.json                             TypeScript settings for checking the Pi extensions, based on those of genai-host.
├── pyproject.toml                                The Python project definition: backend dependencies, tool settings, and the list of src/lib packages and their borders.
├── redeploy.sh                                   The one way to deploy production: updates its checkout, takes dependencies and restarts the services.
├── roles/                                        Defines the kinds of agent threads the app can start, each with its model, tools, skills and instructions.
│   ├── coding.role.md                            Role of the Pi tab's coding threads: adds an own workspace with review and merge tools, user memory and notes.
│   ├── subagent.role.md                          ?
│   ├── supervisor.role.md                        Role of threads that drive agent-factory tasks: the base setup plus the factory, brainstorm and message tools.
│   ├── thread.role.md                            Base role the other roles include: the model, tools, skill and extensions that interactive agent threads get.
│   ├── workbench-canvas.role.md                  Role of the chat beside a canvas: the setup every thread gets, with the canvas instructions added.
│   ├── workbench-latex.role.md                   Role of the chat beside a LaTeX project: the base setup with the LaTeX writing guide and prompt added.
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
│   ├── backup-production-database.sh             Backs up the production database to the user's home folder and keeps the newest three backups.
│   ├── compress_ui.py                            Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it.
│   ├── dev-db-from-prod.sh                       Replaces the development database with a copy of production's, to try things on real data.
│   ├── machine-job.sh                            Runs a project's long job in a reserved terminal session on this or another machine and follows its log.
│   ├── machine-sessions.sh                       Shell functions that find the tmux and screen sessions gigachad reserves for jobs on a machine.
│   ├── machine-settings.sh                       Shell entry that prints this machine's settings, or whether it is short of CPU or memory, for other programs.
│   ├── setup-postgres.sh                         Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker.
│   └── sync-factory-answers.sh                   Writes the files generated from the factory's and genai-host's answer sources, or checks that they are current.
├── skills/                                       Skills shipped in this repository: instructions agents load when a task calls for them.
│   ├── analyze-factory/                          Skill by which agents analyze the agent factory's cost and run time from its stored records.
│   │   ├── SKILL.md                              Skill for analyzing where the agent factory wastes money and time, and for judging its reviews.
│   │   ├── frames.py                             Loads the stored factory records as data frames for the analysis commands of the analyze-factory skill.
│   │   ├── open-measurements.md                  Open questions about the agent factory that only later records can answer, each with its baseline and query.
│   │   └── sections/                             Parts of the analyze-factory skill, one per topic of the factory's work, such as cost, waiting, rework and reviews.
│   │       ├── context.md                        Part of the factory analysis skill on agents' prompt size, context growth, cache use and use of the repository map.
│   │       ├── cost.md                           Part of the factory analysis skill on why cost per merged task changed, by role and model.
│   │       ├── messages.md                       Part of the factory analysis skill on whether messages between agents arrive and get answers.
│   │       ├── orchestration.md                  Part of the factory analysis skill on what orchestrators cost beside the writing and reviewing of code.
│   │       ├── planning.md                       Part of the factory analysis skill on how well specifications were cut into tasks.
│   │       ├── reviews.md                        Part of the factory analysis skill on judging whether reviews find what matters and their translations are right.
│   │       ├── rework.md                         Part of the factory analysis skill on redone work and quality, to be read before proposing any saving.
│   │       ├── tools.md                          Part of the factory analysis skill on how many tool calls agents make, their size and their failures.
│   │       └── waiting.md                        Part of the factory analysis skill on where wall time goes: queues, gate runs and waits.
│   ├── analyze-performance/                      Skill by which agents analyze where the app's time goes and how it performs.
│   │   ├── SKILL.md                              Skill for measuring gigachad's speed and data use and finding what makes it slow or stuttering.
│   │   ├── open-measurements.md                  Open performance questions that only later records can answer, each with its baseline and way of counting.
│   │   └── sections/                             Parts of the analyze-performance skill, one per area examined, such as the backend, search and session start.
│   │       ├── backend.md                        Part of the performance skill on slow routes, engine calls and blocked event loops.
│   │       ├── bundle.md                         Part of the performance skill on page load time and script size.
│   │       ├── conversation.md                   Part of the performance skill on opening, scrolling and streaming a session or chat.
│   │       ├── data-transfer.md                  Part of the performance skill on bytes sent, polling and repeated reads.
│   │       ├── factory.md                        Part of the performance skill on the factory's views, commands and waits.
│   │       ├── search.md                         Part of the performance skill on the pickers and on search over sessions, chats and files.
│   │       └── session-start.md                  Part of the performance skill on how long starting an agent session takes.
│   ├── gigachad-latex/                           Skill that tells agents how the user wants LaTeX written.
│   │   └── SKILL.md                              Skill that tells agents how the user wants LaTeX written, above all presentations.
│   └── gigachad-plugin/                          Skill that teaches coding agents to write a gigachad plugin: a page with live data for one project.
│       └── SKILL.md                              Instructions for agents on writing a gigachad plugin: a page with live data for one project.
├── src/                                          The app's source: Python backend and its libraries, web frontend, native app, diagram service and PDF parser.
│   ├── backend/                                  The Python web server behind the app: its web API, access checks, live sync and helper processes.
│   │   ├── __init__.py                           Empty file that makes the backend folder an importable Python package.
│   │   ├── http_plumbing.py                      Shared HTTP helpers of the backend: error mapping, event streams, heartbeats, content policy, caching, compression.
│   │   ├── identity.py                           Works out who sends a request and whether they may act on the host machine.
│   │   ├── install_deps.py                       Installs Node.js and the locked frontend packages, and repairs outdated lock files in development.
│   │   ├── jupyter_service.py                    Separate process that runs the Jupyter Server and its notebook kernels for all backend workers.
│   │   ├── machine_samples.py                    Samples what the whole machine is doing every few seconds, so that slow moments can be explained.
│   │   ├── plugin_service.py                     Separate process that runs the servers of project plugins for all backend workers.
│   │   ├── preview_gate.py                       Access gate in front of factory previews: lets only logins with host access reach a preview's running app.
│   │   ├── preview_picker.js                     Lets the user point at an element of a framed preview: the gate adds this script to the pages it serves into the app's…
│   │   ├── request_records.py                    Records how the backend performs and runs the hourly jobs that compact and export the stored records.
│   │   ├── reverse_proxy.py                      Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser.
│   │   ├── routes/                               The backend's web API: HTTP, live-stream and WebSocket addresses the app calls, one file per topic.
│   │   │   ├── __init__.py                       Empty package marker that makes the route modules importable as backend.routes.
│   │   │   ├── architecture.py                   HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language.
│   │   │   ├── assets.py                         Serves the bytes of a user's stored binary files, such as images, by their storage path.
│   │   │   ├── canvases.py                       HTTP and WebSocket API for collaborative canvases: submit edits, read a snapshot, follow new edits.
│   │   │   ├── chat.py                           Streams one reply of the app's plain model chat, with or without the built-in tools.
│   │   │   ├── config.py                         Tells the browser its model defaults and allowed host features, and reads, changes and syncs the user's settings.
│   │   │   ├── decisions.py                      HTTP routes to list decisions taken on the owner's behalf and to overrule one.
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
│   │   │   ├── library.py                        HTTP API of the store of agents, skills and connectors, relayed from genai-host.
│   │   │   ├── logins.py                         HTTP API for signing in to and out of everything that needs a login, through genai-host.
│   │   │   ├── machines.py                       HTTP API of the user's machines and hosts: list and probe them for the UI, and answer what other hosts ask of this one.
│   │   │   ├── models.py                         HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts.
│   │   │   ├── neovim.py                         WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection.
│   │   │   ├── ocr.py                            Streams the text and LaTeX formulas a vision model reads out of an image.
│   │   │   ├── perf.py                           HTTP route through which the web page adds its measurements to the performance records.
│   │   │   ├── pi.py                             Supporting HTTP API of the agent chat tab: start folders, file mentions, videos, packages, findings, memory and notes.
│   │   │   ├── plugins.py                        HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions.
│   │   │   ├── projects.py                       HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.
│   │   │   ├── repo_map.py                       Shows the machine's repository map viewer inside the app, as a read-only proxy on the backend.
│   │   │   ├── scheduled_tasks.py                HTTP API to list, create, change, delete and run the user's scheduled agent tasks.
│   │   │   ├── schemas.py                        Request and response shapes that several backend route files share: chats, file listings, mounted files and canvases.
│   │   │   ├── share_links.py                    HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login.
│   │   │   ├── sync.py                           Live stream that tells a user's open devices which of their documents and other resources changed.
│   │   │   ├── terminal.py                       WebSocket that runs a login shell on the host for the app's terminal, or shows an agent thread's running processes.
│   │   │   ├── theme.py                          Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme.
│   │   │   ├── thread_workspace.py               HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.
│   │   │   ├── threads.py                        The web app's API for agent threads: create, list, send to, fork and delete them, and follow them over sockets.
│   │   │   ├── tool_server.py                    Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins.
│   │   │   ├── upstream.py                       Turns failures of previews and of services the backend uses into HTTP errors, for routes that let them escape.
│   │   │   ├── vault_access.py                   `/api/vault-access`: which secrets and passkeys of the owner's password managers agents may use. Host access only.
│   │   │   └── workbench.py                      HTTP routes of the workbench: open LaTeX, Markdown and PDF files, create the first two, each with its own agent chats.
│   │   ├── server.py                             The backend application: puts together all routes, browser access rules, background services and the built web app.
│   │   ├── sync.py                               Passes database change notifications on to each user's open browser tabs, so devices stay in sync.
│   │   ├── thread_feed.py                        Serves the page's agent-thread socket: live events of subscribed threads and notices that something changed.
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
│   │   │   ├── operation.ts                      Defines what planning and applying a diagram edit yield, and the error that refuses one with a message for the user.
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
│   │   ├── wire.ts                               Defines the data the diagram service sends and accepts: the model, its views and layouts, and the edit operations.
│   │   └── workspace.ts                          Loads a diagram workspace from in-memory sources and links each element and view to its place in the source.
│   ├── config.py                                 Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys.
│   ├── desktop/                                  The app for Linux, Windows and Android: a native window around the web frontend, with notifications and self-updates.
│   │   ├── .gitignore                            Keeps the desktop app's build output and generated Tauri schemas and permissions out of git.
│   │   ├── Cargo.toml                            Rust package manifest of the app for Linux, Windows and Android: Tauri, its plugins and the release profile.
│   │   ├── build-appimage.sh                     Builds the Linux AppImage of the app with the media plugins its web view needs.
│   │   ├── build.rs                              Build step of the Tauri app: embeds its configuration and puts its own commands under access control.
│   │   ├── capabilities/                         Permissions of the Linux desktop app: which native functions its own bundled page may call.
│   │   │   └── default.json                      Grants the app's bundled page the native functions it may call, such as notifications and updates.
│   │   ├── gen/                                  Holds the Gradle project that builds the app's Android version, a native window around the web frontend.
│   │   │   └── android/                          The Gradle project that builds the Android app, a native window around the web frontend.
│   │   │       ├── .editorconfig                 Editor formatting rules for the Android project's files.
│   │   │       ├── .gitignore                    Keeps the Android project's build output, IDE state, key files and Tauri-generated settings out of git.
│   │   │       ├── app/                          The Gradle module of the Android app itself: its sources, its build script and its ProGuard rules.
│   │   │       │   ├── .gitignore                Keeps the files Tauri generates into the Android app module out of git.
│   │   │       │   ├── build.gradle.kts          Build script of the Android app: package settings, the Rust library build, dependencies and release signing.
│   │   │       │   ├── proguard-rules.pro        Place for the Android app's own code-shrinking rules; it holds only the commented template.
│   │   │       │   └── src/                      Source folder of the Android app, a native window around the web frontend: manifest, Kotlin code and resources.
│   │   │       │       └── main/                 Main sources of the Android app: its manifest, Kotlin code and Android resources such as icon, themes and layout.
│   │   │       │           ├── AndroidManifest.xml  Android manifest of the app: its permissions, its one screen, the update receiver and file sharing.
│   │   │       │           ├── java/             Source root of the Android app's Kotlin code: its screen, restarting the app and installing its own updates.
│   │   │       │           │   └── dev/          Package path folder leading to the Android app's Kotlin code: its screen, restarting and self-updates.
│   │   │       │           │       └── gigachadbot/  Package folder for the Android app's Kotlin code: its screen, restarting the app and installing its own updates.
│   │   │       │           │           └── app/  Kotlin code of the Android app: its one screen, restarting the app and installing its own updates.
│   │   │       │           │               ├── AppPlugin.kt  Android side of the app's restart and self-update: checks a manifest, downloads the APK and installs it.
│   │   │       │           │               └── MainActivity.kt  The Android app's one screen: draws edge to edge and keeps the page above the keyboard.
│   │   │       │           └── res/              Android resources of the app: its screen layout, colours, texts, themes, launcher icon and list of file paths.
│   │   │       │               ├── layout/       Android screen layouts of the app: holds the layout of its main screen.
│   │   │       │               │   └── activity_main.xml  Template screen layout with a placeholder text, which the app's own screen code does not load.
│   │   │       │               ├── mipmap-anydpi-v26/  Defines the Android app's launcher icon for Android 8.0 (API 26) and later.
│   │   │       │               │   └── ic_launcher.xml  Composes the Android launcher icon from a foreground image and a background colour.
│   │   │       │               ├── values-night/  Theme of the Android app for the system's dark mode.
│   │   │       │               │   └── themes.xml  Dark mode copy of the Android app's base theme, identical to the default one.
│   │   │       │               ├── values/       Default Android resources of the app: its colours, texts, theme and launcher icon background.
│   │   │       │               │   ├── colors.xml  Template colour palette of the Android project, which the app's themes do not use.
│   │   │       │               │   ├── ic_launcher_background.xml  Sets the white background colour of the Android launcher icon.
│   │   │       │               │   ├── strings.xml  Holds the name the Android app shows in the launcher and on its screen title.
│   │   │       │               │   └── themes.xml  Base theme of the Android app: Material 3, following day and night, without a title bar.
│   │   │       │               └── xml/          XML configuration resource of the Android app: holds its list of file paths.
│   │   │       │                   └── file_paths.xml  Lists the folders from which the Android app's file provider may hand out files.
│   │   │       ├── build.gradle.kts              Top-level Gradle build of the Android app: pins the Android and Kotlin build plugins and the repositories.
│   │   │       ├── buildSrc/                     The Android app's own Gradle build code, written in Kotlin: a plugin for Rust and a build task.
│   │   │       │   ├── build.gradle.kts          Builds the Android project's own Gradle code and registers its Rust plugin.
│   │   │       │   └── src/                      Source folder of the Android app's own Gradle build code, written in Kotlin: a plugin for Rust and a build task.
│   │   │       │       └── main/                 Holds the Android app's own Gradle build code, written in Kotlin: a plugin for Rust and a build task.
│   │   │       │           └── java/             Source root of the Android app's own Gradle build code, written in Kotlin: a plugin for Rust and a build task.
│   │   │       │               └── dev/          Package path folder leading to the code of the Android app's own Gradle build: a Rust plugin and task.
│   │   │       │                   └── gigachadbot/  Package folder for the code of the Android app's own Gradle build: a plugin for Rust and a build task.
│   │   │       │                       └── app/  Holds the code of the Android app's own Gradle build: a plugin for Rust and a build task.
│   │   │       │                           └── kotlin/  Kotlin code of the Android app's Gradle build: a plugin for Rust and a build task.
│   │   │       │                               ├── BuildTask.kt  Gradle task that compiles the Rust library for one Android target through the Tauri CLI.
│   │   │       │                               └── RustPlugin.kt  Gradle plugin that adds one build variant per processor type and runs the Rust build before packaging.
│   │   │       ├── gradle.properties             Gradle settings of the Android build: memory, configuration cache and compatibility switches.
│   │   │       ├── gradle/                       Holds the Gradle wrapper of the Android app's build: the wrapper's Java archive and its settings.
│   │   │       │   └── wrapper/                  Gradle wrapper files of the Android app's build: the wrapper's Java archive and its properties file.
│   │   │       │       ├── gradle-wrapper.jar    ?
│   │   │       │       └── gradle-wrapper.properties  Pins the Gradle version the Android build downloads and runs.
│   │   │       ├── gradlew                       Gradle's standard launch script for Linux and macOS, which runs the Android build with the pinned Gradle.
│   │   │       ├── gradlew.bat                   Gradle's standard launch script for Windows, which runs the Android build with the pinned Gradle.
│   │   │       └── settings.gradle               Names the modules of the Android Gradle build: the app and those Tauri adds.
│   │   ├── mise.toml                             Pins the tool versions the app is built with: Rust, the Tauri CLI and patchelf.
│   │   ├── src/                                  The native program of the app for Linux, Windows and Android: one window around the web frontend, with app updates.
│   │   │   ├── android.rs                        Rust bridge to Android for what only Android can do: restart the app, find and install an update.
│   │   │   ├── dev_mode.rs                       Desktop dev mode: opens the window on a server's live page instead of the bundled one.
│   │   │   ├── lib.rs                            Start of the app on Linux, Windows and Android: registers plugins and commands and opens its window.
│   │   │   ├── main.rs                           Entry point of the app's desktop program, which only starts the app defined in the crate's library.
│   │   │   ├── mode.rs                           Stores whether the app shows its bundled frontend or a server's live page, and opens its window accordingly.
│   │   │   └── updates.rs                        Lets the app check for a newer release and install it, on request of the frontend.
│   │   ├── tauri.android.conf.json               Android's settings of the app: it opens on the phone UI and takes updates from its own release file.
│   │   ├── tauri.conf.json                       Main configuration of the app: its window, bundled frontend, update source and Linux packages.
│   │   └── tauri.windows.conf.json               Windows settings of the app: a per-user installer and its own update release file.
│   ├── frontend/                                 The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files.
│   │   ├── .npmrc                                npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old.
│   │   ├── AGENTS.md                             Tells coding agents to read the installed Next.js version's own docs before writing frontend code.
│   │   ├── CLAUDE.md                             Points Claude at the frontend's shared agent instructions in AGENTS.md.
│   │   ├── app/                                  The web frontend's pages by address: the main app, the phone UI, the presentation window and share links.
│   │   │   ├── _components/                      The desktop app's shell: starts the app and joins sidebar, tabs, chats and editors into one window.
│   │   │   │   ├── App.tsx                       The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects.
│   │   │   │   ├── AppChrome.tsx                 The frame shown once around all tabs: the sidebar, the pickers and the windows the settings menu opens.
│   │   │   │   ├── AppEntry.dev.tsx              Development stand-in for the app entry that renders the app in the browser only.
│   │   │   │   ├── AppEntry.tsx                  Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt.
│   │   │   │   ├── AppShell.tsx                  The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers.
│   │   │   │   ├── AppSidebar.tsx                Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it.
│   │   │   │   ├── CanvasLedge.tsx               The ledge of a canvas that fills the center: it takes the canvas into the left sidebar, and what it was opened over…
│   │   │   │   ├── FloatViewButton.tsx           Button that moves what a tab shows into a floating window, by clicking or dragging it out.
│   │   │   │   ├── TabContent.tsx                The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.
│   │   │   │   ├── WorkspaceSurface.tsx          Picks what a tab shows (chat, agent, document, workbench, factory, view, plugin) and the top bar to match.
│   │   │   │   ├── deepLink.ts                   Reads the `?open=` link parameter that tells the app which chat or workspace item to show at startup.
│   │   │   │   ├── useTabChat.ts                 Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts.
│   │   │   │   └── useTabRecording.ts            Reports to the performance records which screen the front tab shows and when the app has finished loading.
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
│   │   │   │   ├── factory/                      The phone page `/m/factory`: the web address of the agent factory's screen in the phone UI.
│   │   │   │   │   └── page.tsx                  The phone's factory page at `/m/factory`, which shows the factory's home screen.
│   │   │   │   ├── file/                         The phone page `/m/file`: shows one file full screen, a canvas attachment or a file of a mounted folder.
│   │   │   │   │   └── page.tsx                  The phone page `/m/file` that shows one file full screen: a canvas attachment or a file of a mounted folder
│   │   │   │   ├── files/                        The phone page `/m/files`: browses mounted folders and projects, one folder or project's documents at a time.
│   │   │   │   │   └── page.tsx                  The phone's files page: the mounted folders and projects, one folder or one project's documents
│   │   │   │   ├── layout.tsx                    The frame of the phone UI under `/m`: an edge-to-edge viewport and what installs it to the home screen.
│   │   │   │   ├── new/                          The phone page `/m/new`: starts a new agent session, chat or factory task.
│   │   │   │   │   └── page.tsx                  The phone page `/m/new` that starts a new agent session, chat or factory task.
│   │   │   │   ├── page.tsx                      The phone UI's start page `/m`, which forwards to the list of sessions.
│   │   │   │   ├── sessions/                     The phone page `/m/sessions`: the phone UI's start screen, listing agent sessions and chats together, with search.
│   │   │   │   │   └── page.tsx                  The phone page `/m/sessions` that lists agent sessions and chats together, with search.
│   │   │   │   ├── task/                         The phone page `/m/task`: shows the one factory task that its address names.
│   │   │   │   │   └── page.tsx                  The phone page that shows one factory task
│   │   │   │   ├── thread/                       The phone page `/m/thread`: shows one agent session as a live conversation.
│   │   │   │   │   └── page.tsx                  The phone page `/m/thread` that shows one agent session as a live conversation.
│   │   │   │   ├── wave/                         The phone page `/m/wave`: shows the one factory wave that its address names.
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
│   │   │   │   ├── AppPreviewFrame.tsx           Sandboxed frame that shows a running preview of an app inside a column.
│   │   │   │   ├── AssistantChat.tsx             Reusable small assistant chat: streams model replies and shows the message list with a composer.
│   │   │   │   ├── HtmlFrame.tsx                 Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs.
│   │   │   │   ├── LaTeXMarkdown.tsx             The app's markdown component: every surface renders markdown through it, loading the real renderer on first use.
│   │   │   │   ├── LazyPdfViewer.tsx             Loads the PDF viewer and the PDF page preview on demand, in the browser only.
│   │   │   │   ├── MarkdownBlock.tsx             Markdown shown as its source, in the code block of the chat.
│   │   │   │   ├── MissingFile.tsx               The shared "File missing" placeholder, with image and video elements that fall back to it.
│   │   │   │   ├── PdfViewer.tsx                 The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF.
│   │   │   │   ├── PlotDraft.tsx                 Small image of a plot draft as the model saw it; a click opens it in full in a new tab.
│   │   │   │   ├── PlotElement.tsx               Shows a Plotly chart from an agent, notebook or saved figure, with zoom, fullscreen, copy, save and download.
│   │   │   │   ├── VisualActions.tsx             The Copy and Save buttons of a plot or diagram that a chat or agent thread produced.
│   │   │   │   ├── WholeOutput.tsx               Fetches the full text of a shortened tool output and hands it to what displays it.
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
│   │   │   │   │   ├── insertBlock.ts            Where a block that is inserted into a Markdown source goes.
│   │   │   │   │   ├── katex.ts                  Loads the KaTeX formula renderer only when the first formula appears.
│   │   │   │   │   ├── literalTags.ts            Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting.
│   │   │   │   │   ├── loadRenderer.ts           Loads the markdown renderer on demand and names the properties it takes.
│   │   │   │   │   ├── markdown.css              Styles the text of the app's rendered markdown: headings, lists, tables, checkboxes, editing controls and outline.
│   │   │   │   │   ├── markdownTables.ts         Finds the tables in a markdown source and writes edits of a cell, row or column back into it.
│   │   │   │   │   ├── math.ts                   Decides which dollar signs in markdown are math and which are money or shell variables.
│   │   │   │   │   ├── modules.d.ts              Type declaration for the Turndown plugin that ships no types.
│   │   │   │   │   ├── selectionToMarkdown.ts    Turns a selection in rendered markdown back into markdown, so copied text keeps formulas, code and tables.
│   │   │   │   │   └── sourceBlocks.ts           Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back.
│   │   │   │   ├── passages/                     Lets users ask about or comment on text selected in shown content, and sends the comments to an agent.
│   │   │   │   │   ├── CommentTray.tsx           Bar of the comments waiting to be sent to one recipient, with their list and a Send button.
│   │   │   │   │   ├── PassageActions.tsx        The Ask and Comment buttons shown next to selected text.
│   │   │   │   │   ├── PassageCards.tsx          Floating cards at selected text: one to write a comment, one to ask about it and read the streamed answer.
│   │   │   │   │   ├── Passages.tsx              Lets a user ask about or comment on text selected in rendered content, on any surface.
│   │   │   │   │   ├── commentStore.ts           Keeps the comments on selected passages that wait to be sent, per recipient, across reloads and browser tabs.
│   │   │   │   │   ├── passage.ts                Defines a commented passage: how it is anchored, found again in a changed text and worded for an agent.
│   │   │   │   │   ├── passageText.ts            Gives the selected passage of rendered markdown as markdown for an agent to read.
│   │   │   │   │   ├── shownText.ts              Reads the text a container shows and converts between text offsets and selections in the page.
│   │   │   │   │   ├── sourceLines.ts            Finds where the markdown source holds a passage selected in the rendered view.
│   │   │   │   │   ├── usePassageMarks.ts        Highlights commented passages in a view and finds them again when its content changes.
│   │   │   │   │   └── useSendComments.ts        Sends all waiting comments of one recipient to the agent as a single message.
│   │   │   │   ├── pdf/                          Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview.
│   │   │   │   │   ├── PdfLoadFailure.tsx        What the PDF views show when a document does not load: "File missing" with its name, or a plain error.
│   │   │   │   │   ├── PdfPageSlot.tsx           One page of the PDF viewer: draws it, bridges redraws with an older picture, and tints it to the app's theme.
│   │   │   │   │   ├── PdfPages.tsx              Shows all pages of a PDF stacked at a fixed width, for small read-only previews.
│   │   │   │   │   ├── PdfZoomControls.tsx       The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper.
│   │   │   │   │   ├── pdf.css                   Gives PDF pages the theme's paper and text colours while images and slides keep their own.
│   │   │   │   │   ├── pdfCanvas.ts              Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages.
│   │   │   │   │   ├── pdfLayout.ts              Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area.
│   │   │   │   │   ├── pdfPageRegions.ts         Finds the images and links on a PDF page so theme coloring can spare them.
│   │   │   │   │   ├── pdfPassages.ts            Reads selected passages of a PDF and finds commented ones again on its pages.
│   │   │   │   │   ├── pdfText.ts                Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands.
│   │   │   │   │   ├── pdfjsWorker.ts            Tells the PDF library where to load its background worker and image decoders from.
│   │   │   │   │   ├── usePdfPageWindow.ts       Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing.
│   │   │   │   │   └── usePdfZoom.ts             The PDF viewer's zoom by buttons, Ctrl/Cmd + wheel, pinch and two fingers, keeping the zoomed spot in place.
│   │   │   │   ├── plotTheme.ts                  Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme.
│   │   │   │   └── visualFiles.ts                Tells saved plots and diagrams from other documents by their file name ending.
│   │   │   ├── diagram/                          Shared parts of the app's diagrams: the React Flow canvas, cards and connections, and a frame for drawn pictures.
│   │   │   │   ├── DiagramCard.css               Selection, highlight and keyboard focus styles of a diagram card.
│   │   │   │   ├── DiagramCard.tsx               The box of one card in a diagram: border, fill, header for frames, selection and highlighting.
│   │   │   │   ├── DiagramDetails.tsx            Shows a diagram with a details panel for the selection, beside it when wide and as a bottom sheet when narrow.
│   │   │   │   ├── DiagramLine.css               Styles diagram connections: widths, halo, dashes, travelling dots and the pressable area.
│   │   │   │   ├── DiagramLine.tsx               Draws one diagram connection along given points with arrow and label, for use in a React Flow edge.
│   │   │   │   ├── DiagramShapes.tsx             The SVG drawing of diagram shapes and connections, in canvas units, for the canvas and the phone's viewer.
│   │   │   │   ├── DiagramSurface.css            Maps React Flow's colours to the app's theme and thickens strokes when zoomed out.
│   │   │   │   ├── DiagramSurface.tsx            The pan-and-zoom canvas every diagram is drawn on, for viewing or editing.
│   │   │   │   ├── PictureFrame.css              Styles the frame of a drawn diagram that can be panned and zoomed within a text.
│   │   │   │   ├── PictureFrame.tsx              Frames a drawn mermaid diagram or mind map so it can be panned, zoomed, copied and saved.
│   │   │   │   ├── PictureHost.tsx               Box that decides whether a drawn diagram inside keeps its own height or fills the box.
│   │   │   │   ├── nestedNodes.ts                Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs.
│   │   │   │   ├── useConnectionRoutes.ts        Decides when a diagram's connections are routed around its cards, and what is drawn until the routes arrive
│   │   │   │   ├── useDiagramDetail.ts           Defines how much a diagram card shows at the current zoom: full, compact or minimal.
│   │   │   │   ├── useSurfaceCamera.ts           The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card.
│   │   │   │   └── useUnchangedItems.ts          Keeps unchanged diagram cards and connections as the same objects so React Flow does not redraw them.
│   │   │   └── ui/                               The web frontend's shared interface parts: buttons, dialogs, popovers, pickers, sidebars, cards and the message editor.
│   │   │       ├── ActionMenu.tsx                A menu of plain actions at its trigger: it stays inside the window, opens with its first row focused and moves between…
│   │   │       ├── AmbientCopy.tsx               Shows the app's animated background inside a floating window, lined up with the background around it.
│   │   │       ├── ArchitectureIcon.tsx          The icon for architecture views: a gridded plane over two plain ones, drawn in lucide's style.
│   │   │       ├── BoardColumn.tsx               A kanban board column: a framed header with title and count over a scrolling list of cards.
│   │   │       ├── CenterCard.tsx                A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right…
│   │   │       ├── Collapse.tsx                  Wrapper that eases its content open and shut, the app's shared expand/collapse motion.
│   │   │       ├── CommandPicker.tsx             The search-list-and-preview picker behind the app's finders, opened by a button or a shortcut.
│   │   │       ├── Composer.tsx                  The message card users type prompts into, with its dictation and send/stop buttons.
│   │   │       ├── ComposerEditor.tsx            The text editor inside the desktop message composers: a growing markdown field with highlighting and live math.
│   │   │       ├── ComposerMicButton.tsx         Dictation button of a message box, with the live transcript shown above it.
│   │   │       ├── ConnectionStatus.tsx          Small status line telling the user the backend connection is connecting, reconnecting or offline.
│   │   │       ├── ContainerCard.tsx             A collapsible card in a board column that groups other cards, with title, progress and meta line.
│   │   │       ├── CoverCenterButton.tsx         Lets what lies in the left sidebar take the center's place, and gives it back.
│   │   │       ├── DataTable.tsx                 Sortable, filterable table over plain records, offered to plugin pages as their table.
│   │   │       ├── Dialog.tsx                    A yes/no question in a small dialog window, asked before a destructive action.
│   │   │       ├── Disclosure.tsx                The app's fold-out row with a chevron, and a static row that lines up with it.
│   │   │       ├── DocumentLoadState.tsx         The loading placeholder and the load error with Retry that document views show.
│   │   │       ├── EditorPage.tsx                Layout of a page for editing one entry in place: title, properties, sections and a notice.
│   │   │       ├── ElevatedContainer.tsx         A surface that gets a brighter fill the deeper it is nested, giving cards and panels consistent depth.
│   │   │       ├── ErrorBoundary.tsx             Catches a crash while drawing a part of the app and shows a message with a reload button in its place.
│   │   │       ├── ErrorText.tsx                 Small red line for an error message, announced to screen readers; nothing when there is no error.
│   │   │       ├── Field.tsx                     A form control with a small caption above it, in a regular and a compact spacing.
│   │   │       ├── FindBar.tsx                   The app's own find-in-page bar on Ctrl or Cmd+F, which replaces the browser's.
│   │   │       ├── FloatingWindow.tsx            The app's modal window with its shared header, and the animated panel that gives floating windows their look.
│   │   │       ├── IconButton.tsx                The app's small square icon-only button with hover, focus and disabled looks.
│   │   │       ├── InlineConfirm.tsx             One-line yes/no question shown in place of a dialog, e.g. before deleting a row.
│   │   │       ├── InlineText.tsx                Text the user edits in place: click to edit, Enter or leaving saves, Escape cancels.
│   │   │       ├── Library.tsx                   Shared look of a searchable list of entries in folding sections, for the sidebar and wide windows.
│   │   │       ├── ListRow.tsx                   One-line entry of a sidebar list with state dot, title, details and hover actions.
│   │   │       ├── MenuPopover.tsx               A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short.
│   │   │       ├── Meter.tsx                     Thin progress bar filled to a given percentage.
│   │   │       ├── ModalBackdrop.tsx             The fading, dimmed full-window layer behind dialogs, floating windows and picker previews.
│   │   │       ├── PanelToggleButton.tsx         Icon button that opens or closes a side panel, its icon and name following side and state.
│   │   │       ├── PillPopover.tsx               A pill-shaped button that opens an animated panel above or below it; the base of the app's pickers.
│   │   │       ├── PillTabs.tsx                  A row of pill buttons to choose one option, usable as plain toggles or as accessible tabs.
│   │   │       ├── PopoverSelector.tsx           A dropdown to pick one item from a list, with optional category tabs, footer and a settings view.
│   │   │       ├── ReplacedTexts.tsx             Messages with the user's text that a file does not hold, to copy it from: another writer changed the same lines, or a…
│   │   │       ├── SaveAsModal.tsx               Small dialog asking for one name, e.g. to save a chat; Enter submits.
│   │   │       ├── SelectionCard.tsx             Floating card beside selected text, closed by Escape or a press outside.
│   │   │       ├── SessionCard.tsx               Entry of one agent session or chat in a picker: state, title, age and place or search snippet.
│   │   │       ├── SessionDot.tsx                The dot of a session's state, the same wherever a session or its work shows: a pulsing dot for what goes on, a still…
│   │   │       ├── SidePanel.tsx                 The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls.
│   │   │       ├── SidebarTakeover.tsx           Lets the view in front fill the app's left sidebar while it is on screen, e.g. a diff with its file list.
│   │   │       ├── Skeleton.tsx                  Shimmering placeholder block shown where content is still loading.
│   │   │       ├── Spinner.tsx                   Centred loading sign for a window's content.
│   │   │       ├── StatusDot.tsx                 The small coloured dot showing whether something is idle, working, waiting on the user, done or failed.
│   │   │       ├── StyledSelect.tsx              The app's own dropdown select, as a boxed form field or as plain inline text.
│   │   │       ├── Switch.tsx                    The app's on/off switch for settings.
│   │   │       ├── ToolbarButtons.tsx            Parts of an icon toolbar: separator, tool button and undo and redo buttons.
│   │   │       ├── TreeGuides.tsx                Drawing parts of the compact tree lists: connecting lines, row marks and aligned value columns.
│   │   │       ├── UnfoldingTools.tsx            A toolbar button that unfolds further tools sideways, for those rarely needed.
│   │   │       ├── ViewSwitch.tsx                Segmented switch between a few views or modes, one pressed button per option.
│   │   │       ├── WorktreesIcon.tsx             The icon for git worktrees: one node branching into three, drawn in lucide's style.
│   │   │       ├── center.ts                     The room of the center between the two sidebars: it is wide enough to work in, or a sidebar takes its place whole.
│   │   │       ├── columnResize.tsx              Lets the user drag the chat column's width by the side edges of its cards and remembers it.
│   │   │       ├── composerEditor/               Editor extensions for markdown text fields: colours, rendered formulas and typing aids while text is written.
│   │   │       │   ├── composerHighlighting.ts   Colours the message draft as markdown while typing and marks skills, commands and file mentions in it.
│   │   │       │   ├── liveMath.ts               Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them.
│   │   │       │   ├── markdownDraft.ts          The markdown editing setup shared by the message box and the in-place editing of rendered text.
│   │   │       │   ├── markdownEditing.ts        Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences.
│   │   │       │   ├── markdownLanguage.ts       The markdown language of the draft fields, which loads the grammar of a code fence or HTML tag only when one appears.
│   │   │       │   └── typingBurst.ts            Joins keys that arrive faster than pictures, as a dictation program types them: each changes the editor's state and is…
│   │   │       ├── controlClasses.ts             Style classes that give fields and buttons one look across the app.
│   │   │       ├── file-tree/                    The shared tree widget for projects, files, sessions and diffs, with its open branches and in-place renaming.
│   │   │       │   ├── FileTree.tsx              The app's shared tree of projects, files, sessions and diffs, with drag, rename, create and row menus.
│   │   │       │   ├── useFileTree.ts            Remembers which branches of a file tree are open, across tabs and reloads.
│   │   │       │   └── useInlineRename.ts        Tracks which tree row is being renamed in place, one at a time.
│   │   │       ├── pages.ts                      Style classes of the pages that editors, previews and notebooks lie on.
│   │   │       ├── snap-view/                    Lets views float as windows or dock in the sidebar, side panel or a tab, keeping their content as they move.
│   │   │       │   ├── Ledge.tsx                 The grip on the top edge of a view that lives in two places, large in the center or in the left sidebar: dragged…
│   │   │       │   ├── ModeKeys.tsx              Handles the modes' keyboard: Alt and a letter toggles one, arrows walk its list, Escape steps out.
│   │   │       │   ├── README.md                 Guide to views that float, dock or fill a tab: how to add one, make it a sidebar mode and open its entries.
│   │   │       │   ├── SidebarView.tsx           Shows the view docked in the left sidebar, in place of the navigation.
│   │   │       │   ├── SnapBar.tsx               Title bar of a view that floats, is docked in the left sidebar or lies on the stage, used to drag and close it.
│   │   │       │   ├── SnapContent.tsx           Renders each open view's content once and moves it between window, side panel and sidebar without remounting.
│   │   │       │   ├── SnapWindows.tsx           Draws the floating view windows and handles their dragging, resizing and snapping into docks.
│   │   │       │   ├── Stage.tsx                 The middle of a tab: a view opened on its stage slides over the chat, which stays mounted beneath and cannot be reached…
│   │   │       │   ├── TabView.tsx               Shows a floating view as the content of a tab.
│   │   │       │   ├── content.ts                Opens an entry picked in an overview beside the front tab and tells which views are on screen.
│   │   │       │   ├── defineSnapView.ts         Registry of view kinds that float, dock or fill a tab, through which a feature defines and opens its view.
│   │   │       │   ├── detachDrag.ts             Drags a view out of its tab, side panel or sidebar so that it pops free as a floating window.
│   │   │       │   ├── frame.ts                  Shared sizes and styles of a floating view's frame.
│   │   │       │   ├── magnet.ts                 Works out where a dragged view would land (tab, side panel or sidebar) and how strongly edges pull.
│   │   │       │   ├── openViews.ts              Keeps which views are open beside the tabs, floating or docked, across reloads and restarts of the native app.
│   │   │       │   └── sidebarTools.ts           Runs the modes: left sidebar tools such as the factory, entered and left per tab with everything opened from them.
│   │   │       └── top-bar/                      The floating toolbar over a tab's content, which shrinks or turns into a card so it does not cover the conversation.
│   │   │           ├── TopBar.tsx                The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation.
│   │   │           ├── TopBarFit.tsx             Defines how a top bar and the page below share room: collapsing controls, page offset and clipping.
│   │   │           └── TopBarSlots.tsx           Named places in a top bar into which the screen below renders its controls.
│   │   ├── contexts/                             State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions.
│   │   │   ├── FirstPaintContext.tsx             Lets a view show its content before it reads what stands beside it: under `ReadsAfterFirstPaint`, reads that ask…
│   │   │   ├── HostScaleContext.ts               Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it.
│   │   │   ├── KeyScope.tsx                      Keeps keyboard shortcuts of floating boxes, such as canvas windows, apart from those of the app around them.
│   │   │   ├── ProjectContext.tsx                Gives the app its project list and the actions to create, rename, archive and delete projects.
│   │   │   ├── SettingsContext.tsx               Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access.
│   │   │   ├── StartupReadContext.tsx            Limits how long the app's startup reads may take, retries them, and shows failures in one banner.
│   │   │   ├── TabContext.tsx                    Defines what a workspace tab is and can show, and hands the current tab to the components inside it.
│   │   │   ├── UndoDeleteContext.tsx             Lets the user undo a deletion or dismissal for six seconds before it is carried out, with a notice on screen.
│   │   │   ├── tabWorkingDirectory.ts            Records which folder each tab is working in, as claimed by the surface the tab shows.
│   │   │   └── useShowsSessions.ts               Whether the sidebar's projects list their chats, agents and worktrees.
│   │   ├── css-escape.d.ts                       Type declaration for the `css.escape` package, which ships none.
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
│   │   │   │   ├── ToolsMenu.tsx                 Menu of the chat's message box that switches the chat tools on and off.
│   │   │   │   ├── attachToComposer.ts           Attaches an existing file to the chat composer as a live reference to its source.
│   │   │   │   ├── attachments.ts                The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads.
│   │   │   │   ├── chatStore.ts                  Holds one tab's chat messages and usage, and streams the model's reply into them.
│   │   │   │   ├── messages/                     Draws the messages of a chat: questions with their attachments, and answers with their reasoning.
│   │   │   │   │   └── ChatMessage.tsx           Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.
│   │   │   │   ├── tokenPacer.ts                 Smooths streamed reply text, so it appears at a steady pace instead of in bursts.
│   │   │   │   ├── toolRenderers.tsx             Draws a chat's tool call: its row and, below it, the result such as a plot, diagram or sources.
│   │   │   │   ├── toolRun.tsx                   Converts a chat's tool call into the form agent sessions use, so both share one tool row.
│   │   │   │   ├── tools.ts                      Defines how chat tools look and start: their labels, icons and whether they are on by default.
│   │   │   │   ├── useChatChanges.ts             Keeps an open chat current with other devices: reads it again once one of them wrote its file, never during a reply…
│   │   │   │   ├── useChatConfig.ts              Gives every tab the available models and system prompts, and saves changes to the model setup.
│   │   │   │   ├── useChatPersistence.ts         Saves a tab's chat to its history file and takes in what other devices wrote to it.
│   │   │   │   ├── useChatPicker.ts              Loads the chat picker's data: the login's listed chats and search hits in their content.
│   │   │   │   ├── useChatRequestSettings.ts     The user's image and search settings as the fields every chat request carries, current whenever a setting changes.
│   │   │   │   ├── useChatSkills.ts              Offers the plain chat's skills as `$name` suggestions in the message box.
│   │   │   │   ├── useChatTurns.ts               Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments.
│   │   │   │   ├── useEnabledTools.ts            Keeps which tools the model may call in each tab's chat, starting new chats with the user's last choice.
│   │   │   │   ├── useFilePicker.ts              Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one.
│   │   │   │   ├── useProjectDocuments.ts        Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message.
│   │   │   │   └── useSeedModel.ts               Gives a new chat tab the model the user used last, or none when the catalog does not serve it.
│   │   │   ├── conversation/                     What chats and agent threads share: scrolling turns, tool calls, the message box and attachment views.
│   │   │   │   ├── ComposerDock.tsx              Floats the message box over its conversation, raised under a greeting while the conversation is empty.
│   │   │   │   ├── ConversationColumn.tsx        The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads.
│   │   │   │   ├── ConversationTurnCard.tsx      The card of one conversation turn, open or collapsed to a header with a preview.
│   │   │   │   ├── MessageAttachments.tsx        Draws the attachments of a message as small image tiles and file chips, each opening a preview.
│   │   │   │   ├── TurnQuestion.tsx              The question and answer parts of a conversation turn, with their edit, copy and branch actions.
│   │   │   │   ├── TurnRail.tsx                  Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click.
│   │   │   │   ├── WideModeToggle.tsx            The top bar button that switches a conversation between its set column width and the full pane width.
│   │   │   │   ├── answerPassage.ts              Reads the text a user selected inside an agent's answer, to ask about it or comment on it.
│   │   │   │   ├── attachments.ts                Attachment handling shared by chats and agent threads: re-reading source files, saving edits, finding uploads.
│   │   │   │   ├── composer/                     The message box of chats and agent threads: unsent drafts, attachments, chips, suggestions and drawings.
│   │   │   │   │   ├── AttachmentChip.tsx        Chips above the message box for the attachments of the draft and of earlier messages.
│   │   │   │   │   ├── ChatInput.tsx             The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers.
│   │   │   │   │   ├── CompletionMenu.tsx        The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling.
│   │   │   │   │   ├── ComposerControls.tsx      The message box's "+" menu for adding attachments, and the panel look its menus share.
│   │   │   │   │   ├── DrawingAttach.tsx         The message box's drawing dialog, which attaches a drawing as an image or as text read from it by OCR.
│   │   │   │   │   ├── DrawingCanvas.tsx         Drawing pad of the message box, whose pen strokes are uploaded as an image on confirm.
│   │   │   │   │   ├── LazyDrawingCanvas.ts      Loads the message box's drawing pad on demand, keeping it out of the start page's bundle.
│   │   │   │   │   ├── TextChip.tsx              Chip for one staged text of the message box: hover to peek at it, click to edit it.
│   │   │   │   │   ├── composerChips.ts          Holds the labelled texts, such as large pastes, staged above the message box for the next message.
│   │   │   │   │   ├── useComposerDraft.ts       Keeps the message box's unsent text and moves or drops it with its chips, attachments and comments.
│   │   │   │   │   └── useDraftAttachments.ts    Keeps the files a composer sends along: uploads, references and previews, stored with the conversation's draft.
│   │   │   │   ├── preview/                      Shows what an attachment holds, in a card on hover or a full preview, and lets text attachments be edited.
│   │   │   │   │   ├── AttachmentHoverCard.tsx   The peek card shown when hovering an attachment: a small scrollable preview above it.
│   │   │   │   │   ├── AttachmentPreview.tsx     Opens the full preview of an attachment: images in a floating window, PDFs and text in the tab's file panel.
│   │   │   │   │   ├── AttachmentView.tsx        The ways an attachment can be drawn: its icon, its text as formatted markdown, or the image, video or PDF itself.
│   │   │   │   │   └── NeovimAttachment.tsx      Lets a text attachment be edited in Neovim from its preview.
│   │   │   │   ├── searchHits.tsx                The bar over a transcript's search hits: steps through them, also with Enter and Shift+Enter, and clears them, also…
│   │   │   │   ├── tools/                        Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays.
│   │   │   │   │   ├── CodemodeTool.tsx          Shows a codemode call, a script an agent runs, with its script as highlighted JavaScript.
│   │   │   │   │   ├── DiffView.tsx              Draws what an opened tool call shows: a file change, a file's text, a shell command or terminal output.
│   │   │   │   │   ├── MemoryTool.tsx            The rows of the user memory tools in chats and agent threads: what was read, saved or changed in one line; opened, the…
│   │   │   │   │   ├── ProcessDetails.tsx        The folded "Process details" line that hides an agent turn's reasoning and non-read tool calls behind their counts.
│   │   │   │   │   ├── RowFigures.tsx            Shows the result size and run time at the end of a tool call's row.
│   │   │   │   │   ├── ToolCallRow.tsx           The default row for one tool call in a conversation: status and preview, expandable to its input and output.
│   │   │   │   │   ├── ToolRowFrame.tsx          The shared collapsible frame of a tool call's row, with the text and collapsed view of a run's result.
│   │   │   │   │   ├── format.ts                 Turns a tool call's name, arguments and run time into the category, preview, command and duration texts its row shows.
│   │   │   │   │   ├── patch.ts                  Parses diff text from tool results into paired left and right lines for the side-by-side diff view.
│   │   │   │   │   ├── renderers.ts              The registry through which a feature gives a tool its own row in chat and agent transcripts.
│   │   │   │   │   ├── terminalText.ts           Turns a tool's text output into coloured spans, by its terminal colour codes or by what the words mean.
│   │   │   │   │   ├── tools.css                 Styles for tool call rows, their expanded details and diffs, and the folded "Process details" line.
│   │   │   │   │   └── types.ts                  Defines the shape of a tool call and its result that tool rows in the chat and agent transcripts read.
│   │   │   │   ├── useAttachmentLabel.ts         Chooses the name an attachment is shown under on chips, message tiles and previews.
│   │   │   │   ├── useConversationRecording.ts   Reports the conversation in front to the performance records, including how long a sent message and its answer take.
│   │   │   │   └── useTextHighlights.ts          Highlights search hits in a conversation's rendered text and scrolls to the one being shown.
│   │   │   ├── editor/                           Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals.
│   │   │   │   ├── AssistedConsoleEditor.tsx     Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines.
│   │   │   │   ├── ConsoleEditor.tsx             Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers.
│   │   │   │   ├── DockedViews.tsx               Shows the views docked in a tab as tabs of that tab's side panel.
│   │   │   │   ├── DocumentEditor.tsx            Picks the right viewer or editor for a document by its path: image, PDF, architecture source, canvas or text.
│   │   │   │   ├── DocumentPicker.tsx            Search window to attach a document, listing the current project's documents or those of all projects.
│   │   │   │   ├── EditorShell.tsx               Frame of a document editor: an overlay that fills the pane, with a paper or transparent background.
│   │   │   │   ├── EditorSidebar.tsx             AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection.
│   │   │   │   ├── EditorViewSwitch.tsx          The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts.
│   │   │   │   ├── FilePanel.tsx                 The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.
│   │   │   │   ├── FileViewer.tsx                File finder window: fuzzy search, folder browsing and a preview of the highlighted file.
│   │   │   │   ├── InsertVisual.tsx              Picker that inserts a saved plot or diagram into the text being edited.
│   │   │   │   ├── LazyDocumentEditor.ts         Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.
│   │   │   │   ├── LazyOCRPanel.ts               Loads the OCR panel on demand, since it opens only after an OCR drawing.
│   │   │   │   ├── MarkdownEditor.tsx            The editor of a Markdown file in the file panel: its rendered page, edited block by block, or its source text.
│   │   │   │   ├── NeovimEditor.tsx              Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view.
│   │   │   │   ├── OCRPanel.tsx                  Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat.
│   │   │   │   ├── RawFileView.tsx               Read-only view of an image or PDF file on disk that refreshes when the file changes.
│   │   │   │   ├── RootFileView.tsx              Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file.
│   │   │   │   ├── ShellTerminal.tsx             Floating terminal windows, one per tab, running a login shell on the backend host.
│   │   │   │   ├── TextDocumentEditor.tsx        Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor.
│   │   │   │   ├── architecture/                 The architecture editor: draw, connect and edit a project's software architecture as a diagram or as text.
│   │   │   │   │   ├── ArchitectureDetails.tsx   Fills the architecture diagram's details panel for the selected element or connection.
│   │   │   │   │   ├── ArchitectureDiagramSurface.tsx  The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections.
│   │   │   │   │   ├── ArchitectureEdge.css      Styles the handle that bends a selected connection in the architecture diagram.
│   │   │   │   │   ├── ArchitectureEdge.tsx      Draws one connection of the architecture diagram and lets the user bend and label it.
│   │   │   │   │   ├── ArchitectureMenu.tsx      The text button that the architecture editor's controls around the diagram are made of.
│   │   │   │   │   ├── ArchitectureNodeCard.css  Styles an architecture diagram card's text, connection handles, resize grips and remove button.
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
│   │   │   │   ├── canvas/                       The infinite drawing canvas: ink, diagrams, text notes, images and live document windows, edited together live.
│   │   │   │   │   ├── CanvasDocumentEditor.tsx  Full-screen editor for a canvas stored in the database, synced live with other clients.
│   │   │   │   │   ├── CanvasEditor.tsx          The infinite pan and zoom canvas itself: assembles ink, diagrams, frames, attachment windows, text notes and toolbar.
│   │   │   │   │   ├── CanvasResizeHandle.tsx    The corner grip that resizes text notes and attachment windows on the canvas.
│   │   │   │   │   ├── CanvasTextNote.tsx        A text note on the canvas: rendered Markdown that turns into its source text while edited.
│   │   │   │   │   ├── CanvasToolMenu.tsx        The tools a pen with its buttons does not need, behind one menu, and the button that puts the chosen one away.
│   │   │   │   │   ├── CanvasToolbar.tsx         The desktop canvas toolbar: add menu, ink tools, lasso and screenshot selection, undo, redo and zoom.
│   │   │   │   │   ├── CompanionCanvas.tsx       Shows a stored drawing canvas in a window or side panel beside the tab's main content.
│   │   │   │   │   ├── FileCanvasEditor.tsx      Editor for a canvas kept as a file in a file root, autosaving back to that file.
│   │   │   │   │   ├── LazyCanvas.ts             Loads the canvas editors on demand, so pages that only might show a canvas stay small.
│   │   │   │   │   ├── SharedCanvas.tsx          The canvas a visitor sees and edits after opening a share link.
│   │   │   │   │   ├── attachments/              Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases.
│   │   │   │   │   │   ├── CanvasAddMenu.tsx     The canvas's plus menu: places pages, project files, architecture diagrams and other canvases on it.
│   │   │   │   │   │   ├── CanvasAttachmentWindow.tsx  A live window on the canvas showing a PDF, document, architecture diagram or nested canvas.
│   │   │   │   │   │   ├── CanvasDocumentAttachment.tsx  Shows a Markdown note or a Plotly plot read-only inside a canvas window, following its file.
│   │   │   │   │   │   ├── CanvasFrameView.tsx   Draws a page or an image lying on the canvas, with its move, resize and delete controls.
│   │   │   │   │   │   ├── canvasTransfer.ts     Lets selected ink be dragged from one canvas into another, such as into or out of a nested canvas window.
│   │   │   │   │   │   ├── useCanvasAttachments.ts  Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal, their files.
│   │   │   │   │   │   ├── useCanvasInsert.ts    Puts new content on a canvas: pages, images, attachment windows and images pasted from the clipboard.
│   │   │   │   │   │   └── useCanvasScreenshot.ts  Captures a dragged rectangle of the canvas as a PNG, for the clipboard and the canvas's chat.
│   │   │   │   │   ├── camera/                   Pan and zoom of the drawing canvas, with the dotted background grid that moves along.
│   │   │   │   │   │   ├── CanvasDotGrid.tsx     The dotted background grid that moves and scales with the canvas.
│   │   │   │   │   │   ├── CanvasMinimap.tsx     The overview behind a button in the canvas's corner: all content, with the visible part framed. A press or drag on it…
│   │   │   │   │   │   ├── liveCamera.ts         Types the drawing canvas's camera as shown in the current frame, held outside React state.
│   │   │   │   │   │   └── useCanvasCamera.ts    Pan and zoom of one desktop canvas by wheel, pointer drag and touch, and conversion from screen to canvas points.
│   │   │   │   │   ├── canvas.css                Styles the drawing canvas's paper surface and the title bars of the windows on it.
│   │   │   │   │   ├── canvasFailures.tsx        Keeps the latest failed action of a drawing canvas and shows it where it belongs.
│   │   │   │   │   ├── diagram/                  ?
│   │   │   │   │   │   ├── DiagramControls.tsx   What floats over the canvas's diagram: the bar of the selected shape or connection, and the field that edits its text.
│   │   │   │   │   │   ├── DiagramLayer.tsx      The canvas's shapes and connections, pressed to select, move, resize and connect them.
│   │   │   │   │   │   ├── ShapeTools.tsx        The toolbar's shapes, unfolded on demand.
│   │   │   │   │   │   └── useDiagram.ts         Editing of a canvas's diagram: placing, selecting, moving, resizing, connecting and labelling its shapes.
│   │   │   │   │   ├── exportCanvasPdf.ts        Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI.
│   │   │   │   │   ├── ink/                      Handwriting on the canvas: pen settings and controls, pointer input turned into strokes, and drawing the finished ones.
│   │   │   │   │   │   ├── CanvasStrokeLayer.tsx  Draws all finished pen and highlighter strokes of the canvas.
│   │   │   │   │   │   ├── InkTools.tsx          Pen, highlighter and eraser controls, with colour and width, for the drawing canvas and PDF viewer.
│   │   │   │   │   │   ├── canvasInk.ts          Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.
│   │   │   │   │   │   ├── recognizeShape.ts     Tells which shape a hand-drawn outline stands for.
│   │   │   │   │   │   └── useInkSurface.ts      Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box.
│   │   │   │   │   ├── oldScratch.ts             Moves the unsaved scratch canvas that older builds kept in the browser into a stored canvas.
│   │   │   │   │   ├── selection/                Selecting, moving and resizing things on the canvas: lasso for ink and shapes, drags for frames, windows and notes.
│   │   │   │   │   │   ├── CanvasSelectionOverlay.tsx  Draws the canvas's selection visuals: outlines, lasso, copy and delete buttons, and the capture rectangle.
│   │   │   │   │   │   ├── canvasSelection.ts    Geometry of the lasso selection: which strokes and diagram shapes a lasso catches and how they move and scale.
│   │   │   │   │   │   ├── useCanvasDrag.ts      Moves and resizes frames, windows and text notes on the canvas by dragging, one undo step per drag.
│   │   │   │   │   │   ├── useCanvasSelection.ts  Selects strokes and shapes with a lasso and moves, scales, copies, deletes or hands them to another canvas.
│   │   │   │   │   │   └── useRubberBand.ts      Switches the canvas between drawing, lasso selection and screenshot, and tracks the shape being dragged.
│   │   │   │   │   ├── useCanvasHistory.ts       Undo and redo for a canvas or annotated PDF, sparing the edits other people make during or after a step.
│   │   │   │   │   ├── useCanvasPointer.ts       Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools.
│   │   │   │   │   ├── useCanvasTextNotes.ts     Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer.
│   │   │   │   │   └── useCollaborativeCanvas.ts  Keeps one canvas in sync with the server, so several clients can edit it at the same time.
│   │   │   │   ├── clipboardPaste.ts             Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files near them.
│   │   │   │   ├── diff/                         Code review views: show changed files as a diff, take comments on lines and send or copy them as one review.
│   │   │   │   │   ├── DiffSurface.tsx           The diff view: a tree of changed files beside each file's diff and its review comments.
│   │   │   │   │   ├── DiffViewer.tsx            Folder diff view of a git checkout: live changes, line notes, handing on the review, editing a file in Neovim.
│   │   │   │   │   ├── FileSection.tsx           Renders one file of a diff, unified or side by side, with its review notes under their lines.
│   │   │   │   │   ├── LazyDiffViewer.ts         Loads the code review views (folder diff, branch diff) on demand, in the browser only.
│   │   │   │   │   ├── ReviewAnnotations.tsx     The review comments of a diff: saved notes, the field to write one, and the button that hands the review over.
│   │   │   │   │   ├── branchPatch.ts            Parses a branch's diff from the backend into files for the diff view
│   │   │   │   │   ├── diffSelection.ts          Turns the browser's text selection in a diff into the anchor of a review note
│   │   │   │   │   ├── diffTree.tsx              The changed-files tree of the diff views, with git status, counts, a path filter and totals, following the current file
│   │   │   │   │   ├── review.ts                 Review notes on diff lines: anchoring, finding the line again after changes, storage and review text
│   │   │   │   │   ├── useBranchDiff.ts          Loads a branch's diff for a view, can keep it live, and runs the review comments on it.
│   │   │   │   │   ├── useDiffLayout.ts          Decides whether a diff is shown unified or side by side, from the user's setting and the pane width.
│   │   │   │   │   ├── useDiffNeovim.ts          Opens a changed file in Neovim against its committed version, saves it and follows renames and changes on disk.
│   │   │   │   │   ├── useDiffScroll.ts          Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes
│   │   │   │   │   ├── useDrawnRows.ts           How much of a diff is drawn: first what a pane shows, then by itself the rest, or all at once on request.
│   │   │   │   │   ├── useReviewSession.ts       Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard
│   │   │   │   │   └── useRootDiff.ts            Keeps the changed files and patches of a git checkout up to date for the folder diff, without polling while idle
│   │   │   │   ├── neovimDisplay.ts              The browser terminal that shows a Neovim session and passes keys and size changes to it.
│   │   │   │   ├── neovimProtocol.ts             Defines the JSON messages between the browser and a Neovim session on the backend.
│   │   │   │   ├── neovimSession.ts              One live Neovim session in the browser: its socket to the backend and the commands waiting for it.
│   │   │   │   ├── openDocuments.ts              Lets code that closes, replaces or moves a document first have its open editors save their unsaved text.
│   │   │   │   ├── pdf/                          Working with PDFs: drawing and highlighting on the pages, and an AI assistant that answers questions about them.
│   │   │   │   │   ├── AnnotatedPdfViewer.tsx    PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download
│   │   │   │   │   ├── LazyAnnotatedPdfViewer.ts  Loads the annotatable PDF viewer on demand, in the browser only
│   │   │   │   │   ├── LazyPdfAssistant.ts       Loads the PDF assistant on demand, in the browser only
│   │   │   │   │   ├── PdfAssistant.tsx          Adds an AI assistant to a PDF: a side chat, questions about selected text, and the extracted text view
│   │   │   │   │   ├── annotatedPdfExport.ts     Draws the annotations of a PDF into its pages as vector shapes, for the annotated download
│   │   │   │   │   ├── pdfInk.css                Styles the annotation ink drawn over PDF pages.
│   │   │   │   │   └── pdfInk.ts                 Coordinates of PDF annotations: which page a stroke belongs to and where on that page
│   │   │   │   ├── snapViews.tsx                 Defines the editor's floating views: drawing canvases, C4 diagrams, documents and files on disk.
│   │   │   │   ├── terminalSlot.ts               Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell.
│   │   │   │   ├── terminalTheme.ts              Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals.
│   │   │   │   ├── useEditorView.ts              Decides whether a text document opens as source or rendered, and follows file links in a rendered preview.
│   │   │   │   ├── useMarkdownDocument.ts        One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere…
│   │   │   │   ├── useOcrStream.ts               Streams the LaTeX a model reads from an image into editable text.
│   │   │   │   ├── usePreviewEdits.ts            Stores edits made in a rendered Markdown preview straight to the file, and says what the preview shows meanwhile.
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
│   │   │   │   ├── ReviewStep.tsx                One code review as a timeline row with its findings, plus the row parts the factory timelines share
│   │   │   │   ├── TaskHandoff.tsx               Pane with a coder's closing message on its task and the list of files it changed
│   │   │   │   ├── TaskSession.tsx               Read-only view of a factory agent's session, drawn like a normal chat thread, or a message why it shows none
│   │   │   │   ├── TaskTimeline.tsx              Compact history of a factory task by round: messages, checks, reviews, merge and total cost
│   │   │   │   ├── TaskView.tsx                  Desktop screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside
│   │   │   │   ├── WaveOutcome.tsx               What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range
│   │   │   │   ├── WaveTree.tsx                  Nested containers of a board column: tracks and milestones around waves, waves around their done tasks
│   │   │   │   ├── factoryDetail.ts              Writes the markdown overviews that the agent windows show for orchestrators, reviewers, scouts and plans
│   │   │   │   ├── items.ts                      Defines how a workspace tab names a factory board or one of its tasks, and reads that name back
│   │   │   │   ├── panel/                        The agent factory's views in the app: plans and their progress, decisions awaiting the user, and analytics.
│   │   │   │   │   ├── AgentLine.tsx             One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent on click
│   │   │   │   │   ├── BrainstormDocument.tsx    Full pages for a brainstorm idea, a plan and a plan's goal, with texts edited in place and the work on them.
│   │   │   │   │   ├── BrainstormRecords.tsx     The editable pieces of the brainstorm's records that the factory's tree and pages share. An editor never overwrites a…
│   │   │   │   │   ├── DecideInbox.tsx           Inbox in the factory panel of what waits on the owner; a row expands to answer it, approve it or open its plan
│   │   │   │   │   ├── DecidedForYou.tsx         List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction
│   │   │   │   │   ├── FactoryDocs.tsx           Page showing how much of the repository's map an orchestrator or coder agent loads, with token counts and texts
│   │   │   │   │   ├── FactoryGraphPage.tsx      Page with the graph of all of a repository's plans and the links between them.
│   │   │   │   │   ├── FactoryItemPage.tsx       Page of one plan, idea, wave or task of the factory: its document and state, or its plan's tree or graph
│   │   │   │   │   ├── FactoryRelease.tsx        Shows that the running factory is behind its master branch, with a button to promote it
│   │   │   │   │   ├── FactorySidebar.tsx        The factory overview in a sidebar: ideas, plans and fast-lane tasks, what to decide and what was decided
│   │   │   │   │   ├── FactoryTree.tsx           The rows of the factory's tree: a plan with the tree of its work below it, an idea and a fast-lane task. Each says its…
│   │   │   │   │   ├── InsightBlockers.tsx       Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log
│   │   │   │   │   ├── InsightCharts.tsx         Charts and small shared parts of the factory's analytics page: bars, box plots, stacked bars and a trend
│   │   │   │   │   ├── InsightContext.tsx        Analytics views of what fills each agent role's context and what orchestrating the work costs
│   │   │   │   │   ├── InsightHandOvers.tsx      Table on the factory's analytics page of how agents' result hand-overs went, per role
│   │   │   │   │   ├── InsightRuntime.tsx        Analytics views of where the factory's running time went and how many agents worked in parallel
│   │   │   │   │   ├── InsightSpecifications.tsx  Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took
│   │   │   │   │   ├── InsightStandstills.tsx    Analytics section on how long waves stood still while nobody was asked, by week, plan and cause
│   │   │   │   │   ├── InsightSummary.tsx        The top of the factory's analytics page: what got better or worse in the recent waves
│   │   │   │   │   ├── InsightSwimlanes.tsx      Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role
│   │   │   │   │   ├── NodeDetails.tsx           What is known of the work on a plan, goal or task, in two parts for its page: where it stands, and the figures, links,…
│   │   │   │   │   ├── PlanTree.tsx              Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline
│   │   │   │   │   ├── UnloadedPlan.tsx          Loads an ended plan once a view opens it, and shows the loading state or the failure in its place
│   │   │   │   │   ├── WaveAnalytics.tsx         The factory's analytics page: where money and time went, for all waves or a single one
│   │   │   │   │   ├── agentWindow.ts            The context through which any view below the app shell opens a factory agent's page
│   │   │   │   │   ├── brainstormDocument.ts     Models the page of one brainstorm idea or plan: its headings and its merged question, decision and foreign-spec lists.
│   │   │   │   │   ├── brainstormOverview.ts     The model of the factory overview: every idea and plan of a brainstorm as a card in one section.
│   │   │   │   │   ├── cardRuns.ts               Runs the owner's actions on a factory card and keeps a failure's message with that card
│   │   │   │   │   ├── decideInbox.ts            Collects the open brainstorm questions and unapproved plans that wait on the owner into one ordered list
│   │   │   │   │   ├── decisionsByNodeId.ts      Hook giving the owner's open decisions by plan graph node without changing identity needlessly
│   │   │   │   │   ├── factoryList.ts            The groups of the factory's tree: which plan, idea or fast-lane task stands where, each once.
│   │   │   │   │   ├── fastLaneCards.ts          Turns factory tasks started outside a plan into cards of the Building, Landed and Parked sections.
│   │   │   │   │   ├── mapAgentView.ts           Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts
│   │   │   │   │   ├── planChangelog.ts          What the repository's changelog says of one plan. Its entries name their plan, while their titles are free text.
│   │   │   │   │   ├── planGoals.ts              The goals of a plan as the tree, the plan's page and a goal's own page show them: each specification with the wave that…
│   │   │   │   │   ├── planGraph/                The factory panel's graph of plans, waves and tasks, showing what waits for what, with details for each card.
│   │   │   │   │   │   ├── LazyPlanGraph.ts      Loads the factory panel's plan graph only when it is first shown, and only in the browser.
│   │   │   │   │   │   ├── PlanGraph.tsx         The graph of plans, waves and tasks as one component that fills its parent's box and reports the pressed card.
│   │   │   │   │   │   ├── PlanGraphCard.tsx     Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures.
│   │   │   │   │   │   ├── PlanGraphSurface.tsx  The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on
│   │   │   │   │   │   ├── StateDot.tsx          The coloured state mark of the plan graph, with a distinct shape or sign per state
│   │   │   │   │   │   ├── planGraphCrossings.ts  Lets plan graph connections cross the borders of open cards by routing them in pieces and joining the routes
│   │   │   │   │   │   ├── planGraphLayout.ts    Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents.
│   │   │   │   │   │   └── planGraphModel.ts     Turns the factory's work graph into the plan graph's cards, connections, facts and words
│   │   │   │   │   ├── planStatus.ts             What the brainstorm graph says by itself: the looks of a record no work node speaks for, and the entry of an agent's…
│   │   │   │   │   ├── setup/                    The form in which the user sets up a repository's `factory.yaml`, the settings file of the agent factory.
│   │   │   │   │   │   ├── FactorySetupDialog.tsx  Floating window holding the form that sets up a repository's `factory.yaml`
│   │   │   │   │   │   ├── FactorySetupForm.tsx  Form for a repository's `factory.yaml`, the settings file of the agent factory
│   │   │   │   │   │   ├── commandLines.ts       Converts `factory.yaml` command lists to editable lines of text and back
│   │   │   │   │   │   ├── setupValues.ts        Translates between `factory.yaml` values and what the setup form's fields show and send
│   │   │   │   │   │   └── useSetupQuestion.ts   Asks the user to set up the factory before a session starts and waits for the answer
│   │   │   │   │   ├── sortableTable.tsx         Shared cell styles, sortable column headers and row sorting for the factory's analytics tables
│   │   │   │   │   ├── taskLook.ts               Which state a factory task shows, whether that one is final, and how it looks in the factory's tree.
│   │   │   │   │   ├── useBrainstorm.ts          Loads a repository's brainstorm, keeps it current and sends the owner's additions, edits and deletions.
│   │   │   │   │   ├── useFastLaneTasks.ts       Gives the Plans tab a repository's fast-lane factory tasks and the time they were read.
│   │   │   │   │   ├── useLastLook.ts            When the owner last looked at a factory list, so that it can tell what landed since. Kept per device.
│   │   │   │   │   ├── usePlanPages.ts           Reads a repository's brainstorm for the factory's plan pages: cards, plan graph inputs and open decisions
│   │   │   │   │   ├── useSessionWaves.ts        Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm
│   │   │   │   │   ├── waveAnalytics.ts          Defines the columns, cell texts and sort values of the table of what each agent of a factory wave used and cost
│   │   │   │   │   └── waveTone.ts               The tone of a wave's dot, and whether the wave has ended.
│   │   │   │   ├── requestImages.tsx             Attaching images to a factory request or message: picking, pasting, listing and sending them
│   │   │   │   ├── snapAgentView.tsx             Opens a factory agent's page as a view beside the tab in front
│   │   │   │   ├── states.ts                     Gives the factory screens a task's status line, dot colour and board column, and tells when its details moved
│   │   │   │   ├── taskBrief.ts                  Writes a factory task up as readable text: its request, final message and what was said to and by its coder
│   │   │   │   ├── taskReview.ts                 Holds a factory task's diff and the user's review comments on it, and sends them to its coder as one message
│   │   │   │   ├── usage.ts                      Writes the token and spend lines of factory tasks and waves
│   │   │   │   ├── useFactoryRepos.ts            Finds the factory's registered repository for a folder, registering the folder first when needed
│   │   │   │   ├── useFactoryTasks.ts            Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way
│   │   │   │   ├── useTaskSession.ts             Loads a factory agent's session as a read-only transcript and keeps it current while the agent works
│   │   │   │   ├── useTaskTimeline.ts            Loads a factory task's history piece by piece as it grows, and groups it into rounds
│   │   │   │   └── waveTree.ts                   Decides which board column a factory wave belongs to and nests waves by track and milestone.
│   │   │   ├── latex/                            The desktop LaTeX workbench: edit a LaTeX project beside its live-built PDF, add slides and present the deck.
│   │   │   │   ├── AddSlide.tsx                  Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview.
│   │   │   │   ├── DownloadPdfButton.tsx         Button in the LaTeX workbench that saves the built PDF under the document's own name.
│   │   │   │   ├── LatexBuildStatus.tsx          Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click.
│   │   │   │   ├── LatexComments.tsx             Comments and questions on a LaTeX project's built PDF, sent to its chat with their source lines
│   │   │   │   ├── LatexPdfPane.tsx              PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place.
│   │   │   │   ├── LatexRootPicker.tsx           List shown in place of the PDF when a LaTeX file has candidates but no known root document, to choose which file builds.
│   │   │   │   ├── LatexWorkbench.tsx            The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project.
│   │   │   │   ├── LazyLatexWorkbench.ts         Loads the LaTeX workbench on demand so its code stays out of the start page's bundle.
│   │   │   │   ├── present/                      Presents a built LaTeX slide deck: full-screen audience window and presenter view with notes and timer.
│   │   │   │   │   ├── PresentButton.tsx         Button that starts presenting a built PDF by opening the presenter window.
│   │   │   │   │   ├── PresentationWindow.tsx    One window of a PDF presentation, either the audience's full-screen slide or the presenter's view, with its keyboard.
│   │   │   │   │   ├── PresenterView.tsx         The speaker's screen during a presentation: current and next slide, speaker notes, slide count and elapsed time.
│   │   │   │   │   ├── SlideView.tsx             Draws one presentation slide fitted to its box, with live web applets and videos running over it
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
│   │   │   │   ├── MemoryLibrary.tsx             The Memory window's views: a searchable list of topics, and one topic's description and facts to edit
│   │   │   │   ├── memoryUtils.ts                Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting.
│   │   │   │   ├── snapMemoryView.tsx            Registers the user's memory as a left sidebar tool whose topics open beside the tab in front
│   │   │   │   └── useMemoryLibrary.ts           State of the Memory window: reads topics and facts and writes the user's hand edits back in order.
│   │   │   ├── mobile/                           The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch.
│   │   │   │   ├── MobileClient.tsx              Sets up the phone UI's data layer and performance recording, and in the installed app its session notifications.
│   │   │   │   ├── MobileComposer.tsx            The phone's message field with attachments, dictation, Send and Stop, shared by every phone screen that sends messages.
│   │   │   │   ├── MobileScreen.tsx              The frame of the phone's screens: header with back link and title, scrolling body and bottom navigation
│   │   │   │   ├── ModelSheet.tsx                The phone's model picker: a button showing the current model that opens a searchable sheet of models.
│   │   │   │   ├── PhoneOffer.tsx                The user's switch between desktop and phone UI: a banner offering the phone layout and the link back.
│   │   │   │   ├── canvas/                       Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom.
│   │   │   │   │   ├── CanvasList.tsx            The phone's list of canvases, the global ones first and then each project's.
│   │   │   │   │   ├── CanvasViewer.tsx          Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two.
│   │   │   │   │   ├── canvasGeometry.ts         Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen.
│   │   │   │   │   ├── useCanvasDocument.ts      Loads a canvas for the phone's read-only viewer, following other devices' edits where the canvas is stored.
│   │   │   │   │   └── useTouchCamera.ts         Pans and zooms the camera of a read-only phone surface by touch, leaving taps to what lies on it.
│   │   │   │   ├── chat/                         Saved chats on the phone: begin one, read the conversation, continue it with text and files, and choose the model.
│   │   │   │   │   ├── ChatConversation.tsx      A saved chat on the phone: its messages, the message field and the choice of model.
│   │   │   │   │   ├── ChatModelPicker.tsx       Lets the phone user choose which model answers a chat, grouped by provider.
│   │   │   │   │   ├── newChat.ts                Starts a new chat on the phone: saves it empty and leaves its first message for the chat screen to send
│   │   │   │   │   └── useChatSession.ts         Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.
│   │   │   │   ├── composerFiles.ts              Prepares the files of the phone's message box, shrinking large photos before they are sent to an agent.
│   │   │   │   ├── drafts.ts                     Keeps the unsent message of each phone conversation, with its files, model and the one being sent
│   │   │   │   ├── factory/                      The phone's screens of the agent factory: a repository's overview, and single waves and tasks with their actions.
│   │   │   │   │   ├── FactoryHome.tsx           The phone's factory overview of one repository: what waits, what works, its supervisors and finished work.
│   │   │   │   │   ├── FactoryRows.tsx           The phone factory's list rows: a wave with its progress and a task, each opening its own page.
│   │   │   │   │   ├── TaskScreen.tsx            The phone's page of one factory task: session, brief, handoff and changes, with actions and messages.
│   │   │   │   │   ├── WaveScreen.tsx            The phone's page of one factory wave: goal, tasks and reviews, with actions and a message field.
│   │   │   │   │   └── retryCancelMenu.tsx       The phone's menu to retry or cancel a factory task or wave, as far as the factory accepts it now.
│   │   │   │   ├── files/                        Files on the phone: browse mounted folders and projects, read a file full screen, and edit text files.
│   │   │   │   │   ├── ArchitectureFileView.tsx  Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button.
│   │   │   │   │   ├── DiskFileScreen.tsx        The phone page for one file of a mounted folder: shows it, edits text files and starts an agent session beside it.
│   │   │   │   │   ├── FileBrowser.tsx           The phone's files screens: mounted folders and projects, one folder's entries, one project's documents, and search.
│   │   │   │   │   ├── FileReader.tsx            Shows a file from disk on the phone, choosing the PDF view or the general file preview by its kind.
│   │   │   │   │   ├── MarkdownFileView.tsx      Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot.
│   │   │   │   │   ├── PdfFileView.tsx           Shows a PDF file on the phone in the shared PDF viewer and records when the file has appeared.
│   │   │   │   │   ├── SourceEditor.tsx          Plain text editor for a disk file at phone width, saved by a button.
│   │   │   │   │   ├── ViewControls.tsx          Floating touch buttons, such as zoom and fit, for the phone's file views.
│   │   │   │   │   ├── architectureGeometry.ts   Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes
│   │   │   │   │   └── index.ts                  The phone's full-screen file views offered to its pages: architecture, Markdown and PDF.
│   │   │   │   ├── new/                          The phone screen that starts a new agent session, chat or factory task with its first message.
│   │   │   │   │   └── NewSession.tsx            The phone screen that starts a new agent session, chat or factory task and sends its first message.
│   │   │   │   ├── review/                       Shows a branch's changes at phone width, for reading and reviewing them file by file and line by line.
│   │   │   │   │   └── DiffView.tsx              Shows a branch's changes at phone width and takes line comments that are sent together as one review.
│   │   │   │   ├── routes.ts                     The addresses of the phone UI's pages and the query parameters they carry.
│   │   │   │   ├── screenTrail.ts                Tracks which phone screens were walked through, so Back returns to the previous one.
│   │   │   │   ├── sessions/                     The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row.
│   │   │   │   │   ├── SessionActions.tsx        The bottom-sheet actions on one session or chat on the phone: pin, archive, restore and delete.
│   │   │   │   │   ├── SessionsScreen.tsx        The phone's start screen: agent sessions and chats in one searchable, filterable list.
│   │   │   │   │   └── sessionEntries.ts         Merges agent sessions, chats and search hits into the one list the phone shows.
│   │   │   │   ├── thread/                       One agent session on the phone: its live conversation, worktree changes, factory work and subagents.
│   │   │   │   │   ├── ImageViewer.tsx           The phone's full-screen view of one session image: swiping walks the others, Back closes it. Its state lies above the…
│   │   │   │   │   ├── ShownView.tsx             The phone's full-screen view of a widget, file or app preview that an agent session shows.
│   │   │   │   │   ├── ThreadChanges.tsx         The phone view of an agent thread's worktree: its state, merge and review actions, preview and diff with comments.
│   │   │   │   │   ├── ThreadConversation.tsx    An agent's conversation on the phone: live transcript, notices and questions, message field and model choice
│   │   │   │   │   ├── ThreadFactory.tsx         The phone thread view of the factory work a session supervises: its waves and the agents at work for it.
│   │   │   │   │   ├── ThreadModelPicker.tsx     Lets the phone user choose the model an agent thread runs on, grouped by harness.
│   │   │   │   │   ├── ThreadRequests.tsx        Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets.
│   │   │   │   │   ├── ThreadScreen.tsx          The phone screen of one agent thread, with its chat, worktree changes, factory work and subagents.
│   │   │   │   │   ├── TranscriptList.tsx        The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items
│   │   │   │   │   ├── shown.tsx                 Opens what a phone agent session shows (widget, file, app preview) above the chat, through the page address
│   │   │   │   │   ├── transcriptParts.tsx       How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.
│   │   │   │   │   └── transcriptRows.ts         Groups a transcript's items into the phone's rows, one row of steps per run of tool calls and thoughts.
│   │   │   │   ├── ui.tsx                        The phone screens' shared building blocks: sheets, list rows, choices, buttons, fields, notes and performance marks.
│   │   │   │   ├── useFollowBottom.ts            Keeps a phone conversation scrolled to its newest line while the reader is at the bottom.
│   │   │   │   └── workbench/                    Workbench documents on the phone: a list by project, and a page per document to read, edit its source and ask its agent.
│   │   │   │       ├── DocumentChatSheet.tsx     The agent chat about a workbench document on the phone, as a panel under the document's view.
│   │   │   │       ├── DocumentScreen.tsx        The phone's page for one workbench document: Markdown or the built LaTeX PDF, its source to edit, and its agent chat.
│   │   │   │       ├── WorkbenchList.tsx         The phone's list of workbench documents, Markdown and LaTeX, grouped by project.
│   │   │   │       └── WorkbenchTabs.tsx         Tabs that switch the phone between its list of documents and its list of canvases.
│   │   │   ├── navigation/                       The desktop app's navigation: the sidebar tree, the open tabs with their switcher and the usage display.
│   │   │   │   ├── ArchiveSelector.tsx           Sidebar header popover that lists projects and directories and restores archived ones.
│   │   │   │   ├── BranchContext.tsx             Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them.
│   │   │   │   ├── ChatBranchPreview.tsx         Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch.
│   │   │   │   ├── ClaudeAccounts.tsx            The Claude subscriptions in the usage display: switch, add, remove, set API keys and spend limit resets.
│   │   │   │   ├── ClaudeApiKeyDialog.tsx        Dialog to enter, replace or remove a Claude account's API key with its monthly credit and renewal day.
│   │   │   │   ├── FileMountPicker.tsx           Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link.
│   │   │   │   ├── ProviderUsage.tsx             Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset.
│   │   │   │   ├── Sidebar.tsx                   The app sidebar's always mounted frame: the panel, what covers the navigation and the file mount dialog.
│   │   │   │   ├── SidebarBody.tsx               The open sidebar's content: session inbox, one tree of projects, chats, files and code folders, usage and settings.
│   │   │   │   ├── SidebarContext.tsx            Shares whether the sidebar is open and how wide it is, with one width per kind of thing it shows.
│   │   │   │   ├── SidebarToggleButton.tsx       The top bar's button for the left sidebar. An open tool, e.g. memory, hides the navigation: the button then closes the…
│   │   │   │   ├── TabManager.tsx                Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.
│   │   │   │   ├── TabPicker.tsx                 The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs.
│   │   │   │   ├── UsageDashboard.tsx            Dashboard of token use and cost over time, by provider, model, day and project.
│   │   │   │   ├── formatReset.ts                Writes the minutes until a usage limit resets in their two largest units, such as `2d 5h`.
│   │   │   │   ├── itemKinds.ts                  Defines per kind of tab item how it is named, when two are the same, its sidebar row and its performance records.
│   │   │   │   ├── tabs.ts                       The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored.
│   │   │   │   ├── useArchivedDirectories.ts     Remembers which code folders the user archived out of the sidebar, on this device.
│   │   │   │   ├── useCodeMounts.ts              Collects what the sidebar shows about code folders: files, git worktrees, git status, sessions and mode buttons.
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
│   │   │   │   ├── notebookSync.ts               Reads and writes notebook files, merges disk changes into the open notebook and finds typed lines that got lost.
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
│   │   │   │   ├── AgentPicker.tsx               Picks the agent for a new thread in the composer row, and names it with its problems once the thread runs.
│   │   │   │   ├── BrainstormDiffNotice.tsx      Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card.
│   │   │   │   ├── BrowserPanel.tsx              File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input.
│   │   │   │   ├── BtwPanel.tsx                  File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed.
│   │   │   │   ├── ContextRow.tsx                The dashed row that folds out context the harness changed or someone gave the agent.
│   │   │   │   ├── ContextUsagePopover.tsx       Popover on a thread's context readout that breaks down what fills its context window.
│   │   │   │   ├── FactoryCard.tsx               Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan.
│   │   │   │   ├── FactoryNotices.tsx            Shows the agent factory's `factory-notice` messages in a transcript, as a factory event card or as plain text.
│   │   │   │   ├── FactoryTool.tsx               Shows an agent's calls to the agent factory in the transcript as readable rows or cards.
│   │   │   │   ├── FoldedContext.tsx             Works out which conversation turns an agent folded out of its context and draws the row that stands in for them
│   │   │   │   ├── HostPicker.tsx                Button in a new session's composer that opens another host's app, taking the draft's text along.
│   │   │   │   ├── InjectedContext.tsx           Draws the thin transcript line for text the system put into an agent's context, such as an ended background process
│   │   │   │   ├── LegacySessionTab.tsx          Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript
│   │   │   │   ├── OtherSessions.tsx             A searchable list of sessions that began elsewhere, for a document's chat to go on with one of them.
│   │   │   │   ├── PiComposer.tsx                The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions.
│   │   │   │   ├── PiSessionPicker.tsx           The Alt+A panel to find, preview, pin, open, archive and delete the user's coding-agent sessions
│   │   │   │   ├── PiTab.tsx                     The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one
│   │   │   │   ├── PiTopBar.tsx                  Header controls of an agent thread: model and thinking pickers, context use, working agents, composer cost.
│   │   │   │   ├── PiWorkspacePicker.tsx         Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread.
│   │   │   │   ├── PreviewAppView.tsx            Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad.
│   │   │   │   ├── PrunedContext.tsx             Shows tool calls pruned from the model's context, and holds the fold-out row of pruned, folded and injected context
│   │   │   │   ├── SessionInbox.tsx              The sidebar's inbox: agent sessions that need attention or are recent, grouped, with rename and archive.
│   │   │   │   ├── ShellOutput.tsx               Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output.
│   │   │   │   ├── SubagentMessages.tsx          Shows messages from subagents and other sessions in the transcript as folded one-line cards.
│   │   │   │   ├── ThreadAsk.tsx                 Answers a question about a selected passage beside it, through a hidden thread that leaves the chat alone.
│   │   │   │   ├── ThreadPreviewPanel.tsx        The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.
│   │   │   │   ├── ThreadTranscript.tsx          Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness.
│   │   │   │   ├── ThreadView.tsx                The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel.
│   │   │   │   ├── ThreadWidgets.tsx             Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel.
│   │   │   │   ├── ThreadWorkspaceControls.tsx   Branch button in a thread's composer row: shows where the session is and how its work gets to the target branch.
│   │   │   │   ├── VideoPreview.tsx              Shows the video frames a model was given for a pasted video, with their times and the file's metadata
│   │   │   │   ├── WorktreeNote.tsx              Composer note that a session works in the main checkout because its repository gives no worktrees.
│   │   │   │   ├── ZettelkastenEdit.tsx          Adds an "Open note" link under a transcript's `edit` or `write` call that changed a zettelkasten note.
│   │   │   │   ├── btw.ts                        Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread
│   │   │   │   ├── composerInput.ts              Suggests `/` commands, `$` skills and `@` files while a message to an agent is typed, and names its draft keys
│   │   │   │   ├── contextUsage.ts               Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar
│   │   │   │   ├── factory/                      Shows the agent factory beside an agent thread: its plans in the sidebar, entry pages, plan graph and analytics.
│   │   │   │   │   ├── FactoryAnalyticsPage.tsx  The factory's analytics, with the waves of the session in front to pick from.
│   │   │   │   │   ├── FactoryOverview.tsx       The sidebar's factory overview: the plans of a project, or of the agent session in front.
│   │   │   │   │   ├── FactoryPage.tsx           The page beside the factory's tree: the graph of the plans it lists.
│   │   │   │   │   ├── ThreadItemPage.tsx        Shows the page of one factory entry on behalf of a thread, whose session makes the changes.
│   │   │   │   │   ├── factoryPaths.ts           Encodes and reads the path of a factory page: which entry, of which repository, changed from which thread.
│   │   │   │   │   ├── openItem.ts               The one selection of the factory's tree and graph: the entry whose page is open.
│   │   │   │   │   ├── snapFactoryPage.tsx       Registers the pages beside the factory view: the graph of the repository's plans, and the factory's analytics.
│   │   │   │   │   └── snapFactoryView.tsx       Registers the factory's views: the sidebar overview and the pages for plans, analytics and agent docs.
│   │   │   │   ├── factoryCard.ts                Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs
│   │   │   │   ├── factoryView.tsx               Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card
│   │   │   │   ├── findings/                     The overview and pages of a repository's findings, and what a user does with them: fix, dismiss, reopen, clean up.
│   │   │   │   │   ├── FindingActions.tsx        What a user does with findings: select, fix, dismiss, reopen and clean up, shared by overview and page.
│   │   │   │   │   ├── FindingPage.tsx           The page of one finding: the problem, proposed solutions and evidence, with fix, dismiss and reopen.
│   │   │   │   │   ├── FindingsOverview.tsx      The sidebar overview of a repository's findings: counts by weight, a map by category and a card for each.
│   │   │   │   │   ├── findingLevels.ts          Ranks findings by impact when reported and by expected gain when an exploration searched for them.
│   │   │   │   │   ├── fixMessage.ts             Writes the message that asks an agent to fix chosen findings, naming only their numbers.
│   │   │   │   │   └── snapFindingsView.tsx      Registers the findings views: the sidebar overview and each finding's page beside the tab.
│   │   │   │   ├── frontThread.ts                Publishes the agent thread in front, so the left sidebar's overviews can follow it and act on it.
│   │   │   │   ├── openFile.tsx                  Opens the file an agent thread's `/files` command picked, and shows it as a transcript row.
│   │   │   │   ├── projectThread.ts              Tells a project-wide mode, such as the factory, which agent thread it works with.
│   │   │   │   ├── renderers.ts                  Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript.
│   │   │   │   ├── repo-map/                     ?
│   │   │   │   │   ├── RepoCanvas.tsx            The drawing of a repository's map: files and directories as nested circles with their imports, to zoom into and to…
│   │   │   │   │   ├── RepoDocs.tsx              The wiki of a repository's `.docs`: the list of its pages for the sidebar, and one page for the middle. A link to…
│   │   │   │   │   ├── RepoGraph.tsx             The graph of a repository's map with its loading and failure states.
│   │   │   │   │   ├── RepoMapSidebar.tsx        The left sidebar of the repo map: a switch over the file tree with its search, the pages of the docs and what agents…
│   │   │   │   │   ├── RepoNodePage.tsx          What the repo map tells of one file or directory, as one block of Markdown whose lines open the nodes they name.
│   │   │   │   │   ├── nodePageMarkdown.ts       The repo map's page of a file or directory as Markdown, with the node each line names.
│   │   │   │   │   ├── repoCanvas.css            The app's look of the explorer's canvas (lib/repo-map/canvas.ts), which brings its own elements and classes. The canvas…
│   │   │   │   │   ├── repoGraphs.ts             The graphs of the repositories' maps, shared by the tree, the drawing and the pages, and read again while one of them…
│   │   │   │   │   ├── repoWiki.ts               Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder.
│   │   │   │   │   └── snapRepoMapView.tsx       The repo map as a mode of the left sidebar: its lists there, the graph or a text in the middle, what the map tells of a…
│   │   │   │   ├── searchFocus.ts                Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.
│   │   │   │   ├── types.ts                      Defines the shapes of Pi's custom messages and their content as the Pi tab reads them.
│   │   │   │   ├── useHeldArrangement.ts         Holds the inbox's order still while the pointer is over the list or the keyboard is in it, so that no row moves away…
│   │   │   │   ├── usePiSidebar.tsx              Builds the sidebar's Sessions folders and does what archiving or deleting a session in a desktop list does.
│   │   │   │   ├── useSkillCommands.ts           Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library.
│   │   │   │   ├── useThreadBrowser.tsx          Shows the web browser an agent is using as a live panel tab that the user can watch and take control of.
│   │   │   │   ├── useThreadContextBreakdown.ts  Loads what fills an agent thread's context window, for the popover in the top bar.
│   │   │   │   ├── useThreadPreview.tsx          Puts a session's app preview into the agent tab: its panel tab, its buttons and the whole-window view.
│   │   │   │   ├── useThreadSideQuestion.tsx     Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched.
│   │   │   │   ├── useThreadTurnActions.ts       Lets the user go back to a past turn of an agent thread, or edit an earlier prompt and run it again.
│   │   │   │   ├── useThreadWorkspace.tsx        Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes.
│   │   │   │   └── useUnmergedConfirmation.tsx   Asks before a session with unmerged work is archived or deleted, and saves what its editors hold unsaved.
│   │   │   ├── plugins/                          Shows a project's plugins, small apps with a page and backend actions of their own, each in a tab of the app.
│   │   │   │   ├── HtmlPage.tsx                  Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions.
│   │   │   │   ├── LazyPlugin.ts                 Loads the plugin tab only when one is first opened, so its code is not in the start page's bundle.
│   │   │   │   ├── PluginTab.tsx                 The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change.
│   │   │   │   ├── hostApi.ts                    Defines what a plugin's React page can import from the app, and runs the page's compiled code.
│   │   │   │   └── snapPluginView.tsx            Makes a project plugin's page a view that opens in a tab.
│   │   │   ├── projects/                         A project's kanban board in a floating window, with cards in Backlog, Doing and Done.
│   │   │   │   ├── LazyProjectDashboard.ts       Loads the project board only when it is first opened, to keep it out of the start page's bundle.
│   │   │   │   └── ProjectDashboard.tsx          A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done.
│   │   │   ├── schedules/                        Shows the user's scheduled tasks for agents: an overview in the sidebar and a page to create or edit each.
│   │   │   │   ├── ScheduledTasks.tsx            Lists the user's scheduled agent tasks and shows one as a page with its recent runs.
│   │   │   │   ├── TaskForm.tsx                  The form of one scheduled task: when it runs, in which session or folder, and the agent's prompt.
│   │   │   │   └── snapScheduleView.tsx          Places scheduled tasks in the app: an overview in the left sidebar, each task as content beside the tab.
│   │   │   ├── settings/                         The app's settings: models, reasoning, providers, system prompts, theme, server address and machines.
│   │   │   │   ├── LazySettings.ts               Loads the settings menu's windows and the model settings on demand, outside the start page's bundle.
│   │   │   │   ├── MachinesWindow.tsx            Window showing the user's network of machines and the settings of each.
│   │   │   │   ├── ModelDropdown.tsx             The model picker: a dropdown with one tab per provider, plus the way into managing providers and default models.
│   │   │   │   ├── ModelSettingsPanel.tsx        The "Manage models" view: model providers and models, Pi picks with their sign-ins, and the default models.
│   │   │   │   ├── NetworkMap.tsx                Draws the user's machines as a read-only map showing each one's state and free resources.
│   │   │   │   ├── PromptEditor.tsx              Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks.
│   │   │   │   ├── ReasoningSelector.tsx         The control for how much a model should reason, and the rule for which effort level a model actually gets.
│   │   │   │   ├── ServerAddress.tsx             The desktop app's server settings: the first-start prompt for the server address and the rows to change it or dev mode.
│   │   │   │   ├── SettingsMenu.tsx              The settings menu in the sidebar: system prompt, web search guidance, theme, display switches and host actions.
│   │   │   │   ├── ThemeSection.tsx              The theme part of the settings menu: presets, accent colour and surface brightness, previewed on the whole app.
│   │   │   │   ├── ThemeToggle.tsx               The button that switches the app between light and dark theme.
│   │   │   │   ├── VaultAccessWindow.tsx         The "Passkeys and secrets" window: what agents may use of Bitwarden and 1Password, on every host of the gigachad…
│   │   │   │   └── useModelSettings.tsx          Holds the state of the "Manage models" view and saves its changes, with the line showing a failed save.
│   │   │   ├── sharing/                          Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens.
│   │   │   │   ├── ShareButton.tsx               The share button and panel for one resource: create, copy, replace or revoke its public link.
│   │   │   │   └── useSharedResource.ts          Loads what a share link points to, telling a dead link apart from a failed load.
│   │   │   ├── sign-in/                          The shared sign-in: shows whether something is signed in, and the dialog that signs in to any service.
│   │   │   │   ├── SignInControl.tsx             Shows whether a service is signed in and offers sign-in and sign-out, given only the login's id.
│   │   │   │   ├── SignInDialog.tsx              The shared sign-in dialog: shows what a running sign-in asks or reports, for any service.
│   │   │   │   ├── loginsResource.ts             Holds the list of sign-ins that all views share, one list per kind of login.
│   │   │   │   └── useSignInFlow.ts              Runs one sign-in from start to end by asking the backend about once a second.
│   │   │   ├── store/                            The store: one window for browsing and installing agents, skills, connectors and Pi packages, each kind in its own tab.
│   │   │   │   ├── AddConnector.tsx              Lets the user install a connector, an MCP server, by typing its address in the store.
│   │   │   │   ├── LibraryDetail.tsx             The store's detail view of an agent, skill or connector, with install, update and remove.
│   │   │   │   ├── StoreDetail.tsx               Shared building blocks of the store's detail views, so all tabs look alike.
│   │   │   │   ├── StoreTabView.tsx              One tab of the store window: a search row, the list of entries and the selected entry's details.
│   │   │   │   ├── StoreWindow.tsx               The store's window: everything that can be browsed and installed, each kind in a tab.
│   │   │   │   ├── defineStoreTab.ts             Defines what a tab of the store window must provide: a searchable catalogue and a view of one entry.
│   │   │   │   ├── libraryItems.ts               Keeps the details of agents, skills and connectors and runs their installs, updates and removals.
│   │   │   │   ├── libraryTabs.tsx               Defines the store's Agents, Skills and Connectors tabs and their source filters.
│   │   │   │   ├── piPackages.tsx                The store's tab of Pi packages from npm, showing commands to try and install them.
│   │   │   │   ├── storeTabs.ts                  Lists the tabs of the store window in the order shown.
│   │   │   │   └── useCatalogue.ts               Loads the pages of a store tab's search and repeats them after something changed.
│   │   │   ├── threads/                          Gives desktop and phone views the live state of agent threads and the actions a user can take on them.
│   │   │   │   ├── FactoryNoticeRows.tsx         The row of factory notices that arrived together: one line, opening to each notice's facts, reason and text. A merged…
│   │   │   │   ├── PasskeyApproval.tsx           What the user answers when an agent wants to use the passkey of a site or to register one of its own there.
│   │   │   │   ├── PendingMessages.tsx           The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now.
│   │   │   │   ├── PreviewBody.tsx               Shows a thread workspace's preview: its frame once it runs, else its state with a start button and what went wrong.…
│   │   │   │   ├── SecretRequestCard.tsx         The card in which a user answers or declines an agent's request for a secret such as a password or token.
│   │   │   │   ├── ThreadAgents.tsx              The agents working for a thread, its subagents and its factory agents, as one list: behind a count in the top bar while…
│   │   │   │   ├── ThreadPlot.tsx                Draws a plot an agent showed with `show_plot` in the transcript, under its title.
│   │   │   │   ├── ThreadSubagents.tsx           The report or error of a subagent a thread started.
│   │   │   │   ├── WorkspaceProgress.tsx         Shows how far a workspace's merge or full run is: the share done, the time left and the list of checks.
│   │   │   │   ├── WorkspaceSteps.tsx            Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone
│   │   │   │   ├── composerAction.ts             What a message typed to an agent thread means (prompt, shell command, `/compact`), and why a view refuses a command.
│   │   │   │   ├── composerTyping.ts             Whether the user is writing a message right now: he typed a moment ago and the message is not sent yet.
│   │   │   │   ├── holdInPlace.ts                Keeps a transcript row at its place on screen while it opens or closes.
│   │   │   │   ├── inboxGroups.ts                What a session needs from the user, for the sidebar's inbox and the phone's list: its group; for the inbox also the…
│   │   │   │   ├── mergeSteps.ts                 Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run
│   │   │   │   ├── noticeAction.ts               What the button of a thread's live notice does: run a command of the thread, or open a page in a new browser tab.
│   │   │   │   ├── notificationRules.ts          The rules of the system notifications: what counts as news of a session, when it is sent and how it is worded. Pure,…
│   │   │   │   ├── notifications.ts              System notifications when a session of the user needs him or finished its work (rules in `notificationRules.ts`). The…
│   │   │   │   ├── ownInterrupts.ts              Which sessions the user just stopped in this app: the thread list cannot tell a stopped run from a finished one.
│   │   │   │   ├── piModels.ts                   Translates between the names of one model: the harness's, Pi's `provider` and `id`, and the catalog's selectors.
│   │   │   │   ├── previewPick.ts                Pointing at an element of the preview: asks the picker script the preview gate adds to a framed page…
│   │   │   │   ├── recordedContent.ts            What the performance records count of a thread: its messages, the user's newest one and whether the model answered it.…
│   │   │   │   ├── renderers.ts                  The registry through which features add their own rendering for special items in an agent thread's transcript.
│   │   │   │   ├── sessionCheckouts.ts           Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone.
│   │   │   │   ├── sessionNews.ts                Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges.
│   │   │   │   ├── sessionStandings.ts           The whole status of sessions, with the review or merge of their work and the waves they started: what every session…
│   │   │   │   ├── skillText.ts                  Separates what the user typed in a sent agent message from the skill text and notices the app added to it.
│   │   │   │   ├── threadLists.ts                Gives components the catalogue of agent engines and their models.
│   │   │   │   ├── threadSessions.ts             Gives components the live session list, each session's status dot and the match of a search by title and folder.
│   │   │   │   ├── threadStart.tsx               Starting an agent session from the desktop's or the phone's start view: the model it starts on, the thread to create,…
│   │   │   │   ├── threadUsage.ts                Gives components an agent thread's token and cost totals, kept current while the thread is shown.
│   │   │   │   ├── threadWorkspace.ts            Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads.
│   │   │   │   ├── useSupervisedWork.ts          Tells the session inbox which supervising sessions have factory waves building, reviewing or merging.
│   │   │   │   ├── useThread.ts                  Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it.
│   │   │   │   ├── useThreadBranches.ts          Gives the start screen the git branches a new agent session in a folder can start from.
│   │   │   │   ├── useThreadCommands.ts          Reads the slash commands an agent thread offers, only once they are asked for.
│   │   │   │   ├── useThreadFollowUps.ts         Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end.
│   │   │   │   ├── useThreadSecrets.ts           Keeps the list of secrets an agent thread is asking for and sends the user's answers.
│   │   │   │   ├── useThreadShell.ts             Runs a shell command the user typed with `!` or `!!` in an agent thread's folder.
│   │   │   │   ├── useThreadSubagents.ts         Gives components the subagents an agent thread started, ended ones included, kept current while the list is shown.
│   │   │   │   ├── useThreadWork.ts              The factory work of an agent thread, merged over every id it may be recorded under.
│   │   │   │   └── useWorkspacePreview.ts        The preview of a thread's workspace: reading it, keeping it running while the user looks at it, starting and stopping…
│   │   │   ├── workbench/                        The desktop workspace for editing a Markdown file, LaTeX project or notebook together with an agent chat.
│   │   │   │   ├── DocumentChat.tsx              The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads.
│   │   │   │   ├── DocumentFrame.tsx             Lays out a LaTeX document or notebook: its page or its editor in the center, its chat beside it in the right panel.
│   │   │   │   ├── FileChat.tsx                  The agent chat beside a file that is only viewed, such as a PDF or a canvas.
│   │   │   │   ├── InsertIntoDocument.tsx        Inserts a saved plot or diagram into the workbench document being edited in Neovim.
│   │   │   │   ├── LazyWorkbench.ts              Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle.
│   │   │   │   ├── MarkdownWorkbench.tsx         The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side.
│   │   │   │   ├── NotebookWorkbench.tsx         The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat.
│   │   │   │   ├── Workbench.tsx                 The desktop workspace for editing a LaTeX file or project: Neovim, the rendered result and an agent chat.
│   │   │   │   ├── WorkbenchChat.tsx             A workbench's chat: the file's thread, quotes and messages sent into it, and the chat as the tab's main view.
│   │   │   │   ├── WorkbenchNotes.tsx            The short texts of a workbench: a note in place of content, and what went wrong.
│   │   │   │   ├── WorkbenchSplit.tsx            Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges.
│   │   │   │   ├── quote.ts                      Turns lines selected in Neovim into a quote for the chat draft, with file name and line range.
│   │   │   │   ├── snapWorkbenchView.tsx         Lets the workbench's document float or snap aside while its chat fills the tab.
│   │   │   │   ├── usePreparedWorkbench.ts       Gets a file ready on disk before the workbench opens it, asking the backend only once per file.
│   │   │   │   └── useWorkbenchNotice.ts         Holds the single error notice a workbench shows when something beside the editor fails.
│   │   │   └── zettelkasten/                     The app's views of the zettelkasten, the user's notes: browse, search, follow links, read and edit them.
│   │   │       ├── MoveMenu.tsx                  The menu that moves a zettelkasten note into another folder.
│   │   │       ├── Note.tsx                      Shows one zettelkasten note to read, with its tags and backlinks, and switches to editing it.
│   │   │       ├── NoteEditor.tsx                Edits a zettelkasten note's whole file as text and saves it without silently overwriting other changes.
│   │   │       ├── NoteGraph.tsx                 Draws the zettelkasten notes and their links as a graph that can be zoomed, dragged and clicked.
│   │   │       ├── Zettelkasten.tsx              The zettelkasten window: notes by folder or as a link graph, a search, and reading or editing one note.
│   │   │       ├── noteLinks.ts                  Turns `[[name]]` links and note images into Markdown the app can draw, and finds which notes link to which.
│   │   │       ├── snapZettelkastenView.tsx      Places the zettelkasten in the app: an overview in the left sidebar, each note as content beside the tab.
│   │   │       └── useZettelkasten.ts            Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes.
│   │   ├── hooks/                                Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen.
│   │   │   ├── lazyView.tsx                      A view whose code is loaded when it is first rendered, and which shows as soon as that code is there.
│   │   │   ├── useAsyncAction.ts                 React hook that runs an async action and tracks whether it is pending and why it last failed
│   │   │   ├── useBusyCount.ts                   React hook that reports busy while at least one of several overlapping async tasks is running
│   │   │   ├── useCameraGestures.ts              Turns wheel, trackpad, touch and drag input into pan and zoom of a zoomable surface, with smooth motion.
│   │   │   ├── useConnectionState.ts             React hooks that tell components how healthy the backend connection is and whether the backend is down
│   │   │   ├── useDebouncedSave.ts               React hooks that delay an action until input goes quiet, and autosave a value on that basis
│   │   │   ├── useDebouncedSearch.ts             React hook that runs a search once typing pauses and returns only the hits of the current query
│   │   │   ├── useDebouncedValue.ts              React hook that returns a value only after it has stayed unchanged for a given delay
│   │   │   ├── useDocumentChat.ts                React hook that opens and tracks the agent chat thread belonging to one file, LaTeX project or canvas
│   │   │   ├── useEditorPath.ts                  Tells whether an editor's new path is its file renamed or moved on this device, which keeps the editor, or another…
│   │   │   ├── useElementSize.ts                 React hook that measures an element's rendered size and follows its resizes without a stale frame
│   │   │   ├── useEscapeLayer.ts                 React hooks that give the Escape key to the innermost open modal, form, panel or overlay only
│   │   │   ├── useEventListener.ts               React hook that listens to a DOM event on the window, the document or an element while active
│   │   │   ├── useFactoryNotices.ts              Re-runs a view's own read when the agent factory reports a change of its topics, only while visible.
│   │   │   ├── useFactoryRead.ts                 React hook through which a view reads a list of the agent factory and keeps it current while visible
│   │   │   ├── useFileOpening.ts                 Finishes the timing of opening a file once a view shows its content, or cancels it when loading fails.
│   │   │   ├── useFollowFiles.ts                 React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents
│   │   │   ├── useFollowedFile.ts                Reads a file for a read-only view and again whenever it changes, keeping the last content until the new one is read.
│   │   │   ├── useIsHydrated.ts                  Whether the page has taken over its prerendered HTML: only then may a component render a portal.
│   │   │   ├── useIsMounted.ts                   Tells a late asynchronous answer whether its component is still on screen.
│   │   │   ├── useLatestRequest.ts               React hook that lets only the newest of several overlapping requests deliver its answer
│   │   │   ├── useLatexBuild.ts                  React hook that builds a LaTeX project's PDF on demand and whenever a file in its folder changes
│   │   │   ├── useLoadWhile.ts                   React hook that loads data each time a condition turns true and drops answers that arrive too late
│   │   │   ├── useLoaded.ts                      React hook that loads the value belonging to a key and never shows the value of an earlier key
│   │   │   ├── useNowMs.ts                       React hook that returns the current time and renews it at an interval so shown ages stay right
│   │   │   ├── useOutgoing.ts                    Holds a message a document sends to its chat until the chat's thread can take it, or gives it back.
│   │   │   ├── useOutsidePress.ts                React hook that calls back when the user presses outside an element, for closing menus and popovers
│   │   │   ├── usePaletteKey.ts                  Signals a change of the custom theme to code that draws with the app's colours itself.
│   │   │   ├── usePlainKeys.ts                   Provides single-key shortcuts without modifiers that do not fire while the user types or a dialog is open.
│   │   │   ├── usePolling.ts                     React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible
│   │   │   ├── usePreviewModels.ts               Makes model menus in a preview show the model that really runs and report the user's picks.
│   │   │   ├── useRefreshed.ts                   Polls a backend value that nothing announces changes of and reports why a read failed.
│   │   │   ├── useRequiredContext.ts             React hook that reads a context and throws a clear message when its provider is missing
│   │   │   ├── useResetOnChange.ts               React hooks that reset a component's state during render when a value changes or a dialog opens
│   │   │   ├── useResource.ts                    React hooks that subscribe components to shared backend data and trigger its reads
│   │   │   ├── useRootFileDocument.ts            React hook that loads, edits, saves and follows one backend-served file for an editor
│   │   │   ├── useSelectionAction.ts             React hooks that track the text selected inside a container, for a floating action beside the selection
│   │   │   ├── useSmoothText.ts                  Makes streamed text grow steadily on screen instead of jumping each time a new piece arrives.
│   │   │   ├── useSpeechInput.ts                 React hook for dictation: records the microphone and turns speech into text in an input field
│   │   │   ├── useStore.ts                       React hook that subscribes a component to a small shared store, or to one part of its value
│   │   │   ├── useStoredJson.ts                  React hook for a validated JSON value kept in browser storage and synced across components and tabs
│   │   │   ├── useStoredString.ts                React hook for a string kept in browser storage and synced across components and tabs
│   │   │   ├── useThemeName.ts                   React hook that tells components whether the light or dark theme is active
│   │   │   ├── useTopLayer.ts                    Lifts an open menu into the browser's top layer so no floating view covers it.
│   │   │   ├── useTwoFingerGesture.ts            React hook that follows a two-finger pinch and pan of a surface, for the canvas, diagrams, plots and PDF viewer.
│   │   │   ├── useUndoRedoKeys.ts                React hook that binds the usual undo and redo keyboard shortcuts for a view
│   │   │   ├── useViewportReframe.ts             React hook that keeps a canvas view centred on the same point when its frame resizes or its host zooms
│   │   │   └── useWheelGestures.ts               Interprets the wheel over a zoomable surface: a mouse wheel zooms, a trackpad pans.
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
│   │   │   │   │   ├── decisions.ts              Backend calls to list the decisions the factory's supervisors took for the user and to overrule one.
│   │   │   │   │   ├── documents.ts              Backend calls that list, create, move, rename and delete the documents of projects and loose notes.
│   │   │   │   │   ├── factory.ts                Backend calls to the agent factory: run any factory action, control task previews and read task diffs.
│   │   │   │   │   ├── fileroots.ts              Backend calls for folders mounted from the backend's disk: listing, mounting, cloning, reading and writing files.
│   │   │   │   │   ├── findings.ts               Backend calls to read, dismiss, reopen and clean up what agents found wrong or worth doing in a repository.
│   │   │   │   │   ├── git.ts                    Backend calls for git worktrees and uncommitted changes of mounted folders.
│   │   │   │   │   ├── index.ts                  Collects the backend call modules, one per route family, into one import.
│   │   │   │   │   ├── jupyter.ts                Backend calls that list, start and shut down the Jupyter kernel of a notebook.
│   │   │   │   │   ├── latex.ts                  Backend calls that build LaTeX documents, jump between source and PDF, and offer slide templates.
│   │   │   │   │   ├── library.ts                Calls to the store: find, read, install and remove agents, skills and connectors.
│   │   │   │   │   ├── logins.ts                 Backend calls to sign in to and out of any service that needs a login, such as a model provider.
│   │   │   │   │   ├── memory.ts                 Backend calls that read and edit the memory agents keep about the user.
│   │   │   │   │   ├── models.ts                 Backend calls for the model catalogue, model settings and the system prompts.
│   │   │   │   │   ├── perf.ts                   Sends what the page measured about its own performance to the backend for storage.
│   │   │   │   │   ├── pi.ts                     Backend calls that support the agent composer: repositories, agents, file completion, pasted videos and Pi packages.
│   │   │   │   │   ├── plugins.ts                Backend calls that list a project's plugins, load a plugin's page and run its actions.
│   │   │   │   │   ├── projects.ts               Backend calls for projects, their kanban cards and the chats saved inside them.
│   │   │   │   │   ├── references.ts             Attaches any app or disk file to a chat as a live reference and saves text edits back to its source.
│   │   │   │   │   ├── repoMap.ts                Reads what the repo map knows of a repository, by its name there, through the backend from the machine's explorer.…
│   │   │   │   │   ├── schedules.ts              Backend calls to manage the user's scheduled tasks, which run an agent at set times.
│   │   │   │   │   ├── shareLinks.ts             Backend calls to create, check, revoke and open share links for documents and canvases.
│   │   │   │   │   ├── system.ts                 Backend calls for app config, user settings, provider usage, text recognition, dictation and redeploy.
│   │   │   │   │   ├── threadWorkspace.ts        Backend calls for a thread's code workspace and preview, its subagents, and the lists of threads with such work.
│   │   │   │   │   ├── threads.ts                Backend calls for agent threads: start, send, interrupt, remove turns, read transcripts and answer requests.
│   │   │   │   │   ├── uploads.ts                Uploads, parses and deletes chat attachments, and keeps recent media in memory to avoid downloading it again.
│   │   │   │   │   ├── vaultAccess.ts            What agents may use of the owner's password managers, for logins with host access. Only references travel, never a…
│   │   │   │   │   ├── workbench.ts              Backend calls that prepare a file for the workbench editor and open the agent chat attached to it.
│   │   │   │   │   └── zettelkasten.ts           Backend calls to search, read, edit, move and delete the user's linked notes (zettelkasten) and their folders.
│   │   │   │   ├── http/                         The frontend's HTTP access to the backend: typed requests, file downloads, streamed replies and the device id.
│   │   │   │   │   ├── bytes.ts                  Downloads the raw bytes behind a URL the backend handed out, such as a PDF, image or attachment.
│   │   │   │   │   ├── connectionPool.ts         Which of the browser's connections requests go over, so that one that hangs on a dead connection is sent again over…
│   │   │   │   │   ├── deviceId.ts               Makes the id by which the backend tells one loaded page's writes from those of all others.
│   │   │   │   │   ├── request.ts                The data layer's one HTTP client to the backend, with typed calls, retries while it restarts and uniform errors.
│   │   │   │   │   ├── sse.ts                    Reads a server-sent event stream from a POST request, for chat replies and text recognition.
│   │   │   │   │   └── streaming.ts              Decodes the chat reply stream and keeps the tool calls of the assistant message in step with it.
│   │   │   │   ├── index.ts                      The single public entry through which frontend features read and write backend data.
│   │   │   │   ├── setup.ts                      Defines what the data layer needs from its platform (API address, page signals, frames) and holds the installed one.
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
│   │   │   │   │   ├── threadChanges.ts          Hears which threads changed, for the lists of sessions.
│   │   │   │   │   ├── threadLists.ts            Holds the shared lists around agent threads (engines, secret requests, decisions) and starts new threads.
│   │   │   │   │   ├── threadTypes.ts            Defines the thread and transcript shapes every agent view renders, whichever engine runs the thread.
│   │   │   │   │   ├── threadUsage.ts            Shares an agent thread's token and cost sums between views and adds each ended turn to them.
│   │   │   │   │   ├── threadWorkspace.ts        Holds the browser's shared state of threads' work: workspaces, unmerged work, working subagents and reports.
│   │   │   │   │   └── transcript.ts             Turns the agent engine's items and events into the transcript the thread views show.
│   │   │   │   ├── streams/                      The frontend's live connections to the backend, which report changes and agent activity as they happen.
│   │   │   │   │   ├── canvas.ts                 Streams the accepted edits of canvases to their editors, without gaps after a reconnect.
│   │   │   │   │   ├── changes.ts                Streams changes to the user's documents, assets, mounts and settings, so open views follow other pages and devices.
│   │   │   │   │   ├── connection.ts             The shared reconnect logic of the frontend's live streams, and the app-wide connection state.
│   │   │   │   │   ├── factoryChanges.ts         Tells factory views over one WebSocket when the factory's state changed, so they re-read instead of polling.
│   │   │   │   │   ├── fileWatch.ts              Follows disk changes of the files, folders and git checkouts open views show, over one WebSocket.
│   │   │   │   │   ├── pacedRuns.ts              Paces a repeated read that change notices trigger: never two at once, and a rest between them.
│   │   │   │   │   ├── pluginLive.ts             Tells an open plugin page when its data or its files changed, and keeps the plugin's server running.
│   │   │   │   │   ├── threadBrowser.ts          Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it.
│   │   │   │   │   ├── threadSocket.ts           The page's one WebSocket for agent threads, carrying live events of watched threads and change signals.
│   │   │   │   │   └── transports.ts             Opens the WebSockets and server-sent event streams of the frontend's live connections and parses their JSON.
│   │   │   │   └── urls.ts                       Builds the backend URLs the frontend uses directly: files, images, embedded pages, event streams and WebSockets.
│   │   │   ├── clientSetup.ts                    Tells the data layer where the backend is and how to get the page's frames and signals in browser or desktop app.
│   │   │   ├── copyText.ts                       Gives the app's screens the shared way to copy text to the clipboard, which also works over plain http.
│   │   │   ├── diagramDrawing.ts                 Draws the shapes and connections of a canvas diagram as plain paths and text lines, for the screen and for exports…
│   │   │   ├── diff.ts                           Parses unified patches into numbered lines for every diff view, inline or side by side
│   │   │   ├── domain/                           The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on.
│   │   │   │   ├── architecture.ts               Types of the architecture diagram API: the LikeC4 workspace the frontend reads and the edit operations it may send
│   │   │   │   ├── architecturePaths.ts          Recognises and splits architecture file paths, and picks the diagram a window opens by default
│   │   │   │   ├── brainstorm.ts                 Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited
│   │   │   │   ├── canvasAttachments.ts          Defines how each kind of window on a canvas behaves: its title, default size, resizing and renaming
│   │   │   │   ├── canvasBounds.ts               The space that canvas content takes, in canvas units.
│   │   │   │   ├── canvasDocument.ts             The canvas document model: what a canvas contains, how it loads, how changes are applied, compared and undone
│   │   │   │   ├── decisions.ts                  Types of the decisions API: decisions taken without the owner, and overruling them.
│   │   │   │   ├── diagramGeometry.ts            Geometry of a canvas diagram: where connections meet their shapes, the lines between them and which shape a point hits.
│   │   │   │   ├── edgeBend.ts                   Geometry of a diagram connection's bend: where a bend passes between two cards, and which bend reaches a point.
│   │   │   │   ├── edgeRouting.ts                Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background
│   │   │   │   ├── edgeRoutingWorker.ts          Web worker that routes diagram connections off the page's main thread, answering each routing request.
│   │   │   │   ├── factory.ts                    Types of everything the agent factory answers, plus the shared figure formats and state words of its views
│   │   │   │   ├── factoryAnswers.ts             Checks the agent factory's answers before views use them, turning an unknown shape into one problem line.
│   │   │   │   ├── factoryNotices.ts             Reads the factory's notices out of the text that woke a thread, so people can read them.
│   │   │   │   ├── fileContent.ts                Decides from a text file's path and content what it shows: notebook, plot, diagram, HTML, Markdown or source.
│   │   │   │   ├── files.ts                      Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing
│   │   │   │   ├── histories.ts                  Types of saved chats and their branches as the chat history API returns them
│   │   │   │   ├── historyFile.ts                Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat
│   │   │   │   ├── jupyter.ts                    Types of the notebook kernel API: the Python environments on offer and the kernel running for a notebook
│   │   │   │   ├── latex.ts                      Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images
│   │   │   │   ├── libavoidRouting.ts            Routes diagram connections with libavoid so that they keep clear of the cards they do not join.
│   │   │   │   ├── memory.ts                     Types of the user memory: topics, the facts stored in them and the edits a person can make
│   │   │   │   ├── pairs.ts                      Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits
│   │   │   │   ├── projects.ts                   Types of projects, their files and kanban cards, and the lookup of a file's display name within a project
│   │   │   │   ├── readOneAtATime.ts             Runs a read, build or other repeatable job one at a time: calls during a run share the one run that follows it.
│   │   │   │   ├── repoMap.ts                    The shapes of the repo map's answers: a repository's graph, the page of a file or directory and the search index.
│   │   │   │   ├── schedules.ts                  Converts between the scheduled task form's choices, such as weekdays at 08:00, and the backend's schedule.
│   │   │   │   ├── severities.ts                 Defines the severities of review findings: their names, their order and which of them reject.
│   │   │   │   ├── threads.ts                    Types of agent threads and their live events, plus the model and transcript rules that thread views share.
│   │   │   │   ├── types.ts                      Shared types of the chat (messages, attachments, tool calls), the model catalogue and what an agent tab shows
│   │   │   │   ├── usageReport.ts                Types of the usage dashboard's report: cost and tokens by provider, model, day and project
│   │   │   │   ├── viewport.ts                   Camera maths for zoomable, pannable surfaces: converting between screen and world points, zooming and resizing
│   │   │   │   └── workbench.ts                  Decides which files open in the LaTeX and Markdown workbench and which paths a project rename moves, and to where.
│   │   │   ├── download.ts                       Saves a generated file such as a PDF or Markdown to the user's device, in browser and desktop app
│   │   │   ├── draftStore.ts                     Stores for what the user typed or attached but did not send yet, one value per draft key, kept in `localStorage` and…
│   │   │   ├── drawing.ts                        Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision
│   │   │   ├── factory-answers/                  Generated files on the agent factory for the frontend: its actions, answer types, samples, texts and answer checks.
│   │   │   │   ├── action-names.ts               Generated list of the names of all agent factory actions, as a type the frontend calls them by.
│   │   │   │   ├── actions.json                  Catalogue of the actions the agent factory accepts: what each does, its parameters and whether it changes state
│   │   │   │   ├── answer-samples.ts             Generated examples of agent-factory answers and notices, for tests to check against.
│   │   │   │   ├── answer-tables.ts              Generated by scripts/sync-factory-answers.sh from the types of the factory's answers: do not edit, rerun the script.
│   │   │   │   ├── answers.ts                    Generated copy of the agent factory's answer types, commit title check and shared constants that the frontend reads.
│   │   │   │   ├── detail-text.ts                Generated copy of the factory's code that words task messages, reviews, orchestrator work and plan stage as markdown.
│   │   │   │   └── generated-answers.ts          Generated copy of the factory's published types and limits that are derived from its schemas.
│   │   │   ├── fileLinks.ts                      Recognises local file paths in agent answers and turns them into links that open the file
│   │   │   ├── findInPage.ts                     The search engine of find-in-page: finds text in what the page shows and scrolls or pans to a hit.
│   │   │   ├── fuzzy.ts                          Fuzzy matching and ranking for the file pickers: scores how well a name or path fits typed letters
│   │   │   ├── hostHandoff.ts                    Carries a composer's typed text to another host's app when the user switches hosts.
│   │   │   ├── models.ts                         Helpers for model selectors: translate model ids, name models and group the catalog for every model picker.
│   │   │   ├── palette.ts                        Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours
│   │   │   ├── pathTree.ts                       Turns a flat list of file paths into a folder tree that opens where the paths first branch
│   │   │   ├── paths.ts                          Path helpers for the whole frontend: split, shorten, compare and classify file paths.
│   │   │   ├── perf/                             Measures what the user waits for in the web app and sends the timings to the backend as performance records.
│   │   │   │   ├── index.ts                      Entry to the web app's performance recording: views mark here when an interaction starts and what is on screen.
│   │   │   │   ├── interactions.ts               Times user interactions from the input event to the paint of each of their steps.
│   │   │   │   ├── presses.ts                    Notes when the user last pressed a key, clicked or touched, to tell user-caused work from background work.
│   │   │   │   ├── recording.ts                  The switch saying whether this page load records performance; off until turned on.
│   │   │   │   ├── records.ts                    Holds the page's performance records in a bounded buffer until they are sent to the backend.
│   │   │   │   ├── requestHeaders.ts             Builds the two headers that mark each backend request for performance records, and tells agent browsers apart.
│   │   │   │   ├── requestTimings.ts             Works out how many requests a user action made and how long they ran, from the browser's resource timing.
│   │   │   │   ├── sending.ts                    Sends the buffered performance records to the backend, when the page is idle and when it is hidden or closed.
│   │   │   │   ├── smoothness.ts                 Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory.
│   │   │   │   ├── streamMessages.ts             Counts the live-stream messages the web app receives, as one performance record per minute, type and cause.
│   │   │   │   └── view.ts                       Keeps what the user has in front for performance records: surface, list size, device and whether an answer streams.
│   │   │   ├── platform/                         Hides the differences between web browser and the native app (Linux, Windows, Android) from the rest of the frontend.
│   │   │   │   ├── browser.ts                    The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses.
│   │   │   │   ├── desktop.ts                    The native app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update.
│   │   │   │   └── index.ts                      The frontend's shared entry point for things that differ between the web browser and the Linux desktop app.
│   │   │   ├── pointer.ts                        Helpers that follow a pointer drag until release, on a drag handle or on the whole window
│   │   │   ├── readerScroll.ts                   Lets a view tell scrolling done on the user's behalf from the browser's own layout scrolling.
│   │   │   ├── repo-map/                         ?
│   │   │   │   ├── canvas-lib.ts                 The map canvas's computations, free of DOM: the layout as nested circles, which nodes stand for which at a zoom,…
│   │   │   │   ├── canvas.ts                     The map canvas: draws the repository as nested circles that open while zooming in, with the legend, which filters by…
│   │   │   │   ├── dom.ts                        Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it.
│   │   │   │   ├── nodes.ts                      What the app and the repo-map explorer share of a map's nodes: ids, states and their colours, escaping, an order that…
│   │   │   │   ├── palette-lib.ts                Ranks the search index's entries for a query and marks what matched. Every word of the query must match; a match in the…
│   │   │   │   ├── sidebar-lib.ts                The file tree of a graph and the rows it shows for a set of open directories.
│   │   │   │   └── types.ts                      The data shapes of the repo map, which its package owns. Types only: the frontend's bundler cannot load code from…
│   │   │   ├── retryImport.ts                    Retries loading a lazy code chunk, so a rebuild or deploy does not break a page that is open.
│   │   │   ├── settings/                         Defines the app's settings and stores them: per user on the server, or per browser on the device.
│   │   │   │   ├── deviceSettings.ts             Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage.
│   │   │   │   ├── phoneStart.ts                 A phone's choice of the phone UI: what counts as a phone, where the choice is stored, and the inline head script that…
│   │   │   │   └── userSettings.ts               Registry of the settings that follow the user to every device, such as theme and default model, stored on the server.
│   │   │   ├── storage.ts                        Safe access to browser storage, and the choice of where a window's state such as its open tabs is kept.
│   │   │   ├── store.ts                          Minimal shared store: one value outside React that tells its subscribers when it is replaced
│   │   │   ├── theme/                            Turns the user's own theme into the app's colors and shows the stored theme before the page is first painted.
│   │   │   │   ├── customTheme.ts                Derives the app's colors from the user's own theme choices and applies them to the page.
│   │   │   │   └── startupTheme.ts               Shows the user's stored theme before the first paint, through a small script placed inline in the page.
│   │   │   ├── themeTransition.ts                Plays the animated colour change when the theme switches, one switch at a time for the whole page
│   │   │   ├── toolCalls.ts                      Reads a chat's tool calls into the data each renderer shows: sources, plots, diagrams, mind maps
│   │   │   ├── twoFingerGesture.ts               Two-finger pinch and pan on a surface that pans and zooms. One-finger input underneath is left untouched. Free of React…
│   │   │   ├── utils.ts                          Small helpers used across the interface: class names, keys and focus, error texts, short readouts and base64 data.
│   │   │   ├── wheelGestures.ts                  The wheel of every surface that pans and zooms: a mouse wheel zooms, a trackpad pans. Free of React and of path…
│   │   │   └── workbenchLead.ts                  Writes the opening lines that tell a document chat's agent which file it is about, and when to add them
│   │   ├── mathjax.d.ts                          Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types.
│   │   ├── next.config.mjs                       Build and dev-server configuration of the web frontend, exported as static files without a Node server.
│   │   ├── package.json                          Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands.
│   │   ├── packages/                             Holds the web frontend's libraries: the shared display of conversations with a model and the app's animated background.
│   │   │   └── chat-ui/                          The frontend's shared library `@gigachad/chat-ui` for showing conversations: answer cards, code, diagrams.
│   │   │       ├── package.json                  Package manifest of the frontend's shared chat rendering library, `@gigachad/chat-ui`.
│   │   │       └── src/                          Shared display library for conversations: code blocks, diagrams, answer cards, colors and markdown list typing.
│   │   │           ├── CodeBlock.tsx             Shows a block of code with syntax colors, line numbers, its language and a copy button.
│   │   │           ├── CopyFailedAlert.tsx       A visually hidden alert that tells screen readers a copy failed.
│   │   │           ├── MarkmapDiagram.tsx        Draws a markmap code fence as a mind map with foldable branches, in a frame that the host supplies.
│   │   │           ├── MermaidDiagram.tsx        Draws a mermaid code fence as a diagram in the app's colors.
│   │   │           ├── Turn.tsx                  Building blocks of the chat's question-and-answer cards: collapsed preview, expanded view and action buttons.
│   │   │           ├── code.css                  Styles of code blocks, mermaid diagrams and mind maps in chat and documents.
│   │   │           ├── copyText.ts               Copies text to the clipboard, also on pages served over plain http.
│   │   │           ├── diagramFrame.ts           Defines the contract between a diagram and the frame a host shows it in, which handles size, pan and zoom.
│   │   │           ├── diagramPrint.ts           Draws a Mermaid diagram or mind map as SVG for printing, in light colors on white whatever theme is active.
│   │   │           ├── fenceCode.ts              Wraps code in a markdown code fence that backticks inside the code cannot end early.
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
│   │   │           ├── themeColors.ts            Turns CSS colors, the active theme's among them, into RGB for tools that understand neither `oklch()` nor `var()`.
│   │   │           ├── turn.css                  Styles of the chat's question-and-answer cards, collapsed and expanded.
│   │   │           ├── useActionFeedback.ts      Lets a button show for a moment whether its last action, such as a copy, succeeded or failed.
│   │   │           └── useHighlightedHtml.ts     React hooks that give components syntax-highlighted code, for finished text and for text still streaming in.
│   │   ├── postcss.config.mjs                    Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin.
│   │   ├── public/                               Static files served as they are: the app's icons and the manifest that installs the phone UI.
│   │   │   └── manifest.webmanifest              Web app manifest that lets a phone install the phone UI to its home screen.
│   │   ├── tsconfig.json                         TypeScript settings of the web frontend, including the import aliases for in-repo packages.
│   │   ├── vitest.config.ts                      Configures the frontend's unit tests: simulated browser, workers shared between test files, compile cache, aliases.
│   │   ├── vitest.runner.ts                      Test runner that lets frontend test files share a worker by undoing what each file changed before the next.
│   │   └── vitest.setup.ts                       Prepares every frontend test: sets up the data layer, refuses connections, settles animations, resets shared state
│   ├── heavy_jobs/                               The PDF parsing program, with a Python environment apart from the app's.
│   │   ├── .python-version                       Names Python 3.12 for the separate environment of the PDF parsing program.
│   │   ├── parse_pdf.py                          Parses one PDF with MinerU in the heavy jobs' own Python environment.
│   │   └── pyproject.toml                        Declares the separate Python environment of the PDF parsing program, so its pins never hold the app back.
│   └── lib/                                      The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents.
│       ├── assistant/                            Gives the plain chat its tools and skills, and draws the plots that chats and agent threads show.
│       │   ├── __init__.py                       Empty file that marks the assistant folder as a Python package.
│       │   ├── agent_sandbox_adapter.py          Lets async backend code run Python scripts in the blocking native sandbox.
│       │   ├── chat_cleanup.py                   Cleans up after deleted chats: their uploads, derived data and sandbox files.
│       │   ├── chat_skills.py                    Defines the `$name` skills of the plain chat and recognises a message that calls one.
│       │   ├── chat_tools.py                     Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling.
│       │   ├── image_paths.py                    Loads the images a user uploaded to a chat so they can be sent along with a prompt.
│       │   ├── non_user_prompts.py               Holds the system prompt that makes a model transcribe an image into Markdown.
│       │   ├── plot_image.py                     Turns a Plotly figure or a drawn diagram into a still PNG or PDF with a headless Chrome.
│       │   ├── plots.py                          Runs a model-written Python script in a sandbox and returns the Plotly figure it makes.
│       │   ├── pyproject.toml                    Declares the assistant library as a package of the Python workspace, with what it depends on.
│       │   ├── sandbox_files.py                  Stores the figures and draft images of a chat's plots and deletes those no chat uses any more.
│       │   └── toolcalling.py                    Runs a chat turn in which the model may call tools, gets their results and finally answers in text.
│       ├── content/                              Manages what users create in the app: projects, chats, documents, canvases, diagrams, attachments and share links.
│       │   ├── __init__.py                       Empty file that marks the content folder, what users create in the app, as a Python package.
│       │   ├── architecture_service.py           Applies changes to a project's architecture diagram sources and saves them, retrying when another edit came first.
│       │   ├── architecture_workspace.py         Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk.
│       │   ├── attachment_materialize.py         Keeps each user's library of attached PDFs and their extracted markdown and images.
│       │   ├── attachments.py                    Takes chat uploads and references to files and project PDFs, and gives their text for the model.
│       │   ├── c4_service.py                     Client of the local diagram service that parses, lays out and edits architecture diagram sources (LikeC4).
│       │   ├── canvas_store.py                   Stores drawing canvases that several pages edit at once and keeps the change log others catch up from.
│       │   ├── chat_store.py                     Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them.
│       │   ├── document_library.py               Derives a document's name and file type from its path and tells which stored document a path names.
│       │   ├── document_service.py               Creates, writes, moves and renames notes and project documents while keeping every reference to them in step.
│       │   ├── extract_queue.py                  Background queue that extracts attached PDFs to markdown with MinerU, one at a time.
│       │   ├── mineru.py                         Turns a PDF into markdown and images with the MinerU parser, run locally or against a remote server.
│       │   ├── project_rename.py                 Rewrites every stored reference in one transaction when a project is renamed or a document moves.
│       │   ├── project_store.py                  Reads and changes the project catalog and each project's state: cards, chat tabs, referenced files, rename, delete.
│       │   ├── pyproject.toml                    Package manifest of the backend's content library, naming the packages it depends on.
│       │   ├── references.py                     Deletes derived data such as library PDFs, annotation canvases and uploads once no stored item uses them.
│       │   ├── share_links.py                    Creates, revokes and resolves public share links, secrets that grant one stored document or asset of their owner.
│       │   ├── workbench.py                      Defines where workbench documents lie on disk and which file endings the workbench edits.
│       │   └── workbench_links.py                Remembers which agent threads belong to each workbench file, canvas or LaTeX project folder of a user.
│       ├── factory_client/                       The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.
│       │   ├── __init__.py                       Empty file that marks the agent factory client folder as a Python package.
│       │   ├── factory_agent_sessions.py         Looks up which session file and engine threads the agent factory recorded for one of its agents' sessions.
│       │   ├── factory_changes.py                Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll
│       │   ├── factory_cli.py                    Runs the agent factory's actions for the backend, one `factory` command process per call.
│       │   ├── factory_images.py                 Stores images attached to a factory task or message where the coding agent can open them.
│       │   ├── factory_revert.py                 Reverts a merged factory task's commit in its repository, so deleting the task also removes its code.
│       │   ├── factory_supervisors.py            Finds which sessions started a factory wave or have a factory scout working for them
│       │   ├── factory_task_code.py              Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree.
│       │   ├── factory_workspaces.py             The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release
│       │   ├── generated_models.py               Generated Python models of what the agent factory answers and its agents hand over.
│       │   ├── mounted_repositories.py           Registers the git repositories behind the user's mounted folders with the agent factory.
│       │   ├── plan_starts.py                    Background sweep that lets the factory resume missed work: due plans and finding explainers.
│       │   └── pyproject.toml                    Package manifest of the backend's agent factory client, naming the packages it depends on.
│       ├── foundation/                           Shared low-level helpers of the backend: running git, locks, safe file writes, text merging and child processes.
│       │   ├── __init__.py                       Empty file that marks the folder of shared low-level backend helpers as a Python package.
│       │   ├── addresses.py                      Gives Python code the app's ports and local addresses as the checkout's deploy settings define them.
│       │   ├── atomic_write.py                   Replaces a file on disk in one step, so readers never see half-written content.
│       │   ├── background.py                     Shared way to run periodic background jobs, log their failures and stop them all together.
│       │   ├── clock.py                          Gives the current UTC time as an ISO 8601 text.
│       │   ├── cron.py                           Parses five-field cron expressions and computes when they next fall due in a given timezone.
│       │   ├── file_lock.py                      Locks that hold across processes, for work the backend's several workers must not do at once.
│       │   ├── git.py                            The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree.
│       │   ├── git_worktree.py                   Clones git repositories and lists, creates and removes their worktrees and branches.
│       │   ├── heavy_jobs.py                     Runs PDF parsing as separate processes in their own Python environment.
│       │   ├── json_io.py                        Defines how the app writes and parses its stored JSON documents.
│       │   ├── llm_json.py                       Pulls the JSON object out of a model's answer that wraps it in code fences or prose.
│       │   ├── machine_settings.py               Lets Python code read this machine's settings and ask whether CPU or memory is scarce.
│       │   ├── mime.py                           Guesses the content type of a file from its name and lists which file endings count as images.
│       │   ├── naming.py                         Turns titles into short slugs and checks that a name is safe as a single folder or file name.
│       │   ├── perf.py                           Gives app code the performance recorder that lives outside `src/`.
│       │   ├── process_owner.py                  Decides what user programs inherit from the backend, ends those it marked as its own, and reads process status.
│       │   ├── pyproject.toml                    Package manifest of the backend's shared low-level helpers.
│       │   ├── text_merge.py                     Merges two edited versions of a text with their original, and decides what a save made from an older text stores.
│       │   ├── ttl_cache.py                      A small in-memory cache that keeps one computed value for a fixed number of seconds.
│       │   └── upstream.py                       Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer.
│       ├── host_files/                           Reads, lists, watches and writes the host's files and mounted folders, and builds LaTeX projects.
│       │   ├── __init__.py                       Empty file that marks the folder for work on the host's files as a Python package.
│       │   ├── checkout_watch.py                 Watches git checkouts and reports changes of their git state and further saves of changed files.
│       │   ├── disk_files.py                     Writes files in the mounted folders and records each change so the user's other devices learn of it.
│       │   ├── file_roots.py                     The mounted host folders of a user: which they are, what lies in them and which paths may be read or written.
│       │   ├── file_roots_repository.py          Stores which folders a user has mounted and which they unmounted, as database rows per user.
│       │   ├── file_search.py                    Fuzzy search over the names and paths of all mounted files, run on the host for clients that cannot rank them all.
│       │   ├── file_walk.py                      Lists a folder's files the way git would ignore them, for the file tree, file lists and search.
│       │   ├── file_watch.py                     Reports changed files live from a set of watched files and folders that the caller can swap at any time.
│       │   ├── git_diff.py                       Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions.
│       │   ├── host_access.py                    Decides which host files privileged logins may open outside their mounted folders: all but secrets and system folders.
│       │   ├── latex.py                          Builds LaTeX documents with latexmk and finds the root document of a LaTeX project.
│       │   ├── latex_references.py               Updates the references in a LaTeX project's sources after a file they point to was renamed.
│       │   ├── latex_templates.py                Reads the LaTeX template sets and their ready-made slides, and starts new documents from them.
│       │   ├── os_theme.py                       Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours
│       │   ├── project_folder.py                 Decides which folder on disk belongs to a project.
│       │   ├── pyproject.toml                    Package manifest of the backend's library for reading and writing the host's files.
│       │   ├── synctex.py                        Maps between places in a built LaTeX PDF and lines in its sources, in both directions.
│       │   ├── tex_source.py                     Text helpers for LaTeX sources: comments, slide (beamer frame) boundaries, image placeholders and words.
│       │   └── wiki_links.py                     Rewrites Obsidian-style embeds, wiki links and relative images in markdown to point at mounted files.
│       ├── host_programs/                        Runs the host programs the browser works with: terminal processes, Neovim, Jupyter and project plugins.
│       │   ├── __init__.py                       Empty marker that makes this folder the Python package of the host programs the app works with.
│       │   ├── jupyter.py                        Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach on it.
│       │   ├── jupyter_service.py                Lets every backend worker use the one shared Jupyter service over its Unix socket.
│       │   ├── neovim_rpc.py                     Minimal client for talking to a running Neovim over its RPC socket, in both directions
│       │   ├── neovim_session.py                 Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app.
│       │   ├── neovim_setup.lua                  Wires the embedded Neovim's saves, yanks, clipboard and keys to the app over an RPC channel.
│       │   ├── plugin_runner.py                  Runs one plugin's server code in its project's Python, and checks a plugin folder from the command line.
│       │   ├── plugin_service.py                 Gives each backend worker access to the plugin host all workers share, over the plugin service's Unix socket.
│       │   ├── plugins.py                        Finds project plugins and runs each plugin's server as a process while it is in use.
│       │   ├── pty_process.py                    Runs a child process on a pseudo-terminal for the app's terminals and embedded Neovim.
│       │   └── pyproject.toml                    Manifest of the host-programs package: declares the libraries its modules need in the Python workspace.
│       ├── machine_sync/                         Keeps the user's machines in step, manages the Claude accounts Pi uses and chooses a machine for a job.
│       │   ├── __init__.py                       Empty marker that makes this folder the Python package for keeping the user's machines in step.
│       │   ├── claude_accounts.py                Switches, adds and removes the owner's Claude subscriptions, of which Pi uses one at a time.
│       │   ├── claude_api_keys.py                Keeps the API keys of the user's Claude accounts, whose credits pay once every subscription is used up.
│       │   ├── login_sync.py                     Keeps Pi's sign-ins the same on all the user's machines and has a single machine renew them before they end.
│       │   ├── machines.py                       Knows the user's machines, reserves one for a heavy task and carries the exchanges with the other hosts.
│       │   ├── pyproject.toml                    Manifest of the machine-sync package: declares the libraries its modules need in the Python workspace.
│       │   ├── settings_sync.py                  Keeps a user's settings, model choices and system prompts the same on every host.
│       │   ├── usage_sync.py                     Copies the other hosts' token usage records, so the usage dashboard counts all of the user's machines.
│       │   └── vault_access.py                   Which secrets and passkeys of the owner's password managers agents may use, the same on every host.
│       ├── model_access/                         The backend's access to language models: model calls, the model catalogue, stored prompts and usage figures.
│       │   ├── __init__.py                       Empty file that makes the language model access folder a Python package.
│       │   ├── completions.py                    Streams the backend's model calls through genai-host's OpenAI-compatible gateway and builds their messages and images.
│       │   ├── genai_host.py                     The backend's HTTP client of genai-host: its address and token and its typed calls of genai-host's routes.
│       │   ├── generated_models.py               Generated Python types of what genai-host answers, such as memory, sign-in, store, notes and findings.
│       │   ├── model_provider_store.py           Stores a user's model providers, default helper models and the order of the model tabs.
│       │   ├── ollama_models.py                  Registers the locally installed Ollama chat models with Pi, so that chats can use them.
│       │   ├── pi_models.py                      Lists the models Pi serves through genai-host and translates stored model ids to theirs.
│       │   ├── pi_models_json.py                 Safely edits the provider list in Pi's model configuration file, `models.json`
│       │   ├── pi_session_files.py               Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts.
│       │   ├── prompt_store.py                   Stores the user's chat system prompts and fills the shared text blocks they include.
│       │   ├── provider_usage.py                 Answers how much of each model subscription's quota is used, from genai-host.
│       │   ├── pyproject.toml                    Manifest declaring the dependencies of the backend's language model access package.
│       │   ├── reasoning_levels.py               Says which reasoning effort levels a model accepts and how a chat completion asks for one.
│       │   └── usage_report.py                   Counts tokens and cost from every coding harness's session files for the usage dashboard.
│       ├── previews/                             Runs extra copies of the app: previews of factory tasks and workspaces, and warm copies that agents claim.
│       │   ├── __init__.py                       Empty file that makes the app previews folder a Python package.
│       │   ├── app_slots.py                      A pool of warm running copies of the app whose code is switched to whichever agent's worktree claims one.
│       │   ├── factory_preview.py                Runs on-demand previews of a factory task's code and of the commit a wave's reviewer looks at.
│       │   ├── preview_cleanup.py                Background sweeps that stop idle previews and drop those of ended workspaces, removed tasks or old age.
│       │   ├── preview_plans.py                  Fills a running preview with a safe copy of the owner's current plans for trying the plan views.
│       │   ├── preview_runtime.py                Starts and stops a preview's processes, ports, database and state, whatever kind of preview it is.
│       │   ├── pyproject.toml                    Manifest declaring the dependencies of the package that runs previews of the app.
│       │   └── workspace_preview.py              Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there.
│       ├── storage/                              Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema.
│       │   ├── __init__.py                       Empty file that makes the data storage folder a Python package.
│       │   ├── asset_store.py                    Stores each user's binary files, such as uploads, PDFs and drawings, in PostgreSQL under a logical path.
│       │   ├── changes.py                        Records what changed in each user's data, so that the user's other devices can catch up.
│       │   ├── data_store.py                     Defines the storage contract for the app's files: what a store must offer, its errors and its key rules.
│       │   ├── database_copy.py                  Copies a PostgreSQL database under a new name on the same server, for previews that work on real data.
│       │   ├── db_schema.py                      Creates and upgrades the PostgreSQL schema by applying numbered SQL files, each exactly once.
│       │   ├── identity_store.py                 Maps a trusted login name to its database user and keeps track of the user's devices, one per loaded page of the app.
│       │   ├── json_docs.py                      Reads and writes JSON documents by storage key, with metadata kept beside them.
│       │   ├── postgres_data_store.py            Keeps a user's documents as rows in PostgreSQL, behind the app's storage interface.
│       │   ├── postgres_pool.py                  Provides the process's shared PostgreSQL connections, records slow statements and listens for notifications.
│       │   ├── pyproject.toml                    Manifest declaring the dependencies of the backend's data storage package.
│       │   ├── storage_namespace.py              Defines where each kind of content is stored: the key scheme for chats, projects, attachments, PDFs and more.
│       │   └── user_settings.py                  Defines and stores the settings that follow a user to every device, such as theme, last model and enabled tools.
│       └── threads/                              Manages agent threads: who owns them, how they are started and configured, their workspaces and chats beside files.
│           ├── __init__.py                       Empty file that makes the agent threads folder a Python package.
│           ├── child_sessions.py                 Sessions an agent session starts to work for it, each an ordinary thread of the user in its own worktree.
│           ├── decisions.py                      Lists the decisions factory supervisors took for the owner and sends the owner's correction back to them.
│           ├── engine.py                         The backend's one client of the agent engine, which it reaches through genai-host.
│           ├── factory_sessions.py               A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app.
│           ├── limit_resumes.py                  Lets the user's threads go on by themselves after a usage limit stopped them.
│           ├── own_threads.py                    Keeps a preview of the app from changing agent threads it did not create itself.
│           ├── passkeys.py                       Passkeys of agents in Bitwarden and 1Password: each lies as JSON in the field `passkey` of an item of its own.
│           ├── pi_pastes.py                      Stores videos pasted into an agent chat inside the session's folder so the agent can look at them
│           ├── pyproject.toml                    Manifest declaring the dependencies of the backend's agent threads package.
│           ├── repository_index.py               Keeps the list of folders on the host where a coding session may start.
│           ├── review_translations.py            Has a cheap model restate a code review's findings in plain language for the user.
│           ├── scheduled_tasks.py                Stores users' scheduled agent prompts and their runs, and works out when each is next due.
│           ├── secret_allow_list.py              Reads the owner's file of named secrets that agents' tools may use without asking.
│           ├── spare_threads.py                  Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process.
│           ├── task_scheduler.py                 Starts the scheduled agent tasks that are due and records how each run ends.
│           ├── thread_configs.py                 Stores each agent thread's role, agent and own changes to the default settings.
│           ├── thread_imports.py                 Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt.
│           ├── thread_owners.py                  Records which user owns which agent thread and which threads the user's lists show.
│           ├── thread_secrets.py                 Handles an agent thread's requests for a secret from the user, fetched from Bitwarden or 1Password.
│           ├── thread_sends.py                   Sends messages and commands to agent threads with what the app adds, and takes waiting messages back.
│           ├── thread_shell.py                   Runs the shell commands a user types in an agent thread and passes their output on to the agent.
│           ├── thread_tool_status.py             Holds the status lines and passing notices that tool servers show the user in an agent thread.
│           ├── thread_ui_parts.py                Stores what people see beside an agent thread's transcript: tool output, plots, widgets and shell runs.
│           ├── thread_workspaces.py              Binds agent threads to factory workspaces and decides where, and whether, turns, reviews and merges may run.
│           ├── user_threads.py                   Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed.
│           ├── workbench_chats.py                Opens and lists the agent chats beside a workbench document, each an agent thread linked to its file.
│           ├── workspace_follow_up_store.py      Database records of the backend's unfinished work on a thread's workspace, and the locks that work runs under.
│           ├── workspace_follow_ups.py           Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones.
│           └── workspace_reviews.py              Keeps every review round of a session's workspace, what became of its findings and their plain-language version
├── templates/                                    Texts and documents the app starts from: LaTeX templates, chat prompts, diagram guidance and document-agent prompts.
│   ├── latex/                                    Starting templates for the LaTeX documents users create in the app: draft talks, polished slide decks and letters.
│   │   ├── AGENTS.md                             Rules for changing the LaTeX template sets: what a set contains, how slides are named and what to rebuild.
│   │   ├── draft/                                LaTeX template for drafting a talk: plain slides that settle the content before any design work.
│   │   │   ├── STYLE.md                          Style guide for the agent while a slide deck is a draft: settle the story, spend no effort on looks.
│   │   │   ├── beamerthemedraft.sty              Plain slide theme for drafting a talk, with placeholders for planned visuals and open questions.
│   │   │   ├── skeleton.tex                      Starting document of a new draft slide deck: title, agenda, two chapters and a closing line.
│   │   │   └── template.toml                     Registers the draft slide deck as a template: its name in the app and the theme file a new deck gets.
│   │   ├── letter/                               LaTeX template for German business letters (DIN 5008) with the sender's details already filled in.
│   │   │   ├── layout.lco                        Design of the letter template: one font, sender block at the top right, no fold marks or lines.
│   │   │   ├── sender.lco                        Sender details printed on every new letter: name, address, phone, mail, place and signature.
│   │   │   ├── skeleton.tex                      Starting document of a new German business letter: recipient, subject, greeting, text and closing.
│   │   │   └── template.toml                     Registers the letter as a template: its name in the app and the design and sender files a new letter gets.
│   │   ├── presentation/                         LaTeX template for polished slide decks: the theme, ready-made slide patterns and the guide for using them.
│   │   │   ├── STYLE.md                          Guide to the presentation slide theme: which ready-made slide fits what, and how to use its macros.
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
│   │   └── tutor.md                              Chat prompt "Tutor": guides a learner to understand and answer by themselves instead of handing out solutions.
│   ├── thread/                                   Prompt text that tells the models in chats and agent threads about drawing diagrams.
│   │   └── diagrams.md                           Prompt text telling models in chats and agent threads when and how to reply with a diagram or mind map.
│   └── workbench/                                Instructions for the AI agents that work beside an open document in the app, one prompt per document type.
│       ├── canvas.md                             Instructions for the agent that answers questions about a whiteboard canvas beside it.
│       ├── latex.md                              Instructions for the agent beside a LaTeX project on what the workbench sends, shows and builds.
│       ├── markdown.md                           Instructions for the agent that edits a Markdown document, Mermaid diagram or mind map beside it.
│       ├── notebook.md                           Instructions for the agent that edits a Jupyter notebook while the user runs it in the browser.
│       └── pdf.md                                Instructions for the agent that answers questions about a PDF from its extracted text.
└── ty-baseline.json                              Lists the known Python type errors that the type check tolerates, so that only new ones fail.
```

## Entry points

- [`.githooks/pre-commit`](map/.githooks/pre-commit.md) — Git runs it before each commit
- [`.github/workflows/desktop.yml`](map/.github/workflows/desktop.yml.md) — App release builds
- [`AGENTS.md`](map/AGENTS.md.md) — Working rules and documentation index for agents
- [`README.md`](map/README.md.md) — Introduction and local setup for people
- [`agents/contracts/index.ts`](map/agents/contracts/index.ts.md) — The hand-over contracts of the factory's agents
- [`db/schema/0057_schema.sql`](map/db/schema/0057_schema.sql.md) — Database schema
- [`deploy/gigachad-bot-backup.timer`](map/deploy/gigachad-bot-backup.timer.md) — Weekly backup of production's database
- [`deploy/gigachad-bot-dev.service`](map/deploy/gigachad-bot-dev.service.md) — Development stack as a systemd user service
- [`deploy/gigachad-bot-genai-host.service`](map/deploy/gigachad-bot-genai-host.service.md) — Production genai-host service
- [`deploy/gigachad-bot-pi-engine.service`](map/deploy/gigachad-bot-pi-engine.service.md) — Pi engine service
- [`deploy/gigachad-bot-preview-gate.service`](map/deploy/gigachad-bot-preview-gate.service.md) — Production preview gate service
- [`deploy/gigachad-bot.service`](map/deploy/gigachad-bot.service.md) — Production backend service
- [`deploy/install-systemd-service.sh`](map/deploy/install-systemd-service.sh.md) — Installing the app's systemd user services
- [`deploy/tailscale-serve.sh`](map/deploy/tailscale-serve.sh.md) — Tailnet access setup, run by hand for production and by run-backend.sh --tailscale in development
- [`factory.yaml`](map/factory.yaml.md) — The agent factory's settings for this repository
- [`factory/preview.sh`](map/factory/preview.sh.md) — Review preview of a wave, called by the factory
- [`factory/preview_findings.ts`](map/factory/preview_findings.ts.md) — factory/preview.sh findings <preview url>
- [`factory/preview_seed.py`](map/factory/preview_seed.py.md) — on_claim step of factory.yaml for a claimed app
- [`genai-host/src/engine/piService.ts`](map/genai-host/src/engine/piService.ts.md) — Pi engine keeper process
- [`genai-host/src/server.ts`](map/genai-host/src/server.ts.md) — genai-host service
- [`packages/agent-catalogues/src/index.ts`](map/packages/agent-catalogues/src/index.ts.md) — Library entry of agent-catalogues: the store's sources are opened here
- [`packages/agent-factory/package.json`](map/packages/agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension
- [`packages/agent-factory/scripts/answer-samples.ts`](map/packages/agent-factory/scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/generate-models.ts`](map/packages/agent-factory/scripts/generate-models.ts.md) — Run by `scripts/sync-factory-answers.sh`, or with `--check` to find stale generated files
- [`packages/agent-factory/scripts/quality-baseline.ts`](map/packages/agent-factory/scripts/quality-baseline.ts.md) — Run by hand: `bun scripts/quality-baseline.ts --from <ISO time> --to <ISO time>`
- [`packages/agent-factory/src/actions/factory-tool.ts`](map/packages/agent-factory/src/actions/factory-tool.ts.md) — The `factory` tool call of the supervisor and of every agent role with factory actions, such as coder or orchestrator
- [`packages/agent-factory/src/actions/namespaces.ts`](map/packages/agent-factory/src/actions/namespaces.ts.md) — Every factory action as one table, callable by name with JSON parameters
- [`packages/agent-factory/src/agent-call.ts`](map/packages/agent-factory/src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/agents/explainer-runner.ts`](map/packages/agent-factory/src/agents/explainer-runner.ts.md) — Explainer job process: `bun explainer-runner.ts <explainer dir>`, started by the explainer's wake
- [`packages/agent-factory/src/agents/scout-runner.ts`](map/packages/agent-factory/src/agents/scout-runner.ts.md) — Detached process of one scout: `bun scout-runner.ts <scout dir>`
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](map/packages/agent-factory/src/agents/tool-server-runner.ts.md) — Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client
- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](map/packages/agent-factory/src/base/machine-sampler-runner.ts.md) — Process of the machine sampler, started with bun by the factory itself
- [`packages/agent-factory/src/cli.ts`](map/packages/agent-factory/src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/pi/index.ts`](map/packages/agent-factory/src/pi/index.ts.md) — The agent factory's extension, loaded by Pi into a session
- [`packages/agent-factory/src/plan/architect-runner.ts`](map/packages/agent-factory/src/plan/architect-runner.ts.md) — Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval
- [`packages/agent-factory/src/release.ts`](map/packages/agent-factory/src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status | dirs <repo>`
- [`packages/agent-factory/src/task/runner.ts`](map/packages/agent-factory/src/task/runner.ts.md) — Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`
- [`packages/agent-factory/src/task/upstream-runner.ts`](map/packages/agent-factory/src/task/upstream-runner.ts.md) — Command that syncs a repository's branch with its upstream on a catching-up host
- [`packages/agent-factory/src/wave/release-promotion.ts`](map/packages/agent-factory/src/wave/release-promotion.ts.md) — Background process that runs one promotion of the factory release
- [`packages/agent-factory/src/wave/wave-runner.ts`](map/packages/agent-factory/src/wave/wave-runner.ts.md) — The wave runner process: `bun wave-runner.ts <wave id>`, spawned detached by a poke of the wave
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](map/packages/agent-factory/src/workspace/target-moved-runner.ts.md) — Detached process that syncs the dependents of a moved target branch
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](map/packages/agent-factory/src/workspace/workspace-land-runner.ts.md) — Detached process of one workspace landing
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](map/packages/agent-factory/src/workspace/workspace-review-runner.ts.md) — Detached process of one workspace review
- [`packages/completion-bridge/src/index.ts`](map/packages/completion-bridge/src/index.ts.md) — Package entry `completion-bridge`: the contract
- [`packages/completion-bridge/src/pi/apiCreditsExtension.ts`](map/packages/completion-bridge/src/pi/apiCreditsExtension.ts.md) — Pi extension that handles a model call refused for its limit
- [`packages/completion-bridge/src/pi/index.ts`](map/packages/completion-bridge/src/pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge
- [`packages/harness-bridge/src/conformance/index.ts`](map/packages/harness-bridge/src/conformance/index.ts.md) — `harness-bridge/conformance`: the test kit an engine adapter's own tests run
- [`packages/harness-bridge/src/index.ts`](map/packages/harness-bridge/src/index.ts.md) — Main entry of the package: engine contract, agents, roles, places, skills, connectors, library and login kinds
- [`packages/harness-bridge/src/messagePools/index.ts`](map/packages/harness-bridge/src/messagePools/index.ts.md) — Agent-to-agent messaging
- [`packages/harness-bridge/src/pi/index.ts`](map/packages/harness-bridge/src/pi/index.ts.md) — Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine
- [`packages/harness-bridge/src/pi/service/main.ts`](map/packages/harness-bridge/src/pi/service/main.ts.md) — Pi service process, launched by the engine's client
- [`packages/harness-bridge/src/tools/index.ts`](map/packages/harness-bridge/src/tools/index.ts.md) — The tool server kit, imported as `harness-bridge/tools`
- [`packages/machine-settings/src/index.ts`](map/packages/machine-settings/src/index.ts.md) — TypeScript import of this machine's settings
- [`packages/memory-store/apps/repo-map-explorer/src/main.rs`](map/packages/memory-store/apps/repo-map-explorer/src/main.rs.md) — The repo-map explorer desktop app
- [`packages/memory-store/ts/changelog/index.ts`](map/packages/memory-store/ts/changelog/index.ts.md) — Library import `memory-store/changelog`
- [`packages/memory-store/ts/cli/main.ts`](map/packages/memory-store/ts/cli/main.ts.md) — The `memory-store` command
- [`packages/memory-store/ts/exploration/index.ts`](map/packages/memory-store/ts/exploration/index.ts.md) — Library `memory-store/exploration`
- [`packages/memory-store/ts/index.ts`](map/packages/memory-store/ts/index.ts.md) — The memory-store library, imported as `memory-store`
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](map/packages/memory-store/ts/repo_map/analysis/worker.ts.md) — Parse worker thread, started by the worker pool
- [`packages/memory-store/ts/repo_map/cli.ts`](map/packages/memory-store/ts/repo_map/cli.ts.md) — The `repo-map` command line
- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](map/packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service.md) — Permanent map viewer service
- [`packages/memory-store/ts/repo_map/deploy/run-repo-map-explorer.sh`](map/packages/memory-store/ts/repo_map/deploy/run-repo-map-explorer.sh.md) — Launch script of the repo-map explorer
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](map/packages/memory-store/ts/repo_map/visualize/client.ts.md) — Browser client of the map viewer
- [`packages/memory-store/ts/user_memory/index.ts`](map/packages/memory-store/ts/user_memory/index.ts.md) — Library entry `memory-store/user-memory`
- [`packages/merge-queue/src/index.ts`](map/packages/merge-queue/src/index.ts.md) — Public API of merge-queue
- [`perf/bench/bundle_size.py`](map/perf/bench/bundle_size.py.md) — `python -m perf.bench.bundle_size`
- [`perf/bench/search.py`](map/perf/bench/search.py.md) — `python -m perf.bench.search`
- [`perf/compact.py`](map/perf/compact.py.md) — `python -m perf.compact`, run by the backend or by hand
- [`perf/factory_export.py`](map/perf/factory_export.py.md) — `python -m perf.factory_export [--all]`
- [`perf/follow.py`](map/perf/follow.py.md) — `uv run python -m perf.follow --area A --name N`
- [`perf/report.py`](map/perf/report.py.md) — `uv run python -m perf.report`: the performance reports
- [`pi-extensions/files.ts`](map/pi-extensions/files.ts.md) — Pi command `/files`
- [`pi-extensions/tool-server-wake.ts`](map/pi-extensions/tool-server-wake.ts.md) — Pi extension, installed as a user extension of terminal Pi
- [`redeploy.sh`](map/redeploy.sh.md) — Production deploy
- [`roles/coding.role.md`](map/roles/coding.role.md.md) — Role `coding`, the default for threads in the Pi tab
- [`roles/supervisor.role.md`](map/roles/supervisor.role.md.md) — Role `supervisor`, for threads that drive factory tasks
- [`roles/workbench-canvas.role.md`](map/roles/workbench-canvas.role.md.md) — Role `workbench-canvas`
- [`roles/workbench-latex.role.md`](map/roles/workbench-latex.role.md.md) — Role `workbench-latex`, the chat of a LaTeX project
- [`roles/workbench-markdown.role.md`](map/roles/workbench-markdown.role.md.md) — Role `workbench-markdown`
- [`roles/workbench-notebook.role.md`](map/roles/workbench-notebook.role.md.md) — Role `workbench-notebook`
- [`roles/workbench-pdf.role.md`](map/roles/workbench-pdf.role.md.md) — Role `workbench-pdf`
- [`run-frontend.sh`](map/run-frontend.sh.md) — Frontend development server
- [`run-genai-host.sh`](map/run-genai-host.sh.md) — genai-host launcher
- [`run-pi-engine.sh`](map/run-pi-engine.sh.md) — Pi engine launcher
- [`run-preview-gate.sh`](map/run-preview-gate.sh.md) — Preview gate launcher
- [`run.sh`](map/run.sh.md) — Development stack
- [`scripts/backup-production-database.sh`](map/scripts/backup-production-database.sh.md) — Weekly production database backup, also run by hand
- [`scripts/dev-db-from-prod.sh`](map/scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](map/scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`
- [`skills/analyze-factory/SKILL.md`](map/skills/analyze-factory/SKILL.md.md) — Skill `analyze-factory`, where an analysis of the factory's cost, time or review quality starts
- [`skills/analyze-performance/SKILL.md`](map/skills/analyze-performance/SKILL.md.md) — Skill `analyze-performance`, where an analysis of the app's speed starts
- [`skills/gigachad-latex/SKILL.md`](map/skills/gigachad-latex/SKILL.md.md) — Skill `gigachad-latex`, read before writing a .tex file
- [`skills/gigachad-plugin/SKILL.md`](map/skills/gigachad-plugin/SKILL.md.md) — Skill `gigachad-plugin`, loaded by the coding role
- [`src/backend/install_deps.py`](map/src/backend/install_deps.py.md) — Command `python src/backend/install_deps.py`
- [`src/backend/jupyter_service.py`](map/src/backend/jupyter_service.py.md) — Jupyter service, started by `run-backend.sh` before the workers
- [`src/backend/plugin_service.py`](map/src/backend/plugin_service.py.md) — Plugin service, started by `run-backend.sh` before the workers
- [`src/backend/preview_gate.py`](map/src/backend/preview_gate.py.md) — Preview gate, run with uvicorn on port 30185
- [`src/backend/server.py`](map/src/backend/server.py.md) — Backend app
- [`src/c4/server.ts`](map/src/c4/server.ts.md) — The diagram service process (`node server.ts`), called by the Python backend
- [`src/desktop/build-appimage.sh`](map/src/desktop/build-appimage.sh.md) — Script that builds the AppImage: `build-appimage.sh <tauri CLI command>`
- [`src/desktop/gen/android/app/src/main/AndroidManifest.xml`](map/src/desktop/gen/android/app/src/main/AndroidManifest.xml.md) — What Android launches and allows the app to do
- [`src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/MainActivity.kt`](map/src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/MainActivity.kt.md) — The screen Android starts when the app is opened
- [`src/desktop/gen/android/gradlew`](map/src/desktop/gen/android/gradlew.md) — Command-line start of the Android Gradle build
- [`src/desktop/gen/android/gradlew.bat`](map/src/desktop/gen/android/gradlew.bat.md) — Command-line start of the Android Gradle build on Windows
- [`src/desktop/src/lib.rs`](map/src/desktop/src/lib.rs.md) — `run`, the app's entry on desktop and mobile
- [`src/desktop/src/main.rs`](map/src/desktop/src/main.rs.md) — The desktop program
- [`src/frontend/app/layout.tsx`](map/src/frontend/app/layout.tsx.md) — Root layout: the document every page of the frontend is rendered into
- [`src/frontend/app/m/canvas/page.tsx`](map/src/frontend/app/m/canvas/page.tsx.md) — Phone canvas page `/m/canvas?key=`
- [`src/frontend/app/m/canvases/page.tsx`](map/src/frontend/app/m/canvases/page.tsx.md) — Phone canvas list `/m/canvases`
- [`src/frontend/app/m/chat/page.tsx`](map/src/frontend/app/m/chat/page.tsx.md) — Phone chat page `/m/chat?file=`
- [`src/frontend/app/m/document/page.tsx`](map/src/frontend/app/m/document/page.tsx.md) — Phone document page `/m/document?path=`
- [`src/frontend/app/m/factory/page.tsx`](map/src/frontend/app/m/factory/page.tsx.md) — Route `/m/factory`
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
- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](map/src/frontend/lib/domain/edgeRoutingWorker.ts.md) — Web worker that routes diagram connections
- [`src/frontend/package.json`](map/src/frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation
- [`src/lib/host_programs/plugin_runner.py`](map/src/lib/host_programs/plugin_runner.py.md) — Command line for checking a gigachad plugin folder and calling its actions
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
