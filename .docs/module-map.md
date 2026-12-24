# Module map

?

## Tree

```text
.
├── .agents/                                      ?
│   └── place.md                                  Sets what every agent thread working in this repository gets as context, whatever its role: AGENTS.md.
├── .factory/                                     ?
│   ├── .gitignore                                Keeps the factory folder's output directory `out/` out of git.
│   └── agents/                                   ?
│       ├── coder.md                              Instructions for the coding agent that implements a factory task in this repository.
│       └── reviewer.md                           Instructions for the agent that reviews a factory task's change in this repository, read-only.
├── .githooks/                                    ?
│   └── pre-commit                                Git hook that refuses a commit whose generated frontend API types lag behind the backend's API schema.
├── .github/                                      ?
│   ├── dependabot.yml                            Schedules weekly dependency update pull requests for the Python backend, the frontend and the C4 service.
│   └── workflows/                                ?
│       └── desktop.yml                           Builds the Linux desktop app as a signed AppImage and publishes it as the update installed apps pick up.
├── .gitignore                                    Lists what git leaves out: local data, credentials, dependencies, build output and tool state.
├── .gitmodules                                   Declares the repository's one git submodule: the ambient backdrop package the frontend uses.
├── .python-version                               Pins the Python version used for the repository's virtual environment to 3.12.
├── .repomixignore                                Lists committed files left out when the repository is packed into one text for an agent (repomix).
├── .vscode/                                      ?
│   └── launch.json                               ?
├── AGENTS.md                                     The rules every coding agent follows here: dev server, testing, packages, and which document to read when.
├── CONTEXT.md                                    The project's glossary: what memory, session, chat session and code session mean, and which words to avoid.
├── DECISIONS.md                                  Generated log of the decisions behind the agent factory, memory store and repository map, with their reasons.
├── PRODUCT.md                                    Product brief: who the app is for, what it should feel like, and the design principles its interface follows.
├── README.md                                     Public introduction: what GigaChad Bot can do, how to run it locally, and where the deeper documents are.
├── bunfig.toml                                   Makes bun install the workspace's packages into one flat node_modules folder at the repository root.
├── compose.yaml                                  Defines the PostgreSQL 17 container that holds the app's database, for development and production alike.
├── db/                                           ?
│   └── schema/                                   ?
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
│       ├── 0017_factory_tasks.sql                Creates the first tables for the agent factory's repositories and tasks, kept only as a source to move from.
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
│       ├── 0025_thread_ui_parts.sql              Stores long tool output of agent threads that people see but the model never does.
│       ├── 0026_thread_side_questions.sql        Marks the hidden threads behind side questions, which a user asks beside a running agent thread (/btw).
│       ├── 0027_thread_tool_status.sql           Stores the status lines tool servers show on an agent thread, only the latest text of each.
│       ├── 0027_user_settings.sql                Gives each user one flexible settings record that holds only what the user changed.
│       ├── 0028_thread_factory_sessions.sql      Marks threads imported from the factory's own agents, kept for later analysis and hidden from the lists.
│       ├── 0029_usage_records.sql                Stores token and cost usage of every coding agent on the host, as the data behind the usage dashboard.
│       ├── 0030_imported_threads_synced.sql      Records how far an imported agent thread has caught up with its original session file.
│       ├── 0031_thread_configs.sql               Stores each agent thread's role and the settings in which it deviates from the defaults.
│       ├── 0032_thread_workspaces.sql            Links each agent thread to the factory workspace (a branch in its own worktree) it works in.
│       ├── 0033_adopted_threads.sql              Marks agent threads that had no owner in the engine and were given to the host's owner login.
│       ├── 0034_thread_workspace_follow_ups.sql  Stores what the backend still has to do by itself after a user clicked Review on a thread's workspace.
│       ├── 0035_thread_workspace_continuation.sql  Remembers that a thread moved to a fresh workspace and its agent has not been told yet.
│       ├── 0036_thread_workspace_review_rounds.sql  Counts the reviews an agent started on its own, so a review and fix loop always returns to the user.
│       └── 0037_thread_workspace_merge_call_off.sql  Remembers that a user's message called off a merge and the thread's agent has not been told yet.
├── deploy/                                       ?
│   ├── gigachad-bot-genai-host.service           Systemd user unit that keeps production's genai-host running, the service for model calls, agent threads and tools.
│   ├── gigachad-bot-pi-engine.service            Systemd user unit that keeps the Pi engine running, the shared service in which all agent threads run.
│   ├── gigachad-bot-preview-gate.service         Systemd user unit that keeps the identity gate running through which Tailnet users open factory previews.
│   ├── gigachad-bot.service                      Systemd user unit that keeps the production backend running and points it at production's genai-host.
│   ├── install-systemd-service.sh                Installs and enables the production systemd user units from a production worktree, without starting them.
│   ├── lib.sh                                    Shared shell helpers for the launcher, deploy and check scripts: processes, dependencies, secrets, databases.
│   ├── load-env.sh                               Loads gigachad's environment file into the script that sources it, without overriding variables already set.
│   ├── run-production-genai-host.sh              Launcher of production's genai-host: loads secrets and the environment file, then starts the common launcher.
│   └── tailscale-serve.sh                        Opens a local port to the private Tailnet over HTTPS, for the production backend or the preview gate.
├── factory.yaml                                  Tells the agent factory how to handle this repository: hooks, checks, previews and the apps agents can claim.
├── factory/                                      ?
│   ├── gates.sh                                  The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
│   └── preview.sh                                Starts and stops the running copy of the app that the factory's final review checks for a wave of tasks.
├── genai-host/                                   ?
│   ├── extensions/                               ?
│   │   ├── gateway-provider.ts                   Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys.
│   │   └── user-memory.ts                        Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt.
│   ├── package.json                              Package manifest of genai-host: its dependencies and its start, test and type-check commands.
│   ├── src/                                      ?
│   │   ├── auth.ts                               Access control of genai-host: creates its two bearer tokens and checks every request against them.
│   │   ├── engine/                               ?
│   │   │   ├── factoryGrants.ts                  Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted.
│   │   │   ├── index.ts                          Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, images and skills.
│   │   │   ├── ownThreads.ts                     Keeps a preview copy of the app from changing the user's real threads: it may change only threads it created.
│   │   │   ├── piService.ts                      Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated.
│   │   │   ├── piThreads.ts                      Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id.
│   │   │   ├── roleDefinition.ts                 Works out the full setup of an agent thread from its role, the user's and project's settings and its own changes.
│   │   │   ├── threadSetup.ts                    Updates an existing agent thread to its role's current settings just before its next turn starts.
│   │   │   └── threadsStore.ts                   Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest.
│   │   ├── gateway/                              ?
│   │   │   ├── completionBridge.ts               Chooses which coding harness runs model completions here: Anthropic through OMP when installed, the rest through Pi.
│   │   │   ├── extension.ts                      Locates the Pi extension that makes a Pi child process use this genai-host as its model provider.
│   │   │   ├── index.ts                          Serves genai-host's OpenAI-style HTTP routes for chat completions and the model list, plus provider quota.
│   │   │   └── previewModel.ts                   Pins every model call of a genai-host to one model named in the environment, so review previews stay cheap.
│   │   ├── json.ts                               Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk.
│   │   ├── memory/                               ?
│   │   │   └── routes.ts                         HTTP routes of the app's Memory window: browse, read and edit the user's long-term memory topics.
│   │   ├── server.ts                             Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory.
│   │   └── tools/                                ?
│   │       ├── backend.ts                        Client through which genai-host's agent tools reach the Python backend: secrets, widgets, plugins, merges, threads.
│   │       ├── browser.ts                        The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots.
│   │       ├── browserSessions.ts                Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up.
│   │       ├── browserStream.ts                  WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back.
│   │       ├── childEnv.ts                       Decides which environment variables processes started by genai-host may inherit, keeping tokens and API keys out.
│   │       ├── deps.ts                           Defines what every agent tool gets from genai-host: sessions, waking, secrets, widgets, plugins, workspaces.
│   │       ├── host.ts                           Starts the MCP tool server that gives agent threads gigachad's own tools, and connects the tools to engine and backend.
│   │       ├── index.ts                          The list of all agent tool modules genai-host's tool server offers.
│   │       ├── intercom.ts                       The agent tool by which agent sessions message each other: list, send, ask and wait, reply, read.
│   │       ├── memory.ts                         The agent tools for the user's long-term memory: browse, read, remember and edit topics.
│   │       ├── plugins.ts                        The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use.
│   │       ├── preview.ts                        The agent tool that opens a file of the thread's working directory in the user's file panel.
│   │       ├── process.ts                        The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends.
│   │       ├── secrets.ts                        The agent tools that ask the user for a secret and list the secret names a role may use, never showing values.
│   │       ├── web.ts                            The agent tools for searching the web and reading a web page as Markdown.
│   │       ├── widget.ts                         The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it.
│   │       └── workspace.ts                      The agent tools that have a thread's finished work reviewed and merged, or merged at once without checks.
│   └── tsconfig.json                             TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled.
├── package.json                                  Joins genai-host and everything under packages/ into one bun workspace with a shared lockfile.
├── packages/                                     ?
│   ├── agent-factory/                            The agent factory: runs coding agents in the background, checks their work and merges it into a repository.
│   │   ├── .gitignore                            Keeps installed packages and local run output of the agent factory package out of git.
│   │   ├── AGENTS.md                             The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats.
│   │   ├── README.md                             Explains what the agent factory is: its concepts, lifecycles, repository settings, installation and stored state.
│   │   ├── VIEWS.md                              Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards.
│   │   ├── bunfig.toml                           Configures the Bun test runner to load the factory's shared test setup before every test file.
│   │   ├── defaults.yaml                         Sets the default AI model of each tier, and the tier each factory agent role runs on.
│   │   ├── package.json                          Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies.
│   │   ├── roles/                                ?
│   │   │   ├── architect.role.md                 Prompt, tools and answer format of the architect, the agent that defines the interfaces between a plan's parts.
│   │   │   ├── coder.role.md                     Sets up the coding and documentation agents when they run as engine threads: their tools and a short opening prompt.
│   │   │   ├── committer.role.md                 Prompt, tools and answer format of the agent that writes the commit message for a change someone else made.
│   │   │   ├── orchestrator.role.md              Prompt, tools and answer format of the orchestrator, the agent that splits a wave's goal into tasks for coders.
│   │   │   ├── read-only-shell.md                Shared prompt fragment telling agents that may only read how they are allowed to use their shell.
│   │   │   ├── reviewer.role.md                  Prompt, tools and verdict format of the reviewer, the agent that judges a change before it may merge.
│   │   │   └── scout.role.md                     Prompt, tools and report format of the scout, the read-only agent that explores code to answer one question.
│   │   ├── scripts/                              ?
│   │   │   ├── answer-samples.ts                 Regenerates the published sample answers of the factory and the record of their shapes.
│   │   │   ├── changed-tests.ts                  The factory package's test check: runs only the test files a change can affect, several at once.
│   │   │   ├── tool-sizes.ts                     Prints how much text each agent role's tool definitions take up, as a markdown report.
│   │   │   └── waves-list-sample.ts              Prints a realistic sample of the factory's progress listing as JSON, for the tests of apps that display it.
│   │   ├── src/                                  ?
│   │   │   ├── actions/                          ?
│   │   │   │   ├── action.ts                     Defines what a factory action is, plus the parameter schemas, helpers and help text all actions share
│   │   │   │   ├── actions-brainstorm.ts         Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications
│   │   │   │   ├── actions-contexts.ts           Action that shows what an agent was given at each launch: its first context, part by part, and its cache share
│   │   │   │   ├── actions-contracts.ts          Action that changes one part of a plan's contract and tells the waves that work by it
│   │   │   │   ├── actions-decisions.ts          Actions to list a session's decisions and to record one the supervisor took on the owner's behalf
│   │   │   │   ├── actions-gates.ts              Action that runs a branch's merge checks in the background, and the notice of how that run ended
│   │   │   │   ├── actions-grants.ts             Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants
│   │   │   │   ├── actions-help.ts               Action that explains the factory's actions: a one-line list of all of them, or one in full
│   │   │   │   ├── actions-insights.ts           Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends
│   │   │   │   ├── actions-map.ts                Action that previews which parts of a repository's map an agent role gets, with token estimates
│   │   │   │   ├── actions-notices.ts            Actions with which the Pi plugin fetches the notices due to a session, each delivered only once
│   │   │   │   ├── actions-plans.ts              Actions to land a finished plan, read its state and cost report, and settle its open points
│   │   │   │   ├── actions-release.ts            Actions to check whether the factory's own installed release is out of date and to promote a newer one
│   │   │   │   ├── actions-scouts.ts             Actions to send a read-only scout that answers a question about the code, and to read its report
│   │   │   │   ├── actions-settings.ts           Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml
│   │   │   │   ├── actions-tasks.ts              Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them
│   │   │   │   ├── actions-waves.ts              Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel
│   │   │   │   ├── actions-workspaces.ts         Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release
│   │   │   │   ├── factory-tool.ts               Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer
│   │   │   │   └── namespaces.ts                 Collects all factory actions into one table and runs any of them by name after checking its parameters
│   │   │   ├── agent-call.ts                     Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result.
│   │   │   ├── agents/                           ?
│   │   │   │   ├── agent-contexts.ts             Records what text each agent session was given as context at launch, and how much of its first request hit the cache.
│   │   │   │   ├── agent-roles.ts                Defines for each agent role its prompt parts, its allowed tools and factory actions, and its Pi extension.
│   │   │   │   ├── agent-runs.ts                 Logs every agent launch and finds an agent's session files and engine threads from those records.
│   │   │   │   ├── context-launcher.ts           Builds every agent's system prompt and first message from its role's declared parts.
│   │   │   │   ├── context-map.ts                Renders the parts of the repository map that go into an agent's first context, chosen by its goal or its files.
│   │   │   │   ├── map-use.ts                    Logs, per plan, how agents were given, read and wrote the repository map, and keeps the plan's map report.
│   │   │   │   ├── metrics.ts                    Computes every cost, time and count the factory shows about its agents, tasks, waves and plans.
│   │   │   │   ├── prompts.ts                    Holds the factory's own prompt texts: the rules for each agent role and the scout's report format.
│   │   │   │   ├── role-child.ts                 Runs the read-only agents (reviewer, orchestrator, architect, scout, committer) and returns how each run ended.
│   │   │   │   ├── scout-runner.ts               Background process that carries out one scout: waits its turn, runs the agent and saves its report.
│   │   │   │   ├── scouts.ts                     Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map.
│   │   │   │   ├── session-figures.ts            Counts what an agent's session used and did: tokens, turns, tool calls, failures and time spent waiting on others.
│   │   │   │   ├── thread-transcript.ts          Presents an agent engine thread as if it were a Pi session, so all readers handle both the same way.
│   │   │   │   ├── tool-server-runner.ts         Background process, one per machine, that serves the factory's tools to agent threads and to supervisor threads.
│   │   │   │   ├── tool-server.ts                Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.
│   │   │   │   └── wave-flow.ts                  Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time.
│   │   │   ├── answer-samples.ts                 Generated sample answers of the factory's published read actions, type-checked against the answer contract.
│   │   │   ├── answer-shapes.json                Committed snapshot of the JSON shape of each answer the factory publishes to clients, to notice breaking changes.
│   │   │   ├── answers.ts                        Defines the data types of the factory's published answers: waves, plans, brainstorms, insights, workspaces, map views.
│   │   │   ├── base/                             Shared helpers of the whole factory: commands, git, locks, background processes, settings and the memory store.
│   │   │   │   ├── card.ts                       Defines the card: the one data shape in which every factory event is shown to people and clients.
│   │   │   │   ├── config.ts                     Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.
│   │   │   │   ├── decision-ask.ts               Defines how an agent asks its supervisor for a decision: the fields, their validation and the plain-text form.
│   │   │   │   ├── dependency-checkouts.ts       Gives a wave's worktrees read-only checkouts of the other repositories its plan depends on.
│   │   │   │   ├── draft.ts                      Drafts a first factory.yaml for a repository from the shipped template.
│   │   │   │   ├── engine.ts                     Connects a factory process to the machine's Pi engine, the service that runs agent threads.
│   │   │   │   ├── factory.template.yaml         Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings.
│   │   │   │   ├── git.ts                        The factory's git layer: reads branches, diffs and task state, snapshots work and removes worktrees.
│   │   │   │   ├── job.ts                        The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end.
│   │   │   │   ├── lock.ts                       Pid locks of the factory's background runners and the one way such a runner is started.
│   │   │   │   ├── models.ts                     Keeps the user's list of models the factory may use, and the /factory models command that edits it.
│   │   │   │   ├── run-facts.ts                  Records and reads the measurements of factory runs: launches, prompts, prices, gate runs, waits and merges.
│   │   │   │   ├── run.ts                        Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment.
│   │   │   │   ├── session-move.ts               Lets a Pi agent session resume in another work folder without losing its prompt cache.
│   │   │   │   ├── settings.ts                   Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents.
│   │   │   │   ├── spawn.ts                      Starts and stops the factory's background processes so that they survive their caller.
│   │   │   │   ├── store-test-kit.ts             Test helper that fills and reads memory stores directly on disk.
│   │   │   │   ├── store.ts                      The factory's access to memory stores, where plans, briefs and their facts are kept.
│   │   │   │   └── util.ts                       Small helpers shared by the whole factory: its error type, id lookup, text formatting and usage sums.
│   │   │   ├── cli.ts                            The `factory` command: runs any factory action from the shell and answers as text or JSON.
│   │   │   ├── core.ts                           The factory's public programming interface: the one module clients import to run factory actions.
│   │   │   ├── notify/                           ?
│   │   │   │   ├── decisions.ts                  Keeps the log of a supervisor's decisions and finds which open notice each one answers.
│   │   │   │   ├── notice-look.ts                Answers a Pi session's regular check for news: what to tell it, retry, draw and watch.
│   │   │   │   ├── notified.ts                   Remembers which notices were sent, so each event is told once even with several sessions or restarts.
│   │   │   │   └── notify.ts                     Decides which events of tasks and waves a supervising session is told about, and how each notice reads.
│   │   │   ├── pi/                               ?
│   │   │   │   ├── agent-tools.ts                The table of factory tools that agents call, implemented once for both Pi sessions and engine threads
│   │   │   │   ├── agent-values.ts               Reads what the current factory agent is assigned to: its role, task, wave, plan and system prompt
│   │   │   │   ├── brainstorm-session.ts         Gives a supervisor session its brainstorm tool and tells it what changed in its brainstorm records
│   │   │   │   ├── cards-tui.ts                  Draws factory notices and factory tool results as readable cards in the Pi terminal
│   │   │   │   ├── defaults-command.ts           The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from
│   │   │   │   ├── factory-agent.ts              The first Pi extension of every factory agent: turns one Pi process into whichever role is assigned to it
│   │   │   │   ├── feedback-tool.ts              The tool with which factory agents report problems that cost them time or context
│   │   │   │   ├── git-tool.ts                   A read-only git tool for agents that explore code, and the rule deciding which git commands only read
│   │   │   │   ├── index.ts                      The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks
│   │   │   │   ├── map-tools.ts                  The tools with which agents read and write the repository's map of directory overviews and file notes
│   │   │   │   ├── notifier.ts                   Watches the factory's records and delivers news of tasks, waves and scouts to the session that started them
│   │   │   │   ├── read-only-bash.ts             Keeps the shell of agents that must not change files read-only, by refusing commands that write
│   │   │   │   ├── reviewer-tool.ts              Gives the reviewer, orchestrator and architect agents their tools and records what each ends its turn with
│   │   │   │   ├── scout-map-write.ts            The Pi extension that gives a scout, the read-only exploring agent, its map and git tools and a guarded shell
│   │   │   │   ├── scout-tool.ts                 The tool that sends a scout to answer a question about the code, and tracks the report owed to the caller
│   │   │   │   ├── supervisor-session.ts         What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm
│   │   │   │   ├── task-detail-tui.ts            The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail
│   │   │   │   ├── task-session.ts               Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge
│   │   │   │   ├── thread-supervisors.ts         Delivers factory notices to supervisors that run as engine threads, by waking each thread with one line
│   │   │   │   ├── tool.ts                       The factory tool in Pi, and the way every Pi module runs factory actions: in a fresh CLI process
│   │   │   │   └── workspace-session.ts          Keeps the worktree of a Pi session working in a factory workspace up to date with the branch it lands on
│   │   │   ├── plan/                             Everything about one plan: its brainstorm, approval, architect, branch syncing and landing on the target branch.
│   │   │   │   ├── architect-runner.ts           Background process that runs one architect turn for a plan, then lets the plan's waiting waves start.
│   │   │   │   ├── architect.ts                  Runs a plan's architect, the read-only agent that writes the contracts between its specifications, and logs its turns.
│   │   │   │   ├── brainstorm-graph.ts           Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item.
│   │   │   │   ├── brainstorm.ts                 Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications, points and agent feedback.
│   │   │   │   ├── feedback.ts                   Keeps what agents report as having cost them time or context, filed under the plan they worked for.
│   │   │   │   ├── owner-notes.ts                Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide.
│   │   │   │   ├── plan-approval.ts              Turns an approved plan into work: creates its stores, starts a wave per specification and passes on changed goals.
│   │   │   │   ├── plan-landing.ts               Lands a finished plan: merges its branch into the target once its checks pass, or starts a wave to fix what stops it.
│   │   │   │   ├── plan-points.ts                Keeps a plan's list of open review remarks and hands the minor ones to tasks that fix them.
│   │   │   │   ├── plan-stage.ts                 What happens to a plan when one of its waves ends: start what became possible, or land the finished plan.
│   │   │   │   ├── plan-state.ts                 Records what happened to a plan (declared, landed, failed to land) and answers its current state.
│   │   │   │   ├── plan-store.ts                 Creates and reads a plan's store, branch and specifications, and merges the target branch into the plan's branch.
│   │   │   │   ├── plan-views.ts                 Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost.
│   │   │   │   ├── sync-facts.ts                 Decides whether a new target commit is safe to merge into running work, which files matter to it, and what to tell it.
│   │   │   │   └── target-sync.ts                Keeps plan and wave branches up to date with the branch they came from, and tells a wave when that affects its tasks.
│   │   │   ├── pool/                             ?
│   │   │   │   ├── app-claims.ts                 Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool.
│   │   │   │   ├── pi-slot-host-runner.ts        Background process that keeps one Pi agent program warm in a work folder and runs one agent assignment at a time in it.
│   │   │   │   ├── pi-slot-host.ts               Launches an agent in a work folder's warm Pi process and records the launch, its waits and provider troubles.
│   │   │   │   ├── pi-slots-folder.ts            Creates, resets and removes the reusable git worktrees agents work in, with their installed dependencies.
│   │   │   │   ├── pi-slots.ts                   Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.
│   │   │   │   ├── pool.ts                       The shared queue with numbered slots by which separate factory processes take turns on limited resources.
│   │   │   │   └── test-slots.ts                 Limits how many test and gate runs execute at once on the machine, across every repository the factory serves.
│   │   │   ├── release.ts                        Promotes, rolls back and reports releases: which built version of the factory this machine actually runs.
│   │   │   ├── scenarios/                        ?
│   │   │   │   └── scenario-kit.ts               Test kit that runs the whole factory end to end in a temporary folder, with only the language model faked.
│   │   │   ├── stats/                            ?
│   │   │   │   ├── cold-resumes.ts               Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost.
│   │   │   │   ├── insights-errors.ts            Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents.
│   │   │   │   ├── insights-roles.ts             Computes the factory's statistics per agent role: context cost, tool input, coordination overhead and waiting.
│   │   │   │   ├── insights-runtime.ts           Splits each wave's elapsed time into what it was spent on: agents, queues, checks, reviews, answers and landing.
│   │   │   │   ├── insights-specs.ts             Compares what each specification asked for with what building it took: waves, tasks, rounds, cost and duration.
│   │   │   │   ├── insights.ts                   Builds the factory's statistics answer: cost, time, tokens and outliers per role, task and plan.
│   │   │   │   ├── plan-report.ts                Builds a plan's report: cost, time, reviews, failures and a closing summary per wave and task.
│   │   │   │   └── tool-failures.ts              Records every failed tool call of the factory's agents and the supervisor, and reads those logs back.
│   │   │   ├── task/                             ?
│   │   │   │   ├── commit-writer.ts              Runs a read-only agent that writes the commit message for a change no factory coder made, from its diff.
│   │   │   │   ├── commitmsg.ts                  Defines the rules for commit messages the factory lands with: format, limits, prompts, parsing and fallback.
│   │   │   │   ├── core-test-kit.ts              Shared test kit for the factory's process tests: temporary git repos, a scripted fake Pi agent and helpers.
│   │   │   │   ├── gates.ts                      Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail.
│   │   │   │   ├── land-hook.ts                  Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands.
│   │   │   │   ├── launch.ts                     Starts factory tasks in the background, sends messages to their agents, and stops or deletes them.
│   │   │   │   ├── map-gaps.ts                   Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes.
│   │   │   │   ├── merge.ts                      Merges finished work into its target branch: commit, bring the target in, run merge gates, move the branch safely.
│   │   │   │   ├── move-target.sh                Shell step that moves a target branch to a finished commit without losing uncommitted work in its checkout.
│   │   │   │   ├── ops.ts                        Operations of one task: start, retry, cancel, route messages, end rounds, merge; shared by both coder hosts.
│   │   │   │   ├── output-limits.ts              Decides when a task's agent has written too much output and must report or stop its round.
│   │   │   │   ├── pipeline.ts                   Decides what follows a coder's turn: gates, change checks, feedback round, review or merge.
│   │   │   │   ├── review-browser.ts             Runs the reviewer's browser commands, confined to the preview of the change under review.
│   │   │   │   ├── reviewer.ts                   Runs the reviewer agent on a diff and turns its answer into a checked verdict.
│   │   │   │   ├── runner.ts                     Background process that runs a task's agent for one message in a leased worktree until the task rests.
│   │   │   │   ├── session-inbox.ts              Reads a task's session log from outside and keeps the file queue of messages waiting for its agent.
│   │   │   │   ├── state.ts                      Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback.
│   │   │   │   ├── target-moved.ts               Starts the background sync of open worktrees after the branch they land on moved or turned green.
│   │   │   │   ├── task-shape.ts                 Defines, validates and renders what a task asks for: one text, or change, contracts and tests.
│   │   │   │   ├── task-steps.ts                 Task steps that need no wave: its diff, a command to a resting task, and the work a removal would drop.
│   │   │   │   ├── task-views.ts                 Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now.
│   │   │   │   ├── tasks.ts                      Stores the factory's list of tasks, one JSON record per task, and each task's lock.
│   │   │   │   ├── thread-task.ts                Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.
│   │   │   │   ├── tool-outbox.ts                Hands a thread coder's notes and questions to the task runner through a file, and checks both.
│   │   │   │   └── worktree-sync.ts              Merges a moved target branch into a running coder's worktree and blocks its writes outside that worktree.
│   │   │   ├── test-preload.ts                   Test setup loaded before every test file, keeping tests away from the machine's real factory, memory and systemd.
│   │   │   ├── views/                            ?
│   │   │   │   ├── agent-view.ts                 Cleans paths and long ids out of text shown to agents and words factory errors with a way out.
│   │   │   │   ├── brainstorm-answer.ts          Builds the brainstorm answer: its records plus a graph linking them to the plans, waves, tasks and agents they led to.
│   │   │   │   ├── cards.ts                      Builds the card of every factory event and the text, one-liner and short notice an agent reads from it.
│   │   │   │   ├── plan-answer.ts                Builds the answer to "show me this plan": its stage, waves, tasks and what each specification cost.
│   │   │   │   ├── plan-card.ts                  Builds the short card that tells the supervisor a plan has landed on its target branch.
│   │   │   │   ├── session-widget.ts             Lays out the factory panel above the Pi editor: tree of work, agents table, clicks, sorting and scrolling.
│   │   │   │   ├── task-detail.ts                Writes the readable markdown page of one task, or of a wave's orchestrator or reviewer, or a plan's architect.
│   │   │   │   ├── tree-input.ts                 Gathers from the factory's state everything the work tree and agents table show, and what notifications judge.
│   │   │   │   ├── view-fixtures.ts              Test fixtures of the factory's views, the published sample answers and the check data for their shape.
│   │   │   │   ├── view-rows.ts                  Turns the factory's state into the tree of work (now, plans, history) and the agents table every surface shows.
│   │   │   │   └── wave-answers.ts               Builds the answers to "list the waves" and "show this wave", with plans, agents, tree and brainstorm joined in.
│   │   │   ├── wave/                             The wave runner process: drives one wave through orchestrating, building, review and merge, with its orchestrator turns.
│   │   │   │   ├── contracts.ts                  Reads and changes the contracts a wave's tasks work by, and tells the affected coders and orchestrators of each change.
│   │   │   │   ├── gates-prove.ts                Runs a branch tip's merge checks in the background to prove the branch is green before waves build or land on it.
│   │   │   │   ├── orchestrator-session.ts       Reads back a wave orchestrator's session: its turns, tool calls, usage, current work and answers to coders' questions.
│   │   │   │   ├── orchestrator.ts               Runs the turns of a wave's orchestrator, the agent that turns the wave's goal into tasks and steers its coders.
│   │   │   │   ├── release-promotion.ts          Shows how far the running factory release lags behind master and promotes master to the new release in the background.
│   │   │   │   ├── review-each.ts                Runs a wave's code reviews, per task and of the whole wave at the end, and hands each verdict to its task.
│   │   │   │   ├── review-preview.ts             Starts a running preview of the app around a wave's final review so the reviewer can check the UI in a browser.
│   │   │   │   ├── role-figures.ts               Computes per agent role how a wave went: lines changed, tasks cut, review findings and tokens per report.
│   │   │   │   ├── scout-caller.ts               Finds out on whose behalf a scout (a read-only exploring agent) is started: a wave, a plan, a task or a plain session.
│   │   │   │   ├── wave-build.ts                 Drives a running wave while its tasks are written and built: starts tasks, runs reviews and orchestrator turns
│   │   │   │   ├── wave-cancel.ts                Cancels a wave and cleans up after it: its scouts, its tasks, and a branch left in a half-finished state
│   │   │   │   ├── wave-declare.ts               Creates a new wave of coding tasks with its branch, and adds or replaces tasks in an existing one
│   │   │   │   ├── wave-fixes.ts                 Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings
│   │   │   │   ├── wave-kept.ts                  Saves a finished wave's agent runs, task facts and result table in its log, so later views need not recompute them
│   │   │   │   ├── wave-message.ts               Delivers a supervisor's message to a wave's orchestrator, answering its open question if it has one
│   │   │   │   ├── wave-process.ts               Shared state and tools of the wave runner process: stop signal, stage changes, review worktree, background jobs
│   │   │   │   ├── wave-proof-gate.ts            Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks
│   │   │   │   ├── wave-queue.ts                 Runs the queue of waves that wait for other waves: when each may start, on which commit, and why one never can
│   │   │   │   ├── wave-record.ts                Defines a wave's event log and how its current state is computed from it, with the rules of each stage
│   │   │   │   ├── wave-remove.ts                Deletes a wave's record and tasks, and its branch only when no unmerged work can be lost
│   │   │   │   ├── wave-retry.ts                 Restarts a blocked or interrupted wave at the right stage, by request or once its target branch passes checks again
│   │   │   │   ├── wave-review.ts                Takes a built wave through its final checks and review and lands it on the target branch as one commit
│   │   │   │   ├── wave-runner.ts                The background process that drives one wave, stage by stage, until nothing is left to do or someone must decide.
│   │   │   │   ├── wave-store.ts                 Stores waves on disk: each wave's event log and state, the index of recent waves, and the poke that wakes its runner.
│   │   │   │   ├── wave-table.ts                 Computes a wave's statistics table: tokens, time and cost of every agent, sums per role, and how the work flowed.
│   │   │   │   ├── wave-task-start.ts            Launches the tasks of a wave that are ready to start, on the right base commit, and records each start.
│   │   │   │   ├── wave-task-steps.ts            Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove.
│   │   │   │   ├── wave-tasks.ts                 Decides which tasks of a wave may start, are stuck or are finished, and validates task specs added to a wave.
│   │   │   │   ├── wave-test-kit.ts              Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions, and a fake Pi.
│   │   │   │   ├── wave-update.ts                Changes a wave or one of its tasks after it was declared, and passes notes between the coders of a wave.
│   │   │   │   ├── wave-views.ts                 Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention.
│   │   │   │   └── wave-wait.ts                  Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention.
│   │   │   └── workspace/                        Long-lived worktrees that agents outside the factory work in: opening, syncing, reviewing, landing, releasing.
│   │   │       ├── sync-dependents.ts            Brings every plan, wave and workspace that lands on a branch up to that branch after it moved.
│   │   │       ├── target-moved-runner.ts        Background process started when a target branch moved; syncs everything that lands on that branch.
│   │   │       ├── workspace-full-run.ts         Runs the repository's full checks after a workspace landed and starts a repair task when they fail.
│   │   │       ├── workspace-land-runner.ts      Background process that lands one workspace on its target branch and then follows the full checks to their end.
│   │   │       ├── workspace-land.ts             Lands a workspace's work on its target branch: checks, commit message, merge, push and release.
│   │   │       ├── workspace-review-runner.ts    Background process that lets the factory's reviewer agent judge one workspace's changes and records the verdict.
│   │   │       ├── workspace-review.ts           Starts and resumes the review of a workspace's changes by the factory's reviewer agent.
│   │   │       ├── workspace-sync.ts             Merges new commits of the target branch into a workspace's worktree without disturbing a running agent.
│   │   │       ├── workspace-turns.ts            Tracks which agent sessions are working in a workspace right now, so that a sync never interferes with them.
│   │   │       └── workspaces.ts                 Stores, opens, renames and releases workspaces: long-lived worktrees for agents outside the factory.
│   │   └── tsconfig.json                         TypeScript settings for type-checking the agent factory's source and scripts.
│   ├── completion-bridge/                        ?
│   │   ├── README.md                             Guide to the completion-bridge package: its entries, routing, how the two adapters differ and how to add one.
│   │   ├── package.json                          Package manifest of completion-bridge: its four public entries, dependencies and check scripts.
│   │   ├── src/                                  ?
│   │   │   ├── conformance/                      ?
│   │   │   │   ├── index.ts                      Shared test suite that every chat-completion adapter must pass, run against a scripted fake provider.
│   │   │   │   └── subject.ts                    Defines the fake-provider setup an adapter must supply to run the shared adapter test suite.
│   │   │   ├── contract.ts                       Defines what every chat-completion adapter must offer: request and answer shapes, operations and the error type.
│   │   │   ├── index.ts                          Main entry of completion-bridge: the engine-neutral contract and the router between the adapters.
│   │   │   ├── omp/                              ?
│   │   │   │   ├── chunks.ts                     Turns the OMP gateway's streamed answer into plain chunk values.
│   │   │   │   ├── index.ts                      Adapter that runs Anthropic chat completions through the OMP command-line tool's local gateway.
│   │   │   │   └── services.ts                   Finds the installed OMP tool and starts and stops its two local services: credential broker and gateway.
│   │   │   ├── pi/                               ?
│   │   │   │   ├── completions.ts                Runs one chat completion, streamed or whole, through Pi's model library.
│   │   │   │   ├── index.ts                      Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins.
│   │   │   │   ├── models.ts                     Lists and looks up the models the app may use through Pi, limited to the allowed providers.
│   │   │   │   ├── pi-usage-meters.d.ts          Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters.
│   │   │   │   ├── request.ts                    Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects.
│   │   │   │   ├── response.ts                   Translates the answers of Pi's model library into OpenAI-style completions and stream chunks.
│   │   │   │   ├── runtime.ts                    Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk.
│   │   │   │   └── usage.ts                      Reads how much of the Anthropic and Mistral subscription quotas is used, cached for 60 seconds.
│   │   │   └── route.ts                          Decides which engine runs each chat completion: Anthropic models on OMP when present, all others on Pi.
│   │   └── tsconfig.json                         TypeScript settings for type-checking the completion-bridge package and its tests.
│   ├── harness-bridge/                           ?
│   │   ├── .gitignore                            Keeps the installed dependencies of the harness-bridge package out of git.
│   │   ├── AGENTS.md                             Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine.
│   │   ├── README.md                             Manual of harness-bridge: how apps run agents through it, configure roles and places, and serve tools to agents.
│   │   ├── docs/                                 ?
│   │   │   └── pi-engine-audit.md                Audit of the Pi engine against Pi 1.11.0: why it runs Pi as child processes and which Pi behaviour it relies on.
│   │   ├── package.json                          Package manifest of harness-bridge: its four public entries, check scripts and dependencies.
│   │   ├── src/                                  ?
│   │   │   ├── conformance/                      ?
│   │   │   │   ├── btw.ts                        Conformance suite: `handoff` gives a value of its schema, and `btw` answers with text or a typed value and its usage,…
│   │   │   │   ├── capabilities.ts               Conformance tests that operations a harness does not support are refused as unsupported, naming the capability.
│   │   │   │   ├── checkpoints.ts                Conformance tests for checkpoints: listing them, rewinding a session to one, and forking a session.
│   │   │   │   ├── commands.ts                   Conformance tests for listing and running a harness's own slash commands in a session.
│   │   │   │   ├── contextBreakdown.ts           Conformance tests for how a session's used context tokens are split into prompt, tools, skills and conversation.
│   │   │   │   ├── contextEdits.ts               Conformance tests for transcript entries recording that a harness folded or pruned its context.
│   │   │   │   ├── contextUsage.ts               Conformance tests for how many context tokens a session uses, read on demand and announced live.
│   │   │   │   ├── definitions.ts                Conformance tests that a session's harness starts with exactly the agent definition it was created from.
│   │   │   │   ├── dialogs.ts                    Conformance tests for questions a harness extension asks the user: asking, answering, cancelling, replaying.
│   │   │   │   ├── events.ts                     Conformance tests for the live event stream: order, resuming from a cursor, and ending cleanly.
│   │   │   │   ├── harnesses.ts                  Conformance tests for the engine's list of available harnesses, their models and capabilities.
│   │   │   │   ├── index.ts                      The conformance test kit: registers every test suite an engine adapter must pass to count as compatible.
│   │   │   │   ├── injectedContext.ts            Conformance tests for adding context to a session's agent that is not a user message.
│   │   │   │   ├── modelSwitch.ts                Conformance tests for changing a session's model and thinking level, also while a turn runs.
│   │   │   │   ├── notices.ts                    Conformance tests that a warning, error or info notice from a harness shows as a notice in the transcript.
│   │   │   │   ├── pendingMessages.ts            Conformance tests for messages waiting to be read: queued follow-ups and steers sent into a running turn.
│   │   │   │   ├── removeTurn.ts                 Conformance tests for removing a turn, and every later one, from a session.
│   │   │   │   ├── runHooks.ts                   Conformance tests for callbacks on a run: at its end, on token usage and before each tool call.
│   │   │   │   ├── sessionDeletion.ts            Conformance tests for deleting a session while a turn runs, and what must survive the deletion.
│   │   │   │   ├── sessionListing.ts             Conformance tests for finding sessions: listing, paging, filtering, archiving, pinning and searching.
│   │   │   │   ├── setAgent.ts                   Conformance tests for replacing the agent definition of an existing session.
│   │   │   │   ├── statusItems.ts                Conformance tests for the status lines a harness sets, changes and clears in a session.
│   │   │   │   ├── structuredOutput.ts           Conformance tests for turns that must answer with JSON matching a given schema.
│   │   │   │   ├── subject.ts                    Defines what an engine adapter must supply to be conformance-tested, plus helpers all the suites share.
│   │   │   │   ├── toolServer.ts                 Conformance tests that tools served by harness-bridge work end to end from inside an agent session.
│   │   │   │   ├── transcript.ts                 Conformance tests for reading a session's stored conversation: order, tool results, ids and paging.
│   │   │   │   ├── turnControl.ts                Conformance tests for controlling a running turn: interrupting, steering into it and queueing behind it.
│   │   │   │   ├── turns.ts                      Conformance tests for the basic case: one message runs to completion and reports its token usage.
│   │   │   │   └── usage.ts                      Conformance tests for a harness's subscription meters, the readings of how much of a plan is used.
│   │   │   ├── contextBreakdown.ts               Works out what fills an agent's context window: prompt, context files, tools, skills and conversation, in tokens.
│   │   │   ├── contract.ts                       Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions.
│   │   │   ├── index.ts                          Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine.
│   │   │   ├── pi/                               ?
│   │   │   │   ├── agentDir.ts                   Builds a private Pi config directory per session, so Pi loads only what the session's agent definition allows.
│   │   │   │   ├── catalogue.ts                  Index of all Pi sessions on disk: finds each session's file and reads its title, model, times and last turn state.
│   │   │   │   ├── client.ts                     Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events.
│   │   │   │   ├── contextEdits.ts               Turns Pi's records of folded or pruned context into transcript items that show what was summarized away.
│   │   │   │   ├── definition.ts                 Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs.
│   │   │   │   ├── engine.ts                     The Pi implementation of the common agent engine interface, forwarding every operation to the background Pi service.
│   │   │   │   ├── files.ts                      File helpers of the Pi engine: atomic writes, reads that tolerate missing files, and detecting changed or grown files.
│   │   │   │   ├── ids.ts                        The only place that encodes and decodes the Pi engine's ids for turns, checkpoints, transcript items and images.
│   │   │   │   ├── index.ts                      Public entry of the Pi engine: checks the given directories and connects a program to the Pi service.
│   │   │   │   ├── launch.ts                     Works out the command line, environment and folder for starting a session's Pi process with only its allowed resources.
│   │   │   │   ├── marks.ts                      Stores which Pi sessions are archived or pinned, in one file of the service's state dir.
│   │   │   │   ├── piExtension.ts                Pi extension the service loads into its Pi processes to mark turns, inject context and rewind conversations.
│   │   │   │   ├── piProcess.ts                  Runs one Pi process and talks to it: sends JSON commands, matches responses, passes on events, shuts it down.
│   │   │   │   ├── runHooks.ts                   Runs a program's callbacks on a Pi session: when a run ends, as usage grows, and before each tool call.
│   │   │   │   ├── service/                      ?
│   │   │   │   │   ├── btw.ts                    Operation group of `btw` and `handoff` (which `engine.ts` asks through `btw`): one question to the session's model with…
│   │   │   │   │   ├── checkpoints.ts            Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn.
│   │   │   │   │   ├── commands.ts               Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name.
│   │   │   │   │   ├── contextEdits.ts           Declares that Pi sessions report folded and pruned context as transcript items.
│   │   │   │   │   ├── contextUsage.ts           Answers how full a session's context window is and what fills it, and announces changes.
│   │   │   │   │   ├── dialogs.ts                Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers.
│   │   │   │   │   ├── eventLog.ts               Stores every engine event on disk and replays them to clients from where they left off.
│   │   │   │   │   ├── fork.ts                   Creates a new session that continues a copy of an existing one, whole or up to a checkpoint.
│   │   │   │   │   ├── images.ts                 Returns an image of a session's conversation by its id, and declares image support for messages.
│   │   │   │   │   ├── injectedContext.ts        Puts information from outside, such as a finished background process, into a running or idle session.
│   │   │   │   │   ├── lifecycle.ts              Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service.
│   │   │   │   │   ├── liveSession.ts            Runs one session's Pi process: feeds it turns and turns its event stream into transcript events.
│   │   │   │   │   ├── main.ts                   Starts the background service that runs Pi sessions, as a process of its own.
│   │   │   │   │   ├── marks.ts                  Archives and pins sessions, or takes the mark off again.
│   │   │   │   │   ├── modelSwitch.ts            Changes a session's model and thinking level, also while a turn runs.
│   │   │   │   │   ├── models.ts                 Knows which models Pi offers, with their context windows and thinking levels.
│   │   │   │   │   ├── moveSession.ts            Moves an idle session to another working folder.
│   │   │   │   │   ├── outsideWriters.ts         Decides whether a Pi started outside the service, such as one in a terminal, has a session open.
│   │   │   │   │   ├── paths.ts                  Names where the Pi service keeps its state, log and socket.
│   │   │   │   │   ├── protocol.ts               Defines the messages the Pi service and its clients exchange over their socket.
│   │   │   │   │   ├── runUsage.ts               Reports the tokens and cost of a running turn while it runs.
│   │   │   │   │   ├── search.ts                 Finds the sessions whose conversation contains a text, newest first.
│   │   │   │   │   ├── server.ts                 Serves the Pi service's clients over a local socket and gives session code its shared basics.
│   │   │   │   │   ├── sessionDeletion.ts        Deletes a session with everything the service keeps for it.
│   │   │   │   │   ├── sessionFiles.ts           Caches parsed session files so that long conversations are not read from disk again each time.
│   │   │   │   │   ├── sessionMethods.ts         Assembles the Pi service's session features and registers the methods clients can call.
│   │   │   │   │   ├── sessions.ts               Holds the state of all Pi sessions: creates and lists them, runs their turns and owns their Pi processes.
│   │   │   │   │   ├── setAgent.ts               Replaces a session's agent setup, such as its prompt and tools, from the next turn on.
│   │   │   │   │   ├── structuredOutput.ts       Declares that Pi sessions can answer a message in a requested output schema.
│   │   │   │   │   ├── toolHooks.ts              Holds an agent's tool calls until a client allows or denies them.
│   │   │   │   │   ├── turnControl.ts            Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.
│   │   │   │   │   ├── usageMeters.ts            Answers the question for subscription usage meters: plain Pi has none.
│   │   │   │   │   └── writerLock.ts             Lets only one writer at a time change a session file and refuses sessions open in another Pi.
│   │   │   │   ├── sessionFile.ts                Parses a Pi session file into its header and entries and picks out the conversation branch that is active.
│   │   │   │   ├── structuredOutput.ts           Lets a program get JSON of a given schema from a Pi turn: writes the request into the prompt and checks the answer.
│   │   │   │   ├── toolHookExtension.ts          Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook.
│   │   │   │   └── transcriptItems.ts            Turns a Pi conversation into turns and transcript items, the same way for stored files and for live streaming.
│   │   │   ├── places/                           ?
│   │   │   │   ├── layer.ts                      Defines the common in-memory shape every source of agent settings is read into before the sources are merged.
│   │   │   │   ├── layerFile.ts                  Reads and validates place files and role files, including the base roles a role file includes.
│   │   │   │   ├── merge.ts                      Merges the layered agent settings into one agent definition and records which layer set each value.
│   │   │   │   ├── piAgentDir.ts                 Finds the user's Pi agent folder, where Pi keeps its settings, extensions and prompts.
│   │   │   │   ├── projectFile.ts                Finds the project's agent settings file for a folder and reads it as committed on the default branch.
│   │   │   │   ├── resolvePlace.ts               Works out the full agent setup for a folder from the global, role, project and per-thread settings.
│   │   │   │   └── types.ts                      Public types of layered agent settings: a thread's deviations, the resolved result, its origins and errors.
│   │   │   ├── roles/                            ?
│   │   │   │   ├── loadRole.ts                   Loads an agent role file, with the base roles it includes, into one ready-to-run role.
│   │   │   │   ├── role.ts                       Types and errors of agent roles: a loaded role, the input for running it and the run's result.
│   │   │   │   └── runRole.ts                    Starts an agent session from a role, sends its task and returns the role's structured result.
│   │   │   ├── skills/                           Looks up the user's personal skills on disk, so a person can list them and call one by name.
│   │   │   │   └── skills.ts                     Lists the user's personal skills on disk and reads one by name.
│   │   │   ├── tools/                            ?
│   │   │   │   ├── index.ts                      Package entry of the tool server kit, which serves a consumer's own tools to agent threads.
│   │   │   │   ├── mcp.ts                        Answers the MCP requests with which agent threads list and call the consumer's tools.
│   │   │   │   ├── sessionEvents.ts              Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine.
│   │   │   │   ├── tokenStore.ts                 Keeps the access tokens of the tool server and says which session, role and tools each one stands for.
│   │   │   │   ├── toolServer.ts                 Runs the local HTTP server through which every agent thread reaches the consumer's own tools.
│   │   │   │   └── types.ts                      Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access.
│   │   │   └── values.ts                         Small shared helpers of harness-bridge: checking plain objects, lenient JSON parsing and paging through lists.
│   │   └── tsconfig.json                         TypeScript settings for type-checking harness-bridge's source and tests.
│   └── memory-store/                             ?
│       ├── .gitignore                            Keeps run output and installed dependencies of the memory-store package out of git.
│       ├── README.md                             Guide to memory-store, the file-based memory for agents: terms, command line, library and user memory.
│       ├── apps/                                 ?
│       │   └── repo-map-explorer/                ?
│       │       ├── .gitignore                    Keeps the explorer desktop app's build output and generated files out of git.
│       │       ├── Cargo.toml                    Rust package manifest of the repo-map explorer, the Linux desktop app around the explorer page.
│       │       ├── build.rs                      Build step of the explorer desktop app: embeds its configuration and declares the commands pages may call.
│       │       ├── capabilities/                 ?
│       │       │   └── default.json              Lists which app commands the explorer desktop app's own page may call.
│       │       ├── mise.toml                     Toolchain versions and the build-and-install command of the explorer desktop app.
│       │       ├── page/                         ?
│       │       │   ├── address.ts                Turns a server address as the user pasted it into the exact page address the explorer app opens.
│       │       │   ├── index.html                The explorer desktop app's own page, where the user enters the address of the repo-map server.
│       │       │   ├── main.ts                   Script of the explorer app's start page: asks for the server address, stores it and opens the explorer.
│       │       │   ├── shell.ts                  Script the explorer app runs in every page it shows, giving the window its zoom keys and Ctrl+wheel zoom.
│       │       │   └── zoom.ts                   Decides which page zoom a key press or Ctrl+wheel step asks for in the explorer desktop app.
│       │       ├── src/                          ?
│       │       │   └── main.rs                   The explorer desktop app itself: opens its one window, guards which pages it shows and keeps its settings.
│       │       └── tauri.conf.json               Tauri configuration of the explorer desktop app: identity, page bundle, content security and packaging.
│       ├── package.json                          Package manifest of memory-store: its two commands, three library entries, scripts and dependencies.
│       ├── ts/                                   ?
│       │   ├── changelog/                        ?
│       │   │   └── index.ts                      Library entry of the changelog plugin, published as `memory-store/changelog`: what each landing of a repository…
│       │   ├── cli/                              ?
│       │   │   └── main.ts                       The `memory-store` command, with which agents create, list, read and change their file-based memory.
│       │   ├── index.ts                          Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks.
│       │   ├── lock.ts                           File locks that let only one process at a time write to a memory store or log.
│       │   ├── log/                              ?
│       │   │   ├── index.ts                      Entry of the append-only log part of memory-store.
│       │   │   └── records.ts                    Append-only logs of typed records: every change is kept as a line and the current state is replayed from it.
│       │   ├── plugin-kit.ts                     The only door through which the repository map and user memory may use the memory-store core.
│       │   ├── render/                           ?
│       │   │   ├── sync.ts                       Makes a folder hold exactly a given set of generated pages, writing changed ones and removing leftovers.
│       │   │   └── tree.ts                       Renders a tree of paths as nested bullets with a one-line description each.
│       │   ├── repo_map/                         ?
│       │   │   ├── DECISIONS.md                  Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons.
│       │   │   ├── README.md                     Reference manual of the repository map: storage, note and overview rules, library, commands, viewer and setup.
│       │   │   ├── affected-tests.ts             Decides which test files a set of changed files can affect, or answers that all tests must run and why.
│       │   │   ├── analysis/                     ?
│       │   │   │   ├── cache.ts                  On-disk cache of what parsing a source file yielded, so unchanged files are never parsed twice.
│       │   │   │   ├── extract.ts                Parses one source file and lifts out its definitions, imports and how often each imported name is used.
│       │   │   │   ├── grammars.ts               Loads the tree-sitter parser and its language grammars, and hands out syntax trees and compiled queries.
│       │   │   │   ├── index.ts                  Front door of source analysis: turns file contents into each file's imports, definitions and parse outcome.
│       │   │   │   ├── languages/                ?
│       │   │   │   │   ├── comments.ts           Turns the doc comments directly above a definition into plain documentation text.
│       │   │   │   │   ├── index.ts              Lists the programming languages repo-map can analyse and picks the right one for a file by its extension.
│       │   │   │   │   ├── python.ts             Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup.
│       │   │   │   │   ├── rust.ts               Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup.
│       │   │   │   │   ├── typescript.ts         Teaches source analysis to read TypeScript and JavaScript, with JSX: exports, imports, doc comments, path aliases.
│       │   │   │   │   └── unit.ts               The contract a programming language must fulfil so that source analysis can read its files.
│       │   │   │   ├── pool.ts                   Spreads the parsing of many files over worker threads, falling back to the calling thread.
│       │   │   │   ├── resolve.ts                Maps the imports found in a file to files of the repository and builds the file's final analysis.
│       │   │   │   ├── types.ts                  Defines the data shapes in which source analysis reports a file's imports, definitions and uses.
│       │   │   │   └── worker.ts                 The program each parsing worker thread runs: it parses the files the pool sends and returns the results.
│       │   │   ├── cli.ts                        Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer.
│       │   │   ├── cli/                          ?
│       │   │   │   ├── affected-tests.ts         The `repo-map affected-tests` command: prints which test files a set of changed files can affect.
│       │   │   │   ├── guidance.ts               The `repo-map guidance` command: prints the instructions someone writing map notes for a repository receives.
│       │   │   │   ├── populate.ts               The `repo-map populate` command: has agents write the map's file notes and directory overviews.
│       │   │   │   ├── render.ts                 The `repo-map render` command: writes a repository's map as markdown files.
│       │   │   │   ├── repository.ts             Decides which repository a repo-map command means when given a name or a path.
│       │   │   │   └── visualize.ts              The default `repo-map` command: serves the map viewer in the browser or exports it as a static copy.
│       │   │   ├── deploy/                       ?
│       │   │   │   └── repo-map-explorer.service  systemd user service that keeps the map viewer running for access over the Tailscale network.
│       │   │   ├── git.ts                        All git access of the repository map: lists files, reads them at a commit and finds what changed.
│       │   │   ├── index.ts                      Public library surface of the repository map: what other packages can import from it.
│       │   │   ├── module-map/                   ?
│       │   │   │   ├── default.repomapignore     Default list of files left out of every repository's map, such as lockfiles, generated code and images.
│       │   │   │   ├── index.ts                  Produces the module map: the repository's file tree with one summary line and note state per file.
│       │   │   │   ├── module-lines.ts           Reads the comment at the top of a file and shortens it to the one line the map shows.
│       │   │   │   ├── render.ts                 Formats the module map as an indented text tree and picks the lines of a map narrowed to some directories.
│       │   │   │   ├── test-support.ts           Test helpers that create throwaway git repositories and temporary directories for repo-map's tests.
│       │   │   │   └── tree.ts                   Decides which files and folders of a repository belong to its map and which are left out.
│       │   │   ├── notes/                        ?
│       │   │   │   ├── guidance.ts               The instruction texts that tell agents how to write and read file notes and directory overviews.
│       │   │   │   ├── interfaces.ts             Works out which names each file offers to others, who imports each one and how often it is used.
│       │   │   │   ├── read.ts                   Reads files of the map with their notes, freshness state and import links, from the working tree or a commit.
│       │   │   │   ├── render.ts                 Turns a file note into compact markdown for agents and for people on the command line.
│       │   │   │   ├── snapshot.ts               Reads the whole map of a repository in one call: all files with notes, all directories with overviews.
│       │   │   │   ├── status.ts                 The one rule that decides whether a file's note is current, stale, to be checked or missing.
│       │   │   │   ├── types.ts                  The data shapes of file notes: states, notes, file views, interface rows, whole-map snapshots and write requests.
│       │   │   │   ├── versions.ts               Stores every version of each file's note in an append-only log per file, and reads them back.
│       │   │   │   └── write.ts                  Checks and stores new file notes, and confirms existing ones against a file's present content.
│       │   │   ├── pages/                        ?
│       │   │   │   ├── overviews.ts              Stores every version of each directory's overview in an append-only log per directory, and reads the latest.
│       │   │   │   ├── page.ts                   Reads a directory's page (overview, files with notes, subdirectories) and checks and stores new overviews.
│       │   │   │   ├── render.ts                 Turns a directory's page into compact markdown for agents and for people on the command line.
│       │   │   │   └── staleness.ts              The one rule that decides whether a directory's overview is out of date, and why.
│       │   │   ├── populate/                     ?
│       │   │   │   ├── fan-out.ts                Has scouts (read-only agents) write the file notes of a populate run, one scout per group of files.
│       │   │   │   ├── measure.ts                Decides which files a populate run writes notes for and measures how many tokens each one has.
│       │   │   │   ├── overview-pass.ts          Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up.
│       │   │   │   ├── overview-views.ts         Decides which directories need an overview and prepares the text a scout reads to write one.
│       │   │   │   ├── pack.ts                   Packs the source of a group of files into text parts small enough for an agent to read one per call.
│       │   │   │   ├── populate.ts               Runs `repo-map populate`: fills a repository's map with file notes, then overviews, then renders it.
│       │   │   │   ├── report.ts                 Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run.
│       │   │   │   ├── scout-rounds.ts           Starts scouts (read-only agents) through the factory, checks their work and retries once what they missed.
│       │   │   │   ├── split.ts                  Divides the files of a populate run into groups of related files, each about the size one scout can handle.
│       │   │   │   └── types.ts                  The data shapes the steps of a populate run hand to each other: sizes, groups, packs and scout outcomes.
│       │   │   ├── render/                       ?
│       │   │   │   ├── pages.ts                  Builds the text of every markdown page of a repository's rendered map: the module map, one per directory and file.
│       │   │   │   └── render.ts                 Writes a repository's map as markdown files into an output directory, by default the repository's `.docs`.
│       │   │   ├── store.ts                      Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely.
│       │   │   ├── types.ts                      Shared data shapes of directory pages and overviews, and the error type the whole repository map throws.
│       │   │   ├── views/                        ?
│       │   │   │   ├── render.ts                 Turns the repository index and the map's directory and file views into compact markdown for agents and people.
│       │   │   │   ├── types.ts                  Defines the data shapes of the map's index and of directory and file views at each detail level.
│       │   │   │   └── views.ts                  Computes what the map shows for the repository index and for a directory or file at each detail level.
│       │   │   └── visualize/                    ?
│       │   │       ├── assets.ts                 Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory.
│       │   │       ├── client-lib.ts             Shared pure helpers of the map viewer's browser code: URL fragments, state colours, escaping, start page entries.
│       │   │       ├── client.ts                 Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages.
│       │   │       ├── client/                   ?
│       │   │       │   ├── app.ts                The map explorer page's central store: shown repository, selection, theme, URL navigation and live graph reload.
│       │   │       │   ├── canvas-lib.ts         Computes the explorer canvas's circle layout, folding, import neighbourhoods and label choice, without a browser.
│       │   │       │   ├── canvas.css            Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint.
│       │   │       │   ├── canvas.ts             The explorer's centre canvas: draws the repository as zoomable nested circles with imports, legend and focus mode.
│       │   │       │   ├── data.ts               Loads the explorer's data, from the document embedded in a static copy or from the server's API.
│       │   │       │   ├── dom.ts                Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it.
│       │   │       │   ├── palette-lib.ts        Ranks files and directories for a search query in the explorer and builds the result rows with matches marked.
│       │   │       │   ├── palette.css           Styles the explorer's search overlay: backdrop, card, search field, result rows and status line.
│       │   │       │   ├── palette.ts            The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one.
│       │   │       │   ├── shell.ts              The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel.
│       │   │       │   ├── sidebar-lib.ts        Turns a repository graph into the explorer sidebar's file tree and the rows visible for a set of open directories.
│       │   │       │   ├── sidebar.css           Styles the explorer's sidebar: repository switcher, search button and file tree.
│       │   │       │   ├── sidebar.ts            The explorer's left sidebar: repository switcher, search button and the repository's file tree.
│       │   │       │   ├── test-fixtures.ts      Sample graph nodes, a small graph and a file note for the tests of the explorer's browser logic.
│       │   │       │   ├── wiki-lib.ts           Builds the HTML of a file's or directory's page in the explorer: state, note or overview, imports and interfaces.
│       │   │       │   ├── wiki.css              Styles the explorer's page panel: page head, sections, path lists, interface rows and rendered markdown.
│       │   │       │   └── wiki.ts               The explorer's right panel: loads and shows the map's page of the selected file or directory.
│       │   │       ├── export.ts                 Writes a static copy of the map viewer to a directory, so a map can be opened from disk without a server.
│       │   │       ├── graph.ts                  Builds the map viewer's data: a repository's graph, the page of each file or directory, and the search index.
│       │   │       ├── page.ts                   The map viewer's HTML page, in a served and a static variant, with its content security policy.
│       │   │       ├── server.ts                 The map viewer's local web server: serves the page, its assets and the map data of every known repository.
│       │   │       ├── styles.css                The map viewer's base stylesheet: light and dark design tokens, page layout, top bar, start page and messages.
│       │   │       └── types.ts                  Defines the data shapes the map viewer's server, static copy and browser code exchange.
│       │   ├── store/                            ?
│       │   │   ├── index.ts                      Public surface of the memory store: which reading, listing and writing operations the rest of the package may use.
│       │   │   ├── memory.ts                     Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and which facts are live.
│       │   │   ├── paths.ts                      Decides which paths in the memory store are valid and where they lie on disk, and keeps access inside the root.
│       │   │   ├── read.ts                       Lists and reads memory stores: their memories, documents and logs, as data or as text for agents.
│       │   │   └── write.ts                      Changes memory stores: creates them and applies batches of fact and document edits under one lock.
│       │   ├── user_memory/                      ?
│       │   │   ├── edit.ts                       Applies every change to the user's memory topics: adding, changing, moving, removing and purging facts and topics.
│       │   │   ├── index.ts                      Library entry of the user memory: the reads, edits, agent tools, prompt block and pages other packages may import.
│       │   │   ├── lines.ts                      Formats what agents see of the user memory: the topic tree, a topic's facts and the result line of each edit.
│       │   │   ├── pages.ts                      Renders the user memory as markdown pages for a person to read, one page per topic, and syncs them to a folder.
│       │   │   ├── prompt.ts                     Holds the rules telling agents when and how to remember, and builds the memory part of a thread's prompt.
│       │   │   ├── tools.ts                      Defines the four tools through which agents list, read, save and edit the user memory, and runs their calls.
│       │   │   └── topics.ts                     Defines what a user memory topic is, where it lies on disk and how it is read from its log.
│       │   └── util.ts                           Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes.
│       └── tsconfig.json                         Type-check settings for memory-store and the web page of its explorer app.
├── pi-extensions/                                The repository's own Pi extensions, loaded into Pi threads by the roles that list them, or into terminal Pi.
│   ├── README.md                                 Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server.
│   ├── files.ts                                  Pi extension adding `/files`: pick a file the agent changed in this session and open it.
│   ├── tool-server-wake.ts                       Pi extension that wakes terminal Pi when gigachad's tool server reports something, such as a finished process.
│   └── tsconfig.json                             TypeScript settings for checking the Pi extensions, based on those of genai-host.
├── pyproject.toml                                The Python project definition: backend dependencies, supply-chain rules, and the ruff and pytest settings.
├── redeploy.sh                                   The one way to deploy production: updates its checkout, takes dependencies and restarts only what changed.
├── roles/                                        Agent role files: templates over harness-bridge's places giving each thread role its gigachad-specific setup.
│   ├── coding.role.md                            Base role of gigachad's interactive agent threads: default model, tools, skills and Pi extensions.
│   ├── supervisor.role.md                        Role of threads that drive agent-factory tasks: a coding thread with the factory and brainstorm tools.
│   ├── workbench-canvas.role.md                  Role of the chat beside a canvas: a coding thread with the canvas instructions added.
│   ├── workbench-latex.role.md                   Role of the chat beside a LaTeX project: a coding thread with the LaTeX instructions added.
│   ├── workbench-markdown.role.md                Role of the chat beside a Markdown file: a coding thread with the Markdown instructions added.
│   ├── workbench-notebook.role.md                Role of the chat beside a notebook: a coding thread with the notebook instructions added.
│   └── workbench-pdf.role.md                     Role of the chat beside a PDF document: a coding thread with the PDF instructions added.
├── run-backend.sh                                Starts the backend together with its database, architecture, Jupyter and plugin services, for dev or production.
├── run-frontend.sh                               Starts the web frontend's development server on port 2999 after installing its dependencies.
├── run-genai-host.sh                             Starts genai-host, the service through which the backend reaches models, usage data and agent threads.
├── run-pi-engine.sh                              Starts the Pi engine: the long-lived service that holds the running coding-agent process of every thread.
├── run-preview-gate.sh                           Starts the preview gate, the one address through which a browser reaches every app preview of the factory.
├── run.sh                                        Starts the whole development stack with one command: agent engine, genai-host, preview gate, backend, frontend.
├── scripts/                                      ?
│   ├── dev-db-from-prod.sh                       Replaces the development database with a copy of production's, to try things on real data.
│   ├── setup-postgres.sh                         Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker.
│   └── sync-factory-answers.sh                   Copies the installed agent factory's answer types and action schemas into the frontend.
├── skills/                                       ?
│   └── gigachad-plugin/                          ?
│       └── SKILL.md                              Instructions for agents on writing a gigachad plugin: a page with live data for one project.
├── src/                                          The app's source: Python backend and its libraries, web frontend, Linux desktop app and the diagram service.
│   ├── backend/                                  The FastAPI backend: app assembly, identity and access gates, background services and one router file per route family.
│   │   ├── __init__.py                           Empty file that makes the backend folder an importable Python package.
│   │   ├── http_plumbing.py                      Shared HTTP helpers of the backend: error mapping, event streams, image decoding, caching and compression.
│   │   ├── identity.py                           Works out who sends a request and whether they may act on the host machine.
│   │   ├── install_deps.py                       Installs Node.js and the locked frontend packages, and repairs outdated lock files in development.
│   │   ├── jupyter_service.py                    Separate process that runs the Jupyter Server and its notebook kernels for all backend workers.
│   │   ├── plugin_service.py                     Separate process that runs the servers of project plugins for all backend workers.
│   │   ├── preview_gate.py                       Access gate in front of factory previews: lets only the owner's browser reach a task's running app.
│   │   ├── reverse_proxy.py                      Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser.
│   │   ├── routes/                               FastAPI routers of the backend: one file per route family, mounted by server.py under /api.
│   │   │   ├── __init__.py                       Empty package marker that makes the route modules importable as backend.routes.
│   │   │   ├── architecture.py                   HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language.
│   │   │   ├── assets.py                         Serves the bytes of a user's stored binary files, such as images, by their storage path.
│   │   │   ├── canvases.py                       HTTP and live-stream API for collaborative canvases: submit edits, read a snapshot, follow new edits.
│   │   │   ├── chat.py                           Streams one reply of the app's plain model chat, with or without the built-in tools.
│   │   │   ├── config.py                         Tells the browser its model defaults and allowed host features, and reads or changes the user's settings.
│   │   │   ├── decisions.py                      HTTP API for questions agents ask the user and for decisions agents took on the user's behalf.
│   │   │   ├── deploy.py                         Lets a login with host access redeploy the running app from the browser.
│   │   │   ├── deps.py                           Shared building blocks of the routes: per-user stores and services, and the access checks on threads and files.
│   │   │   ├── dictation.py                      Turns a voice recording from the browser into text, using the speech tool installed on the backend host.
│   │   │   ├── documents.py                      HTTP API for the documents of projects and for loose notes: list, write, upload, move, rename and remove.
│   │   │   ├── factory.py                        HTTP access to the agent factory, which runs coding agents in the background: actions, task diffs, images, changes.
│   │   │   ├── factory_preview.py                Starts, reads and stops a running preview of a factory task's code, so its changes can be tried before merging.
│   │   │   ├── file_attach.py                    Attaches files from mounted host folders to chats and projects as live references, without copying them.
│   │   │   ├── file_git.py                       Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone.
│   │   │   ├── file_roots.py                     HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files.
│   │   │   ├── file_watch.py                     WebSocket that tells the browser when files or folders it has open change on disk.
│   │   │   ├── files.py                          HTTP API for files uploaded into a chat: store one, parse them for the model, delete one.
│   │   │   ├── fileviewer.py                     Serves any file the app can preview, as text or raw bytes, and finds the canvas with a PDF's annotations.
│   │   │   ├── histories.py                      HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete.
│   │   │   ├── jupyter.py                        Lets the browser run notebooks: starts and stops a notebook's kernel and relays traffic to the Jupyter server.
│   │   │   ├── latex.py                          HTTP API for LaTeX work: build a PDF, jump between source and PDF, find project roots, offer slide templates.
│   │   │   ├── models.py                         HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts.
│   │   │   ├── neovim.py                         WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection.
│   │   │   ├── ocr.py                            Streams the text and LaTeX formulas a vision model reads out of an image.
│   │   │   ├── pi.py                             Supporting HTTP API of the agent chat tab: start folders, file mentions, pasted videos, packages and user memory.
│   │   │   ├── plugins.py                        HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions.
│   │   │   ├── projects.py                       HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.
│   │   │   ├── schemas.py                        Request and response shapes that several backend route files share: acknowledgements, chats, file listings and canvases.
│   │   │   ├── share_links.py                    HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login.
│   │   │   ├── sync.py                           Live stream that tells a user's open devices which of their documents and other resources changed.
│   │   │   ├── terminal.py                       WebSocket that runs a login shell on the host for the app's terminal tab, or shows a repository's agent processes.
│   │   │   ├── theme.py                          Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme.
│   │   │   ├── thread_workspace.py               HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.
│   │   │   ├── threads.py                        The web app's API for agent chats: create, list, send to, fork and delete threads, and follow them live over a socket.
│   │   │   ├── tool_server.py                    Internal API that gives agents' tools what only the backend has: secrets, widgets, plugins, thread settings and merging.
│   │   │   ├── upstream.py                       Turns failures of the services the backend depends on into HTTP error answers, in one place for all routes.
│   │   │   └── workbench.py                      HTTP routes of the workbench: open and create LaTeX, Markdown and PDF files on disk, each with its own agent chats.
│   │   ├── server.py                             The backend application: puts together all routes, browser access rules and background services.
│   │   ├── sync.py                               Passes database change notifications on to each user's open browser tabs, so devices stay in sync.
│   │   └── websocket_origin.py                   Decides which web pages may open sockets or send changes to the backend, to stop hostile sites.
│   ├── c4/                                       ?
│   │   ├── .npmrc                                npm install policy of the diagram service: no dependency install scripts, only releases at least 7 days old.
│   │   ├── ast.ts                                The one place that knows how LikeC4's syntax tree is shaped, for the code that edits diagram source text.
│   │   ├── fqn.ts                                Helpers for dotted element names such as `shop.api.db`: parent, last name, ancestry and renaming.
│   │   ├── layout.ts                             Reads and writes hand-arranged diagram positions and merges them over LikeC4's automatic layout.
│   │   ├── ops/                                  ?
│   │   │   ├── apply.ts                          Runs a batch of diagram edits all or nothing, re-parsing and checking the sources after each one.
│   │   │   ├── context.ts                        Shared toolkit of the diagram edit planners: finds elements and builds text edits that fit the source's layout.
│   │   │   ├── ids.ts                            Derives identifiers for new diagram elements, views and files from their titles and makes them unique.
│   │   │   ├── operation.ts                      Defines every diagram edit the UI can request, what planning one yields and what the service answers.
│   │   │   ├── pins.ts                           Updates saved diagram positions when elements are renamed or moved and when the user arranges a view.
│   │   │   ├── plan-delete.ts                    Plans deletions in a diagram, removing everything that refers to a deleted element along with it.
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
│   ├── desktop/                                  ?
│   │   ├── .gitignore                            Keeps the desktop app's build output and generated Tauri schemas and permissions out of git.
│   │   ├── Cargo.toml                            Rust package manifest of the Linux desktop app: Tauri, its plugins and the crates for probing a server.
│   │   ├── build.rs                              Build step of the desktop app: embeds its configuration and puts its own commands under access control.
│   │   ├── capabilities/                         ?
│   │   │   └── default.json                      Grants the desktop app's bundled page the native functions it may call, such as notifications and updates.
│   │   ├── mise.toml                             Pins the Rust and Tauri CLI versions the desktop app is built with, installed by `mise install`.
│   │   ├── src/                                  ?
│   │   │   ├── main.rs                           Starts the Linux desktop app: registers native plugins and commands and opens its one window.
│   │   │   ├── mode.rs                           Decides whether the desktop app shows its bundled frontend or a server's live page, and stores that choice.
│   │   │   └── updates.rs                        Lets the desktop app check for a newer release and install it, on request of the frontend.
│   │   └── tauri.conf.json                       Main configuration of the desktop app: window, bundled frontend, update source and Linux packages.
│   ├── frontend/                                 ?
│   │   ├── .npmrc                                npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old.
│   │   ├── AGENTS.md                             Tells coding agents to read the installed Next.js version's own docs before writing frontend code.
│   │   ├── CLAUDE.md                             Points Claude at the frontend's shared agent instructions in AGENTS.md.
│   │   ├── app/                                  ?
│   │   │   ├── _components/                      ?
│   │   │   │   ├── App.tsx                       The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects.
│   │   │   │   ├── AppChrome.tsx                 The frame shown once around all tabs: the sidebar, the pickers, the prompt editor and the Pi package gallery.
│   │   │   │   ├── AppEntry.dev.tsx              Development stand-in for the app entry that renders the app in the browser only.
│   │   │   │   ├── AppEntry.tsx                  Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt.
│   │   │   │   ├── AppShell.tsx                  The app's shell: holds the tabs, routes every open action to the right one, and runs the app-wide watchers.
│   │   │   │   ├── AppSidebar.tsx                Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it.
│   │   │   │   ├── TabContent.tsx                The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog.
│   │   │   │   ├── WorkspaceSurface.tsx          Picks what a tab shows (chat, agent, canvas, document, workbench, factory or plugin) and the top bar to match.
│   │   │   │   ├── deepLink.ts                   Reads the `?open=` link parameter that tells the app which chat, canvas or document to show at startup.
│   │   │   │   └── useTabChat.ts                 Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts.
│   │   │   ├── globals.css                       The app's global stylesheet: colour tokens for dark and light, glass mode, and the styling of shared surfaces.
│   │   │   ├── layout.tsx                        The HTML shell around every page: fonts, metadata and the small scripts that must run before the app starts.
│   │   │   ├── m/                                ?
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/canvas` that shows one canvas full screen, read-only.
│   │   │   │   ├── canvases/                     ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/canvases` that lists the global and per-project canvases to open.
│   │   │   │   ├── chat/                         ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/chat` that shows one saved chat as a conversation.
│   │   │   │   ├── document/                     ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/document` that shows one Markdown or LaTeX document rendered, with its chat.
│   │   │   │   ├── file/                         ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/file` that shows a file attached to a canvas full screen: Markdown, PDF or a diagram.
│   │   │   │   ├── layout.tsx                    The frame of the phone UI under `/m`: an edge-to-edge viewport and what installs it to the home screen.
│   │   │   │   ├── page.tsx                      The phone UI's start page `/m`, which forwards to the list of sessions.
│   │   │   │   ├── sessions/                     ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/sessions` that lists agent sessions and chats together, with search.
│   │   │   │   ├── thread/                       ?
│   │   │   │   │   └── page.tsx                  The phone page `/m/thread` that shows one agent session as a live conversation.
│   │   │   │   └── workbench/                    ?
│   │   │   │       └── page.tsx                  The phone page `/m/workbench` that lists each project's Markdown and LaTeX documents to open.
│   │   │   ├── page.tsx                          The main page `/`: connects the frontend to its backend and shows the whole app.
│   │   │   ├── present/                          ?
│   │   │   │   └── page.tsx                      The presentation window `/present`: shows a PDF's slides to the audience or in the presenter's view.
│   │   │   └── share/                            ?
│   │   │       └── page.tsx                      The page behind a share link: shows the one canvas or file the link grants, full screen.
│   │   ├── components/                           ?
│   │   │   ├── content/                          ?
│   │   │   │   ├── AssistantChat.tsx             Reusable small assistant chat: streams model replies and shows the message list with a composer.
│   │   │   │   ├── HtmlFrame.tsx                 Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs.
│   │   │   │   ├── LaTeXMarkdown.tsx             The app's markdown component: renders text with math, code and diagrams, and optionally lets the user edit it.
│   │   │   │   ├── LazyPdfViewer.tsx             The only place to import the PDF viewer and PDF page previews from: loads them on demand, in the browser only.
│   │   │   │   ├── MissingFile.tsx               The shared "File missing" placeholder, with image and video elements that fall back to it.
│   │   │   │   ├── PdfViewer.tsx                 The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF.
│   │   │   │   ├── PlotElement.tsx               Shows an interactive chart produced by an agent's plot tool, with zoom, fullscreen and PNG download.
│   │   │   │   ├── markdown/                     ?
│   │   │   │   │   ├── BlockLayer.tsx            Lets the user edit a rendered markdown document in place, one paragraph, heading or list at a time.
│   │   │   │   │   ├── Outline.tsx               Shows a table of contents beside a long markdown text, with a link to each heading.
│   │   │   │   │   ├── SortableTable.tsx         Read-only markdown tables whose rows the reader can sort by clicking a column header.
│   │   │   │   │   ├── TableCellEditor.tsx       Lets the user edit the tables of a rendered markdown document cell by cell and add or remove rows and columns.
│   │   │   │   │   ├── anchors.ts                Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it.
│   │   │   │   │   ├── boxGlyphs.ts              Shows box characters such as ☐ and ☑ in model-written markdown as real checkboxes.
│   │   │   │   │   ├── components.tsx            Maps markdown elements to the HTML and components that draw them, including which code blocks become diagrams.
│   │   │   │   │   ├── literalTags.ts            Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting.
│   │   │   │   │   ├── markdownTables.ts         Finds the tables in a markdown source and writes edits of a cell, row or column back into it.
│   │   │   │   │   ├── math.ts                   Decides which dollar signs in markdown are math and which are money or shell variables.
│   │   │   │   │   └── sourceBlocks.ts           Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back.
│   │   │   │   ├── pdf/                          ?
│   │   │   │   │   ├── PdfLoadFailure.tsx        What the PDF views show when a document does not load: "File missing" with its name, or a plain error.
│   │   │   │   │   ├── PdfPageSlot.tsx           One page of the PDF viewer: draws it, bridges redraws with an older picture, and tints it to the app's theme.
│   │   │   │   │   ├── PdfPages.tsx              Shows all pages of a PDF stacked at a fixed width, for small read-only previews.
│   │   │   │   │   ├── PdfZoomControls.tsx       The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper.
│   │   │   │   │   ├── pdfCanvas.ts              Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages.
│   │   │   │   │   ├── pdfLayout.ts              Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area.
│   │   │   │   │   ├── pdfPageRegions.ts         Finds the images and links on a PDF page so theme coloring can spare them.
│   │   │   │   │   ├── pdfText.ts                Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands.
│   │   │   │   │   ├── pdfjsWorker.ts            Tells the PDF library where to load its background worker script from.
│   │   │   │   │   ├── usePdfPageWindow.ts       Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing.
│   │   │   │   │   └── usePdfZoom.ts             Zoom of the PDF viewer, by buttons or Ctrl/Cmd + wheel, keeping the point under the cursor in place.
│   │   │   │   └── plotTheme.ts                  Decides the colors, height and layout defaults of agent-made charts so they match the app's theme.
│   │   │   └── ui/                               ?
│   │   │       ├── AmbientCopy.tsx               Shows the app's animated background inside a floating window, lined up with the background around it.
│   │   │       ├── ArchitectureIcon.tsx          The icon for architecture views: a gridded plane over two plain ones, drawn in lucide's style.
│   │   │       ├── BoardColumn.tsx               A kanban board column: a framed header with title and count over a scrolling list of cards.
│   │   │       ├── Collapse.tsx                  Wrapper that eases its content open and shut, the app's one expand/collapse motion.
│   │   │       ├── CommandPicker.tsx             The search-list-and-preview picker behind every finder of the app, opened by a button or a shortcut.
│   │   │       ├── Composer.tsx                  The message card users type prompts into, with its dictation and send/stop buttons.
│   │   │       ├── ComposerEditor.tsx            The text editor inside every message composer: a growing markdown field with highlighting and live math.
│   │   │       ├── ConnectionStatus.tsx          Small status line telling the user the backend connection is connecting, reconnecting or offline.
│   │   │       ├── ContainerCard.tsx             A collapsible card in a board column that groups other cards, with title, progress, description and meta line.
│   │   │       ├── ContentArea.tsx               Tracks where the visible main content is, so dialogs and floating controls center on it, not on the window.
│   │   │       ├── DataTable.tsx                 Sortable, filterable table over plain records, offered to plugin pages as their table.
│   │   │       ├── Dialog.tsx                    The shell of small centered dialogs: dimmed backdrop, animated card and an icon-and-title header.
│   │   │       ├── Disclosure.tsx                A row with a chevron that opens and closes the content below it.
│   │   │       ├── DocumentLoadState.tsx         The loading placeholder and the load error with Retry that document views show.
│   │   │       ├── ElevatedContainer.tsx         A surface that gets a brighter fill the deeper it is nested, giving cards and panels consistent depth.
│   │   │       ├── ErrorBoundary.tsx             Catches a crash while drawing a part of the app and shows a message with a reload button in its place.
│   │   │       ├── ErrorText.tsx                 Small red line for an error message, announced to screen readers; nothing when there is no error.
│   │   │       ├── Field.tsx                     A form control with a small caption above it, in a regular and a compact spacing.
│   │   │       ├── FloatingWindow.tsx            A large modal window floating over the app, and the animated panel that gives floating windows their look.
│   │   │       ├── IconButton.tsx                The app's small square icon-only button with hover, focus and disabled looks.
│   │   │       ├── InlineConfirm.tsx             One-line yes/no question shown in place of a dialog, e.g. before deleting a row.
│   │   │       ├── InlineText.tsx                Text the user edits in place: click to edit, Enter or leaving saves, Escape cancels.
│   │   │       ├── MenuPopover.tsx               A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short.
│   │   │       ├── ModalBackdrop.tsx             The dimmed full-screen layer behind dialogs and floating windows, centering them over the main content.
│   │   │       ├── PanelToggleButton.tsx         Icon button that opens or closes a side panel, its icon and name following side and state.
│   │   │       ├── PillPopover.tsx               A pill-shaped button that opens an animated panel above or below it; the base of the app's pickers.
│   │   │       ├── PillTabs.tsx                  A row of pill buttons to choose one option, usable as plain toggles or as accessible tabs.
│   │   │       ├── PopoverSelector.tsx           A dropdown to pick one item from a list, with optional category tabs, footer and a settings view.
│   │   │       ├── SaveAsModal.tsx               Small dialog asking for one name, e.g. to save a chat; Enter submits.
│   │   │       ├── SelectionBubble.tsx           Speech-bubble button that appears at a text selection, to act on the selected text.
│   │   │       ├── SidePanel.tsx                 The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls.
│   │   │       ├── Skeleton.tsx                  Shimmering placeholder block shown where content is still loading.
│   │   │       ├── StatusDot.tsx                 The small coloured dot showing whether something is idle, working, waiting on the user, done or failed.
│   │   │       ├── StyledSelect.tsx              The app's own dropdown select, as a boxed form field or as plain inline text.
│   │   │       ├── Switch.tsx                    The app's on/off switch for settings.
│   │   │       ├── TopBarFit.tsx                 Shared rules for a conversation's top bar: how its controls collapse and where pages below it start.
│   │   │       ├── TreeGuides.tsx                Drawing parts of the compact tree lists: connecting lines, row marks and aligned value columns.
│   │   │       ├── ViewSwitch.tsx                Segmented switch between a few views or modes, one pressed button per option.
│   │   │       ├── WorktreesIcon.tsx             The icon for git worktrees: one node branching into three, drawn in lucide's style.
│   │   │       ├── columnResize.tsx              Lets the user drag the width of the chat column or the height of a box, and remembers the size.
│   │   │       ├── composerEditor/               ?
│   │   │       │   ├── composerHighlighting.ts   Colours the message draft as markdown while typing and marks skills, commands and file mentions in it.
│   │   │       │   ├── liveMath.ts               Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them.
│   │   │       │   └── markdownEditing.ts        Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences.
│   │   │       └── file-tree/                    ?
│   │   │           ├── FileTree.tsx              The sidebar's tree of projects, folders, files and sessions, with drag, rename, create and row menus.
│   │   │           ├── useFileTree.ts            Remembers which branches of a sidebar tree are open, across tabs and reloads.
│   │   │           └── useInlineRename.ts        Tracks which tree row is being renamed in place, one at a time.
│   │   ├── contexts/                             ?
│   │   │   ├── HostScaleContext.ts               Tells embedded content the zoom of the canvas it sits in, so it can magnify along with it.
│   │   │   ├── ProjectContext.tsx                Gives the app its project list and the actions to create, rename, archive and delete projects and rename files.
│   │   │   ├── SettingsContext.tsx               Provides app-wide settings: defaults for new tabs, the OCR model, the Neovim editor choice and host access.
│   │   │   ├── StartupReadContext.tsx            Limits how long the app's startup reads may take, retries them, and shows failures in one banner.
│   │   │   ├── TabContext.tsx                    Defines what a workspace tab is and can show, and hands the current tab to the components inside it.
│   │   │   ├── UndoDeleteContext.tsx             Lets the user undo a deletion for six seconds before it is carried out, with a notice at the screen's bottom.
│   │   │   └── tabWorkingDirectory.ts            Records which folder each tab is working in, as claimed by the surface the tab shows.
│   │   ├── eslint.config.mjs                     Lint rules of the web frontend, including which folders may import from which.
│   │   ├── features/                             ?
│   │   │   ├── ambient/                          ?
│   │   │   │   └── AmbientBackdrop.tsx           Draws the animated night ocean behind the whole app, or a plain grain when animation is turned off.
│   │   │   ├── chat/                             ?
│   │   │   │   ├── ChatContainer.tsx             The chat view: the conversation's question and answer pairs, the floating composer and attachment previews.
│   │   │   │   ├── ChatPair.tsx                  Draws one question and answer of a chat, open as a full card or collapsed as a short preview.
│   │   │   │   ├── ChatPicker.tsx                The Alt+C picker: finds any saved chat by title or content, with a preview, and opens it in the active tab.
│   │   │   │   ├── ChatPreview.tsx               Shows the last turns of a saved chat read-only, as the preview inside the chat picker.
│   │   │   │   ├── ComposerDock.tsx              Positions the floating message composer: at the bottom of a conversation, or lifted under a greeting when it is empty.
│   │   │   │   ├── ContextUsage.tsx              Shows in the top bar how much of the model's context window the chat's last turn used.
│   │   │   │   ├── EnabledToolsContext.tsx       Keeps which tools the model may call in each tab's chat, and remembers the last choice for new chats.
│   │   │   │   ├── attachToComposer.ts           Attaches an existing file to the chat composer as a live reference to its source.
│   │   │   │   ├── attachments.ts                The rules for chat attachments: what the model reads of them, their URLs, and refreshing files they refer to.
│   │   │   │   ├── chatStore.ts                  Holds one tab's chat messages and usage, and streams the model's reply into them.
│   │   │   │   ├── composer/                     ?
│   │   │   │   │   ├── AttachmentChip.tsx        The small pill above the message box that stands for one attachment, with preview, remove and on/off.
│   │   │   │   │   ├── ChatInput.tsx             The message box of every conversation: text, attachments, staged text chips, suggestions and sending.
│   │   │   │   │   ├── CompletionMenu.tsx        The menu above the message box: suggestions while typing, or a choice the typed text filters.
│   │   │   │   │   ├── ComposerControls.tsx      The message box's two menus: "+" for attaching things and the switches for the chat's tools.
│   │   │   │   │   ├── DrawingAttach.tsx         Lets the user draw something for a message, attached as an image or turned into text by OCR first.
│   │   │   │   │   ├── DrawingCanvas.tsx         The drawing pad opened from the message box: pen strokes and eraser, confirmed as an uploaded image.
│   │   │   │   │   ├── LazyDrawingCanvas.ts      Loads the drawing pad only when it is opened, keeping it out of the start page's download.
│   │   │   │   │   ├── TextChip.tsx              The pill above the message box for a staged piece of text, which can be peeked at, edited and removed.
│   │   │   │   │   ├── ToolMenuItem.tsx          Rows and section headings of the message box's tool menu, each row a switch.
│   │   │   │   │   ├── composerChips.ts          Stores labeled pieces of text staged for a conversation's next message, such as a selection or large paste.
│   │   │   │   │   ├── useComposerDraft.ts       Keeps each conversation's unsent message text, so it survives closing the tab or reloading.
│   │   │   │   │   └── useDraftAttachments.ts    Manages the attachments of a message not yet sent: uploading, removing, previewing and editing them.
│   │   │   │   ├── messages/                     ?
│   │   │   │   │   ├── ChatMessage.tsx           Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.
│   │   │   │   │   ├── MessageAttachments.tsx    Shows the attachments of a sent message as image tiles and file chips that open a preview.
│   │   │   │   │   └── SandboxOutputElement.tsx  Shows one result of code the chat's tools ran: an interactive figure, image, text or a download link.
│   │   │   │   ├── preview/                      ?
│   │   │   │   │   ├── AttachmentHoverCard.tsx   The peek card shown when hovering an attachment: a small scrollable preview above it.
│   │   │   │   │   ├── AttachmentPreview.tsx     Opens a chat attachment in full: an image in a floating window, anything else in the tab's side panel.
│   │   │   │   │   ├── AttachmentView.tsx        The ways an attachment can be drawn: its icon, its text as formatted markdown, or the image, video or PDF itself.
│   │   │   │   │   └── NeovimAttachment.tsx      Opens a text attachment of a chat in Neovim, saving through the chat and closing on `:q`.
│   │   │   │   ├── tokenPacer.ts                 Smooths streamed reply text, so it appears at a steady pace instead of in bursts.
│   │   │   │   ├── toolRenderers.tsx             Draws a chat's tool call: its row and, below it, the result such as a plot, diagram, sources or files.
│   │   │   │   ├── toolRun.tsx                   Converts a chat's tool call into the form agent sessions use, so both share one tool row.
│   │   │   │   ├── tools.ts                      The table of tools a chat can offer the model, with their labels, icons and which are on by default.
│   │   │   │   ├── useAttachmentLabel.ts         Decides the name shown for a chat attachment, preferring the display name its project gave the file.
│   │   │   │   ├── useChatConfig.ts              Gives every tab the available models and system prompts, and saves changes to the model setup.
│   │   │   │   ├── useChatPersistence.ts         Saves a tab's chat to its history file: save-as, quick save and autosave after each turn.
│   │   │   │   ├── useChatPicker.ts              Loads the chat picker's data: all saved chats of the login and search hits in their content.
│   │   │   │   ├── useChatTurns.ts               Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments.
│   │   │   │   ├── useFilePicker.ts              Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one.
│   │   │   │   └── useProjectDocuments.ts        Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message.
│   │   │   ├── conversation/                     ?
│   │   │   │   ├── ConversationColumn.tsx        The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads.
│   │   │   │   ├── ConversationTurnCard.tsx      The card of one conversation turn, open or collapsed to a header with a preview.
│   │   │   │   ├── TurnQuestion.tsx              The question and answer parts of a conversation turn, with their edit, copy and branch actions.
│   │   │   │   ├── TurnRail.tsx                  Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click.
│   │   │   │   ├── WideModeToggle.tsx            The top bar button that switches a conversation between its set column width and the full pane width.
│   │   │   │   ├── tools/                        ?
│   │   │   │   │   ├── CodemodeTool.tsx          Shows a codemode call, a script an agent runs, with its script as highlighted JavaScript.
│   │   │   │   │   ├── DiffView.tsx              Shows a tool's result in its expanded row: a side-by-side diff for file changes, plain text otherwise.
│   │   │   │   │   ├── ProcessDetails.tsx        The folded "Process details" line that hides an agent turn's intermediate messages and tool calls behind their counts.
│   │   │   │   │   ├── ToolCallRow.tsx           The default row for one tool call in a conversation: status and preview, expandable to its input and output.
│   │   │   │   │   ├── format.ts                 Turns a tool call's name and arguments into the category, preview, command and duration texts its row shows.
│   │   │   │   │   ├── htmlOutput.tsx            Shows tool output that is HTML in a sandboxed frame instead of as text; the app does not load it at present.
│   │   │   │   │   ├── patch.ts                  Parses diff text from tool results into paired left and right lines for the side-by-side diff view.
│   │   │   │   │   ├── renderers.ts              The registry through which a feature gives a tool its own display in chat and agent transcripts.
│   │   │   │   │   ├── tools.css                 Styles for tool call rows, their expanded details and diffs, and the folded "Process details" line.
│   │   │   │   │   └── types.ts                  Defines the shape of a tool call and its result that tool rows in the chat and agent transcripts read.
│   │   │   │   └── useTextHighlights.ts          Highlights search hits in a conversation's rendered text and scrolls to the one being shown.
│   │   │   ├── editor/                           ?
│   │   │   │   ├── AssistedConsoleEditor.tsx     Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines.
│   │   │   │   ├── ConsoleEditor.tsx             Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers.
│   │   │   │   ├── DocumentEditor.tsx            Picks the right viewer or editor for a document by its path: image, architecture source, canvas or text.
│   │   │   │   ├── DocumentPicker.tsx            Search window to attach a document, listing the current project's documents or all documents.
│   │   │   │   ├── EditorShell.tsx               Frame of a document editor: an overlay that fills the pane, with a paper or transparent background.
│   │   │   │   ├── EditorSidebar.tsx             AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection.
│   │   │   │   ├── EditorViewSwitch.tsx          The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts.
│   │   │   │   ├── FilePanel.tsx                 The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.
│   │   │   │   ├── FileViewer.tsx                File finder window: fuzzy search, folder browsing and a preview of the highlighted file.
│   │   │   │   ├── LazyDocumentEditor.ts         Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.
│   │   │   │   ├── LazyOCRPanel.ts               Loads the OCR panel on demand, since it opens only after an OCR drawing.
│   │   │   │   ├── NeovimEditor.tsx              Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view.
│   │   │   │   ├── OCRPanel.tsx                  Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat.
│   │   │   │   ├── RawFileView.tsx               Read-only view of an image or PDF file on disk that refreshes when the file changes.
│   │   │   │   ├── RootFileView.tsx              Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file.
│   │   │   │   ├── ShellTerminal.tsx             Floating terminal windows, one per tab, running a login shell on the backend host.
│   │   │   │   ├── TextDocumentEditor.tsx        Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor.
│   │   │   │   ├── architecture/                 ?
│   │   │   │   │   ├── ArchitectureDiagramSurface.tsx  The interactive architecture diagram canvas: draw, move, connect, label and delete boxes and connections.
│   │   │   │   │   ├── ArchitectureEdge.tsx      Draws one connection of the architecture diagram, with its arrow, label and draggable bend handle.
│   │   │   │   │   ├── ArchitectureMenu.tsx      Popover menu shell of the architecture editor: a trigger button with a styled menu under it.
│   │   │   │   │   ├── ArchitectureNodeCard.tsx  One element card of the architecture diagram: hand-drawn box with editable title, kind and bullets.
│   │   │   │   │   ├── ArchitectureTree.tsx      The architecture window's file tree: lists systems, modules and saved views, creates and deletes them.
│   │   │   │   │   ├── ArchitectureViewPicker.tsx  The "Add to view" menu: picks model elements to show in a saved architecture view.
│   │   │   │   │   ├── ArchitectureWindow.tsx    The architecture editor window: file tree beside the diagram or source text of one LikeC4 file.
│   │   │   │   │   ├── LazyArchitectureWindow.ts  Loads the architecture window on demand, so its heavy diagram libraries stay out of other bundles.
│   │   │   │   │   ├── RemoveReferenceDialog.tsx  Dialog asking whether elements just removed from a saved view should be deleted from the model too.
│   │   │   │   │   ├── architectureFlow.ts       Converts between the architecture graph and the node and edge form the React Flow library draws.
│   │   │   │   │   ├── architectureLabelWidth.ts  Measures how wide an architecture card must be to show its whole title and kind label.
│   │   │   │   │   ├── architectureSketch.ts     Produces the hand-drawn outlines of the architecture diagram's cards and curved connections.
│   │   │   │   │   ├── diagramGraph.ts           Defines the graph the architecture editor edits and translates it to and from the LikeC4 model.
│   │   │   │   │   ├── graphEdits.ts             Pure functions for the architecture diagram's edits: patch, duplicate, find the enclosing box, end a drag.
│   │   │   │   │   ├── useArchitectureView.ts    Loads a project's architecture for one window and saves its edits to the server, one at a time in order.
│   │   │   │   │   ├── useCardFit.ts             Keeps an architecture card large enough for its text and sets the smallest size it can be resized to.
│   │   │   │   │   ├── useCardText.ts            Text editing inside an architecture card: title and bullet drafts, caret moves and the save on leaving.
│   │   │   │   │   ├── useEdgeGeometry.ts        Computes where the architecture diagram's connections run, live while cards or bends are dragged.
│   │   │   │   │   ├── useNodeClipboard.ts       Keyboard copy, paste and duplicate for the selected cards of the architecture diagram.
│   │   │   │   │   ├── useRemoveFromViewOffer.ts  Removes elements from a saved architecture view, then offers to delete them from the model as well.
│   │   │   │   │   ├── useSurfaceCamera.ts       Controls the architecture diagram's zoom, pan and fit, and keeps the view steady when its frame changes.
│   │   │   │   │   └── useSurfaceDrawing.ts      Pen drawing and lasso selection on the architecture diagram: a closed loop becomes a box or a selection.
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   ├── CanvasContextMenu.tsx     The canvas's long-press menu, offering to paste a clipboard image at the pressed point.
│   │   │   │   │   ├── CanvasDocumentEditor.tsx  Full-screen editor for a canvas stored in the database, synced live with other clients.
│   │   │   │   │   ├── CanvasEditor.tsx          The infinite pan and zoom canvas itself: assembles ink, frames, attachment windows, text notes and toolbar.
│   │   │   │   │   ├── CanvasResizeHandle.tsx    The corner grip that resizes text notes and attachment windows on the canvas.
│   │   │   │   │   ├── CanvasTextNote.tsx        A text note on the canvas: rendered Markdown that turns into its source text while edited.
│   │   │   │   │   ├── CanvasToolbar.tsx         The canvas toolbar and its reusable parts: ink tools with colour and width, select, capture, undo and redo.
│   │   │   │   │   ├── CanvasWorkspace.tsx       The canvas mode of a tab: an unsaved scratch canvas, or the canvas document the user selected.
│   │   │   │   │   ├── FileCanvasEditor.tsx      Full-screen editor for a canvas kept as a file in a file root, autosaving back to that file.
│   │   │   │   │   ├── LazyCanvas.ts             Loads the canvas editors on demand, so pages that only might show a canvas stay small.
│   │   │   │   │   ├── SharedCanvas.tsx          The canvas a visitor sees and edits after opening a share link.
│   │   │   │   │   ├── attachments/              ?
│   │   │   │   │   │   ├── CanvasAddMenu.tsx     The canvas's plus menu: places pages, project files, architecture diagrams and other canvases on it.
│   │   │   │   │   │   ├── CanvasAttachmentWindow.tsx  A live window on the canvas showing a PDF, document, architecture diagram or nested canvas.
│   │   │   │   │   │   ├── CanvasDocumentAttachment.tsx  Shows a Markdown note or a Plotly plot read-only inside a canvas window.
│   │   │   │   │   │   ├── CanvasFrameView.tsx   Draws a page or an image lying on the canvas, with its move, resize and delete controls.
│   │   │   │   │   │   ├── canvasTransfer.ts     Lets selected ink be dragged from one canvas into another, such as into or out of a nested canvas window.
│   │   │   │   │   │   ├── useCanvasAttachments.ts  Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal.
│   │   │   │   │   │   ├── useCanvasInsert.ts    Puts new content on a canvas: pages, images, attachment windows and images pasted from the clipboard.
│   │   │   │   │   │   └── useCanvasScreenshot.ts  Captures a dragged rectangle of the canvas as a PNG, for the clipboard and the canvas's chat.
│   │   │   │   │   ├── camera/                   ?
│   │   │   │   │   │   ├── CanvasDotGrid.tsx     The dotted background grid that moves and scales with the canvas.
│   │   │   │   │   │   └── useCanvasCamera.ts    Pan and zoom of one canvas by wheel, touch and drag, and conversion between screen and canvas points.
│   │   │   │   │   ├── exportCanvasPdf.ts        Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI.
│   │   │   │   │   ├── ink/                      ?
│   │   │   │   │   │   ├── CanvasStrokeLayer.tsx  Draws all finished pen and highlighter strokes of the canvas.
│   │   │   │   │   │   ├── canvasInk.ts          Ink rules for canvas and PDF writing: colours, widths, which pointer draws or erases, and how erasing hits.
│   │   │   │   │   │   └── useInkSurface.ts      Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box.
│   │   │   │   │   ├── selection/                ?
│   │   │   │   │   │   ├── CanvasSelectionOverlay.tsx  Draws the canvas's selection visuals: lasso outline, copy and delete buttons, and the capture rectangle.
│   │   │   │   │   │   ├── canvasSelection.ts    Geometry of the ink selection: which strokes a lasso catches and how they move and scale.
│   │   │   │   │   │   ├── useCanvasDrag.ts      Moves and resizes frames, windows and text notes on the canvas by dragging, one undo step per drag.
│   │   │   │   │   │   ├── useCanvasSelection.ts  Selects ink strokes with a lasso and moves, scales, copies, deletes or hands them to another canvas.
│   │   │   │   │   │   └── useRubberBand.ts      Switches the canvas between drawing, lasso selection and screenshot, and tracks the shape being dragged.
│   │   │   │   │   ├── useCanvasHistory.ts       Undo and redo for one canvas, built so that undoing never reverts other people's edits.
│   │   │   │   │   ├── useCanvasPointer.ts       Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools.
│   │   │   │   │   ├── useCanvasTextNotes.ts     Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer.
│   │   │   │   │   ├── useCanvasView.ts          Tracks what a tab's canvas mode shows: a canvas, the scratch canvas or a project's architecture diagram.
│   │   │   │   │   └── useCollaborativeCanvas.ts  Keeps one canvas in sync with the server, so several clients can edit it at the same time.
│   │   │   │   ├── clipboardPaste.ts             Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files beside them.
│   │   │   │   ├── diff/                         ?
│   │   │   │   │   ├── BranchDiff.tsx            Read-only diff view of a branch (factory task or thread workspace) with a file tree and line comments
│   │   │   │   │   ├── DiffViewer.tsx            Folder diff view of a git checkout: changed files, line notes, sending the review, editing a file in Neovim
│   │   │   │   │   ├── FileSection.tsx           Renders one file of a diff, unified or side by side, with its review notes under their lines
│   │   │   │   │   ├── LazyDiffViewer.ts         Loads the folder diff viewer on demand, in the browser only
│   │   │   │   │   ├── ReviewAnnotations.tsx     Shows review notes and the note editor below a diff line, with edit and delete
│   │   │   │   │   ├── branchPatch.ts            Parses a branch's diff from the backend into files for the diff view, and writes the text of its review
│   │   │   │   │   ├── diffSelection.ts          Turns the browser's text selection in a diff into the anchor of a review note
│   │   │   │   │   ├── diffTree.tsx              The changed-files tree of the diff views, with git status, line counts, note counts and totals
│   │   │   │   │   ├── review.ts                 Review notes on diff lines: anchoring, finding the line again after changes, storage and review text
│   │   │   │   │   ├── useDiffLayout.ts          Decides whether a diff is shown unified or side by side, from the user's setting and the pane width
│   │   │   │   │   ├── useDiffNeovim.ts          Opens a changed file in Neovim against its committed version, saves it and follows changes on disk
│   │   │   │   │   ├── useDiffScroll.ts          Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes
│   │   │   │   │   ├── useReviewSession.ts       Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard
│   │   │   │   │   └── useRootDiff.ts            Keeps the changed files and patches of a git checkout up to date by polling the backend
│   │   │   │   ├── neovimProtocol.ts             Defines the JSON messages between the browser and a Neovim session on the backend.
│   │   │   │   ├── pdf/                          ?
│   │   │   │   │   ├── AnnotatedPdfViewer.tsx    PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download
│   │   │   │   │   ├── LazyAnnotatedPdfViewer.ts  Loads the annotatable PDF viewer on demand, in the browser only
│   │   │   │   │   ├── LazyPdfAssistant.ts       Loads the PDF assistant on demand, in the browser only
│   │   │   │   │   ├── PdfAssistant.tsx          Adds an AI assistant to a PDF: a side chat, questions about selected text, and the extracted text view
│   │   │   │   │   ├── annotatedPdfExport.ts     Draws the annotations of a PDF into its pages as vector shapes, for the annotated download
│   │   │   │   │   └── pdfInk.ts                 Coordinates of PDF annotations: which page a stroke belongs to and where on that page
│   │   │   │   ├── terminalSlot.ts               Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell.
│   │   │   │   ├── terminalTheme.ts              Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals.
│   │   │   │   ├── useEditorView.ts              Decides whether a text document opens as source or rendered, and recognises plots, mind maps and diagrams.
│   │   │   │   ├── useOcrStream.ts               Streams the LaTeX a model reads from an image into editable text.
│   │   │   │   └── useWorkbenchEditor.ts         Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file.
│   │   │   ├── factory/                          ?
│   │   │   │   ├── AgentPanel.tsx                Side panel of a factory task: what its coding agent did, and a box to send that agent a message
│   │   │   │   ├── AgentWindow.tsx               Floating window that shows one factory agent: its overview, and on request its session transcripts
│   │   │   │   ├── ChangelogView.tsx             ?
│   │   │   │   ├── ConfigDraft.tsx               Editor for the generated factory.yaml of a repository that does not have one yet
│   │   │   │   ├── FactoryBoard.tsx              Board of a repository's factory tasks and waves in the columns Working, Merging and Finished
│   │   │   │   ├── FactorySettingsDialog.tsx     Dialog for a repository's factory settings: rounds, preview, model per tier, tier per agent role
│   │   │   │   ├── FactorySurface.tsx            The factory tab of a repository: shows its task board, or one task's screen when the tab names a task
│   │   │   │   ├── LazyFactory.ts                Loads the factory tab and the agent window only when first shown, keeping them out of the start page
│   │   │   │   ├── NewTaskDialog.tsx             Dialog that starts a single factory task from a title, a request, images and an optional model choice
│   │   │   │   ├── PreviewPane.tsx               Pane that starts, stops and shows a running preview of the app as a factory task changed it
│   │   │   │   ├── ReviewStep.tsx                One code review as a timeline row with its findings, plus the row styles the factory timelines share
│   │   │   │   ├── TaskHandoff.tsx               Pane with a coder's closing message on its task and the list of files it changed
│   │   │   │   ├── TaskSession.tsx               Read-only view of a factory agent's session, drawn like a normal chat thread
│   │   │   │   ├── TaskTimeline.tsx              Compact history of a factory task by round: messages, checks, reviews, merge and total cost
│   │   │   │   ├── TaskView.tsx                  Screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside
│   │   │   │   ├── WaveOutcome.tsx               What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range
│   │   │   │   ├── WaveTree.tsx                  Nested containers of a board column: tracks and milestones around waves, waves around their done tasks
│   │   │   │   ├── items.ts                      Defines how a workspace tab names a factory board or one of its tasks, and reads that name back
│   │   │   │   ├── requestImages.tsx             Attaching images to a factory request or message: picking, pasting, listing and sending them
│   │   │   │   ├── states.ts                     Decides how a factory task's state is worded, coloured and placed on the board
│   │   │   │   ├── styles.ts                     Shared styles for the fields and buttons of the factory screens, so controls keep one shape
│   │   │   │   ├── taskBrief.ts                  Writes a factory task up as readable text: its request, final message and what was said to and by its coder
│   │   │   │   ├── taskReview.ts                 Collects a user's review comments on a factory task's diff and sends them to its coder as one message
│   │   │   │   ├── usage.ts                      Formats token counts and spend of factory tasks and waves for display
│   │   │   │   ├── useFactoryRepos.ts            Finds the factory's registered repository for a folder, registering the folder first when needed
│   │   │   │   ├── useFactoryTasks.ts            Live shared lists of the factory's tasks and waves per repository, and of task starts still on their way
│   │   │   │   ├── useTaskDiff.ts                Loads the files a factory task has changed on its branch, ready for the diff view
│   │   │   │   ├── useTaskSession.ts             Loads a factory agent's session as a read-only transcript and keeps it current while the agent works
│   │   │   │   ├── useTaskTimeline.ts            Loads a factory task's history piece by piece as it grows, and groups it into rounds
│   │   │   │   └── waveTree.ts                   Decides which board column a factory wave belongs to and nests waves by track and milestone
│   │   │   ├── latex/                            ?
│   │   │   │   ├── AddSlide.tsx                  Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview.
│   │   │   │   ├── DownloadPdfButton.tsx         Button in the LaTeX workbench that saves the built PDF under the document's own name.
│   │   │   │   ├── LatexBuildStatus.tsx          Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click.
│   │   │   │   ├── LatexPdfPane.tsx              PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place.
│   │   │   │   ├── LatexRootPicker.tsx           List shown in place of the PDF when a LaTeX file has no known root document, to choose which file builds.
│   │   │   │   ├── LatexWorkbench.tsx            The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project.
│   │   │   │   ├── LazyLatexWorkbench.ts         Loads the LaTeX workbench on demand so its code stays out of the start page's bundle.
│   │   │   │   ├── present/                      ?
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
│   │   │   ├── memory/                           ?
│   │   │   │   ├── EditableText.tsx              Text in the Memory window that becomes an input on click and saves in place.
│   │   │   │   ├── MemoryChrome.tsx              Small shared pieces of the Memory window: its loading indicator and the header that leads back to the topic list.
│   │   │   │   ├── MemoryPage.tsx                An open topic in the Memory window: its description and facts, which the user edits, adds and deletes in place.
│   │   │   │   ├── MemoryViewer.tsx              Mounts the Memory window when it is open and loads its code only then.
│   │   │   │   ├── MemoryViewerContext.tsx       Shares whether the Memory window is open, so any part of the app can open or close it.
│   │   │   │   ├── MemoryWindow.tsx              The window where the user reads and hand-edits what the assistant remembers about them, by topic.
│   │   │   │   ├── Overview.tsx                  The Memory window's start view: the tree of remembered topics and the form that creates a new one.
│   │   │   │   ├── memoryUtils.ts                Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting.
│   │   │   │   └── useMemoryLibrary.ts           State of the Memory window: reads topics and facts and writes the user's hand edits back in order.
│   │   │   ├── mobile/                           ?
│   │   │   │   ├── MobileComposer.tsx            The phone's message field with Send and Stop, shared by agent threads and chats.
│   │   │   │   ├── MobileScreen.tsx              The frame of every phone page: header with back link, title and connection state, scrolling body, bottom navigation.
│   │   │   │   ├── PhoneOffer.tsx                Banner on the desktop start page that offers the phone layout on phone-sized touch screens.
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   ├── CanvasList.tsx            The phone's list of canvases, the global ones first and then each project's.
│   │   │   │   │   ├── CanvasViewer.tsx          Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two.
│   │   │   │   │   ├── canvasGeometry.ts         Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen.
│   │   │   │   │   └── useCanvasDocument.ts      Loads a canvas for the phone's viewer and applies other devices' edits to it live.
│   │   │   │   ├── chat/                         ?
│   │   │   │   │   ├── ChatConversation.tsx      A saved chat on the phone: its messages, the message field and the choice of model.
│   │   │   │   │   ├── ChatModelPicker.tsx       Lets the phone user choose which model answers a chat, grouped by provider.
│   │   │   │   │   └── useChatSession.ts         Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.
│   │   │   │   ├── files/                        ?
│   │   │   │   │   ├── ArchitectureFileView.tsx  Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button.
│   │   │   │   │   ├── MarkdownFileView.tsx      Shows a document file read-only on the phone: formatted Markdown, or a chart for a saved plot.
│   │   │   │   │   ├── PdfFileView.tsx           Shows a PDF on the phone at screen width, zoomed by pinch or touch buttons.
│   │   │   │   │   ├── ViewControls.tsx          Floating touch buttons, such as zoom and fit, for the phone's file views.
│   │   │   │   │   ├── architectureGeometry.ts   Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes.
│   │   │   │   │   └── index.ts                  The phone's full-screen file views offered to its pages: architecture, Markdown and PDF.
│   │   │   │   ├── routes.ts                     The addresses of the phone UI's pages and the query parameters they carry.
│   │   │   │   ├── sessions/                     ?
│   │   │   │   │   ├── SessionList.tsx           The phone's start list: agent sessions and chats together, newest first, with a search over their content.
│   │   │   │   │   └── sessionEntries.ts         Merges agent sessions, chats and search hits into the one list the phone shows.
│   │   │   │   ├── thread/                       ?
│   │   │   │   │   ├── ThreadConversation.tsx    An agent's conversation on the phone: live transcript, questions it asks, message field and model choice.
│   │   │   │   │   ├── ThreadModelPicker.tsx     Lets the phone user choose the model an agent thread runs on, grouped by harness.
│   │   │   │   │   ├── ThreadRequests.tsx        Cards on the phone for what an agent is waiting on: its questions to the user and its requests for secrets.
│   │   │   │   │   ├── TranscriptList.tsx        The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items.
│   │   │   │   │   └── transcriptParts.tsx       How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.
│   │   │   │   └── workbench/                    ?
│   │   │   │       ├── DocumentChatSheet.tsx     The chat about a workbench document on the phone, as a sheet that slides over the document.
│   │   │   │       ├── DocumentScreen.tsx        The phone's page for one workbench document: Markdown or the built LaTeX PDF, read-only, with its chat.
│   │   │   │       └── WorkbenchList.tsx         The phone's list of workbench documents, Markdown and LaTeX, grouped by project.
│   │   │   ├── navigation/                       The app's navigation chrome: sidebar with project and code trees, tab strip and pickers, top bar and usage dashboard.
│   │   │   │   ├── ArchiveSelector.tsx           Sidebar header popover that lists all projects and directories and restores archived ones.
│   │   │   │   ├── BranchContext.tsx             Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them.
│   │   │   │   ├── ChatBranchPreview.tsx         Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch.
│   │   │   │   ├── FileMountPicker.tsx           Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link.
│   │   │   │   ├── ProviderUsage.tsx             Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset.
│   │   │   │   ├── Sidebar.tsx                   The app's left sidebar: one tree of projects, chats, files and code folders, plus agent sessions and provider usage.
│   │   │   │   ├── SidebarContext.tsx            Shares whether the sidebar is open and how wide it is, remembered on this device.
│   │   │   │   ├── TabManager.tsx                Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.
│   │   │   │   ├── TabPicker.tsx                 The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs.
│   │   │   │   ├── TopBar.tsx                    The toolbar floating over the workspace, which shrinks its controls when they would cover the chat.
│   │   │   │   ├── TopBarSlots.tsx               Named places in the top bar into which a chat, editor or agent view renders its own controls.
│   │   │   │   ├── UsageDashboard.tsx            Dashboard of token use and cost over time, by provider, model, day and project.
│   │   │   │   ├── itemKinds.ts                  Defines, for each kind of thing a tab can show, how it is named and whether it counts as an open file.
│   │   │   │   ├── tabs.ts                       The rules for tabs, free of UI: where an item opens, what renames and deletions do to tabs, and how tabs are restored.
│   │   │   │   ├── useArchivedDirectories.ts     Remembers which code folders the user archived out of the sidebar, on this device.
│   │   │   │   ├── useCodeMounts.ts              Collects what the sidebar shows about code folders: files, git worktrees, git status and agent sessions.
│   │   │   │   ├── useDeleteChat.ts              Deletes a chat together with all its branches, with time to undo.
│   │   │   │   ├── useFileRename.ts              Renames a file from its sidebar row, whether it belongs to a project or lies in a mounted folder.
│   │   │   │   ├── useGitStatus.ts               Tells the sidebar which files in mounted folders have uncommitted git changes, and which folders contain them.
│   │   │   │   ├── useProjectActions.ts          Renames, archives and deletes projects from their sidebar rows.
│   │   │   │   ├── useWorkspaceDocuments.ts      Lists each project's files and the loose notes for the sidebar, and creates, moves, uploads and deletes them.
│   │   │   │   ├── useWorkspaceSwitch.ts         Tracks which tab is in front and keeps the previous one visible while the two cross-fade.
│   │   │   │   ├── useWorktrees.tsx              Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar.
│   │   │   │   └── workspaceTree.ts              Builds the rows of the sidebar's tree: projects with chats, canvases and files, and code folders with sessions.
│   │   │   ├── notebook/                         ?
│   │   │   │   ├── NotebookDocument.tsx          Mount point of the notebook editor in a tab: loads it on demand and keeps it alive when the file is renamed.
│   │   │   │   ├── NotebookEditor.tsx            The notebook editor: JupyterLab's notebook panel wired to the app's files, kernels, theme and toolbar.
│   │   │   │   ├── NotebookToolbar.tsx           The notebook's controls in the app's top bar: run, interrupt, restart, add cell and the kernel picker.
│   │   │   │   ├── empty.css                     Empty stylesheet that stands in for the Jupyter packages' stylesheets the notebook editor does not use.
│   │   │   │   ├── markdownRenderer.tsx          Renders markdown cells and outputs of a notebook with the app's own markdown pipeline instead of JupyterLab's.
│   │   │   │   ├── notebook-theme.css            Gives the notebook editor the app's look: maps app colors and fonts onto JupyterLab's and hides unused chrome.
│   │   │   │   ├── notebookSync.ts               Reads and writes notebook file text, and merges a change made on disk into the notebook open in the editor.
│   │   │   │   ├── notebookText.ts               Converts a notebook to one plain text with `# %%` cell markers for Neovim, and applies edited text back.
│   │   │   │   ├── notebookTextStore.ts          Links an open notebook to its Neovim session: pushes the notebook's text out and takes saved text back in.
│   │   │   │   ├── serviceManager.ts             Connects the Jupyter client library to the backend's Jupyter proxy, for kernels and their sockets.
│   │   │   │   ├── syntaxHighlight.ts            Colors code in notebook cells after the user's Neovim scheme, beyond what JupyterLab's highlighter can tell apart.
│   │   │   │   ├── turbopack/                    ?
│   │   │   │   │   ├── emptyStylesheetLoader.cjs  Turbopack loader that empties the Jupyter packages' stylesheets the notebook editor does not use.
│   │   │   │   │   ├── stylesheetLoader.cjs      Turbopack loader that turns a Jupyter stylesheet imported as text into a normal stylesheet of the page.
│   │   │   │   │   └── svgMarkupLoader.cjs       Turbopack loader that gives the Jupyter packages' scripts their svg icons as markup text.
│   │   │   │   ├── useKernelShutdown.ts          Stops a notebook's kernel once its last tab closes, for the whole app.
│   │   │   │   ├── useNotebookFile.ts            Loads a notebook file, saves the editor's changes to it and merges in changes others write to disk.
│   │   │   │   ├── useNotebookKernel.ts          Starts or reuses the kernel of an open notebook and lets the user switch to another environment.
│   │   │   │   └── webpackGlobals.ts             Declares a webpack global that the notebook library assigns, so it also loads under Turbopack.
│   │   │   ├── pi/                               ?
│   │   │   │   ├── AgentLine.tsx                 One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent's window on click.
│   │   │   │   ├── BrainstormCards.tsx           Cards for brainstorm ideas, plans and fast-lane tasks, plus the editable record pieces that documents and inbox reuse.
│   │   │   │   ├── BrainstormDiffNotice.tsx      Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card.
│   │   │   │   ├── BrainstormDocument.tsx        Full page for one brainstorm idea or plan, shown in the factory panel in place of the card list.
│   │   │   │   ├── BrowserPanel.tsx              File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input.
│   │   │   │   ├── BtwPanel.tsx                  File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed.
│   │   │   │   ├── ContextUsagePopover.tsx       Popover on the top bar's context readout that breaks down what fills a thread's context window.
│   │   │   │   ├── DecideInbox.tsx               Inbox in the factory panel of everything that waits on the owner; each row expands to the control that answers it.
│   │   │   │   ├── DecidedForYou.tsx             List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction.
│   │   │   │   ├── FactoryCard.tsx               Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan.
│   │   │   │   ├── FactoryDocs.tsx               Docs tab of the factory panel: which parts of the repository map an agent of a given role loads, with token counts.
│   │   │   │   ├── FactoryNotices.tsx            Shows the agent factory's notices in a session's transcript, as a factory event card or as plain text.
│   │   │   │   ├── FactoryRelease.tsx            Indicator in the factory panel that the running factory is behind its master branch, with a button to promote it.
│   │   │   │   ├── FactorySidebar.tsx            The factory panel beside a session: tabs for its plans, wave analytics and the docs its agents load.
│   │   │   │   ├── FactoryTool.tsx               Shows an agent's calls to the agent factory in the transcript, and supplies the collapsible row other tools reuse
│   │   │   │   ├── FoldedContext.tsx             Works out which conversation turns an agent folded out of its context and draws the row that stands in for them
│   │   │   │   ├── InjectedContext.tsx           Draws the thin transcript line for text the system put into an agent's context, such as an ended background process
│   │   │   │   ├── InsightBlockers.tsx           Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log
│   │   │   │   ├── InsightCharts.tsx             Small hand-drawn chart kit for the factory's Analytics tab: bars, box plots, stacked bars and trends
│   │   │   │   ├── InsightContext.tsx            Analytics views of what fills each agent role's context and what orchestrating the work costs
│   │   │   │   ├── InsightRuntime.tsx            Analytics views of where the factory's running time went and how many agents worked in parallel
│   │   │   │   ├── InsightSpecifications.tsx     Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took
│   │   │   │   ├── InsightSwimlanes.tsx          Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role
│   │   │   │   ├── LegacySessionTab.tsx          Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript
│   │   │   │   ├── MemoryTool.tsx                Shows an agent's reads and changes of its long-term memory as readable rows in the transcript
│   │   │   │   ├── PiComposer.tsx                The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions
│   │   │   │   ├── PiSearchBar.tsx               Small bar above a thread's transcript for stepping through search hits and clearing the search
│   │   │   │   ├── PiSessionPicker.tsx           The Alt+A panel to find, preview, open, archive and delete the user's coding-agent sessions
│   │   │   │   ├── PiTab.tsx                     The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one
│   │   │   │   ├── PiTopBar.tsx                  Header controls of an agent thread: harness, model and thinking pickers, context use, cost and running agents
│   │   │   │   ├── PiWorkspacePicker.tsx         Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread.
│   │   │   │   ├── PlanTree.tsx                  Draws a factory plan's card as a tree of branches, tasks and agents with their status, token use and timeline bars.
│   │   │   │   ├── PreviewAppView.tsx            Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad.
│   │   │   │   ├── PrunedContext.tsx             Shows which tool calls were pruned from the model's context and lets the user bring them back into view.
│   │   │   │   ├── RepoWiki.tsx                  Wiki view of a repository's .docs folder: a page tree beside the selected page rendered as markdown.
│   │   │   │   ├── SessionCard.tsx               Shows one agent session as a compact card: status dot, title, age, folder and worktree.
│   │   │   │   ├── SessionInbox.tsx              The sidebar's inbox: sessions waiting for the user or changed within the last hour, each with an archive button.
│   │   │   │   ├── ShellNotices.tsx              Shows the end of an agent's background shell session as one line in the transcript, and hides successful ones.
│   │   │   │   ├── ShellOutput.tsx               Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output.
│   │   │   │   ├── SubagentMessages.tsx          Shows messages from subagents and other sessions in the transcript as folded one-line cards.
│   │   │   │   ├── SubagentRoster.tsx            List of a thread's subagents above the composer: what each is doing, its cost and time, and its output on demand.
│   │   │   │   ├── ThreadPreviewPanel.tsx        The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running.
│   │   │   │   ├── ThreadTranscript.tsx          Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness.
│   │   │   │   ├── ThreadView.tsx                The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel.
│   │   │   │   ├── ThreadWidgets.tsx             Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel.
│   │   │   │   ├── ThreadWorkspaceControls.tsx   Branch button in a thread's composer row: shows its git workspace's state and the review, merge and rename actions
│   │   │   │   ├── VideoPreview.tsx              Shows the video frames a model was given for a pasted video, with their times and the file's metadata
│   │   │   │   ├── WaveAnalytics.tsx             Analytics tab of the Factory sidebar: where the factory's money and time went, for all waves or a single one
│   │   │   │   ├── agentWindow.ts                Lets any view open a factory agent's floating window by the agent's handle, through a React context
│   │   │   │   ├── brainstormDocument.ts         Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists
│   │   │   │   ├── brainstormOverview.ts         Turns a repository's brainstorm records into the idea and plan cards of the Brainstorm tab, sorted into status sections
│   │   │   │   ├── btw.ts                        Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread
│   │   │   │   ├── composerInput.ts              Decides what a message typed to a Pi agent means and suggests `/` commands and `@` files while typing
│   │   │   │   ├── contextUsage.ts               Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar
│   │   │   │   ├── decideInbox.ts                Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar
│   │   │   │   ├── factoryCard.ts                Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs
│   │   │   │   ├── factoryDetail.ts              Writes the markdown shown in the factory's agent windows: orchestrators, reviewers, plans and scouts
│   │   │   │   ├── factoryView.tsx               Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card
│   │   │   │   ├── fastLaneCards.ts              Builds the Plans tab's cards for single factory tasks started outside a plan, as building or landed
│   │   │   │   ├── mapAgentView.ts               Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts
│   │   │   │   ├── notifications.ts              Raises desktop notifications when an agent thread finishes, fails or waits for the user's answer
│   │   │   │   ├── openFile.tsx                  Opens the file an agent thread's `/files` command picked in the tab's file panel, and shows it as a transcript row
│   │   │   │   ├── planTree.ts                   Builds a plan card's tree of specifications, tasks and agents with their status, timing, tokens and cost
│   │   │   │   ├── renderers.ts                  Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript.
│   │   │   │   ├── repoWiki.ts                   Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder.
│   │   │   │   ├── searchFocus.ts                Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.
│   │   │   │   ├── sortedByValue.ts              Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables.
│   │   │   │   ├── subagents.ts                  Turns a thread's items into the list of subagents it started, with their status, cost, times and details.
│   │   │   │   ├── types.ts                      Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them.
│   │   │   │   ├── useBrainstorm.ts              Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions.
│   │   │   │   ├── useFastLaneTasks.ts           Loads a repository's fast-lane factory tasks for the Plans tab and keeps them current.
│   │   │   │   ├── usePiSidebar.tsx              Builds the sidebar's Sessions folders: which agent sessions belong to a repository, their status, pins and deletes.
│   │   │   │   ├── useSessionWaves.ts            Loads the factory work of one agent session: its waves, plans, agents and brainstorm, for the Factory panel.
│   │   │   │   ├── useSkillCommands.ts           Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library.
│   │   │   │   ├── useThreadBrowser.tsx          Shows the web browser an agent is using as a live panel tab that the user can watch and take control of.
│   │   │   │   ├── useThreadContextBreakdown.ts  Loads what fills an agent thread's context window, for the popover in the top bar.
│   │   │   │   ├── useThreadFactory.tsx          Connects an agent thread to the agent factory: its Factory panel, the top bar's button, active agents and cost.
│   │   │   │   ├── useThreadPreview.tsx          Shows the running preview of a thread's code changes in a panel tab or as a whole-window app.
│   │   │   │   ├── useThreadRoster.tsx           Shows the subagents an agent thread started and fetches the details of the one the user inspects.
│   │   │   │   ├── useThreadSideQuestion.tsx     Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched.
│   │   │   │   ├── useThreadSubagents.ts         Gives the current list of subagents of one live agent thread.
│   │   │   │   ├── useThreadTurnActions.ts       Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again.
│   │   │   │   ├── useThreadWorkspace.tsx        Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes.
│   │   │   │   └── waveAnalytics.ts              Defines the columns, cell texts and sorting of the table showing what each agent of a factory wave used and cost.
│   │   │   ├── plugins/                          ?
│   │   │   │   ├── HtmlPage.tsx                  Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions.
│   │   │   │   ├── LazyPlugin.ts                 Loads the plugin tab only when one is first opened, so no plugin code is in the start page's bundle.
│   │   │   │   ├── PluginTab.tsx                 The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change.
│   │   │   │   └── hostApi.ts                    Defines what a plugin's React page can import from the app, and runs the page's compiled code.
│   │   │   ├── projects/                         ?
│   │   │   │   ├── LazyProjectDashboard.ts       Loads the project board only when it is first opened, to keep it out of the start page's bundle.
│   │   │   │   └── ProjectDashboard.tsx          A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done.
│   │   │   ├── settings/                         ?
│   │   │   │   ├── LazySettings.ts               ?
│   │   │   │   ├── ModelDropdown.tsx             The model picker popover of chats and agent threads, with provider tabs, a harness switcher and Manage models.
│   │   │   │   ├── ModelSettingsPanel.tsx        ?
│   │   │   │   ├── ParamSlider.tsx               ?
│   │   │   │   ├── PiPackageGallery.tsx          Pi package gallery of npm packages, see below; registry requests go to npm directly, outside the data layer.
│   │   │   │   ├── PromptEditor.tsx              Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion.
│   │   │   │   ├── ReasoningSelector.tsx         The reasoning effort selector and the levels each model accepts.
│   │   │   │   ├── ServerAddress.tsx             The desktop app's server address and mode (contracts desktop-app, desktop-mode): the first-start prompt shown instead…
│   │   │   │   ├── SettingsMenu.tsx              The sidebar's settings popover: system prompt, Deep Research tuning, display switches, the desktop app's server…
│   │   │   │   ├── ThemeToggle.tsx               Light/dark theme toggle: the per-user `theme` setting.
│   │   │   │   ├── useCompactLabel.ts            ?
│   │   │   │   └── useModelSettings.tsx          State of the model admin view, kept for the dropdown's lifetime, and its save error line.
│   │   │   ├── sharing/                          ?
│   │   │   │   ├── ShareButton.tsx               The share panel of one resource: create, copy, replace or revoke its link.
│   │   │   │   └── useSharedResource.ts          What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.
│   │   │   ├── threads/                          ?
│   │   │   │   ├── SecretRequestCard.tsx         One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests").
│   │   │   │   ├── renderers.ts                  Registry of renderers for a thread's harness items and UI-only parts, read by the Pi transcript.
│   │   │   │   ├── threadLists.ts                React bindings of the user's thread lists and the harness catalog (`@/lib/client`'s `state/threadLists.ts`).
│   │   │   │   ├── threadSessions.ts             React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the rows of a filter, kept live while…
│   │   │   │   ├── threadUsage.ts                React binding of a thread's usage readout (`@/lib/client`'s `state/threadUsage.ts`): its token and cost sums.
│   │   │   │   ├── threadWorkspace.ts            React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract…
│   │   │   │   ├── useThread.ts                  A view's hold on one agent thread: its live summary and transcript (`@/lib/client`'s `state/liveThread.ts`) plus the…
│   │   │   │   ├── useThreadFollowUps.ts         Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds…
│   │   │   │   ├── useThreadReviewTarget.ts      Offers the user's threads working in a diff's folder as targets to send a review to, newest created first.
│   │   │   │   ├── useThreadSecrets.ts           The open secret requests of one agent thread (contract thread-view, "Secret requests"), for `SecretRequestCard`.
│   │   │   │   └── useThreadShell.ts             A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the…
│   │   │   └── workbench/                        ?
│   │   │       ├── DocumentChat.tsx              The chat panel of a workbench file or viewed file: the docked `ThreadView` of the file's thread below a header holding…
│   │   │       ├── FileChat.tsx                  The chat of a file its owner only views (a PDF, a canvas): the file is prepared, then its thread shows in…
│   │   │       ├── LazyWorkbench.ts              ?
│   │   │       ├── MarkdownWorkbench.tsx         ?
│   │   │       ├── NotebookWorkbench.tsx         A notebook (`.ipynb`) in the workbench: the notebook view, optionally a Neovim buffer of its percent text, and the Pi…
│   │   │       ├── Workbench.tsx                 The desktop workbench frame for one file or LaTeX project: Neovim, the rendered pane the owner draws and the Pi chat…
│   │   │       ├── WorkbenchChat.tsx             A workbench's chat drawer: its thread (`useDocumentChat`, opened only while the drawer is open) and quotes into the…
│   │   │       ├── WorkbenchFrame.tsx            ?
│   │   │       ├── WorkbenchSplit.tsx            The workbench's editor/render split: view choice, pane layout, page-edge resize handles and the view switch.
│   │   │       ├── pages.ts                      The pages of the split view, the one source of their look.
│   │   │       ├── quote.ts                      ?
│   │   │       ├── usePreparedWorkbench.ts       Prepares workbench files on disk, asking the backend once per item across double effects and remounts.
│   │   │       └── useWorkbenchNotice.ts         ?
│   │   ├── hooks/                                ?
│   │   │   ├── useAsyncAction.ts                 ?
│   │   │   ├── useBusyCount.ts                   ?
│   │   │   ├── useConnectionState.ts             The data layer's connection health for React: what the ambient indicators show and composers block on.
│   │   │   ├── useDebouncedSave.ts               ?
│   │   │   ├── useDebouncedSearch.ts             ?
│   │   │   ├── useDebouncedValue.ts              ?
│   │   │   ├── useDocumentChat.ts                One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF…
│   │   │   ├── useElementSize.ts                 ?
│   │   │   ├── useEscapeLayer.ts                 ?
│   │   │   ├── useEventListener.ts               ?
│   │   │   ├── useFollowFiles.ts                 Calls back with every changed file of a watch set: disk files through the file watch, stored keys through the change…
│   │   │   ├── useFrameOverSlot.ts               ?
│   │   │   ├── useLatestRequest.ts               ?
│   │   │   ├── useLatexBuild.ts                  Builds a LaTeX project's root on demand and whenever a file in its folder changes; builds never overlap. Shared by the…
│   │   │   ├── useLoadWhile.ts                   ?
│   │   │   ├── useLoaded.ts                      ?
│   │   │   ├── useModeLabel.ts                   ?
│   │   │   ├── useNowMs.ts                       ?
│   │   │   ├── useOutsidePress.ts                ?
│   │   │   ├── usePolling.ts                     ?
│   │   │   ├── useRequiredContext.ts             ?
│   │   │   ├── useResetOnChange.ts               ?
│   │   │   ├── useResource.ts                    The one module binding shared client resources to components: load-once (startup or quiet) and load-on-mount reads.
│   │   │   ├── useRootFileDocument.ts            Load, edit, save and follow one file the backend serves, through a codec for its text.
│   │   │   ├── useSelectionAction.ts             ?
│   │   │   ├── useSpeechInput.ts                 Speech input: cuts the microphone stream at pauses and transcribes each segment once.
│   │   │   ├── useStore.ts                       ?
│   │   │   ├── useStoredJson.ts                  ?
│   │   │   ├── useStoredString.ts                ?
│   │   │   ├── useThemeName.ts                   ?
│   │   │   ├── useTwoFingerGesture.ts            ?
│   │   │   ├── useUndoRedoKeys.ts                ?
│   │   │   └── useViewportReframe.ts             ?
│   │   ├── lib/                                  ?
│   │   │   ├── ambientCanvas.ts                  The canvas the app background draws on, for windows that show the same picture (`AmbientCopy`).
│   │   │   ├── canvasExport.ts                   Renders a canvas (strokes, highlights and embedded images) to a PNG for export.
│   │   │   ├── canvasRender.ts                   Renders canvases to JPEG with their image frames, for screenshots, PDF export and attaching a canvas to a chat.
│   │   │   ├── chatTurn.ts                       The UI-free half of a chat turn, shared by the desktop chat (`features/chat/chatStore.ts`) and the phone's chat session…
│   │   │   ├── client/                           ?
│   │   │   │   ├── api/                          ?
│   │   │   │   │   ├── architecture.ts           Architecture model routes under /api/architecture, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── canvases.ts               Canvas snapshot and mutation routes, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── chat.ts                   Chat stream and chat history routes.
│   │   │   │   │   ├── decisions.ts              Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route.
│   │   │   │   │   ├── documents.ts              Project document routes under /api/documents, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── factory.ts                Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task diffs…
│   │   │   │   │   ├── fileroots.ts              File root routes under /api/fileroots (and the file viewer's text read), typed by the backend's schema through…
│   │   │   │   │   ├── git.ts                    Git worktree and diff routes of mounted file roots, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── index.ts                  The HTTP API of the backend, one module per route family: an `export` in a domain file is public, request helpers live…
│   │   │   │   │   ├── jupyter.ts                Jupyter notebook kernel routes.
│   │   │   │   │   ├── latex.ts                  LaTeX build, SyncTeX and template routes, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── memory.ts                 The host's user memory through the backend relay `/api/pi/memory/*` (contract user-memory-wiring); typed by the…
│   │   │   │   │   ├── models.ts                 Model catalog, model settings and prompt routes.
│   │   │   │   │   ├── pi.ts                     Pi agent routes: repositories, `@` completion, pasted videos, Pi packages and genai-host settings…
│   │   │   │   │   ├── plugins.ts                A project's plugins (`/api/plugins`): their list, a plugin's page and its actions.
│   │   │   │   │   ├── projects.ts               Project, kanban card and project tab routes under /api/projects, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── references.ts             Live chat references: attach any app or disk file by path, re-read on every send, and write a text reference back to…
│   │   │   │   │   ├── shareLinks.ts             Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/<secret>` routes,…
│   │   │   │   │   ├── system.ts                 Backend config, user settings, provider usage, OCR stream, dictation and redeploy routes.
│   │   │   │   │   ├── threadWorkspace.ts        A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).
│   │   │   │   │   ├── threads.ts                Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their…
│   │   │   │   │   ├── uploads.ts                Chat upload routes under /files.
│   │   │   │   │   └── workbench.ts              Workbench preparation, chat and image routes (`backend/routes/workbench.py`, contract workbench-chat).
│   │   │   │   ├── http/                         ?
│   │   │   │   │   ├── bytes.ts                  Byte reads of URLs the backend handed out (raw files, PDFs, images, attachments, canvas export images).
│   │   │   │   │   ├── deviceId.ts               The per-install device id, kept in the platform's storage and sent as `X-Device-Id` on every request.
│   │   │   │   │   ├── request.ts                The layer's one HTTP client: `openapi-fetch` typed by the backend's schema (`generated/openapi.ts`), plus the transport…
│   │   │   │   │   ├── sse.ts                    Reads a `text/event-stream` response body into events, for the POST streams `EventSource` cannot open (chat, OCR).
│   │   │   │   │   └── streaming.ts              Decodes the chat stream's SSE events and folds them into the streamed assistant message.
│   │   │   │   ├── index.ts                      The frontend's UI-free data layer (contract client-data-layer): every feature reads and writes backend data only…
│   │   │   │   ├── setup.ts                      What the data layer needs from the platform it runs on (contract client-data-layer, "Setup"): the app installs one…
│   │   │   │   ├── state/                        Shared client-side resources and live state: thread lists, session rows, live transcripts, files, usage, workspaces.
│   │   │   │   │   ├── fileEvents.ts             In-page announcements of file moves, changes, removals and closes, merged with the change feed's document events from…
│   │   │   │   │   ├── liveThread.ts             One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.
│   │   │   │   │   ├── resource.ts               Shared store for backend values every mounted tab reads, e.g. the model catalog. Consumes one read function per value.…
│   │   │   │   │   ├── resources.ts              The user-global backend values every tab shows: models, prompts, provider usage, reasoning levels per model, whether…
│   │   │   │   │   ├── sessionRows.ts            Builds the rows of every Pi session list from the user's threads, with read marks and live list resources.
│   │   │   │   │   ├── threadLists.ts            Shared resource of the user's thread summaries by filter, plus thread creation and forking that re-read it.
│   │   │   │   │   ├── threadTypes.ts            The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from…
│   │   │   │   │   ├── threadUsage.ts            Usage readout (contract thread-view "Usage") as a shared resource: a thread's token sums.
│   │   │   │   │   ├── threadWorkspace.ts        A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread.
│   │   │   │   │   └── transcript.ts             Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine…
│   │   │   │   ├── streams/                      ?
│   │   │   │   │   ├── canvas.ts                 The canvas mutation stream (SSE `<canvas endpoint>/stream`): accepted mutation batches after a known revision.
│   │   │   │   │   ├── changes.ts                The change feed (SSE `/sync/stream`): every change to the user's documents and assets, resumed from the last applied…
│   │   │   │   │   ├── connection.ts             The shared core of every stream client (contract client-data-layer, "Streams" and "Connection state"): reconnect with…
│   │   │   │   │   ├── factoryChanges.ts         The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,…
│   │   │   │   │   ├── fileWatch.ts              The file watch socket (`WS /api/files/watch`): disk files the open views follow, announced through…
│   │   │   │   │   ├── pluginLive.ts             The live socket of one open plugin page (`WS /api/plugins/{slug}/{name}/live`): it keeps the plugin's server running…
│   │   │   │   │   ├── threadBrowser.ts          A thread's browser stream (`WS /api/threads/{thread_id}/browser`, contract session-browser): the agent's Chrome as JPEG…
│   │   │   │   │   └── threadSocket.ts           The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched…
│   │   │   │   └── urls.ts                       URL builders for the backend: query strings, asset and media URLs, SSE streams and WebSocket endpoints.
│   │   │   ├── clientSetup.ts                    The browser and desktop app's `ClientPlatform` for the data layer `@/lib/client` (contract client-data-layer, "Setup"):…
│   │   │   ├── diff.ts                           ?
│   │   │   ├── domain/                           ?
│   │   │   │   ├── architecture.ts               Wire types for /api/architecture: the LikeC4 workspace the C4 service returns and the operations it accepts. The `.c4`…
│   │   │   │   ├── architecturePaths.ts          Path helpers for architecture windows (`graph/<slug>/<source>.c4`) and the entry a window opens by default.
│   │   │   │   ├── brainstorm.ts                 The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it, and what of it is…
│   │   │   │   ├── canvasAttachments.ts          Per-kind traits of canvas attachment windows: default size, fixed height, rename behaviour, export exclusion, titles.
│   │   │   │   ├── canvasDocument.ts             Canvas document model: frames, strokes, text notes, attachments, snapshot and mutation types, parse, apply and diff.
│   │   │   │   ├── decisions.ts                  Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): the…
│   │   │   │   ├── edgeRouting.ts                Connection routing with libavoid (WebAssembly, served from /libavoid.wasm): right-angled routes that keep clear of…
│   │   │   │   ├── factory.ts                    The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost…
│   │   │   │   ├── factoryAnswers.ts             The one parser of the factory answers `waves.list`, `brainstorm.get`, `plans.get`, `insights`, `release.status`,…
│   │   │   │   ├── files.ts                      File-root wire types (aliases of the backend's schema) and the tree helpers that read them.
│   │   │   │   ├── histories.ts                  Saved-chat wire shapes of `/api/chat-histories`: aliases of the backend's generated schema.
│   │   │   │   ├── historyFile.ts                Split `slug/filename` (project chat) into parts. A bare filename has no slug.
│   │   │   │   ├── jupyter.ts                    Wire shapes of the Jupyter kernel routes (`/api/jupyter`): the frontend's names for the generated schema types…
│   │   │   │   ├── latex.ts                      Wire shapes of the LaTeX routes (`/api/latex`) and the workbench image paste: the frontend's names for the generated…
│   │   │   │   ├── memory.ts                     Shapes of the host's user memory (memory-store's user_memory plugin, contract user-memory-plugin), served through the…
│   │   │   │   ├── memoryTool.ts                 The text of a memory tool call's row (`list_memories`, `read_memories`, `apply_memory_ops`), shared by the chat's tool…
│   │   │   │   ├── pairs.ts                      ?
│   │   │   │   ├── projects.ts                   Project wire types (aliases of the backend's schema, a few fields narrowed for the UI) and project lookups.
│   │   │   │   ├── threads.ts                    Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.
│   │   │   │   ├── types.ts                      The frontend's shared domain types: chat usage and messages, model catalogs, workspace views (Pi) and the shapes the…
│   │   │   │   ├── usageReport.ts                Usage dashboard report, the shape `GET /api/threads/usage/report` returns (`src/lib/usage_report.py`). Adapted from…
│   │   │   │   ├── viewport.ts                   ?
│   │   │   │   └── workbench.ts                  Decides which files open in the workbench: .tex/.bib/.sty/.cls are LaTeX, .md is Markdown, notes excluded.
│   │   │   ├── download.ts                       Saves a generated file (PDF, Markdown) to the user's device, in the browser and in the desktop app alike.
│   │   │   ├── drawing.ts                        Freehand ink shared by every canvas surface (desktop editor, PDF annotations, phone viewer, exports): stroke data,…
│   │   │   ├── factory-answers/                  ?
│   │   │   │   ├── actions.json                  ?
│   │   │   │   ├── answer-samples.ts             Generated by scripts/sync-factory-answers.sh from agent-factory 271608134dce78aef5707424fee8c6217c8a1dbf…
│   │   │   │   └── answers.ts                    Generated by scripts/sync-factory-answers.sh from agent-factory 271608134dce78aef5707424fee8c6217c8a1dbf…
│   │   │   ├── fileLinks.ts                      Local file links in agent answers, after kahme247/ompweb `lib/file-links.ts` (MIT, Copyright (c) 2026 agegr).
│   │   │   ├── fuzzy.ts                          ?
│   │   │   ├── latexBuildQueue.ts                Serializes LaTeX builds: one at a time, extra triggers during a build collapse into one follow-up (used by…
│   │   │   ├── models.ts                         Model selector helpers: Pi gateway ids, catalog offerings, display names, provider order and reasoning levels.
│   │   │   ├── palette.ts                        Fallback colors for `readToken` where no CSS custom property resolves (canvas fills, exports).
│   │   │   ├── pathTree.ts                       Compressed path-prefix tree over path segments, for browsing flat filepaths as directories. Chains of directories with…
│   │   │   ├── paths.ts                          Return the last segment of a slash-separated path.
│   │   │   ├── platform/                         ?
│   │   │   │   ├── browser.ts                    The browser platform, and the Web API helpers the desktop platform shares with it.
│   │   │   │   ├── desktop.ts                    The Tauri desktop platform, over the globals Tauri injects (no `@tauri-apps/*` package, contract desktop-app).
│   │   │   │   └── index.ts                      The frontend's one platform seam: the browser or the Tauri desktop app, resolved once at module load.
│   │   │   ├── pointer.ts                        Pointer drag helpers: following the pointer on window, and capturing it on a drag handle.
│   │   │   ├── retryImport.ts                    Lazy chunk loading that survives a rebuild: while the dev server recompiles (or a deploy swaps chunks) a chunk request…
│   │   │   ├── settings/                         ?
│   │   │   │   ├── deviceSettings.ts             Per-device settings: the one registry of settings that belong to this browser (layout, open folders), kept in…
│   │   │   │   └── userSettings.ts               The registry of per-user settings synced to the server, with their frontend defaults and legacy local-storage migration.
│   │   │   ├── storage.ts                        Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage).
│   │   │   ├── store.ts                          One value with listeners: `set` replaces it and calls every subscriber before it returns.
│   │   │   ├── themeTransition.ts                Color switches share one document, even when several workspace tabs are mounted.
│   │   │   ├── toolCalls.ts                      Reads tool-call records into the payload each renderer needs; the one place that knows tool names and their detail keys.
│   │   │   ├── utils.ts                          Small shared UI helpers: class-name merge, key checks, elapsed time, error-to-text conversion and set toggling.
│   │   │   └── workbenchLead.ts                  The file lead of a workbench chat (contract workbench-chat): the lines that name a chat's file to its thread, when a…
│   │   ├── mathjax.d.ts                          Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types.
│   │   ├── next-env.d.ts                         Next.js's type references for the frontend, marked as not to be edited by hand.
│   │   ├── next.config.mjs                       Build and dev-server configuration of the web frontend, exported as static files without a Node server.
│   │   ├── package.json                          Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands.
│   │   ├── packages/                             ?
│   │   │   └── chat-ui/                          ?
│   │   │       ├── package.json                  ?
│   │   │       └── src/                          ?
│   │   │           ├── CodeBlock.tsx             ?
│   │   │           ├── MarkmapDiagram.tsx        ?
│   │   │           ├── MermaidDiagram.tsx        ?
│   │   │           ├── Turn.tsx                  ?
│   │   │           ├── code.css                  Fenced code and diagrams of @gigachad/chat-ui (`CodeBlock`, `MermaidDiagram`, `MarkmapDiagram`).
│   │   │           ├── diagramPalette.ts         Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid can't parse oklch() and…
│   │   │           ├── grammars/                 ?
│   │   │           │   └── likec4.tmLanguage.json  ?
│   │   │           ├── hints.css                 Click hint labels (`hints.ts`). Reads the host's role tokens (--surface-elevated, --ink, --ink-faint, --divider,…
│   │   │           ├── hints.ts                  Keyboard click hints, like Vimium's `f`: label every visible clickable, typing a label activates it.
│   │   │           ├── index.ts                  ?
│   │   │           ├── listEditing.ts            Enter and Tab in a markdown list, shared by every text input that edits markdown (textareas here, the composer's…
│   │   │           ├── markdown.css              Prose presentation of @gigachad/chat-ui.
│   │   │           ├── modules.d.ts              ?
│   │   │           ├── palette.css               gigachad-bot's role colors per mode, the one place their values live.
│   │   │           ├── previewHead.ts            ?
│   │   │           ├── scheme.css                Fallback copy of the oh-lucy-evening scheme (Neovim/Pi), for installs without ~/.os. Edited by hand, no generator. With…
│   │   │           ├── schemeTheme.ts            Shiki theme of the code blocks: TextMate scopes on the color scheme's syntax roles (`--nb-syn-*`), the ones Neovim and…
│   │   │           ├── selectionToMarkdown.ts    ?
│   │   │           ├── shikiBundle.ts            Shiki with every grammar and theme the code blocks use: one chunk `syntaxHighlighting` loads on the first highlight,…
│   │   │           ├── syntaxHighlighting.ts     ?
│   │   │           ├── turn.css                  Q&A turn cards (`Turn.tsx`), the one definition gigachad-bot's chat renders.
│   │   │           ├── useCopyFeedback.ts        ?
│   │   │           └── useHighlightedHtml.ts     ?
│   │   ├── postcss.config.mjs                    Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin.
│   │   ├── public/                               ?
│   │   │   └── manifest.webmanifest              ?
│   │   ├── tsconfig.json                         TypeScript settings of the web frontend, including the import aliases for in-repo packages.
│   │   ├── vitest.config.ts                      Configures the frontend's unit tests: simulated browser, shared setup file and import aliases.
│   │   └── vitest.setup.ts                       Prepares every frontend test: sets up the data layer, disables animations, resets shared state, fills jsdom gaps.
│   └── lib/                                      The backend's libraries: storage, model calls, agent threads, factory access, previews, files and documents.
│       ├── agent_sandbox_adapter.py              Adapt native sandbox calls to Gigachad's asynchronous runner seam.
│       ├── app_slots.py                          App slots: a pool of warm, running applications whose code is switched to whichever worktree claims one.
│       ├── architecture_service.py               Validated architecture writes: read the workspace, apply through the C4 service, commit, retry on a lost race.
│       ├── architecture_workspace.py             Storage for LikeC4 architecture workspaces.
│       ├── asset_store.py                        PostgreSQL storage for binary application state (uploads, PDFs, drawings).
│       ├── async_utils.py                        Bridges from blocking code to asyncio.
│       ├── atomic_write.py                       Replace a file in one rename, so a reader sees the old content or the whole new one, never half a file.
│       ├── attachment_materialize.py             Shared attach/parse core for the documents/files/file_roots routes.
│       ├── attachments.py                        Chat attachments: uploads with their parsed-markdown sidecars, and mounted files attached as live references.
│       ├── c4_service.py                         Client for the loopback LikeC4 service in ``src/c4`` (parsing, layout, surgical edits).
│       ├── canvas_store.py                       Transactional authority for collaborative ``.canvas`` mutation batches.
│       ├── changes.py                            Per-user change log: `UserScope` (pool, user, device) writes rows, `latest_changes` and `head_cursor` read them for…
│       ├── chat_cleanup.py                       Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state.
│       ├── chat_store.py                         Single seam for all chat-file I/O, validation, indexing, and cleanup.
│       ├── clock.py                              Shared timestamp helpers.
│       ├── completions.py                        Chat completions through genai-host's OpenAI-compatible gateway, the one path every backend model call takes.
│       ├── data_store.py                         Backend-neutral storage for application-owned data.
│       ├── database_copy.py                      Copies a PostgreSQL database under a new name on its own server.
│       ├── db_schema.py                          Apply checksum-protected PostgreSQL schema steps.
│       ├── decision_asks.py                      Decision asks and "Decided for you" entries: their store, validation and delivery (contract decision-asks-api).
│       ├── disk_files.py                         Writes of file-root files that tell the user's other devices.
│       ├── document_library.py                   Helpers for document metadata and storage keys.
│       ├── document_service.py                   Where a stored document lives (the notes collection or one project's documents).
│       ├── engine.py                             The backend's one client of the agent engine: threads over pi-host's engine bridge.
│       ├── extract_queue.py                      Background MinerU extraction queue.
│       ├── factory_changes.py                    Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads).
│       ├── factory_cli.py                        Runs agent-factory's factory CLI actions for the backend; keeps no factory state.
│       ├── factory_images.py                     Images attached to a factory task's request or message, stored on the host where the coder's `read` tool opens them.
│       ├── factory_preview.py                    On-demand previews of a factory task's code, and where the browser reaches them.
│       ├── factory_revert.py                     Drop a merged factory task's code from its repository before the task is deleted.
│       ├── factory_sessions.py                   Background sweep that adopts settled terminal Pi sessions the engine lists as threads of the owner login's user.
│       ├── factory_task_code.py                  A factory task's code and diff, computed from the repo's refs instead of the core's worktree folder.
│       ├── file_roots.py                         Per-user registry of mounted file roots (folders) and validated access to files under them.
│       ├── file_roots_repository.py              Stores a user's file root list as vault_roots rows.
│       ├── file_walk.py                          Ignore-aware listing of a directory, as the file tree and the flat file lists show it.
│       ├── file_watch.py                         Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.
│       ├── genai_host.py                         Server-to-server client for genai-host, the Bun service that serves the completion gateway, the engine and the tool…
│       ├── git.py                                One way to run git: captured output, a timeout, and a locale-independent environment.
│       ├── git_diff.py                           Working-tree changes of a git directory, as the file list and unified patches the diff viewer shows.
│       ├── git_worktree.py                       Clones and their worktrees: clone, list, create, remove, and delete branches.
│       ├── host_access.py                        What logins with host access reach outside the file roots: the home directory minus credential stores.
│       ├── identity_store.py                     Database users and browser devices behind a trusted login.
│       ├── image_paths.py                        Resolve chat upload filenames into image payloads.
│       ├── json_docs.py                          JSON documents over a ``DataStore``: one reader with a fallback, one writer in the stored byte format.
│       ├── json_io.py                            The stored JSON byte format, shared by ``JsonDocs`` and atomic multi-document writes.
│       ├── jupyter.py                            Jupyter notebooks on the host: a private Jupyter Server, kernelspecs, one kernel per notebook, and the proxy to reach…
│       ├── jupyter_service.py                    The backend workers' side of the Jupyter service (`backend.jupyter_service`), over its Unix socket…
│       ├── latex.py                              ?
│       ├── latex_references.py                   Repoints the references a LaTeX project holds to a file that was renamed.
│       ├── latex_templates.py                    ?
│       ├── llm_json.py                           Extract JSON from chatty LLM responses.
│       ├── mime.py                               MIME types and image suffixes of stored and referenced document paths.
│       ├── mineru.py                             The MinerU PDF extraction engine.
│       ├── model_provider_store.py               User-managed model provider catalog and model defaults (small/vision) stored as YAML documents.
│       ├── naming.py                             Shared naming utilities.
│       ├── neovim_rpc.py                         Msgpack-RPC with a running Neovim, plus the Lua that bridges its `:w`, yanks and selections back to the caller.
│       ├── neovim_session.py                     Neovim in a PTY, editing private copies of documents.
│       ├── neovim_setup.lua                      ?
│       ├── ollama_models.py                      Installed Ollama chat models, served to chats through Pi as the custom provider `ollama`.
│       ├── os_theme.py                           Turns the user's desktop color scheme file into CSS variables that override the app's built-in colors.
│       ├── pi_models.py                          Pi as a model source: chats reach Pi's logins through genai-host's completion gateway.
│       ├── pi_models_json.py                     Locked read-change-write of Pi's models.json providers, the only thing the backend writes in Pi's agent dir.
│       ├── pi_pastes.py                          Videos pasted into a Pi composer, stored in the session folder's `.pi/pastes/` where the user's Pi extension…
│       ├── pi_session_files.py                   Read-only parser and lister of Pi and OMP session files: headers, facts, branch transcripts and images.
│       ├── plugin_runner.py                      Runs one plugin's `server.py` in its project's Python, and checks a plugin folder from the command line.
│       ├── plugin_service.py                     The backend workers' way to the one `lib.plugins.PluginHost`, which the plugin service (`backend.plugin_service`) runs.
│       ├── plugins.py                            Project plugins: folders that add a page, a server or both to one project.
│       ├── postgres_data_store.py                PostgreSQL implementation of the application DataStore contract.
│       ├── postgres_pool.py                      The process-wide PostgreSQL connection pool.
│       ├── preview_cleanup.py                    Live previews nobody uses end without anyone opening their thread: a background sweep stops the idle ones…
│       ├── process_owner.py                      Host processes the backend starts never outlive it: each carries its owner, which stops what is left of them.
│       ├── project_rename.py                     Rewrite stored references in one transaction: rename a project, or relocate one stored document to a new key or disk…
│       ├── project_store.py                      The project catalog: slug-named projects with kanban cards, chat tabs, files and an optional linked folder.
│       ├── prompt_store.py                       Prompt store backed by the database-native ``prompt`` namespace.
│       ├── prompts/                              ?
│       │   ├── __init__.py                       ?
│       │   └── non_user_prompts.py               ruff: noqa
│       ├── provider_usage.py                     Subscription quota usage of Pi's logins, read from genai-host's `/usage`.
│       ├── pty_process.py                        A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.
│       ├── reasoning_levels.py                   Which `reasoning_effort` levels a model accepts, read from the gateway's `/v1/models` `thinking_levels`.
│       ├── references.py                         What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more.
│       ├── repository_index.py                   Scans the home folder for where Pi sessions may start and keeps the host-wide list in the repositories table.
│       ├── research.py                           Configure and execute serialized GPT-Researcher runs, its chat models served by genai-host's gateway.
│       ├── sandbox_plot.py                       Create interactive Plotly figures through the fast or persistent sandbox path.
│       ├── sandbox_service.py                    Coordinate workspace snapshots and durable rich sandbox outputs.
│       ├── sandbox_store.py                      Persist chat-scoped sandbox metadata.
│       ├── secret_allow_list.py                  Reads the owner's secret allow list file (secrets.env) that pi-host's tools may use by name.
│       ├── share_links.py                        Share links: a revocable secret granting one stored resource of its owner to whoever holds it.
│       ├── storage_namespace.py                  Canonical database namespaces for application-owned artifacts.
│       ├── synctex.py                            ?
│       ├── tex_source.py                         ?
│       ├── text_merge.py                         Three-way text merge through `git merge-file`, conflicting hunks take the other side's text.
│       ├── thread_configs.py                     Each agent thread's configuration record (contract thread-config): its role name and its deviations.
│       ├── thread_imports.py                     Reads and serves the existing imported_threads records: threads made earlier from old Pi/OMP session files.
│       ├── thread_owners.py                      Records which user owns which agent thread (agent_threads), plus hidden-thread and adoption bookkeeping.
│       ├── thread_secrets.py                     Per-thread secret requests: store, answer by reference (bw/op CLI) or value, and resolution at use.
│       ├── thread_sends.py                       A user's message to an agent thread with everything gigachad does before its turn.
│       ├── thread_shell.py                       The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract…
│       ├── thread_tool_status.py                 Stores tool-server status lines of threads and relays their notices live over Postgres NOTIFY, never storing notices.
│       ├── thread_ui_parts.py                    UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.
│       ├── thread_workspaces.py                  Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.
│       ├── tool_context.py                       Request-owned settings and dependencies handed to one built-in tool call.
│       ├── toolcalling.py                        Offer, parse, dispatch, and answer with at most one tool call per turn.
│       ├── tools.py                              Bind Gigachad's built-in tools to the generic one-call runtime.
│       ├── ttl_cache.py                          A single value cached for a fixed number of seconds.
│       ├── upstream.py                           Shared HTTP plumbing of the server-to-server adapters (the factory engine, C4, the Jupyter Server).
│       ├── usage_report.py                       Token and cost usage across every harness's session files, for the usage dashboard.
│       ├── user_settings.py                      Per-user settings kept in the users.settings jsonb column; only values the user changed are stored.
│       ├── web_search.py                         Plan queries and retrieve citation-ready Brave evidence.
│       ├── wiki_links.py                         Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files.
│       ├── workbench/                            ?
│       │   ├── __init__.py                       Disk layout of workbench documents: one chat directory per kind, one folder per document inside it.
│       │   ├── links.py                          The agent threads linked to each workbench file or LaTeX project folder, one user's in `workbench/chats.json` (G4).
│       │   └── prompts.py                        The kinds of workbench chat, one per role `workbench-<kind>` (contract workbench-chat).
│       ├── workspace_follow_ups.py               Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).
│       └── workspace_preview.py                  Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery.
└── templates/                                    ?
    ├── latex/                                    ?
    │   ├── AGENTS.md                             ?
    │   ├── draft/                                ?
    │   │   ├── STYLE.md                          ?
    │   │   ├── beamerthemedraft.sty              ?
    │   │   ├── skeleton.tex                      ?
    │   │   └── template.toml                     ?
    │   ├── letter/                               ?
    │   │   ├── layout.lco                        ?
    │   │   ├── sender.lco                        ?
    │   │   ├── skeleton.tex                      ?
    │   │   └── template.toml                     ?
    │   ├── presentation/                         ?
    │   │   ├── STYLE.md                          ?
    │   │   ├── beamerthemepresentation.sty       ?
    │   │   ├── example.tex                       ?
    │   │   ├── primitives/                       ?
    │   │   │   ├── figures/                      ?
    │   │   │   │   ├── 01-fullbleed.tex          ?
    │   │   │   │   ├── 02-evidence.tex           ?
    │   │   │   │   ├── 03-annotated.tex          ?
    │   │   │   │   ├── 04-chart.tex              ?
    │   │   │   │   ├── 05-bars.tex               ?
    │   │   │   │   └── 06-figrow.tex             ?
    │   │   │   ├── numbers/                      ?
    │   │   │   │   ├── 01-hero.tex               ?
    │   │   │   │   ├── 02-keyfigures.tex         ?
    │   │   │   │   ├── 03-keyequation.tex        ?
    │   │   │   │   └── 04-equations.tex          ?
    │   │   │   ├── process/                      ?
    │   │   │   │   ├── 01-steps.tex              ?
    │   │   │   │   └── 02-gantt.tex              ?
    │   │   │   ├── tables/                       ?
    │   │   │   │   ├── 01-datatable.tex          ?
    │   │   │   │   └── 02-decision.tex           ?
    │   │   │   └── text/                         ?
    │   │   │       ├── 01-bullets.tex            ?
    │   │   │       ├── 02-cards.tex              ?
    │   │   │       ├── 03-statement.tex          ?
    │   │   │       └── 04-references.tex         ?
    │   │   ├── skeleton.tex                      ?
    │   │   └── template.toml                     ?
    │   └── render.py                             Render each template set's primitives into example.tex, build example.pdf and one preview PNG per primitive.
    ├── prompts/                                  ?
    │   ├── _blocks/                              ?
    │   │   ├── didactics.md                      ?
    │   │   ├── format-emoji.md                   ?
    │   │   ├── format-general.md                 ?
    │   │   └── wiki-style.md                     ?
    │   ├── _order                                ?
    │   ├── advisor.md                            ?
    │   ├── article.md                            ?
    │   ├── concept-in-depth.md                   ?
    │   ├── empty.md                              ?
    │   ├── feynman.md                            ?
    │   ├── quick-overview.md                     ?
    │   └── tutor.md                              ?
    └── workbench/                                ?
        ├── canvas.md                             ?
        ├── latex.md                              ?
        ├── markdown.md                           ?
        ├── notebook.md                           ?
        └── pdf.md                                ?
```

## Entry points

- [`.githooks/pre-commit`](map/.githooks/pre-commit.md) — Git runs it before each commit
- [`.github/workflows/desktop.yml`](map/.github/workflows/desktop.yml.md) — Desktop app release build
- [`AGENTS.md`](map/AGENTS.md.md) — Working rules and documentation index for agents
- [`README.md`](map/README.md.md) — Introduction and local setup for people
- [`deploy/gigachad-bot-genai-host.service`](map/deploy/gigachad-bot-genai-host.service.md) — Production genai-host service
- [`deploy/gigachad-bot-pi-engine.service`](map/deploy/gigachad-bot-pi-engine.service.md) — Pi engine service
- [`deploy/gigachad-bot-preview-gate.service`](map/deploy/gigachad-bot-preview-gate.service.md) — Production preview gate service
- [`deploy/gigachad-bot.service`](map/deploy/gigachad-bot.service.md) — Production backend service
- [`deploy/install-systemd-service.sh`](map/deploy/install-systemd-service.sh.md) — Production service installation, run by hand
- [`deploy/tailscale-serve.sh`](map/deploy/tailscale-serve.sh.md) — Tailnet access setup, run by hand
- [`factory/gates.sh`](map/factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](map/factory/preview.sh.md) — Review preview of a wave, called by the factory
- [`genai-host/src/engine/piService.ts`](map/genai-host/src/engine/piService.ts.md) — Pi engine keeper process
- [`genai-host/src/server.ts`](map/genai-host/src/server.ts.md) — genai-host service
- [`packages/agent-factory/package.json`](map/packages/agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension
- [`packages/agent-factory/scripts/answer-samples.ts`](map/packages/agent-factory/scripts/answer-samples.ts.md) — Command that regenerates the published sample answers
- [`packages/agent-factory/scripts/changed-tests.ts`](map/packages/agent-factory/scripts/changed-tests.ts.md) — Command that runs the factory package's tests, for gates and by hand
- [`packages/agent-factory/scripts/tool-sizes.ts`](map/packages/agent-factory/scripts/tool-sizes.ts.md) — Command that reports the size of the tool definitions per agent role
- [`packages/agent-factory/scripts/waves-list-sample.ts`](map/packages/agent-factory/scripts/waves-list-sample.ts.md) — Command that prints a sample waves listing for other repositories' tests
- [`packages/agent-factory/src/actions/factory-tool.ts`](map/packages/agent-factory/src/actions/factory-tool.ts.md) — The `factory` tool call of the supervisor and of a wave's orchestrator
- [`packages/agent-factory/src/actions/namespaces.ts`](map/packages/agent-factory/src/actions/namespaces.ts.md) — Every factory action, called by name with JSON parameters
- [`packages/agent-factory/src/agent-call.ts`](map/packages/agent-factory/src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/agents/scout-runner.ts`](map/packages/agent-factory/src/agents/scout-runner.ts.md) — Detached process of one scout: `bun scout-runner.ts <scout dir>`
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](map/packages/agent-factory/src/agents/tool-server-runner.ts.md) — Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client
- [`packages/agent-factory/src/cli.ts`](map/packages/agent-factory/src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/pi/factory-agent.ts`](map/packages/agent-factory/src/pi/factory-agent.ts.md) — Every factory agent's Pi process, loaded as its first extension
- [`packages/agent-factory/src/pi/index.ts`](map/packages/agent-factory/src/pi/index.ts.md) — The agent factory's extension in a Pi session, for users and coders
- [`packages/agent-factory/src/plan/architect-runner.ts`](map/packages/agent-factory/src/plan/architect-runner.ts.md) — Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](map/packages/agent-factory/src/pool/pi-slot-host-runner.ts.md) — Host process of one pi-slot: `bun pi-slot-host-runner.ts <slot dir> <host lock>`
- [`packages/agent-factory/src/release.ts`](map/packages/agent-factory/src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status <repo>`
- [`packages/agent-factory/src/task/runner.ts`](map/packages/agent-factory/src/task/runner.ts.md) — Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`
- [`packages/agent-factory/src/wave/gates-prove.ts`](map/packages/agent-factory/src/wave/gates-prove.ts.md) — Background process that runs one gate proof, started with the proof's id
- [`packages/agent-factory/src/wave/release-promotion.ts`](map/packages/agent-factory/src/wave/release-promotion.ts.md) — Background process that runs one promotion of the factory release
- [`packages/agent-factory/src/wave/wave-runner.ts`](map/packages/agent-factory/src/wave/wave-runner.ts.md) — The wave runner process: `bun wave-runner.ts <wave id>`, spawned detached by a poke of the wave
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](map/packages/agent-factory/src/workspace/target-moved-runner.ts.md) — Detached process that syncs all dependents of a moved target branch
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](map/packages/agent-factory/src/workspace/workspace-land-runner.ts.md) — Detached process of one workspace landing
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](map/packages/agent-factory/src/workspace/workspace-review-runner.ts.md) — Detached process of one workspace review
- [`packages/completion-bridge/src/conformance/index.ts`](map/packages/completion-bridge/src/conformance/index.ts.md) — Package entry `completion-bridge/conformance`: the suite an adapter's tests run
- [`packages/completion-bridge/src/index.ts`](map/packages/completion-bridge/src/index.ts.md) — Package entry `completion-bridge`: contract and routing
- [`packages/completion-bridge/src/omp/index.ts`](map/packages/completion-bridge/src/omp/index.ts.md) — Package entry `completion-bridge/omp`: creates the OMP adapter
- [`packages/completion-bridge/src/pi/index.ts`](map/packages/completion-bridge/src/pi/index.ts.md) — Package entry `completion-bridge/pi`: creates the Pi bridge
- [`packages/harness-bridge/src/conformance/index.ts`](map/packages/harness-bridge/src/conformance/index.ts.md) — `harness-bridge/conformance`: the test kit an engine adapter's own tests run
- [`packages/harness-bridge/src/index.ts`](map/packages/harness-bridge/src/index.ts.md) — Main entry of the package: the engine contract with the role, place and skill API
- [`packages/harness-bridge/src/pi/index.ts`](map/packages/harness-bridge/src/pi/index.ts.md) — Package entry `harness-bridge/pi`: `connectPi` opens the Pi engine
- [`packages/harness-bridge/src/pi/service/main.ts`](map/packages/harness-bridge/src/pi/service/main.ts.md) — Pi service process, launched detached by the engine's client
- [`packages/harness-bridge/src/tools/index.ts`](map/packages/harness-bridge/src/tools/index.ts.md) — The tool server kit, imported as `harness-bridge/tools`
- [`packages/memory-store/apps/repo-map-explorer/src/main.rs`](map/packages/memory-store/apps/repo-map-explorer/src/main.rs.md) — The repo-map explorer desktop app
- [`packages/memory-store/ts/cli/main.ts`](map/packages/memory-store/ts/cli/main.ts.md) — The `memory-store` command
- [`packages/memory-store/ts/index.ts`](map/packages/memory-store/ts/index.ts.md) — The memory-store library, imported as `memory-store`
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](map/packages/memory-store/ts/repo_map/analysis/worker.ts.md) — Parse worker thread, started by the worker pool
- [`packages/memory-store/ts/repo_map/cli.ts`](map/packages/memory-store/ts/repo_map/cli.ts.md) — The `repo-map` command line
- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](map/packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service.md) — Permanent map viewer service
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](map/packages/memory-store/ts/repo_map/visualize/client.ts.md) — Browser client of the map viewer
- [`packages/memory-store/ts/user_memory/index.ts`](map/packages/memory-store/ts/user_memory/index.ts.md) — Library entry `memory-store/user-memory`
- [`pi-extensions/files.ts`](map/pi-extensions/files.ts.md) — Pi command `/files`
- [`pi-extensions/tool-server-wake.ts`](map/pi-extensions/tool-server-wake.ts.md) — Pi extension, installed as a user extension of terminal Pi
- [`redeploy.sh`](map/redeploy.sh.md) — Production deploy
- [`roles/coding.role.md`](map/roles/coding.role.md.md) — Role `coding`, the default for threads in the Pi tab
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
- [`scripts/sync-factory-answers.sh`](map/scripts/sync-factory-answers.sh.md) — Command `scripts/sync-factory-answers.sh`
- [`skills/gigachad-plugin/SKILL.md`](map/skills/gigachad-plugin/SKILL.md.md) — Skill `gigachad-plugin`, loaded by the coding role
- [`src/backend/install_deps.py`](map/src/backend/install_deps.py.md) — Command `python src/backend/install_deps.py`
- [`src/backend/jupyter_service.py`](map/src/backend/jupyter_service.py.md) — Jupyter service, started by `run-backend.sh` before the workers
- [`src/backend/plugin_service.py`](map/src/backend/plugin_service.py.md) — Plugin service, started by `run-backend.sh` before the workers
- [`src/backend/preview_gate.py`](map/src/backend/preview_gate.py.md) — Preview gate, run with uvicorn on port 30185
- [`src/backend/server.py`](map/src/backend/server.py.md) — Backend app
- [`src/c4/server.ts`](map/src/c4/server.ts.md) — The diagram service process (`node server.ts`), called by the Python backend
- [`src/desktop/src/main.rs`](map/src/desktop/src/main.rs.md) — The Linux desktop app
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
- [`src/frontend/features/memory/MemoryWindow.tsx`](map/src/frontend/features/memory/MemoryWindow.tsx.md) — Memory window
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](map/src/frontend/features/mobile/workbench/DocumentScreen.tsx.md) — Phone page of a workbench document
- [`src/frontend/package.json`](map/src/frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation

## Pages

- [`.agents/`](map/.agents.md)
- [`.factory/`](map/.factory.md)
- [`.githooks/`](map/.githooks.md)
- [`.github/`](map/.github.md)
- [`.gitignore`](map/.gitignore.md)
- [`.gitmodules`](map/.gitmodules.md)
- [`.python-version`](map/.python-version.md)
- [`.repomixignore`](map/.repomixignore.md)
- [`.vscode/`](map/.vscode.md)
- [`AGENTS.md`](map/AGENTS.md.md)
- [`CONTEXT.md`](map/CONTEXT.md.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`PRODUCT.md`](map/PRODUCT.md.md)
- [`README.md`](map/README.md.md)
- [`bunfig.toml`](map/bunfig.toml.md)
- [`compose.yaml`](map/compose.yaml.md)
- [`db/`](map/db.md)
- [`deploy/`](map/deploy.md)
- [`factory/`](map/factory.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`genai-host/`](map/genai-host.md)
- [`package.json`](map/package.json.md)
- [`packages/`](map/packages.md)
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
