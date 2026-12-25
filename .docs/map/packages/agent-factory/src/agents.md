# `packages/agent-factory/src/agents`

Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost.

Tasks, waves, plans and workspaces all need agents; this directory gives them one table of the agent roles and one way to find out later what an agent was told, did and cost. An agent runs either in Pi, the coding agent program, or as a thread of an agent engine; `thread-agent.ts` gives a thread the system prompt, extensions and tools of its role's Pi process, and a thread's results are translated into Pi's format, so cost sums and most views and statistics need not tell them apart (the cache of session summaries does).

A launch starts from the role table in `agent-roles.ts`: `context-launcher.ts` puts the caller's inputs and parts of the repository map into the order declared there, and the launch is logged under its caller in append-only files. Which of the two ways an agent runs is decided in `role-child.ts`, for coders too: how its session already ran, else what its wave was declared with, which the caller hands in, else the machine's setting. Read-only roles run through `role-child.ts`, which leases a checkout, reruns after rate limits and puts back changes the agent made to files git does not ignore; coders and documenters are started by the task runner. A scout, a read-only agent that explores code for a caller, gets its own detached process (`scout-runner.ts`), which waits for a free place, saves the report and ends the scout as done or failed; a cancel is recorded by the one who cancels, before the process is stopped, and by the process itself only when it is stopped without one. Engine threads reach the factory's tools through one tool server per machine, which accepts only the tools each thread was granted; it is replaced by one of the current release when a process of that release needs it, and runs a thread's calls from the release its record names. Afterwards readers find an agent's sessions through its launch records, a task's own session also through its task record, and `thread-transcript.ts` merges session file and threads into the entries from which costs and figures are derived; the reviews in a task's cost and a workspace's costs are taken from the runs themselves instead.

## Boundaries

- Must not import the factory's views or plans, and of the tasks and waves only the runner entry `scout-runner.ts` reads records, for a scout caller's wave: detached runners, the slot host and the coder's Pi load modules from here, so these stay light; the tool server process is the exception, it loads them through the agents' tools
- Cost sums across agent runs, tasks, waves and plans belong in `metrics.ts`; the usage of a single agent is also added up where its session or run is read (task and wave views, reviewer), and workspaces and the statistics add up their own figures
- Read what an agent did through `thread-transcript.ts`: the session file alone misses everything done in engine threads and serves only for the factory's own entries

## Where to change

- Give a role another tool, factory action or context part (a factory tool for engine threads also goes into the role's file in the package's `roles/` folder): `packages/agent-factory/src/agents/agent-roles.ts`
- Change what an engine thread starts with compared with its Pi process: `packages/agent-factory/src/agents/thread-agent.ts`
- Reword the coder's, documenter's or fast-lane rules (read-only roles' texts live in the package's `roles/` folder): `packages/agent-factory/src/agents/prompts.ts`
- Change whether an agent runs on Pi or as a thread, rate-limit reruns or how a read-only agent's edits are undone: `packages/agent-factory/src/agents/role-child.ts`
- Change how many scouts run at once, or when a new request joins a running scout: `packages/agent-factory/src/agents/scout-runner.ts`, `packages/agent-factory/src/agents/scouts.ts`
- Change which failed tool calls are recorded, or what counts as waiting time: `packages/agent-factory/src/agents/session-figures.ts`, `packages/agent-factory/src/agents/tool-failures.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`agent-contexts.ts`](agents/agent-contexts.ts.md)         | Records what text each agent session was given as context at launch, and how much of its first request hit the cache. |
| [`agent-roles.ts`](agents/agent-roles.ts.md)               | Defines for each agent role its prompt parts, its allowed tools and factory actions, and its Pi extension. |
| [`agent-runs.ts`](agents/agent-runs.ts.md)                 | Logs every agent launch and finds an agent's session files and engine threads from those records. |
| [`context-launcher.ts`](agents/context-launcher.ts.md)     | Builds every agent's system prompt and first message from its role's declared parts. |
| [`context-map.ts`](agents/context-map.ts.md)               | Renders the parts of the repository map that go into an agent's first context, chosen by its goal or its files. |
| [`map-use.ts`](agents/map-use.ts.md)                       | Logs, per plan, how agents were given, read and wrote the repository map, and keeps the plan's map report. |
| [`metrics.ts`](agents/metrics.ts.md)                       | Computes the costs, times and counts the factory shows about its agent runs, tasks, waves and plans. |
| [`prompts.ts`](agents/prompts.ts.md)                       | Holds the factory's own prompt texts: the rules for each agent role and the scout's report format. |
| [`role-child.ts`](agents/role-child.ts.md)                 | Runs the read-only agents (reviewer, orchestrator, architect, scout, committer) and decides how every agent runs. |
| [`scout-runner.ts`](agents/scout-runner.ts.md)             | Background process that carries out one scout: waits its turn, runs the agent and saves its report. |
| [`scout-test-kit.ts`](agents/scout-test-kit.ts.md)         | Test helper that fakes scouts, the factory's read-only exploring agents, without starting a real agent |
| [`scouts.ts`](agents/scouts.ts.md)                         | Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map. |
| [`session-figures.ts`](agents/session-figures.ts.md)       | Counts what an agent's session used and did: tokens, turns, tool calls, failures, and where its time and rounds went. |
| [`thread-agent.ts`](agents/thread-agent.ts.md)             | Turns a factory role and launch into what an engine thread starts with: model, prompt, tools, settings and shell guard. |
| [`thread-transcript.ts`](agents/thread-transcript.ts.md)   | Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way. |
| [`tool-failures.ts`](agents/tool-failures.ts.md)           | Tool calls that ended in an error, recorded by every agent's pi (`recordToolFailures`: `pi/factory-agent.ts` for the… |
| [`tool-server-runner.ts`](agents/tool-server-runner.ts.md) | Background process, one per machine, that serves the factory's tools to agent threads and to supervisor threads. |
| [`tool-server.ts`](agents/tool-server.ts.md)               | Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools. |
| [`wave-flow.ts`](agents/wave-flow.ts.md)                   | Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time. |

## Entry points

- [`packages/agent-factory/src/agents/scout-runner.ts`](agents/scout-runner.ts.md) — Detached process of one scout: `bun scout-runner.ts <scout dir>`
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](agents/tool-server-runner.ts.md) — Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionFile`](agents/agent-runs.ts.md#interface-sessionFile) | function | ×12 | ×21 | The session's file `&lt;time>_&lt;id>.jsonl` in its dir, null before it exists. | `packages/agent-factory/src/agents/agent-runs.ts:81-84` |
| [`sumKnown`](agents/metrics.ts.md#interface-sumKnown) | function | ×10 | ×27 | The sum of the known values; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:62-65` |
| [`AGENT_ROLE_ENV`](agents/agent-roles.ts.md#interface-AGENT_ROLE_ENV) | constant | ×9 | ×14 |  | `packages/agent-factory/src/agents/agent-roles.ts:284` |
| [`AgentSession`](agents/agent-contexts.ts.md#interface-AgentSession) | type | ×8 | ×16 | An agent's Pi session: its folder and session id. | `packages/agent-factory/src/agents/agent-contexts.ts:32` |
| [`AgentRole`](agents/agent-roles.ts.md#interface-AgentRole) | type | ×7 | ×13 |  | `packages/agent-factory/src/agents/agent-roles.ts:212` |
| [`ScoutView`](agents/scouts.ts.md#interface-ScoutView) | interface | ×7 | ×21 | A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone. | `packages/agent-factory/src/agents/scouts.ts:97-112` |
| [`compose`](agents/context-launcher.ts.md#interface-compose) | function | ×7 | ×7 | The `role`'s system prompt and first message from `inputs`, and their parts. | `packages/agent-factory/src/agents/context-launcher.ts:129-139` |
| [`sessionEntries`](agents/agent-runs.ts.md#interface-sessionEntries) | function | ×7 | ×10 | The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line… | `packages/agent-factory/src/agents/agent-runs.ts:91-96` |
| [`ROLES`](agents/agent-roles.ts.md#interface-ROLES) | constant | ×6 | ×8 |  | `packages/agent-factory/src/agents/agent-roles.ts:101-210` |
| [`cost`](agents/metrics.ts.md#interface-cost) | function | ×6 | ×16 | The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names… | `packages/agent-factory/src/agents/metrics.ts:78-80` |
| [`AgentCaller`](agents/agent-runs.ts.md#interface-AgentCaller) | type | ×5 | ×8 | `id`: the task's, the wave's, the session's, the plan's store or the workspace's (null for a caller without one: the… | `packages/agent-factory/src/agents/agent-runs.ts:24` |
| [`ToolFailure`](agents/tool-failures.ts.md#interface-ToolFailure) | type | ×5 | ×14 |  | `packages/agent-factory/src/agents/tool-failures.ts:23` |
| [`agentSessionEntries`](agents/thread-transcript.ts.md#interface-agentSessionEntries) | function | ×5 | ×8 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:221-233` |
| [`composedPrompt`](agents/role-child.ts.md#interface-composedPrompt) | constant | ×5 | ×5 |  | `packages/agent-factory/src/agents/role-child.ts:267` |
| [`known`](agents/metrics.ts.md#interface-known) | function | ×5 | ×17 |  | `packages/agent-factory/src/agents/metrics.ts:169-171` |
| [`readAgentRecords`](agents/agent-runs.ts.md#interface-readAgentRecords) | function | ×5 | ×7 | The caller's records in file order; none without a log. | `packages/agent-factory/src/agents/agent-runs.ts:43-45` |
| [`recordMapUse`](agents/map-use.ts.md#interface-recordMapUse) | function | ×5 | ×8 | Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder. | `packages/agent-factory/src/agents/map-use.ts:50-59` |
| [`withRoleSlot`](agents/role-child.ts.md#interface-withRoleSlot) | function | ×5 | ×5 | Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued. `run`… | `packages/agent-factory/src/agents/role-child.ts:209-224` |
| [`MapReport`](agents/map-use.ts.md#interface-MapReport) | type | ×4 | ×8 | The plan's use of the repository map (contract plans-report). | `packages/agent-factory/src/agents/map-use.ts:76-84` |
| [`ToolRole`](agents/agent-roles.ts.md#interface-ToolRole) | type | ×4 | ×10 | A role that sees tools: an agent role, or the user's own pi. | `packages/agent-factory/src/agents/agent-roles.ts:219` |
| [`agentSessions`](agents/agent-runs.ts.md#interface-agentSessions) | function | ×4 | ×4 | The distinct sessions the records of `handle` name, in order of their first launch. | `packages/agent-factory/src/agents/agent-runs.ts:58-60` |
| [`agentWay`](agents/role-child.ts.md#interface-agentWay) | function | ×4 | ×5 | The way of the agent of `session`, first match wins: how its session already ran, the declared way of the wave it works… | `packages/agent-factory/src/agents/role-child.ts:131-136` |
| [`callUsage`](agents/metrics.ts.md#interface-callUsage) | function | ×4 | ×4 | The usage of the model call `entry` holds, null for any other entry. | `packages/agent-factory/src/agents/metrics.ts:31-33` |
| [`deliveredUses`](agents/context-map.ts.md#interface-deliveredUses) | function | ×4 | ×4 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:46-48` |
| [`runRoleChild`](agents/role-child.ts.md#interface-runRoleChild) | function | ×4 | ×5 | A read-only role child in its reading folder's host. No time limit: only a cancel (an abort) ends it early. | `packages/agent-factory/src/agents/role-child.ts:232-249` |
| [`runsUsage`](agents/metrics.ts.md#interface-runsUsage) | function | ×4 | ×5 | The known usages summed; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:73-75` |
| [`unknownRuns`](agents/metrics.ts.md#interface-unknownRuns) | function | ×4 | ×4 | The runs whose usage is unknown, named. | `packages/agent-factory/src/agents/metrics.ts:83-85` |
| [`AGENT_ROLES`](agents/agent-roles.ts.md#interface-AGENT_ROLES) | constant | ×3 | ×6 |  | `packages/agent-factory/src/agents/agent-roles.ts:213` |
| [`AgentRecord`](agents/agent-runs.ts.md#interface-AgentRecord) | type | ×3 | ×6 | `handle`: `&lt;type>:&lt;id>` (`contexts.get`'s handle); `at`: the launch, ISO. | `packages/agent-factory/src/agents/agent-runs.ts:26` |
| [`CHARS_PER_TOKEN`](agents/agent-contexts.ts.md#interface-CHARS_PER_TOKEN) | constant | ×3 | ×3 | Estimated characters per token: the factory's one token estimate, no tokenizer runs. | `packages/agent-factory/src/agents/agent-contexts.ts:13` |
| [`ComposedPrompt`](agents/role-child.ts.md#interface-ComposedPrompt) | type | ×3 | ×5 | A composed message and its volatile parts, to record with the launch. | `packages/agent-factory/src/agents/role-child.ts:265` |
| [`SCOUT_ID_ENV`](agents/scouts.ts.md#interface-SCOUT_ID_ENV) | constant | ×3 | ×6 | Set on a scout's runner and child: a scout starts no scout. | `packages/agent-factory/src/agents/scouts.ts:50` |
| [`agentSessionIds`](agents/agent-runs.ts.md#interface-agentSessionIds) | function | ×3 | ×3 | The Pi session ids of the distinct sessions of `handle`, oldest first. | `packages/agent-factory/src/agents/agent-runs.ts:63-65` |
| [`cancelScouts`](agents/scouts.ts.md#interface-cancelScouts) | function | ×3 | ×4 | Cancels every scout of `caller` that has not ended (a cancelled task or wave). | `packages/agent-factory/src/agents/scouts.ts:338-340` |
| [`fiveNumbers`](agents/metrics.ts.md#interface-fiveNumbers) | function | ×3 | ×12 | Min, quartiles (`quantile`) and max of `values`; null for none. | `packages/agent-factory/src/agents/metrics.ts:174-178` |
| [`isProbe`](agents/session-figures.ts.md#interface-isProbe) | function | ×3 | ×3 | Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`), an… | `packages/agent-factory/src/agents/session-figures.ts:44-51` |
| [`readDeliveryRecord`](agents/tool-server.ts.md#interface-readDeliveryRecord) | function | ×3 | ×3 | The delivery record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:136-138` |
| [`readSupervisorBinding`](agents/tool-server.ts.md#interface-readSupervisorBinding) | function | ×3 | ×5 | The supervisor binding of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:131-133` |
| [`taskMap`](agents/context-map.ts.md#interface-taskMap) | function | ×3 | ×3 | The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories and… | `packages/agent-factory/src/agents/context-map.ts:99-103` |
| [`CACHE_RETENTION`](agents/agent-roles.ts.md#interface-CACHE_RETENTION) | constant | ×2 | ×3 | The one cache retention of every agent's pi. | `packages/agent-factory/src/agents/agent-roles.ts:288` |
| [`FlowTask`](agents/wave-flow.ts.md#interface-FlowTask) | interface | ×2 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:14-19` |
| [`Kept`](agents/metrics.ts.md#interface-Kept) | interface | ×2 | ×4 | A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its… | `packages/agent-factory/src/agents/metrics.ts:50-56` |
| [`RoleRun`](agents/role-child.ts.md#interface-RoleRun) | interface | ×2 | ×4 | A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).… | `packages/agent-factory/src/agents/role-child.ts:174-181` |
| [`SCOUT_COMMIT_ENV`](agents/scouts.ts.md#interface-SCOUT_COMMIT_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:54` |
| [`SCOUT_DIR_ENV`](agents/scouts.ts.md#interface-SCOUT_DIR_ENV) | constant | ×2 | ×2 | The scout child's environment: its directory, its map's store and the commit it stamps facts with. | `packages/agent-factory/src/agents/scouts.ts:52` |
| [`SCOUT_MAP_STORE_ENV`](agents/scouts.ts.md#interface-SCOUT_MAP_STORE_ENV) | constant | ×2 | ×3 |  | `packages/agent-factory/src/agents/scouts.ts:53` |
| [`TOOL_SERVER_NAME`](agents/tool-server.ts.md#interface-TOOL_SERVER_NAME) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/tool-server.ts:39` |
| [`askThread`](agents/thread-transcript.ts.md#interface-askThread) | function | ×2 | ×2 | The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no… | `packages/agent-factory/src/agents/thread-transcript.ts:241-254` |
| [`dropDeliveryRecord`](agents/tool-server.ts.md#interface-dropDeliveryRecord) | function | ×2 | ×5 | Ends the delivery to the session outside its own process. | `packages/agent-factory/src/agents/tool-server.ts:159-161` |
| [`factParts`](agents/context-launcher.ts.md#interface-factParts) | function | ×2 | ×2 | Recorded context parts as run-fact parts, each in exactly one kind. | `packages/agent-factory/src/agents/context-launcher.ts:124-126` |
| [`goalMap`](agents/context-map.ts.md#interface-goalMap) | function | ×2 | ×2 | The map of a goal: the index with files and the `full` views of the directories the goal names (`goalDirectories`). | `packages/agent-factory/src/agents/context-map.ts:185-192` |
| [`readThreadRecord`](agents/tool-server.ts.md#interface-readThreadRecord) | function | ×2 | ×2 | The thread record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:126-128` |
| [`readToolFailures`](agents/tool-failures.ts.md#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/agents/tool-failures.ts:69-74` |
| [`realPath`](agents/scouts.ts.md#interface-realPath) | function | ×2 | ×2 | `path` with its symlinks resolved; as given (absolute) when it does not exist. | `packages/agent-factory/src/agents/scouts.ts:379-385` |
| [`recordAgentLaunch`](agents/agent-runs.ts.md#interface-recordAgentLaunch) | function | ×2 | ×2 | Appends the record with one write, so launches from different processes never tear a line. | `packages/agent-factory/src/agents/agent-runs.ts:37-40` |
| [`recordContext`](agents/agent-contexts.ts.md#interface-recordContext) | function | ×2 | ×3 | Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes. | `packages/agent-factory/src/agents/agent-contexts.ts:39-42` |
| [`recordDelivery`](agents/tool-server.ts.md#interface-recordDelivery) | function | ×2 | ×3 | Records this process as the one delivering the session's notices, and starts the tool server that follows it when none… | `packages/agent-factory/src/agents/tool-server.ts:146-156` |
| [`recordSessionThread`](agents/agent-runs.ts.md#interface-recordSessionThread) | function | ×2 | ×2 | Appends `thread` to the session's threads unless it is already the last; null drops its entry. | `packages/agent-factory/src/agents/agent-runs.ts:116-124` |
| [`recordToolFailures`](agents/tool-failures.ts.md#interface-recordToolFailures) | function | ×2 | ×2 | Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is… | `packages/agent-factory/src/agents/tool-failures.ts:52-66` |
| [`roleTools`](agents/agent-roles.ts.md#interface-roleTools) | function | ×2 | ×2 | The tools and `factory` actions a role may use. | `packages/agent-factory/src/agents/agent-roles.ts:277-282` |
| [`scoutDirs`](agents/scouts.ts.md#interface-scoutDirs) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:131-138` |
| [`scoutView`](agents/scouts.ts.md#interface-scoutView) | function | ×2 | ×3 | The scout's view; `usage.cost` in dollars, unrounded. | `packages/agent-factory/src/agents/scouts.ts:307-310` |
| [`sessionRecords`](agents/agent-runs.ts.md#interface-sessionRecords) | function | ×2 | ×2 | The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session. | `packages/agent-factory/src/agents/agent-runs.ts:48-55` |
| [`sumAll`](agents/metrics.ts.md#interface-sumAll) | function | ×2 | ×5 | The sum, null as soon as one value is unknown: a mean over it must not leave a member out. | `packages/agent-factory/src/agents/metrics.ts:68-70` |
| [`sumFigures`](agents/session-figures.ts.md#interface-sumFigures) | function | ×2 | ×2 | Several agents' figures as one, `peakContext` the largest; null for none. | `packages/agent-factory/src/agents/session-figures.ts:240-259` |
| [`taskCost`](agents/metrics.ts.md#interface-taskCost) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/metrics.ts:108-110` |
| [`taskCount`](agents/metrics.ts.md#interface-taskCount) | function | ×2 | ×3 | Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike. | `packages/agent-factory/src/agents/metrics.ts:99-101` |
| [`threadRecordPath`](agents/tool-server.ts.md#interface-threadRecordPath) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/tool-server.ts:96-98` |
| [`AgentContext`](agents/agent-contexts.ts.md#interface-AgentContext) | type | ×1 | ×3 | One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens. | `packages/agent-factory/src/agents/agent-contexts.ts:29` |
| [`ContextInputs`](agents/context-launcher.ts.md#interface-ContextInputs) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/context-launcher.ts:56` |
| [`ContextPartRecord`](agents/agent-contexts.ts.md#interface-ContextPartRecord) | type | ×1 | ×1 | One rendered part of an agent's first context, as the agent got it. | `packages/agent-factory/src/agents/agent-contexts.ts:16` |
| [`DeliveredOverview`](agents/context-map.ts.md#interface-DeliveredOverview) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/context-map.ts:39` |
| [`DoneTasks`](agents/metrics.ts.md#interface-DoneTasks) | type | ×1 | ×4 | Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null. | `packages/agent-factory/src/agents/metrics.ts:113` |
| [`FILE_CHANGE_TOOLS`](agents/session-figures.ts.md#interface-FILE_CHANGE_TOOLS) | constant | ×1 | ×1 | The tools whose call changes a file. | `packages/agent-factory/src/agents/session-figures.ts:21` |
| [`FlowState`](agents/wave-flow.ts.md#interface-FlowState) | type | ×1 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:13` |
| [`MapContext`](agents/context-map.ts.md#interface-MapContext) | type | ×1 | ×2 | The map parts of a launch context and the overviews they hold. | `packages/agent-factory/src/agents/context-map.ts:41` |
| [`MapUse`](agents/map-use.ts.md#interface-MapUse) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:28-31` |
| [`MapUseEntry`](agents/map-use.ts.md#interface-MapUseEntry) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:32` |
| [`NoteOutcome`](agents/map-use.ts.md#interface-NoteOutcome) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:26` |
| [`PROMPT_CODER_TIERS`](agents/prompts.ts.md#interface-PROMPT_CODER_TIERS) | constant | ×1 | ×1 | Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task. It… | `packages/agent-factory/src/agents/prompts.ts:100-101` |
| [`PlanScout`](agents/scouts.ts.md#interface-PlanScout) | type | ×1 | ×1 | A scout started for a plan, whoever started it. | `packages/agent-factory/src/agents/scouts.ts:355` |
| [`PlanTasks`](agents/metrics.ts.md#interface-PlanTasks) | type | ×1 | ×1 | A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms). | `packages/agent-factory/src/agents/metrics.ts:127` |
| [`RATE_LIMIT_RETRIES`](agents/role-child.ts.md#interface-RATE_LIMIT_RETRIES) | constant | ×1 | ×2 | Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/role-child.ts:71` |
| [`ROLES_DIR`](agents/prompts.ts.md#interface-ROLES_DIR) | constant | ×1 | ×1 | The read-only roles' role files (harness-bridge's role file format) and the files they load as context. | `packages/agent-factory/src/agents/prompts.ts:16` |
| [`RoleLaunch`](agents/role-child.ts.md#interface-RoleLaunch) | interface | ×1 | ×1 | A read-only role child (`pi/reviewer-tool.ts`) in a reading folder it may read, not change. | `packages/agent-factory/src/agents/role-child.ts:89-125` |
| [`RoleRow`](agents/agent-roles.ts.md#interface-RoleRow) | interface | ×1 | ×3 | - `fastSystem`: the system prompt of a fast-lane task, for the roles a task runs as | `packages/agent-factory/src/agents/agent-roles.ts:50-57` |
| [`SCOUT_LENGTHS`](agents/scouts.ts.md#interface-SCOUT_LENGTHS) | constant | ×1 | ×1 | How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). | `packages/agent-factory/src/agents/scouts.ts:68` |
| [`SCOUT_MEMORY_SECTION`](agents/prompts.ts.md#interface-SCOUT_MEMORY_SECTION) | constant | ×1 | ×1 | The report's last section, appended by the scout runner from its written log, never asked of the model. | `packages/agent-factory/src/agents/prompts.ts:146` |
| [`SCOUT_PLAN_ENV`](agents/scouts.ts.md#interface-SCOUT_PLAN_ENV) | constant | ×1 | ×1 | The store of the plan the scout was sent for; unset without a plan. | `packages/agent-factory/src/agents/scouts.ts:56` |
| [`SCOUT_REPORT_HEAD_COUNT`](agents/prompts.ts.md#interface-SCOUT_REPORT_HEAD_COUNT) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:144` |
| [`SCOUT_REPORT_SECTIONS`](agents/prompts.ts.md#interface-SCOUT_REPORT_SECTIONS) | constant | ×1 | ×2 | The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its… | `packages/agent-factory/src/agents/prompts.ts:141` |
| [`SCOUT_SNAPSHOT_REFS`](agents/scouts.ts.md#interface-SCOUT_SNAPSHOT_REFS) | constant | ×1 | ×1 | Where the refs of the scouts' snapshots are: each is deleted when its scout ends. | `packages/agent-factory/src/agents/scouts.ts:59` |
| [`SERVER_TOOL_PREFIX`](agents/thread-transcript.ts.md#interface-SERVER_TOOL_PREFIX) | constant | ×1 | ×1 | How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. | `packages/agent-factory/src/agents/thread-transcript.ts:35` |
| [`SUPERVISOR_SCOUT_TIERS`](agents/scouts.ts.md#interface-SUPERVISOR_SCOUT_TIERS) | constant | ×1 | ×1 | The tiers the supervisor may pick for its scouts. | `packages/agent-factory/src/agents/scouts.ts:388` |
| [`SUPERVISOR_TOOLS`](agents/agent-roles.ts.md#interface-SUPERVISOR_TOOLS) | constant | ×1 | ×1 | The user's own pi: it loads the plugin directly, without the visibility filter. The rest is reached by `help {about}`… | `packages/agent-factory/src/agents/agent-roles.ts:226-274` |
| [`Span`](agents/wave-flow.ts.md#interface-Span) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/wave-flow.ts:12` |
| [`TaskFact`](agents/metrics.ts.md#interface-TaskFact) | interface | ×1 | ×1 | A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started. | `packages/agent-factory/src/agents/metrics.ts:41-47` |
| [`ThreadFollower`](agents/thread-transcript.ts.md#interface-ThreadFollower) | class | ×1 | ×3 | Follows a thread's runs, delivering their Pi events while they go on. | `packages/agent-factory/src/agents/thread-transcript.ts:398-520` |
| [`ThreadRecord`](agents/tool-server.ts.md#interface-ThreadRecord) | type | ×1 | ×1 | The assignment file shape of a pi-slot host plus the thread's workspace as given (a symlink is not resolved).… | `packages/agent-factory/src/agents/tool-server.ts:79` |
| [`VISIBILITY_TOOL`](agents/agent-roles.ts.md#interface-VISIBILITY_TOOL) | constant | ×1 | ×4 |  | `packages/agent-factory/src/agents/agent-roles.ts:285` |
| [`addDoneTasks`](agents/metrics.ts.md#interface-addDoneTasks) | function | ×1 | ×1 | Several waves' done tasks as one. | `packages/agent-factory/src/agents/metrics.ts:122-124` |
| [`agentMapView`](agents/context-map.ts.md#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: goalMap's index with files, or… | `packages/agent-factory/src/agents/context-map.ts:135-161` |
| [`bareToolName`](agents/thread-transcript.ts.md#interface-bareToolName) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/thread-transcript.ts:96` |
| [`bindGrant`](agents/tool-server.ts.md#interface-bindGrant) | function | ×1 | ×1 | Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`: the… | `packages/agent-factory/src/agents/tool-server.ts:214-216` |
| [`byType`](agents/metrics.ts.md#interface-byType) | function | ×1 | ×1 | The runs by type, in the order of each type's first run. | `packages/agent-factory/src/agents/metrics.ts:88-96` |
| [`callerKey`](agents/agent-runs.ts.md#interface-callerKey) | function | ×1 | ×1 | The caller's file and directory name: `&lt;kind>-&lt;id URI-encoded>` (`none` for a caller without id). | `packages/agent-factory/src/agents/agent-runs.ts:29-31` |
| [`contextPart`](agents/agent-contexts.ts.md#interface-contextPart) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/agent-contexts.ts:18-20` |
| [`deliveryRecordsDir`](agents/tool-server.ts.md#interface-deliveryRecordsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:108-110` |
| [`directoryOverviewState`](agents/map-use.ts.md#interface-directoryOverviewState) | function | ×1 | ×1 | A map view's `DirectoryState` as this log records it. | `packages/agent-factory/src/agents/map-use.ts:22-24` |
| [`directoryPath`](agents/scouts.ts.md#interface-directoryPath) | function | ×1 | ×2 | `path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root (""). | `packages/agent-factory/src/agents/scouts.ts:42-45` |
| [`doneTasks`](agents/metrics.ts.md#interface-doneTasks) | function | ×1 | ×2 | The done ones of `tasks`, summed. | `packages/agent-factory/src/agents/metrics.ts:116-119` |
| [`extensionArgs`](agents/agent-roles.ts.md#interface-extensionArgs) | function | ×1 | ×1 | The pi argv part every factory pi gets: only the factory's extensions, no context files, skills, prompts or themes. | `packages/agent-factory/src/agents/agent-roles.ts:308-311` |
| [`goalNamesMapDirectory`](agents/context-map.ts.md#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map… | `packages/agent-factory/src/agents/context-map.ts:198-205` |
| [`handleRecords`](agents/agent-runs.ts.md#interface-handleRecords) | function | ×1 | ×1 | Every record of the agent `&lt;type>:&lt;id>`, `id` its own or a unique prefix of it, over every caller's log; none without a… | `packages/agent-factory/src/agents/agent-runs.ts:71-78` |
| [`issueGrant`](agents/tool-server.ts.md#interface-issueGrant) | function | ×1 | ×1 | A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. | `packages/agent-factory/src/agents/tool-server.ts:205-208` |
| [`launchWay`](agents/role-child.ts.md#interface-launchWay) | function | ×1 | ×1 | `agentWay` of a role child's session, unless its caller decided it. | `packages/agent-factory/src/agents/role-child.ts:139-141` |
| [`modelCall`](agents/metrics.ts.md#interface-modelCall) | function | ×1 | ×2 | The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's;… | `packages/agent-factory/src/agents/metrics.ts:23-28` |
| [`modelRequests`](agents/thread-transcript.ts.md#interface-modelRequests) | function | ×1 | ×1 | Every model request of the thread's conversation, oldest first, over all its pages. | `packages/agent-factory/src/agents/thread-transcript.ts:167-175` |
| [`outputBeforeFirstFileChange`](agents/session-figures.ts.md#interface-outputBeforeFirstFileChange) | function | ×1 | ×1 | The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without… | `packages/agent-factory/src/agents/session-figures.ts:227-237` |
| [`perTask`](agents/metrics.ts.md#interface-perTask) | function | ×1 | ×1 | `plans`: newest first. | `packages/agent-factory/src/agents/metrics.ts:130-143` |
| [`planScouts`](agents/scouts.ts.md#interface-planScouts) | function | ×1 | ×1 | Every scout of `plan` (its store), oldest first. | `packages/agent-factory/src/agents/scouts.ts:358-372` |
| [`rangedReadDecision`](agents/thread-agent.ts.md#interface-rangedReadDecision) | function | ×1 | ×1 | Allows a call, an unranged `read` ranged from the file start. | `packages/agent-factory/src/agents/thread-agent.ts:36-39` |
| [`rateLimitError`](agents/role-child.ts.md#interface-rateLimitError) | function | ×1 | ×1 | The provider's rate-limit error that ended the child's run, null when its run did not end on one. | `packages/agent-factory/src/agents/role-child.ts:151-154` |
| [`rateLimitWaitMs`](agents/role-child.ts.md#interface-rateLimitWaitMs) | constant | ×1 | ×1 | The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. | `packages/agent-factory/src/agents/role-child.ts:157` |
| [`readAgentContexts`](agents/agent-contexts.ts.md#interface-readAgentContexts) | function | ×1 | ×1 | The session's launches in file order; lines before any launch are skipped. | `packages/agent-factory/src/agents/agent-contexts.ts:45-62` |
| [`readMapReport`](agents/map-use.ts.md#interface-readMapReport) | function | ×1 | ×1 | The map report last written for `store`; null before any. | `packages/agent-factory/src/agents/map-use.ts:89-92` |
| [`readMapUse`](agents/map-use.ts.md#interface-readMapUse) | function | ×1 | ×1 | The uses of `plan`, oldest first. | `packages/agent-factory/src/agents/map-use.ts:62-73` |
| [`readScout`](agents/scouts.ts.md#interface-readScout) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:244-248` |
| [`recordScoutState`](agents/scouts.ts.md#interface-recordScoutState) | function | ×1 | ×2 | Sets the scout's state unless it is final already; a stale read is read again. | `packages/agent-factory/src/agents/scouts.ts:211-231` |
| [`recordingToolServer`](agents/role-child.ts.md#interface-recordingToolServer) | function | ×1 | ×1 | The tool server's `factory` server for one thread start, writing the thread's record as its grant is bound, before the… | `packages/agent-factory/src/agents/role-child.ts:529-554` |
| [`revokeGrant`](agents/tool-server.ts.md#interface-revokeGrant) | function | ×1 | ×1 | Drops an issued, unbound grant; one that is bound or gone is no error (`revokeSession` drops a bound one). | `packages/agent-factory/src/agents/tool-server.ts:219-221` |
| [`revokeSession`](agents/tool-server.ts.md#interface-revokeSession) | function | ×1 | ×1 | Drops every token bound to the session, on both servers, and its supervisor binding. | `packages/agent-factory/src/agents/tool-server.ts:224-226` |
| [`scoutDir`](agents/scouts.ts.md#interface-scoutDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:118-120` |
| [`scoutDirOf`](agents/scouts.ts.md#interface-scoutDirOf) | function | ×1 | ×1 | The folder of the scout whose id is `id` or starts with it. | `packages/agent-factory/src/agents/scouts.ts:483-485` |
| [`scoutFacts`](agents/scouts.ts.md#interface-scoutFacts) | function | ×1 | ×1 | The scout's view without its usage: reads the scout's own files, never its session. | `packages/agent-factory/src/agents/scouts.ts:285-304` |
| [`scoutTier`](agents/scouts.ts.md#interface-scoutTier) | function | ×1 | ×1 | The tier `tier` a scout of a `caller` runs on; undefined: the `scout` role's. | `packages/agent-factory/src/agents/scouts.ts:392-397` |
| [`scoutsDir`](agents/scouts.ts.md#interface-scoutsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:114-116` |
| [`sendScout`](agents/scouts.ts.md#interface-sendScout) | function | ×1 | ×1 | The scout for `request`: the one of its repository's map working on the concern (joined), else a new one. `dir`: the… | `packages/agent-factory/src/agents/scouts.ts:455-480` |
| [`sessionFigures`](agents/session-figures.ts.md#interface-sessionFigures) | function | ×1 | ×1 | The figures of one or several sessions' entries, concatenated. | `packages/agent-factory/src/agents/session-figures.ts:78-92` |
| [`sessionRounds`](agents/session-figures.ts.md#interface-sessionRounds) | function | ×1 | ×1 | The rounds of a task's session with their times and the cost of their model calls. | `packages/agent-factory/src/agents/session-figures.ts:158-179` |
| [`sessionThread`](agents/agent-runs.ts.md#interface-sessionThread) | function | ×1 | ×1 | The session's last engine thread, the one a run resumes; null when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:111-113` |
| [`sessionThreads`](agents/agent-runs.ts.md#interface-sessionThreads) | function | ×1 | ×3 | Every engine thread of the session, oldest first; none when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:106-108` |
| [`sessionTime`](agents/session-figures.ts.md#interface-sessionTime) | function | ×1 | ×1 | The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a… | `packages/agent-factory/src/agents/session-figures.ts:125-149` |
| [`supervisorBindingPath`](agents/tool-server.ts.md#interface-supervisorBindingPath) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:104-106` |
| [`supervisorBindingsDir`](agents/tool-server.ts.md#interface-supervisorBindingsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:100-102` |
| [`taskUsage`](agents/metrics.ts.md#interface-taskUsage) | function | ×1 | ×1 | A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records). | `packages/agent-factory/src/agents/metrics.ts:104-106` |
| [`threadAgent`](agents/thread-agent.ts.md#interface-threadAgent) | function | ×1 | ×1 | Makes the definition of a thread of `roleFile` that of the factory's `role` with `systemPrompt`. | `packages/agent-factory/src/agents/thread-agent.ts:42-46` |
| [`transcriptItems`](agents/thread-transcript.ts.md#interface-transcriptItems) | function | ×1 | ×1 | Every item of the thread's transcript, oldest first, over all its pages. | `packages/agent-factory/src/agents/thread-transcript.ts:40-49` |
| [`visibleTools`](agents/agent-roles.ts.md#interface-visibleTools) | function | ×1 | ×1 | The subset of `loaded` that the role's model sees; the configured hidden tools never. | `packages/agent-factory/src/agents/agent-roles.ts:298-305` |
| [`waitForScout`](agents/scouts.ts.md#interface-waitForScout) | function | ×1 | ×2 | Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest. | `packages/agent-factory/src/agents/scouts.ts:407-415` |
| [`waitUnlessCancelled`](agents/role-child.ts.md#interface-waitUnlessCancelled) | function | ×1 | ×1 | Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/role-child.ts:160-167` |
| [`waveFlow`](agents/wave-flow.ts.md#interface-waveFlow) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/wave-flow.ts:30-39` |
| [`waveTime`](agents/metrics.ts.md#interface-waveTime) | function | ×1 | ×1 | Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's `reviewing` and… | `packages/agent-factory/src/agents/metrics.ts:152-167` |
| [`writeMapReport`](agents/map-use.ts.md#interface-writeMapReport) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:94-96` |
| [`writeScoutDeclaration`](agents/scouts.ts.md#interface-writeScoutDeclaration) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:183-190` |
| [`writtenLog`](agents/scouts.ts.md#interface-writtenLog) | function | ×1 | ×2 | The log of the scout's map writes, one item per accepted overview or note and per confirmed note path. | `packages/agent-factory/src/agents/scouts.ts:267-269` |

**`sessionFile`** · `packages/agent-factory/src/agents/agent-runs.ts:81-84` · function · ×12 files · ×21 uses

```ts
export async function sessionFile(session: AgentSession): Promise<string | null>
```

The session's file `<time>_<id>.jsonl` in its dir, null before it exists.

**`sumKnown`** · `packages/agent-factory/src/agents/metrics.ts:62-65` · function · ×10 files · ×27 uses

```ts
export function sumKnown(values: readonly (number | null)[]): number | null
```

The sum of the known values; null when none is known.

**`AGENT_ROLE_ENV`** · `packages/agent-factory/src/agents/agent-roles.ts:284` · constant · ×9 files · ×14 uses

```ts
export const AGENT_ROLE_ENV
```

**`AgentSession`** · `packages/agent-factory/src/agents/agent-contexts.ts:32` · type · ×8 files · ×16 uses

```ts
export type AgentSession
```

An agent's Pi session: its folder and session id.

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:212` · type · ×7 files · ×13 uses

```ts
export type AgentRole
```

**`ScoutView`** · `packages/agent-factory/src/agents/scouts.ts:97-112` · interface · ×7 files · ×21 uses

```ts
export interface ScoutView extends Omit<ScoutDeclaration, "cwd">
```

A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone.

**`compose`** · `packages/agent-factory/src/agents/context-launcher.ts:129-139` · function · ×7 files · ×7 uses

```ts
export async function compose(role: ContextRole, inputs: ContextInputs): Promise<{ system: string; first: string; parts: ContextPartRecord[] }>
```

The `role`'s system prompt and first message from `inputs`, and their parts.

**`sessionEntries`** · `packages/agent-factory/src/agents/agent-runs.ts:91-96` · function · ×7 files · ×10 uses

```ts
export async function sessionEntries(path: string | null, customType?: string): Promise<Record<string, unknown>[]>
```

The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line
is skipped. With `customType` a line is parsed only if it holds the type's name: most of a session is tool output, and
every state read would parse all of it.

**`ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:101-210` · constant · ×6 files · ×8 uses

```ts
export const ROLES
```

**`cost`** · `packages/agent-factory/src/agents/metrics.ts:78-80` · function · ×6 files · ×16 uses

```ts
export function cost(runs: readonly Pick<AgentRun, "usage">[]): number | null
```

The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names it.

**`AgentCaller`** · `packages/agent-factory/src/agents/agent-runs.ts:24` · type · ×5 files · ×8 uses

```ts
export type AgentCaller
```

`id`: the task's, the wave's, the session's, the plan's store or the workspace's (null for a caller without one: the CLI).

**`ToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:23` · type · ×5 files · ×14 uses

```ts
export type ToolFailure
```

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:221-233` · function · ×5 files · ×8 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.

**`composedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:267` · constant · ×5 files · ×5 uses

```ts
export const composedPrompt
```

**`known`** · `packages/agent-factory/src/agents/metrics.ts:169-171` · function · ×5 files · ×17 uses

```ts
export function known(values: readonly (number | null)[]): number[]
```

**`readAgentRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:43-45` · function · ×5 files · ×7 uses

```ts
export async function readAgentRecords(caller: AgentCaller): Promise<AgentRecord[]>
```

The caller's records in file order; none without a log.

**`recordMapUse`** · `packages/agent-factory/src/agents/map-use.ts:50-59` · function · ×5 files · ×8 uses

```ts
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void>
```

Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder.

**`withRoleSlot`** · `packages/agent-factory/src/agents/role-child.ts:209-224` · function · ×5 files · ×5 uses

```ts
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null>
```

Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
`run` gets the folder its prompts name and read: the request's session folder, else the leased one.

**`MapReport`** · `packages/agent-factory/src/agents/map-use.ts:76-84` · type · ×4 files · ×8 uses

```ts
export type MapReport
```

The plan's use of the repository map (contract plans-report).

**`ToolRole`** · `packages/agent-factory/src/agents/agent-roles.ts:219` · type · ×4 files · ×10 uses

```ts
export type ToolRole
```

A role that sees tools: an agent role, or the user's own pi.

**`agentSessions`** · `packages/agent-factory/src/agents/agent-runs.ts:58-60` · function · ×4 files · ×4 uses

```ts
export function agentSessions(records: readonly AgentRecord[], handle: string): AgentSession[]
```

The distinct sessions the records of `handle` name, in order of their first launch.

**`agentWay`** · `packages/agent-factory/src/agents/role-child.ts:131-136` · function · ×4 files · ×5 uses

```ts
export async function agentWay(session: AgentSession, waveWay: AgentWay | null): Promise<AgentWay>
```

The way of the agent of `session`, first match wins: how its session already ran, the declared way of the wave it
works for (`waveWay`; null: no wave), `configuredWay`.

**`callUsage`** · `packages/agent-factory/src/agents/metrics.ts:31-33` · function · ×4 files · ×4 uses

```ts
export function callUsage(entry: Entry): Usage | null
```

The usage of the model call `entry` holds, null for any other entry.

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:46-48` · function · ×4 files · ×4 uses

```ts
export function deliveredUses(delivered: readonly DeliveredOverview[], role: AgentRole, session: string): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

**`runRoleChild`** · `packages/agent-factory/src/agents/role-child.ts:232-249` · function · ×4 files · ×5 uses

```ts
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null>
```

A read-only role child in its reading folder's host. No time limit: only a cancel (an abort) ends it early.
- A run that ends on a rate limit runs again in the same session and slot after a growing wait; after
  `RATE_LIMIT_RETRIES` the last run is answered as it is
- Null: cancelled between runs

**`runsUsage`** · `packages/agent-factory/src/agents/metrics.ts:73-75` · function · ×4 files · ×5 uses

```ts
export function runsUsage(runs: readonly { usage: Usage | null }[]): Usage | null
```

The known usages summed; null when none is known.

**`unknownRuns`** · `packages/agent-factory/src/agents/metrics.ts:83-85` · function · ×4 files · ×4 uses

```ts
export function unknownRuns(runs: readonly Pick<AgentRun, "id" | "usage">[]): Unknown[]
```

The runs whose usage is unknown, named.

**`AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:213` · constant · ×3 files · ×6 uses

```ts
export const AGENT_ROLES
```

**`AgentRecord`** · `packages/agent-factory/src/agents/agent-runs.ts:26` · type · ×3 files · ×6 uses

```ts
export type AgentRecord
```

`handle`: `<type>:<id>` (`contexts.get`'s handle); `at`: the launch, ISO.

**`CHARS_PER_TOKEN`** · `packages/agent-factory/src/agents/agent-contexts.ts:13` · constant · ×3 files · ×3 uses

```ts
export const CHARS_PER_TOKEN
```

Estimated characters per token: the factory's one token estimate, no tokenizer runs.

**`ComposedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:265` · type · ×3 files · ×5 uses

```ts
export type ComposedPrompt
```

A composed message and its volatile parts, to record with the launch.

**`SCOUT_ID_ENV`** · `packages/agent-factory/src/agents/scouts.ts:50` · constant · ×3 files · ×6 uses

```ts
export const SCOUT_ID_ENV
```

Set on a scout's runner and child: a scout starts no scout.

**`agentSessionIds`** · `packages/agent-factory/src/agents/agent-runs.ts:63-65` · function · ×3 files · ×3 uses

```ts
export function agentSessionIds(records: readonly AgentRecord[], handle: string): string[]
```

The Pi session ids of the distinct sessions of `handle`, oldest first.

**`cancelScouts`** · `packages/agent-factory/src/agents/scouts.ts:338-340` · function · ×3 files · ×4 uses

```ts
export async function cancelScouts(caller: AgentCaller): Promise<void>
```

Cancels every scout of `caller` that has not ended (a cancelled task or wave).

**`fiveNumbers`** · `packages/agent-factory/src/agents/metrics.ts:174-178` · function · ×3 files · ×12 uses

```ts
export function fiveNumbers(values: readonly number[]): FiveNumbers | null
```

Min, quartiles (`quantile`) and max of `values`; null for none.

**`isProbe`** · `packages/agent-factory/src/agents/session-figures.ts:44-51` · function · ×3 files · ×3 uses

```ts
export function isProbe(toolName: string, text: string): boolean
```

Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`),
an `ls`/`cat` of a missing path, or a read of a missing file. Its error text must hold the bash exit status line.

**`readDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:136-138` · function · ×3 files · ×3 uses

```ts
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null>
```

The delivery record of the engine session; null when it has none.

**`readSupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:131-133` · function · ×3 files · ×5 uses

```ts
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null>
```

The supervisor binding of the engine session; null when it has none.

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:99-103` · function · ×3 files · ×3 uses

```ts
export async function taskMap(dir: string, paths: readonly string[], commit?: string): Promise<MapContext>
```

The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories
and the `description` views of the task's directories; and the writer instructions.
- A path's directory: itself when it ends in `/` or is a directory, else its dirname; then its nearest ancestor that
  is a directory of the map, so a folder the task creates counts as its existing parent

**`CACHE_RETENTION`** · `packages/agent-factory/src/agents/agent-roles.ts:288` · constant · ×2 files · ×3 uses

```ts
export const CACHE_RETENTION: "short" | "long"
```

The one cache retention of every agent's pi.

**`FlowTask`** · `packages/agent-factory/src/agents/wave-flow.ts:14-19` · interface · ×2 files · ×3 uses

```ts
export interface FlowTask
```

**`Kept`** · `packages/agent-factory/src/agents/metrics.ts:50-56` · interface · ×2 files · ×4 uses

```ts
export interface Kept
```

A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its declaration; `ended`: its final stage.

**`RoleRun`** · `packages/agent-factory/src/agents/role-child.ts:174-181` · interface · ×2 files · ×4 uses

```ts
export interface RoleRun
```

A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
`isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
`handoff`: a thread turn's output, valid against its schema; null on Pi and for a turn that ended without one.

**`SCOUT_COMMIT_ENV`** · `packages/agent-factory/src/agents/scouts.ts:54` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_COMMIT_ENV
```

**`SCOUT_DIR_ENV`** · `packages/agent-factory/src/agents/scouts.ts:52` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_DIR_ENV
```

The scout child's environment: its directory, its map's store and the commit it stamps facts with.

**`SCOUT_MAP_STORE_ENV`** · `packages/agent-factory/src/agents/scouts.ts:53` · constant · ×2 files · ×3 uses

```ts
export const SCOUT_MAP_STORE_ENV
```

**`TOOL_SERVER_NAME`** · `packages/agent-factory/src/agents/tool-server.ts:39` · constant · ×2 files · ×2 uses

```ts
export const TOOL_SERVER_NAME
```

**`askThread`** · `packages/agent-factory/src/agents/thread-transcript.ts:241-254` · function · ×2 files · ×2 uses

```ts
export async function askThread(engine: Engine, session: AgentSession, question: string, log: (line: string) => void): Promise<string | null>
```

The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no
thread or gives no answer: the caller then asks in a turn.

**`dropDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:159-161` · function · ×2 files · ×5 uses

```ts
export async function dropDeliveryRecord(session: string): Promise<void>
```

Ends the delivery to the session outside its own process.

**`factParts`** · `packages/agent-factory/src/agents/context-launcher.ts:124-126` · function · ×2 files · ×2 uses

```ts
export function factParts(parts: readonly ContextPartRecord[]): PromptPartInput[]
```

Recorded context parts as run-fact parts, each in exactly one kind.

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:185-192` · function · ×2 files · ×2 uses

```ts
export async function goalMap(dir: string, goal: string, commit?: string): Promise<MapContext>
```

The map of a goal: the index with files and the `full` views of the directories the goal names (`goalDirectories`).

**`readThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:126-128` · function · ×2 files · ×2 uses

```ts
export function readThreadRecord(session: string): Promise<ThreadRecord | null>
```

The thread record of the engine session; null when it has none.

**`readToolFailures`** · `packages/agent-factory/src/agents/tool-failures.ts:69-74` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

**`realPath`** · `packages/agent-factory/src/agents/scouts.ts:379-385` · function · ×2 files · ×2 uses

```ts
export function realPath(path: string): string
```

`path` with its symlinks resolved; as given (absolute) when it does not exist.

**`recordAgentLaunch`** · `packages/agent-factory/src/agents/agent-runs.ts:37-40` · function · ×2 files · ×2 uses

```ts
export async function recordAgentLaunch(record: AgentRecord): Promise<void>
```

Appends the record with one write, so launches from different processes never tear a line.

**`recordContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:39-42` · function · ×2 files · ×3 uses

```ts
export async function recordContext(session: AgentSession, entry: ContextEntry): Promise<void>
```

Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes.

**`recordDelivery`** · `packages/agent-factory/src/agents/tool-server.ts:146-156` · function · ×2 files · ×3 uses

```ts
export async function recordDelivery(session: string): Promise<void>
```

Records this process as the one delivering the session's notices, and starts the tool server that follows it when
none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.

**`recordSessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:116-124` · function · ×2 files · ×2 uses

```ts
export async function recordSessionThread(session: AgentSession, thread: SessionId | null): Promise<void>
```

Appends `thread` to the session's threads unless it is already the last; null drops its entry.

**`recordToolFailures`** · `packages/agent-factory/src/agents/tool-failures.ts:52-66` · function · ×2 files · ×2 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).

**`roleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:277-282` · function · ×2 files · ×2 uses

```ts
export function roleTools(role: ToolRole): RoleTools
```

The tools and `factory` actions a role may use.

**`scoutDirs`** · `packages/agent-factory/src/agents/scouts.ts:131-138` · function · ×2 files · ×2 uses

```ts
export async function scoutDirs(caller?: AgentCaller): Promise<string[]>
```

**`scoutView`** · `packages/agent-factory/src/agents/scouts.ts:307-310` · function · ×2 files · ×3 uses

```ts
export async function scoutView(dir: string): Promise<ScoutView>
```

The scout's view; `usage.cost` in dollars, unrounded.

**`sessionRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:48-55` · function · ×2 files · ×2 uses

```ts
export function sessionRecords(records: readonly AgentRecord[]): AgentRecord[]
```

The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session.

**`sumAll`** · `packages/agent-factory/src/agents/metrics.ts:68-70` · function · ×2 files · ×5 uses

```ts
export function sumAll(values: readonly (number | null)[]): number | null
```

The sum, null as soon as one value is unknown: a mean over it must not leave a member out.

**`sumFigures`** · `packages/agent-factory/src/agents/session-figures.ts:240-259` · function · ×2 files · ×2 uses

```ts
export function sumFigures(figures: readonly SessionFigures[]): SessionFigures | null
```

Several agents' figures as one, `peakContext` the largest; null for none.

**`taskCost`** · `packages/agent-factory/src/agents/metrics.ts:108-110` · function · ×2 files · ×2 uses

```ts
export function taskCost(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): number | null
```

**`taskCount`** · `packages/agent-factory/src/agents/metrics.ts:99-101` · function · ×2 files · ×3 uses

```ts
export function taskCount(tasks: readonly { state: State | "pending" }[]): { done: number; total: number }
```

Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike.

**`threadRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:96-98` · function · ×2 files · ×2 uses

```ts
export function threadRecordPath(session: string): string
```

**`AgentContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:29` · type · ×1 files · ×3 uses

```ts
export type AgentContext
```

One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens.

**`ContextInputs`** · `packages/agent-factory/src/agents/context-launcher.ts:56` · type · ×1 files · ×1 uses

```ts
export type ContextInputs
```

**`ContextPartRecord`** · `packages/agent-factory/src/agents/agent-contexts.ts:16` · type · ×1 files · ×1 uses

```ts
export type ContextPartRecord
```

One rendered part of an agent's first context, as the agent got it.

**`DeliveredOverview`** · `packages/agent-factory/src/agents/context-map.ts:39` · type · ×1 files · ×1 uses

```ts
export type DeliveredOverview
```

**`DoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:113` · type · ×1 files · ×4 uses

```ts
export type DoneTasks
```

Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null.

**`FILE_CHANGE_TOOLS`** · `packages/agent-factory/src/agents/session-figures.ts:21` · constant · ×1 files · ×1 uses

```ts
export const FILE_CHANGE_TOOLS: readonly string[]
```

The tools whose call changes a file.

**`FlowState`** · `packages/agent-factory/src/agents/wave-flow.ts:13` · type · ×1 files · ×3 uses

```ts
export type FlowState
```

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:41` · type · ×1 files · ×2 uses

```ts
export type MapContext
```

The map parts of a launch context and the overviews they hold.

**`MapUse`** · `packages/agent-factory/src/agents/map-use.ts:28-31` · type · ×1 files · ×1 uses

```ts
export type MapUse
```

**`MapUseEntry`** · `packages/agent-factory/src/agents/map-use.ts:32` · type · ×1 files · ×1 uses

```ts
export type MapUseEntry
```

**`NoteOutcome`** · `packages/agent-factory/src/agents/map-use.ts:26` · type · ×1 files · ×1 uses

```ts
export type NoteOutcome
```

**`PROMPT_CODER_TIERS`** · `packages/agent-factory/src/agents/prompts.ts:100-101` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER_TIERS
```

Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task.
It names the tiers `roles.coder` allows (a repository's `factory.yaml`): change both together.

**`PlanScout`** · `packages/agent-factory/src/agents/scouts.ts:355` · type · ×1 files · ×1 uses

```ts
export type PlanScout
```

A scout started for a plan, whoever started it.

**`PlanTasks`** · `packages/agent-factory/src/agents/metrics.ts:127` · type · ×1 files · ×1 uses

```ts
export type PlanTasks
```

A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms).

**`RATE_LIMIT_RETRIES`** · `packages/agent-factory/src/agents/role-child.ts:71` · constant · ×1 files · ×2 uses

```ts
export const RATE_LIMIT_RETRIES
```

Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all.

**`ROLES_DIR`** · `packages/agent-factory/src/agents/prompts.ts:16` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIR
```

The read-only roles' role files (harness-bridge's role file format) and the files they load as context.

**`RoleLaunch`** · `packages/agent-factory/src/agents/role-child.ts:89-125` · interface · ×1 files · ×1 uses

```ts
export interface RoleLaunch
```

A read-only role child (`pi/reviewer-tool.ts`) in a reading folder it may read, not change.

**`RoleRow`** · `packages/agent-factory/src/agents/agent-roles.ts:50-57` · interface · ×1 files · ×3 uses

```ts
export interface RoleRow
```

- `fastSystem`: the system prompt of a fast-lane task, for the roles a task runs as
- `firstMessages`: the first message per context role: the role's own, plus a message kind where it differs
- `extension`: the factory extension module `pi/factory-agent.ts` runs for the role; absent: the role has no factory tool
- `planValue`: the agent value naming the role's plan store; without one, a coder kind's plan is its task's

**`SCOUT_LENGTHS`** · `packages/agent-factory/src/agents/scouts.ts:68` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LENGTHS
```

How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`).

**`SCOUT_MEMORY_SECTION`** · `packages/agent-factory/src/agents/prompts.ts:146` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_MEMORY_SECTION
```

The report's last section, appended by the scout runner from its written log, never asked of the model.

**`SCOUT_PLAN_ENV`** · `packages/agent-factory/src/agents/scouts.ts:56` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_PLAN_ENV
```

The store of the plan the scout was sent for; unset without a plan.

**`SCOUT_REPORT_HEAD_COUNT`** · `packages/agent-factory/src/agents/prompts.ts:144` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_HEAD_COUNT
```

**`SCOUT_REPORT_SECTIONS`** · `packages/agent-factory/src/agents/prompts.ts:141` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_SECTIONS
```

The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.

**`SCOUT_SNAPSHOT_REFS`** · `packages/agent-factory/src/agents/scouts.ts:59` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_SNAPSHOT_REFS
```

Where the refs of the scouts' snapshots are: each is deleted when its scout ends.

**`SERVER_TOOL_PREFIX`** · `packages/agent-factory/src/agents/thread-transcript.ts:35` · constant · ×1 files · ×1 uses

```ts
export const SERVER_TOOL_PREFIX
```

How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi.

**`SUPERVISOR_SCOUT_TIERS`** · `packages/agent-factory/src/agents/scouts.ts:388` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_SCOUT_TIERS
```

The tiers the supervisor may pick for its scouts.

**`SUPERVISOR_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:226-274` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_TOOLS
```

The user's own pi: it loads the plugin directly, without the visibility filter.
The rest is reached by `help {about}` and the CLI; it holds every action the factory calls itself as "supervisor".
The `factory` tool leaves out the repair-marked ones (`offeredActions`); they stay callable.

**`Span`** · `packages/agent-factory/src/agents/wave-flow.ts:12` · type · ×1 files · ×2 uses

```ts
export type Span
```

**`TaskFact`** · `packages/agent-factory/src/agents/metrics.ts:41-47` · interface · ×1 files · ×1 uses

```ts
export interface TaskFact
```

A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started.

**`ThreadFollower`** · `packages/agent-factory/src/agents/thread-transcript.ts:398-520` · class · ×1 files · ×3 uses

```ts
export class ThreadFollower
```

Follows a thread's runs, delivering their Pi events while they go on.

**`ThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:79` · type · ×1 files · ×1 uses

```ts
export type ThreadRecord
```

The assignment file shape of a pi-slot host plus the thread's workspace as given (a symlink is not resolved).
`factoryRoot`: the factory root of the release that launched the run; its tool calls run from there.

**`VISIBILITY_TOOL`** · `packages/agent-factory/src/agents/agent-roles.ts:285` · constant · ×1 files · ×4 uses

```ts
export const VISIBILITY_TOOL
```

**`addDoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:122-124` · function · ×1 files · ×1 uses

```ts
export function addDoneTasks(parts: readonly DoneTasks[]): DoneTasks
```

Several waves' done tasks as one.

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:135-161` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: goalMap's index with files,
or taskMap's index of directories and writer instructions) and one part per directory a goal or task may name
(`on-demand`: its view at the role's detail), each rendered exactly as `goalMap` and `taskMap` render it.
- A map that cannot be read answers no parts and a `note` naming the error

**`bareToolName`** · `packages/agent-factory/src/agents/thread-transcript.ts:96` · constant · ×1 files · ×1 uses

```ts
export const bareToolName
```

**`bindGrant`** · `packages/agent-factory/src/agents/tool-server.ts:214-216` · function · ×1 files · ×1 uses

```ts
export async function bindGrant(grant: string, session: string, engineSession?: string): Promise<void>
```

Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`:
the engine's id of a supervisor thread whose `session` is gigachad's alias of it.

**`byType`** · `packages/agent-factory/src/agents/metrics.ts:88-96` · function · ×1 files · ×1 uses

```ts
export function byType(runs: readonly Pick<AgentRun, "type" | "usage" | "time">[]): TypeTotals
```

The runs by type, in the order of each type's first run.

**`callerKey`** · `packages/agent-factory/src/agents/agent-runs.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function callerKey(caller: AgentCaller): string
```

The caller's file and directory name: `<kind>-<id URI-encoded>` (`none` for a caller without id).

**`contextPart`** · `packages/agent-factory/src/agents/agent-contexts.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function contextPart(name: string, source: string, stable: boolean, text: string): ContextPartRecord
```

**`deliveryRecordsDir`** · `packages/agent-factory/src/agents/tool-server.ts:108-110` · function · ×1 files · ×1 uses

```ts
export function deliveryRecordsDir(): string
```

**`directoryOverviewState`** · `packages/agent-factory/src/agents/map-use.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function directoryOverviewState(state: DirectoryState): OverviewState
```

A map view's `DirectoryState` as this log records it.

**`directoryPath`** · `packages/agent-factory/src/agents/scouts.ts:42-45` · function · ×1 files · ×2 uses

```ts
export function directoryPath(path: string): string
```

`path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root ("").

**`doneTasks`** · `packages/agent-factory/src/agents/metrics.ts:116-119` · function · ×1 files · ×2 uses

```ts
export function doneTasks(tasks: readonly { state: State | "pending"; cost: number | null; time: number | null }[]): DoneTasks
```

The done ones of `tasks`, summed.

**`extensionArgs`** · `packages/agent-factory/src/agents/agent-roles.ts:308-311` · function · ×1 files · ×1 uses

```ts
export function extensionArgs(): string[]
```

The pi argv part every factory pi gets: only the factory's extensions, no context files, skills, prompts or themes.

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:198-205` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map
cannot be read, as `goalMap` then gives none.

**`handleRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:71-78` · function · ×1 files · ×1 uses

```ts
export async function handleRecords(handle: string): Promise<AgentRecord[]>
```

Every record of the agent `<type>:<id>`, `id` its own or a unique prefix of it, over every caller's log; none without
a match. A prefix that matches more than one handle is `invalid`.

**`issueGrant`** · `packages/agent-factory/src/agents/tool-server.ts:205-208` · function · ×1 files · ×1 uses

```ts
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }>
```

A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks.

**`launchWay`** · `packages/agent-factory/src/agents/role-child.ts:139-141` · function · ×1 files · ×1 uses

```ts
export async function launchWay(input: RoleLaunch): Promise<AgentWay>
```

`agentWay` of a role child's session, unless its caller decided it.

**`modelCall`** · `packages/agent-factory/src/agents/metrics.ts:23-28` · function · ×1 files · ×2 uses

```ts
export function modelCall(entry: Entry): Entry | null
```

The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's; null for any other entry.

**`modelRequests`** · `packages/agent-factory/src/agents/thread-transcript.ts:167-175` · function · ×1 files · ×1 uses

```ts
export async function modelRequests(engine: Engine, thread: SessionId): Promise<ModelRequest[]>
```

Every model request of the thread's conversation, oldest first, over all its pages.

**`outputBeforeFirstFileChange`** · `packages/agent-factory/src/agents/session-figures.ts:227-237` · function · ×1 files · ×1 uses

```ts
export function outputBeforeFirstFileChange(entries: readonly Entry[]): number
```

The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without one.

**`perTask`** · `packages/agent-factory/src/agents/metrics.ts:130-143` · function · ×1 files · ×1 uses

```ts
export function perTask(plans: readonly PlanTasks[], window: Window): PerTask
```

`plans`: newest first.

**`planScouts`** · `packages/agent-factory/src/agents/scouts.ts:358-372` · function · ×1 files · ×1 uses

```ts
export async function planScouts(plan: string): Promise<PlanScout[]>
```

Every scout of `plan` (its store), oldest first.

**`rangedReadDecision`** · `packages/agent-factory/src/agents/thread-agent.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function rangedReadDecision(call: ToolCallRequest): ToolDecision
```

Allows a call, an unranged `read` ranged from the file start.

**`rateLimitError`** · `packages/agent-factory/src/agents/role-child.ts:151-154` · function · ×1 files · ×1 uses

```ts
export function rateLimitError(events: readonly PiEvent[]): string | null
```

The provider's rate-limit error that ended the child's run, null when its run did not end on one.

**`rateLimitWaitMs`** · `packages/agent-factory/src/agents/role-child.ts:157` · constant · ×1 files · ×1 uses

```ts
export const rateLimitWaitMs
```

The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first.

**`readAgentContexts`** · `packages/agent-factory/src/agents/agent-contexts.ts:45-62` · function · ×1 files · ×1 uses

```ts
export async function readAgentContexts(session: AgentSession): Promise<AgentContext[]>
```

The session's launches in file order; lines before any launch are skipped.

**`readMapReport`** · `packages/agent-factory/src/agents/map-use.ts:89-92` · function · ×1 files · ×1 uses

```ts
export async function readMapReport(store: string): Promise<MapReport | null>
```

The map report last written for `store`; null before any.

**`readMapUse`** · `packages/agent-factory/src/agents/map-use.ts:62-73` · function · ×1 files · ×1 uses

```ts
export async function readMapUse(plan: string): Promise<MapUseEntry[]>
```

The uses of `plan`, oldest first.

**`readScout`** · `packages/agent-factory/src/agents/scouts.ts:244-248` · function · ×1 files · ×1 uses

```ts
export async function readScout(dir: string): Promise<Scout>
```

**`recordScoutState`** · `packages/agent-factory/src/agents/scouts.ts:211-231` · function · ×1 files · ×2 uses

```ts
export async function recordScoutState(dir: string, state: ScoutState, error?: string): Promise<void>
```

Sets the scout's state unless it is final already; a stale read is read again.

**`recordingToolServer`** · `packages/agent-factory/src/agents/role-child.ts:529-554` · function · ×1 files · ×1 uses

```ts
export async function recordingToolServer(grant: { role: string; tools: readonly string[] }, record: ThreadRecord): Promise<{ server: ToolServer; revokeUnsettled(): Promise<void> }>
```

The tool server's `factory` server for one thread start, writing the thread's record as its grant is bound, before
the first run. It issues `grant` whatever the places asked of it: the factory's tools are its own.
`revokeUnsettled`: after a failed start, revokes the grant unless it was bound or revoked: the machine-wide tool
server would keep it for the life of its process (runRole revokes its own failures).

**`revokeGrant`** · `packages/agent-factory/src/agents/tool-server.ts:219-221` · function · ×1 files · ×1 uses

```ts
export async function revokeGrant(grant: string): Promise<void>
```

Drops an issued, unbound grant; one that is bound or gone is no error (`revokeSession` drops a bound one).

**`revokeSession`** · `packages/agent-factory/src/agents/tool-server.ts:224-226` · function · ×1 files · ×1 uses

```ts
export async function revokeSession(session: string): Promise<void>
```

Drops every token bound to the session, on both servers, and its supervisor binding.

**`scoutDir`** · `packages/agent-factory/src/agents/scouts.ts:118-120` · function · ×1 files · ×1 uses

```ts
export function scoutDir(caller: AgentCaller, id: string): string
```

**`scoutDirOf`** · `packages/agent-factory/src/agents/scouts.ts:483-485` · function · ×1 files · ×1 uses

```ts
export async function scoutDirOf(id: string): Promise<string>
```

The folder of the scout whose id is `id` or starts with it.

**`scoutFacts`** · `packages/agent-factory/src/agents/scouts.ts:285-304` · function · ×1 files · ×1 uses

```ts
export async function scoutFacts(dir: string): Promise<Omit<ScoutView, "usage">>
```

The scout's view without its usage: reads the scout's own files, never its session.

**`scoutTier`** · `packages/agent-factory/src/agents/scouts.ts:392-397` · function · ×1 files · ×1 uses

```ts
export function scoutTier(caller: AgentCaller["kind"], tier: unknown): Tier | undefined
```

The tier `tier` a scout of a `caller` runs on; undefined: the `scout` role's.

**`scoutsDir`** · `packages/agent-factory/src/agents/scouts.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function scoutsDir(): string
```

**`sendScout`** · `packages/agent-factory/src/agents/scouts.ts:455-480` · function · ×1 files · ×1 uses

```ts
export async function sendScout(request: ScoutRequest, env?: RunnerEnv): Promise<{ dir: string; joined: boolean }>
```

The scout for `request`: the one of its repository's map working on the concern (joined), else a new one. `dir`: the scout's directory.

**`sessionFigures`** · `packages/agent-factory/src/agents/session-figures.ts:78-92` · function · ×1 files · ×1 uses

```ts
export function sessionFigures(entries: readonly Entry[]): SessionFigures
```

The figures of one or several sessions' entries, concatenated.

**`sessionRounds`** · `packages/agent-factory/src/agents/session-figures.ts:158-179` · function · ×1 files · ×1 uses

```ts
export function sessionRounds(entries: readonly Entry[]): CoderTime["rounds"]
```

The rounds of a task's session with their times and the cost of their model calls.

**`sessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:111-113` · function · ×1 files · ×1 uses

```ts
export async function sessionThread(session: AgentSession): Promise<SessionId | null>
```

The session's last engine thread, the one a run resumes; null when it has none.

**`sessionThreads`** · `packages/agent-factory/src/agents/agent-runs.ts:106-108` · function · ×1 files · ×3 uses

```ts
export async function sessionThreads(session: AgentSession): Promise<SessionId[]>
```

Every engine thread of the session, oldest first; none when it has none.

**`sessionTime`** · `packages/agent-factory/src/agents/session-figures.ts:125-149` · function · ×1 files · ×1 uses

```ts
export function sessionTime(entries: readonly Entry[]): Pick<CoderTime, "modelMs" | "toolsMs">
```

The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a model call.

**`supervisorBindingPath`** · `packages/agent-factory/src/agents/tool-server.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingPath(session: string): string
```

**`supervisorBindingsDir`** · `packages/agent-factory/src/agents/tool-server.ts:100-102` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingsDir(): string
```

**`taskUsage`** · `packages/agent-factory/src/agents/metrics.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function taskUsage(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): Usage | null
```

A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records).

**`threadAgent`** · `packages/agent-factory/src/agents/thread-agent.ts:42-46` · function · ×1 files · ×1 uses

```ts
export async function threadAgent(role: AgentRole, systemPrompt: string, roleFile: Role): Promise<(agent: AgentDefinition) => AgentDefinition>
```

Makes the definition of a thread of `roleFile` that of the factory's `role` with `systemPrompt`.

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:40-49` · function · ×1 files · ×1 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId): Promise<TranscriptItem[]>
```

Every item of the thread's transcript, oldest first, over all its pages.

**`visibleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:298-305` · function · ×1 files · ×1 uses

```ts
export function visibleTools(role: AgentRole, loaded: readonly string[]): string[]
```

The subset of `loaded` that the role's model sees; the configured hidden tools never.

**`waitForScout`** · `packages/agent-factory/src/agents/scouts.ts:407-415` · function · ×1 files · ×2 uses

```ts
export async function waitForScout(dir: string, signal?: AbortSignal): Promise<{ scout: ScoutView; timedOut: boolean }>
```

Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest.

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/role-child.ts:160-167` · function · ×1 files · ×1 uses

```ts
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean>
```

Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end.

**`waveFlow`** · `packages/agent-factory/src/agents/wave-flow.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function waveFlow(input: FlowInput): WaveFlow
```

**`waveTime`** · `packages/agent-factory/src/agents/metrics.ts:152-167` · function · ×1 files · ×1 uses

```ts
export function waveTime(wave: WaveSpans, tasks: readonly Partial<Record<State | "gates", number>>[]): WaveTime
```

Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's
`reviewing` and `merging` time not spent in its gates or reviews is its rebase and landing (`merge`); `queued` counts nowhere.

**`writeMapReport`** · `packages/agent-factory/src/agents/map-use.ts:94-96` · function · ×1 files · ×1 uses

```ts
export async function writeMapReport(store: string, report: MapReport): Promise<void>
```

**`writeScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:183-190` · function · ×1 files · ×1 uses

```ts
export async function writeScoutDeclaration(dir: string, declaration: ScoutDeclaration): Promise<void>
```

**`writtenLog`** · `packages/agent-factory/src/agents/scouts.ts:267-269` · function · ×1 files · ×2 uses

```ts
export function writtenLog(dir: string): Log<typeof written.fields>
```

The log of the scout's map writes, one item per accepted overview or note and per confirmed note path.
