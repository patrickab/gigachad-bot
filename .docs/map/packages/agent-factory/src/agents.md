# `packages/agent-factory/src/agents`

Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost.

Tasks, waves, plans and workspaces all need agents; this directory gives them one table of the agent roles and one way to find out later what an agent was told, did and cost. A role's definition, `agents/<role>.md` at the repository's root, holds its general prompt and built-in tools; the factory's own rules are files in the package's `protocol/`, which `prompts.ts` loads. The role's row in `agent-roles.ts` says which of them follow the definition, in which order, and which factory tools the role gets; a launch may withhold some of those tools, which also leaves out the prompt parts about them. Every agent runs as a thread of an agent engine, set up by `thread-agent.ts`, which keeps secrets out of its shell commands; its results are translated into the session format of Pi (the coding agent program), so cost sums, views and statistics read them like session files.

At launch `context-launcher.ts` puts together the configured prompt fragments, the definition's prompt (left out in the fast lane, a task's short system prompt), the role row's rules, the caller's inputs and parts of the repository map, and logs the launch in append-only files. `context-map.ts` renders those map parts: an index of the directories and views chosen by a task's files and `reads` (map paths the caller says the agent should know), by an orchestrator's `reads` or else its goal, or every directory for the architect; a reviewer also gets who outside its diff uses the exports the diff changed (`changed-exports.ts`). Read-only roles run through `role-child.ts`, which leases a checkout and puts back changes the agent made to files git does not ignore; coders and documenters are started by the task runner. Both start threads through `thread-launch.ts`. An agent hands over its result by calling a tool made for that, whose shape is a contract (a named schema under `agents/contracts/`); a read-only run without a contract answers in text. `hand-over.ts` keeps with the session what a turn expects and what the agent handed over, for read-only agents and for coders (whose side lies in the task area). A required hand-over that is missing is asked for in one more turn, and what the receiver refuses goes back to the agent a limited number of times. A read-only run that is to hand over on a thread without the contract's tool ends `failed`. After a provider's rate limit, a read-only agent and a task's coder run again after the wait `rate-limit-wait.ts` decides; a read-only agent whose caller has a fallback does not wait for a quota reset. A scout is a read-only agent that takes one task from its caller and returns one report, in a form the caller names or in the usual sections (`subagents.ts`), on the model tier the caller picks, else its role's, in its own detached process (`scout-runner.ts`). Reported findings are judged by explainers, scouts on the big tier that are offered neither the tool that writes the map nor the one that reports findings; a detached job per repository sends them one at a time (`explainers.ts`). Engine threads reach the factory's tools through one tool server per machine, which accepts only the tools each thread was granted; a process of a newer release replaces it when it needs it, and a thread's calls, the message tool's excepted, run from the release its record names (the server's own where that one is not on disk; a bound supervisor's from the current one). Readers find an agent's sessions through its launch records, and `thread-transcript.ts` merges session file and threads into the entries from which costs and figures are derived.

For the factory's message pools, through which agents and supervisors write to each other, `messages.ts` defines names and addresses, the tool server's process holds all messages (`message-host.ts`), and other processes reach them through `message-client.ts`, which repeats a call at the next tool server when the one it asked ended, except a call of the agents' message tool that may already have been carried out.

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`agent-contexts.ts`](agents/agent-contexts.ts.md)         | Records what text each agent session was given as context at launch, and how much of its first request hit the cache. |
| [`agent-definitions.ts`](agents/agent-definitions.ts.md)   | Loads and checks the definition file of each factory agent role, which says what that agent is and which tools it has. |
| [`agent-roles.ts`](agents/agent-roles.ts.md)               | Defines for each agent role its prompt parts and its allowed tools and factory actions. |
| [`agent-runs.ts`](agents/agent-runs.ts.md)                 | Logs every agent launch and finds an agent's session files and engine threads from those records. |
| [`changed-exports.ts`](agents/changed-exports.ts.md)       | Adds to a reviewer's map which files and tests outside its diff use the exports the diff changed or removed, as they… |
| [`context-launcher.ts`](agents/context-launcher.ts.md)     | Builds every agent's system prompt and first message from its role's definition and declared parts. |
| [`context-map.ts`](agents/context-map.ts.md)               | Renders the parts of the repository map that go into an agent's first context, chosen by its files, reads or goal. |
| [`explainer-queue.ts`](agents/explainer-queue.ts.md)       | Decides which findings the next explainer run gets and records what its answer does to them. |
| [`explainer-runner.ts`](agents/explainer-runner.ts.md)     | Detached background job that works through one repository's queue of explainer requests until none is left. |
| [`explainers.ts`](agents/explainers.ts.md)                 | Starts and reports the background job that has scouts work through a repository's reported findings. |
| [`hand-over.ts`](agents/hand-over.ts.md)                   | Records what result an agent's turn must hand over and what the agent handed in, checked against a schema. |
| [`map-use.ts`](agents/map-use.ts.md)                       | Logs how agents were given, read and wrote the repository map, and keeps each plan's map report. |
| [`message-client.ts`](agents/message-client.ts.md)         | How every factory process sends and reads messages between agents and people, by asking the one process that holds them. |
| [`message-host.ts`](agents/message-host.ts.md)             | Holds the machine's one store of messages between agents and answers all requests about them. |
| [`messages.ts`](agents/messages.ts.md)                     | Defines the names of the factory's message pools and addresses, and reads the factory's data of a pool message. |
| [`metrics.ts`](agents/metrics.ts.md)                       | Computes the costs, times and counts the factory shows about its agent runs, tasks, waves and plans. |
| [`prompts.ts`](agents/prompts.ts.md)                       | Loads the factory's own prompt texts for its agent roles and declares the scout's report format. |
| [`rate-limit-wait.ts`](agents/rate-limit-wait.ts.md)       | Decides how long an agent waits before running again after a model provider's rate limit, and does the waiting. |
| [`reads.ts`](agents/reads.ts.md)                           | Checks the `reads` of a start: refuses blank or repeated paths, and names the paths a commit does not hold, which count… |
| [`role-child.ts`](agents/role-child.ts.md)                 | Runs the factory's read-only agents, such as reviewers and scouts, as threads of the agent engine. |
| [`scout-runner.ts`](agents/scout-runner.ts.md)             | Background process that carries out one scout: waits its turn, runs the agent and saves its report. |
| [`scout-test-kit.ts`](agents/scout-test-kit.ts.md)         | Test helper that fakes scouts, the factory's read-only exploring agents, without starting a real agent |
| [`scouts.ts`](agents/scouts.ts.md)                         | Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map. |
| [`session-figures.ts`](agents/session-figures.ts.md)       | Counts what an agent's session used and did: tokens, turns, tool calls, failures, and where its time and rounds went. |
| [`subagents.ts`](agents/subagents.ts.md)                   | Defines each subagent type, today the scout alone: its parameters and the text of the tool that starts one. |
| [`thread-agent.ts`](agents/thread-agent.ts.md)             | Turns a factory role and launch into what an engine thread starts with: model, prompt, tools and settings. |
| [`thread-launch.ts`](agents/thread-launch.ts.md)           | Starts a factory agent as a thread of the agent engine and records that launch, for every place that launches one. |
| [`thread-transcript.ts`](agents/thread-transcript.ts.md)   | Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way. |
| [`tool-failures.ts`](agents/tool-failures.ts.md)           | Logs the tool calls of agents and supervisors that ended in an error, and reads those logs back. |
| [`tool-server-runner.ts`](agents/tool-server-runner.ts.md) | Background process, one per machine, that serves the factory's tools to agent threads and holds their messages. |
| [`tool-server.ts`](agents/tool-server.ts.md)               | Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools. |
| [`wave-flow.ts`](agents/wave-flow.ts.md)                   | Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time. |

## Entry points

- [`packages/agent-factory/src/agents/explainer-runner.ts`](agents/explainer-runner.ts.md) — Explainer job process: `bun explainer-runner.ts <explainer dir>`, started by the explainer's wake
- [`packages/agent-factory/src/agents/scout-runner.ts`](agents/scout-runner.ts.md) — Detached process of one scout: `bun scout-runner.ts <scout dir>`
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](agents/tool-server-runner.ts.md) — Machine-wide tool server process: `bun tool-server-runner.ts`, started on demand by its client

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sumKnown`](agents/metrics.ts.md#interface-sumKnown) | function | ×12 | ×31 | The sum of the known values; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:62-65` |
| [`AgentSession`](agents/agent-contexts.ts.md#interface-AgentSession) | type | ×11 | ×22 | An agent's Pi session: its folder and session id. | `packages/agent-factory/src/agents/agent-contexts.ts:34` |
| [`postAddress`](agents/messages.ts.md#interface-postAddress) | function | ×11 | ×24 |  | `packages/agent-factory/src/agents/messages.ts:67-78` |
| [`sessionFile`](agents/agent-runs.ts.md#interface-sessionFile) | function | ×9 | ×17 | The session's file `&lt;time>_&lt;id>.jsonl` in its dir, null before it exists. | `packages/agent-factory/src/agents/agent-runs.ts:83-86` |
| [`ScoutView`](agents/scouts.ts.md#interface-ScoutView) | interface | ×7 | ×20 | A scout as this package answers it: clients of `answers.ts` read all but `answer`. | `packages/agent-factory/src/agents/scouts.ts:133-138` |
| [`cost`](agents/metrics.ts.md#interface-cost) | function | ×7 | ×17 | The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names… | `packages/agent-factory/src/agents/metrics.ts:78-80` |
| [`known`](agents/metrics.ts.md#interface-known) | function | ×7 | ×18 |  | `packages/agent-factory/src/agents/metrics.ts:183-185` |
| [`parsePool`](agents/messages.ts.md#interface-parsePool) | function | ×7 | ×18 | null for a name of no known form. | `packages/agent-factory/src/agents/messages.ts:81-108` |
| [`parsePost`](agents/messages.ts.md#interface-parsePost) | function | ×7 | ×14 | null for an address of no known form. | `packages/agent-factory/src/agents/messages.ts:111-131` |
| [`poolName`](agents/messages.ts.md#interface-poolName) | function | ×7 | ×12 |  | `packages/agent-factory/src/agents/messages.ts:50-65` |
| [`readThreadRecord`](agents/tool-server.ts.md#interface-readThreadRecord) | function | ×7 | ×12 | The thread record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:155-157` |
| [`sessionEntries`](agents/agent-runs.ts.md#interface-sessionEntries) | function | ×7 | ×11 | The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line… | `packages/agent-factory/src/agents/agent-runs.ts:93-96` |
| [`PendingMessage`](agents/message-host.ts.md#interface-PendingMessage) | type | ×6 | ×24 | An undelivered message with what its agent reads. `isLateReturn`: it starts no turn. | `packages/agent-factory/src/agents/message-host.ts:33` |
| [`checkOf`](agents/hand-over.ts.md#interface-checkOf) | function | ×6 | ×6 | `check` for any stored value: it gets the value of an older thread as the contract reads it now. | `packages/agent-factory/src/agents/hand-over.ts:41-43` |
| [`compose`](agents/context-launcher.ts.md#interface-compose) | function | ×6 | ×6 | The `role`'s system prompt and first message from `inputs`, and their parts. | `packages/agent-factory/src/agents/context-launcher.ts:154-165` |
| [`messageData`](agents/messages.ts.md#interface-messageData) | function | ×6 | ×6 | The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error. | `packages/agent-factory/src/agents/messages.ts:153-160` |
| [`readAgentRecords`](agents/agent-runs.ts.md#interface-readAgentRecords) | function | ×6 | ×8 | The caller's records in file order; none without a log. | `packages/agent-factory/src/agents/agent-runs.ts:45-47` |
| [`recordMapUse`](agents/map-use.ts.md#interface-recordMapUse) | function | ×6 | ×9 | Append `uses` to `plan`'s log, or to today's file without a plan or its store folder; never throws. | `packages/agent-factory/src/agents/map-use.ts:82-89` |
| [`AgentCaller`](answers.ts.md#interface-AgentCaller) | re-export | ×5 | ×8 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/agents/agent-runs.ts:26` |
| [`AgentRole`](agents/agent-roles.ts.md#interface-AgentRole) | type | ×5 | ×5 |  | `packages/agent-factory/src/agents/agent-roles.ts:240` |
| [`MESSAGE_TOOL_NAME`](agents/session-figures.ts.md#interface-MESSAGE_TOOL_NAME) | constant | ×5 | ×6 | The message pools' tool in the threads of every role. | `packages/agent-factory/src/agents/session-figures.ts:25` |
| [`ToolFailure`](agents/tool-failures.ts.md#interface-ToolFailure) | type | ×5 | ×14 |  | `packages/agent-factory/src/agents/tool-failures.ts:23` |
| [`agentSessionEntries`](agents/thread-transcript.ts.md#interface-agentSessionEntries) | function | ×5 | ×6 | The session's entries (`readSessionEntries`); its file's only while the engine is unreachable. | `packages/agent-factory/src/agents/thread-transcript.ts:293-295` |
| [`deliveredUses`](agents/context-map.ts.md#interface-deliveredUses) | function | ×5 | ×5 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:60-62` |
| [`fiveNumbers`](agents/metrics.ts.md#interface-fiveNumbers) | function | ×5 | ×14 | Min, quartiles (`quantile`) and max of `values`; null for none. | `packages/agent-factory/src/agents/metrics.ts:188-192` |
| [`pendingMessages`](agents/message-client.ts.md#interface-pendingMessages) | function | ×5 | ×6 | Undelivered messages of `post`, oldest first, each with what its agent reads. | `packages/agent-factory/src/agents/message-client.ts:32-34` |
| [`unknownRuns`](agents/metrics.ts.md#interface-unknownRuns) | function | ×5 | ×5 | The runs whose usage is unknown, named. | `packages/agent-factory/src/agents/metrics.ts:83-85` |
| [`AgentRecord`](agents/agent-runs.ts.md#interface-AgentRecord) | type | ×4 | ×10 | `handle`: `&lt;type>:&lt;id>` (`contexts.get`'s handle); `at`: the launch, ISO. | `packages/agent-factory/src/agents/agent-runs.ts:28` |
| [`FORMER_AGENT_ROLES`](agents/agent-roles.ts.md#interface-FORMER_AGENT_ROLES) | constant | ×4 | ×5 | The roles that no longer run, for readers of stored records alone: those keep the names as they were written. | `packages/agent-factory/src/agents/agent-roles.ts:243` |
| [`MapReport`](agents/map-use.ts.md#interface-MapReport) | type | ×4 | ×8 | The plan's use of the repository map (contract plans-report). | `packages/agent-factory/src/agents/map-use.ts:128-136` |
| [`SPAWN_SUBAGENT_TOOL_NAME`](agents/subagents.ts.md#interface-SPAWN_SUBAGENT_TOOL_NAME) | constant | ×4 | ×4 |  | `packages/agent-factory/src/agents/subagents.ts:107` |
| [`ToolRole`](agents/agent-roles.ts.md#interface-ToolRole) | type | ×4 | ×13 | A role that sees tools: an agent role, or the user's own pi. | `packages/agent-factory/src/agents/agent-roles.ts:251` |
| [`agentSessions`](agents/agent-runs.ts.md#interface-agentSessions) | function | ×4 | ×4 | The distinct sessions the records of `handle` name, in order of their first launch. | `packages/agent-factory/src/agents/agent-runs.ts:60-62` |
| [`callUsage`](agents/metrics.ts.md#interface-callUsage) | function | ×4 | ×5 | The usage of the model call `entry` holds, null for any other entry. | `packages/agent-factory/src/agents/metrics.ts:31-33` |
| [`cancelScouts`](agents/scouts.ts.md#interface-cancelScouts) | function | ×4 | ×5 | Cancels every scout of `caller` that has not ended (a cancelled task or wave), except those `isKept` holds for. One… | `packages/agent-factory/src/agents/scouts.ts:401-409` |
| [`composedPrompt`](agents/role-child.ts.md#interface-composedPrompt) | constant | ×4 | ×4 |  | `packages/agent-factory/src/agents/role-child.ts:283` |
| [`newPathRows`](agents/reads.ts.md#interface-newPathRows) | constant | ×4 | ×5 | The card row naming the paths `newPathsOf` found; none when all exist. | `packages/agent-factory/src/agents/reads.ts:19-20` |
| [`readSupervisorBinding`](agents/tool-server.ts.md#interface-readSupervisorBinding) | function | ×4 | ×7 | The supervisor binding of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:165-167` |
| [`requireReads`](agents/reads.ts.md#interface-requireReads) | function | ×4 | ×4 | Refuses a blank or repeated path as `invalid`; `where` names the field, e.g. `tasks[0].reads`. | `packages/agent-factory/src/agents/reads.ts:9-16` |
| [`runsUsage`](agents/metrics.ts.md#interface-runsUsage) | function | ×4 | ×5 | The known usages summed; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:73-75` |
| [`sessionRecords`](agents/agent-runs.ts.md#interface-sessionRecords) | function | ×4 | ×4 | The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session. | `packages/agent-factory/src/agents/agent-runs.ts:50-57` |
| [`sessionThread`](agents/agent-runs.ts.md#interface-sessionThread) | function | ×4 | ×5 | The session's last engine thread, the one a run resumes; null when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:153-155` |
| [`withRoleSlot`](agents/role-child.ts.md#interface-withRoleSlot) | function | ×4 | ×4 | Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued. `run`… | `packages/agent-factory/src/agents/role-child.ts:205-220` |
| [`ComposedPrompt`](agents/role-child.ts.md#interface-ComposedPrompt) | type | ×3 | ×5 | A composed message and its volatile parts, to record with the launch. | `packages/agent-factory/src/agents/role-child.ts:281` |
| [`HandOverId`](agents/hand-over.ts.md#interface-HandOverId) | type | ×3 | ×3 |  | `packages/agent-factory/src/agents/hand-over.ts:17` |
| [`MapUseTarget`](agents/map-use.ts.md#interface-MapUseTarget) | type | ×3 | ×5 | The folder or file a use shows: its full repository-relative path ("" = the root); `level` null: written before levels… | `packages/agent-factory/src/agents/map-use.ts:40` |
| [`PoolKind`](agents/messages.ts.md#interface-PoolKind) | interface | ×3 | ×7 | Who is in the pools whose names start with `&lt;name>/`. | `packages/agent-factory/src/agents/messages.ts:17-19` |
| [`SUBAGENT_START_PARAMS`](agents/subagents.ts.md#interface-SUBAGENT_START_PARAMS) | constant | ×3 | ×3 |  | `packages/agent-factory/src/agents/subagents.ts:63-68` |
| [`agentSessionIds`](agents/agent-runs.ts.md#interface-agentSessionIds) | function | ×3 | ×3 | The Pi session ids of the distinct sessions of `handle`, oldest first. | `packages/agent-factory/src/agents/agent-runs.ts:65-67` |
| [`confirmMessages`](agents/message-client.ts.md#interface-confirmMessages) | function | ×3 | ×4 | Records messages of `post` as delivered; idempotent. | `packages/agent-factory/src/agents/message-client.ts:37-39` |
| [`isProbe`](agents/session-figures.ts.md#interface-isProbe) | function | ×3 | ×3 | Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`), an… | `packages/agent-factory/src/agents/session-figures.ts:55-62` |
| [`newPathsOf`](agents/reads.ts.md#interface-newPathsOf) | function | ×3 | ×4 | Those of `paths` that `commit` of `repo` holds neither as file nor as folder, each once, as given. Also right for paths… | `packages/agent-factory/src/agents/reads.ts:23-35` |
| [`openQuestions`](agents/message-client.ts.md#interface-openQuestions) | function | ×3 | ×3 | Questions to `to` that have no answer and did not go back, oldest first, delivered or not. | `packages/agent-factory/src/agents/message-client.ts:47-49` |
| [`postMessage`](agents/message-client.ts.md#interface-postMessage) | function | ×3 | ×4 |  | `packages/agent-factory/src/agents/message-client.ts:41-44` |
| [`readDeliveryRecord`](agents/tool-server.ts.md#interface-readDeliveryRecord) | function | ×3 | ×3 | The delivery record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:170-172` |
| [`runRoleChild`](agents/role-child.ts.md#interface-runRoleChild) | function | ×3 | ×3 | A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early. | `packages/agent-factory/src/agents/role-child.ts:228-246` |
| [`sessionThreads`](agents/agent-runs.ts.md#interface-sessionThreads) | function | ×3 | ×5 | Every engine thread of the session, oldest first; none when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:148-150` |
| [`sumAll`](agents/metrics.ts.md#interface-sumAll) | function | ×3 | ×6 | The sum, null as soon as one value is unknown: a mean over it must not leave a member out. | `packages/agent-factory/src/agents/metrics.ts:68-70` |
| [`taskMap`](agents/context-map.ts.md#interface-taskMap) | function | ×3 | ×3 | The map of a task's `files` (repository-relative files or directories) and `reads`, and the writer instructions. | `packages/agent-factory/src/agents/context-map.ts:228-232` |
| [`transcriptItems`](agents/thread-transcript.ts.md#interface-transcriptItems) | function | ×3 | ×3 | The thread's transcript items after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:52-60` |
| [`AGENT_ROLES`](agents/agent-roles.ts.md#interface-AGENT_ROLES) | constant | ×2 | ×3 |  | `packages/agent-factory/src/agents/agent-roles.ts:241` |
| [`AgentContext`](agents/agent-contexts.ts.md#interface-AgentContext) | type | ×2 | ×4 | One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens. | `packages/agent-factory/src/agents/agent-contexts.ts:31` |
| [`CHARS_PER_TOKEN`](agents/agent-contexts.ts.md#interface-CHARS_PER_TOKEN) | constant | ×2 | ×2 | Estimated characters per token: the factory's one token estimate, no tokenizer runs. | `packages/agent-factory/src/agents/agent-contexts.ts:13` |
| [`FlowTask`](agents/wave-flow.ts.md#interface-FlowTask) | interface | ×2 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:14-19` |
| [`Kept`](agents/metrics.ts.md#interface-Kept) | interface | ×2 | ×8 | A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its… | `packages/agent-factory/src/agents/metrics.ts:50-56` |
| [`PI_MESSAGE_TOOL_NAME`](agents/session-figures.ts.md#interface-PI_MESSAGE_TOOL_NAME) | constant | ×2 | ×2 | Its name in a user's own Pi, where another extension may hold `intercom` (`pi-intercom`), and in the logs of older… | `packages/agent-factory/src/agents/session-figures.ts:27` |
| [`PoolRef`](agents/messages.ts.md#interface-PoolRef) | type | ×2 | ×3 |  | `packages/agent-factory/src/agents/messages.ts:23-30` |
| [`PostRef`](agents/messages.ts.md#interface-PostRef) | type | ×2 | ×3 | `pool` of a supervisor: the name of the private pool (`orchestrator/...`, `coder/...` or `architect/...`) it supervises. | `packages/agent-factory/src/agents/messages.ts:32-38` |
| [`ROLES`](agents/agent-roles.ts.md#interface-ROLES) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/agent-roles.ts:128-238` |
| [`RecordedAgentRole`](agents/agent-roles.ts.md#interface-RecordedAgentRole) | type | ×2 | ×4 | A role as a stored record names it. | `packages/agent-factory/src/agents/agent-roles.ts:245` |
| [`RoleLaunch`](agents/role-child.ts.md#interface-RoleLaunch) | interface | ×2 | ×3 | A read-only role child in a reading folder it may read, not change. | `packages/agent-factory/src/agents/role-child.ts:101-139` |
| [`RoleRun`](agents/role-child.ts.md#interface-RoleRun) | interface | ×2 | ×6 | A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).… | `packages/agent-factory/src/agents/role-child.ts:146-153` |
| [`SERVER_TOOL_PREFIX`](agents/thread-transcript.ts.md#interface-SERVER_TOOL_PREFIX) | constant | ×2 | ×4 | How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. | `packages/agent-factory/src/agents/thread-transcript.ts:47` |
| [`ScoutDeclaration`](agents/scouts.ts.md#interface-ScoutDeclaration) | interface | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:104-127` |
| [`ThreadRecord`](agents/tool-server.ts.md#interface-ThreadRecord) | type | ×2 | ×3 | The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).… | `packages/agent-factory/src/agents/tool-server.ts:97-107` |
| [`bareToolName`](agents/thread-transcript.ts.md#interface-bareToolName) | constant | ×2 | ×6 |  | `packages/agent-factory/src/agents/thread-transcript.ts:106` |
| [`callPoolTool`](agents/message-client.ts.md#interface-callPoolTool) | function | ×2 | ×2 | A call of the pool tool by an agent whose process has no tool server grant; `signal` ends the wait for the answer. | `packages/agent-factory/src/agents/message-client.ts:76-78` |
| [`describeSubagentsOrFault`](agents/subagents.ts.md#interface-describeSubagentsOrFault) | function | ×2 | ×2 | `describeSubagents`, or which definition is faulty: for a text whose failure would take the other actions or tools with… | `packages/agent-factory/src/agents/subagents.ts:98-105` |
| [`dropDeliveryRecord`](agents/tool-server.ts.md#interface-dropDeliveryRecord) | function | ×2 | ×5 | Ends the delivery to the session outside its own process. | `packages/agent-factory/src/agents/tool-server.ts:201-203` |
| [`isMessageAsk`](agents/session-figures.ts.md#interface-isMessageAsk) | function | ×2 | ×2 | Whether a call is an `ask` of the message tool; false when its arguments are not known. | `packages/agent-factory/src/agents/session-figures.ts:99-101` |
| [`isMessageTool`](agents/session-figures.ts.md#interface-isMessageTool) | constant | ×2 | ×4 | Whether `name`, without a server's prefix, is the message tool under either name. | `packages/agent-factory/src/agents/session-figures.ts:32` |
| [`missingHandOverPrompt`](agents/hand-over.ts.md#interface-missingHandOverPrompt) | constant | ×2 | ×3 | Asks an agent that has the tool `name` for the hand-over its turn ended without. | `packages/agent-factory/src/agents/hand-over.ts:117` |
| [`openMessageHost`](agents/message-host.ts.md#interface-openMessageHost) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/message-host.ts:48-114` |
| [`pendingPosts`](agents/message-client.ts.md#interface-pendingPosts) | function | ×2 | ×2 | Every post with undelivered messages. One whose messages all go back when fetched is listed too. Every look asks this,… | `packages/agent-factory/src/agents/message-client.ts:55-58` |
| [`pointClientAt`](agents/message-client.ts.md#interface-pointClientAt) | function | ×2 | ×5 | The client of this process talks to `host` instead of the tool server; null: the tool server again. For tests. | `packages/agent-factory/src/agents/message-client.ts:27-29` |
| [`readAgentContexts`](agents/agent-contexts.ts.md#interface-readAgentContexts) | function | ×2 | ×3 | The session's launches in file order; lines before any launch are skipped. | `packages/agent-factory/src/agents/agent-contexts.ts:47-64` |
| [`readHandOver`](agents/hand-over.ts.md#interface-readHandOver) | function | ×2 | ×2 | What the opened turn handed over. Repeatable, also by another process after a crash; marks nothing. | `packages/agent-factory/src/agents/hand-over.ts:103-110` |
| [`readScout`](agents/scouts.ts.md#interface-readScout) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:288-292` |
| [`readSessionEntries`](agents/thread-transcript.ts.md#interface-readSessionEntries) | function | ×2 | ×2 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:302-322` |
| [`readToolFailures`](agents/tool-failures.ts.md#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/agents/tool-failures.ts:47-52` |
| [`realPath`](agents/scouts.ts.md#interface-realPath) | function | ×2 | ×2 | `path` with its symlinks resolved; as given (absolute) when it does not exist. | `packages/agent-factory/src/agents/scouts.ts:448-454` |
| [`recordDelivery`](agents/tool-server.ts.md#interface-recordDelivery) | function | ×2 | ×3 | Records this process as the one delivering the session's notices, and starts the tool server that follows it when none… | `packages/agent-factory/src/agents/tool-server.ts:180-190` |
| [`roleTools`](agents/agent-roles.ts.md#interface-roleTools) | function | ×2 | ×2 | The tools and `factory` actions a role may use. | `packages/agent-factory/src/agents/agent-roles.ts:323-328` |
| [`say`](agents/message-client.ts.md#interface-say) | function | ×2 | ×2 | What a person or a supervisor says to `to` through a factory action. It answers the open question of `to` to `from`:… | `packages/agent-factory/src/agents/message-client.ts:88-100` |
| [`scoutDirs`](agents/scouts.ts.md#interface-scoutDirs) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:162-169` |
| [`scoutView`](agents/scouts.ts.md#interface-scoutView) | function | ×2 | ×3 | The scout's view; `usage.cost` in dollars, unrounded. | `packages/agent-factory/src/agents/scouts.ts:367-370` |
| [`sendScout`](agents/scouts.ts.md#interface-sendScout) | function | ×2 | ×2 | The scout for `request`: the one of its type and its repository's map working on the task (joined), else a new one.… | `packages/agent-factory/src/agents/scouts.ts:563-591` |
| [`standingChanged`](agents/message-client.ts.md#interface-standingChanged) | function | ×2 | ×2 | Someone ended, or who is in charge changed. A hint for speed: correctness never depends on it. | `packages/agent-factory/src/agents/message-client.ts:71-73` |
| [`storyFormat`](agents/context-launcher.ts.md#interface-storyFormat) | function | ×2 | ×2 | The text of `~/.agents/prompts/story-format.md`, null when the file is missing. | `packages/agent-factory/src/agents/context-launcher.ts:29-31` |
| [`sumFigures`](agents/session-figures.ts.md#interface-sumFigures) | function | ×2 | ×2 | Several agents' figures as one, `peakContext` the largest; null for none. | `packages/agent-factory/src/agents/session-figures.ts:258-277` |
| [`takeHandOver`](agents/hand-over.ts.md#interface-takeHandOver) | function | ×2 | ×3 | Takes what the agent hands over: stores it when the opened turn expects `contract`, the value fits its schema and… | `packages/agent-factory/src/agents/hand-over.ts:137-159` |
| [`taskCost`](agents/metrics.ts.md#interface-taskCost) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/metrics.ts:108-110` |
| [`taskCount`](agents/metrics.ts.md#interface-taskCount) | function | ×2 | ×3 | Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike. | `packages/agent-factory/src/agents/metrics.ts:99-101` |
| [`threadContract`](agents/tool-server.ts.md#interface-threadContract) | function | ×2 | ×3 | The contract `name` as the thread of `record` was started with it; undefined when it has no such tool. | `packages/agent-factory/src/agents/tool-server.ts:160-162` |
| [`toolServerPaths`](agents/tool-server.ts.md#interface-toolServerPaths) | function | ×2 | ×2 | The tool server's files: control socket, kit state, kept port, message store, pid lock and log. | `packages/agent-factory/src/agents/tool-server.ts:113-126` |
| [`wakeExplainers`](agents/explainers.ts.md#interface-wakeExplainers) | function | ×2 | ×2 | Starts the explainer of `repo` (a primary checkout) where it has work and does not run; without `repo` that of every… | `packages/agent-factory/src/agents/explainers.ts:108-115` |
| [`withChangedExports`](agents/changed-exports.ts.md#interface-withChangedExports) | function | ×2 | ×2 | `map` with the usages of the exports `diff` changes added after its views; `dir` is a checkout of the diff's new side. | `packages/agent-factory/src/agents/changed-exports.ts:22-28` |
| [`CACHE_RETENTION`](agents/agent-roles.ts.md#interface-CACHE_RETENTION) | constant | ×1 | ×2 | The prompt cache retention that `stats/cold-resumes.ts` assumes for every agent; it sets none. | `packages/agent-factory/src/agents/agent-roles.ts:331` |
| [`CALL_PARAMS`](agents/subagents.ts.md#interface-CALL_PARAMS) | constant | ×1 | ×2 | The parameters of every type that say how a call is made: no part of the agent's brief or of its record, and not a… | `packages/agent-factory/src/agents/subagents.ts:36-39` |
| [`ContextInputs`](agents/context-launcher.ts.md#interface-ContextInputs) | type | ×1 | ×1 | `withheldTools`: the factory tools of the role's row this launch is not offered. | `packages/agent-factory/src/agents/context-launcher.ts:72` |
| [`ContextPartRecord`](agents/agent-contexts.ts.md#interface-ContextPartRecord) | type | ×1 | ×1 | One rendered part of an agent's first context, as the agent got it. | `packages/agent-factory/src/agents/agent-contexts.ts:18` |
| [`DoneTasks`](agents/metrics.ts.md#interface-DoneTasks) | type | ×1 | ×4 | Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null. | `packages/agent-factory/src/agents/metrics.ts:113` |
| [`FILE_CHANGE_TOOLS`](agents/session-figures.ts.md#interface-FILE_CHANGE_TOOLS) | constant | ×1 | ×1 | The tools whose call changes a file. | `packages/agent-factory/src/agents/session-figures.ts:22` |
| [`FactoryMessageData`](agents/messages.ts.md#interface-FactoryMessageData) | type | ×1 | ×1 | What the factory puts into `data` of a pool message. | `packages/agent-factory/src/agents/messages.ts:21` |
| [`FlowState`](agents/wave-flow.ts.md#interface-FlowState) | type | ×1 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:13` |
| [`HandOverCheck`](agents/hand-over.ts.md#interface-HandOverCheck) | type | ×1 | ×1 | What only the receiver can check: throws a `FactoryError` with the text the agent reads; a returned note is added to… | `packages/agent-factory/src/agents/hand-over.ts:38` |
| [`MapContext`](agents/context-map.ts.md#interface-MapContext) | type | ×1 | ×2 | The map parts of a launch context and the views they hold. | `packages/agent-factory/src/agents/context-map.ts:45` |
| [`MapUse`](agents/map-use.ts.md#interface-MapUse) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:54-57` |
| [`MapUseEntry`](agents/map-use.ts.md#interface-MapUseEntry) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:58` |
| [`MapUser`](agents/map-use.ts.md#interface-MapUser) | type | ×1 | ×1 | Who used the map: `session` its own session id, `run` the id of what it works for ("" for a supervisor). | `packages/agent-factory/src/agents/map-use.ts:37` |
| [`MessageHost`](agents/message-host.ts.md#interface-MessageHost) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/message-host.ts:38-46` |
| [`MessageTrace`](agents/message-host.ts.md#interface-MessageTrace) | type | ×1 | ×2 | A stored message without what it says. | `packages/agent-factory/src/agents/message-host.ts:36` |
| [`NoteOutcome`](agents/map-use.ts.md#interface-NoteOutcome) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:34` |
| [`PI_MESSAGE_TOOL_NOTE`](agents/session-figures.ts.md#interface-PI_MESSAGE_TOOL_NOTE) | constant | ×1 | ×1 | Begins the description of the tool under `PI_MESSAGE_TOOL_NAME`. | `packages/agent-factory/src/agents/session-figures.ts:29` |
| [`PROMPT_CODER_TIERS`](agents/prompts.ts.md#interface-PROMPT_CODER_TIERS) | constant | ×1 | ×1 | Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task. It… | `packages/agent-factory/src/agents/prompts.ts:54-55` |
| [`PerTask`](agents/metrics.ts.md#interface-PerTask) | interface | ×1 | ×1 | Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,… | `packages/agent-factory/src/agents/metrics.ts:133-141` |
| [`PlanScout`](agents/scouts.ts.md#interface-PlanScout) | type | ×1 | ×1 | A scout started for a plan, whoever started it. | `packages/agent-factory/src/agents/scouts.ts:424` |
| [`PlanTasks`](agents/metrics.ts.md#interface-PlanTasks) | type | ×1 | ×1 | A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms). | `packages/agent-factory/src/agents/metrics.ts:127` |
| [`PoolQuestion`](agents/message-client.ts.md#interface-PoolQuestion) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/message-client.ts:19` |
| [`RATE_LIMIT_RERUN_MESSAGE`](agents/rate-limit-wait.ts.md#interface-RATE_LIMIT_RERUN_MESSAGE) | constant | ×1 | ×3 | What a rerun sends to the thread that already holds the agent's message. | `packages/agent-factory/src/agents/rate-limit-wait.ts:27` |
| [`RoleHandOver`](agents/role-child.ts.md#interface-RoleHandOver) | type | ×1 | ×1 | What a run hands over. `apply` takes an accepted value once per id and refuses by throwing a `FactoryError`, which the… | `packages/agent-factory/src/agents/role-child.ts:98` |
| [`SCOUT_LIMIT`](agents/scouts.ts.md#interface-SCOUT_LIMIT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:55` |
| [`SCOUT_MEMORY_SECTION`](agents/prompts.ts.md#interface-SCOUT_MEMORY_SECTION) | constant | ×1 | ×1 | The report's last section, appended by the scout runner from its written log, never asked of the model. | `packages/agent-factory/src/agents/prompts.ts:79` |
| [`SCOUT_REPORT_HEAD_COUNT`](agents/prompts.ts.md#interface-SCOUT_REPORT_HEAD_COUNT) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:77` |
| [`SCOUT_REPORT_SECTIONS`](agents/prompts.ts.md#interface-SCOUT_REPORT_SECTIONS) | constant | ×1 | ×2 | The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its… | `packages/agent-factory/src/agents/prompts.ts:74` |
| [`SCOUT_SNAPSHOT_REFS`](agents/scouts.ts.md#interface-SCOUT_SNAPSHOT_REFS) | constant | ×1 | ×1 | Where the refs of the scouts' snapshots are: each is deleted when its scout ends. | `packages/agent-factory/src/agents/scouts.ts:82` |
| [`SCRATCH_FOLDER`](agents/prompts.ts.md#interface-SCRATCH_FOLDER) | constant | ×1 | ×1 | The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it. | `packages/agent-factory/src/agents/prompts.ts:47` |
| [`SUPERVISOR_TOOLS`](agents/agent-roles.ts.md#interface-SUPERVISOR_TOOLS) | constant | ×1 | ×1 | The user's own pi: it loads the plugin directly, without the visibility filter. The rest is reached by `help {about}`… | `packages/agent-factory/src/agents/agent-roles.ts:258-309` |
| [`SUPERVISOR_UNLISTED`](agents/agent-roles.ts.md#interface-SUPERVISOR_UNLISTED) | constant | ×1 | ×1 | Actions the user's own pi may call but its `factory` tool does not list: agents hardly ever need them, the app and the… | `packages/agent-factory/src/agents/agent-roles.ts:312-315` |
| [`Span`](agents/wave-flow.ts.md#interface-Span) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/wave-flow.ts:12` |
| [`TOOL_SERVER_NAME`](agents/tool-server.ts.md#interface-TOOL_SERVER_NAME) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:47` |
| [`TaskFact`](agents/metrics.ts.md#interface-TaskFact) | interface | ×1 | ×1 | A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started. | `packages/agent-factory/src/agents/metrics.ts:41-47` |
| [`ThreadFollower`](agents/thread-transcript.ts.md#interface-ThreadFollower) | class | ×1 | ×3 | Follows a thread's runs, delivering their Pi events while they go on. | `packages/agent-factory/src/agents/thread-transcript.ts:534-694` |
| [`addDoneTasks`](agents/metrics.ts.md#interface-addDoneTasks) | function | ×1 | ×1 | Several waves' done tasks as one. | `packages/agent-factory/src/agents/metrics.ts:122-124` |
| [`agentMapView`](agents/context-map.ts.md#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of directories) and… | `packages/agent-factory/src/agents/context-map.ts:276-293` |
| [`askThreadFor`](agents/thread-transcript.ts.md#interface-askThreadFor) | function | ×1 | ×1 | What the session's last thread answers `question` with outside its conversation, as a value of `contract`; null,… | `packages/agent-factory/src/agents/thread-transcript.ts:378-391` |
| [`attachAsCreated`](agents/thread-launch.ts.md#interface-attachAsCreated) | function | ×1 | ×1 | Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good. | `packages/agent-factory/src/agents/thread-launch.ts:242-250` |
| [`bindGrant`](agents/tool-server.ts.md#interface-bindGrant) | function | ×1 | ×1 | Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`: the… | `packages/agent-factory/src/agents/tool-server.ts:240-242` |
| [`byType`](agents/metrics.ts.md#interface-byType) | function | ×1 | ×1 | The runs by type, in the order of each type's first run. | `packages/agent-factory/src/agents/metrics.ts:88-96` |
| [`callerKey`](agents/agent-runs.ts.md#interface-callerKey) | function | ×1 | ×1 | The caller's file and directory name: `&lt;kind>-&lt;id URI-encoded>` (`none` for a caller without id). | `packages/agent-factory/src/agents/agent-runs.ts:31-33` |
| [`canHandOverAgain`](agents/hand-over.ts.md#interface-canHandOverAgain) | function | ×1 | ×1 | Whether the opened turn may still take a hand-over: its refusals have not reached the limit. | `packages/agent-factory/src/agents/hand-over.ts:92-95` |
| [`cancelScout`](agents/scouts.ts.md#interface-cancelScout) | function | ×1 | ×1 | Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped. | `packages/agent-factory/src/agents/scouts.ts:390-395` |
| [`checkSubmitReport`](agents/scouts.ts.md#interface-checkSubmitReport) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:57-59` |
| [`cleanUpFindings`](agents/explainers.ts.md#interface-cleanUpFindings) | function | ×1 | ×1 | Requests a clean-up of all findings of `repo` (a primary checkout) and starts its explainer; `refused` while one is… | `packages/agent-factory/src/agents/explainers.ts:140-156` |
| [`contextPart`](agents/agent-contexts.ts.md#interface-contextPart) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/agent-contexts.ts:20-22` |
| [`deliveryRecordsDir`](agents/tool-server.ts.md#interface-deliveryRecordsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:140-142` |
| [`derivedMessageId`](agents/messages.ts.md#interface-derivedMessageId) | function | ×1 | ×1 | The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once. | `packages/agent-factory/src/agents/messages.ts:44-48` |
| [`describeSpawnSubagentTool`](agents/subagents.ts.md#interface-describeSpawnSubagentTool) | function | ×1 | ×1 | The supervisor's form; a factory agent is not offered `CALL_PARAMS`. | `packages/agent-factory/src/agents/subagents.ts:110-119` |
| [`directoryPath`](agents/scouts.ts.md#interface-directoryPath) | function | ×1 | ×2 | `path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root (""). | `packages/agent-factory/src/agents/scouts.ts:73-76` |
| [`doneTasks`](agents/metrics.ts.md#interface-doneTasks) | function | ×1 | ×2 | The done ones of `tasks`, summed. | `packages/agent-factory/src/agents/metrics.ts:116-119` |
| [`endLeftRun`](agents/thread-launch.ts.md#interface-endLeftRun) | function | ×1 | ×2 | Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:219-223` |
| [`ensureDeliveryRecord`](agents/tool-server.ts.md#interface-ensureDeliveryRecord) | function | ×1 | ×1 | Has the tool server look for the session's notices, unless a binding or a record says already who does. | `packages/agent-factory/src/agents/tool-server.ts:193-198` |
| [`explainerState`](agents/explainers.ts.md#interface-explainerState) | function | ×1 | ×1 | The state of the explainer of the repository with the primary checkout `repo`. | `packages/agent-factory/src/agents/explainers.ts:81-99` |
| [`factParts`](agents/context-launcher.ts.md#interface-factParts) | function | ×1 | ×1 | Recorded context parts as run-fact parts, each in exactly one kind. | `packages/agent-factory/src/agents/context-launcher.ts:149-151` |
| [`goalMap`](agents/context-map.ts.md#interface-goalMap) | function | ×1 | ×1 | The map of a goal: the index and the views of its `reads`, without any those `goalViews` chooses by its text. | `packages/agent-factory/src/agents/context-map.ts:373-383` |
| [`goalNamesMapDirectory`](agents/context-map.ts.md#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so its text alone gives `goalMap` views to start from; false when… | `packages/agent-factory/src/agents/context-map.ts:389-396` |
| [`handOverRefusals`](agents/hand-over.ts.md#interface-handOverRefusals) | function | ×1 | ×1 | How often the opened turn's calls were refused: `malformed` by the schema, `refused` by the check or the effect. | `packages/agent-factory/src/agents/hand-over.ts:127-131` |
| [`handedOver`](agents/role-child.ts.md#interface-handedOver) | function | ×1 | ×1 | What a plan agent's run handed over; throws why there is nothing. | `packages/agent-factory/src/agents/role-child.ts:156-164` |
| [`handleRecords`](agents/agent-runs.ts.md#interface-handleRecords) | function | ×1 | ×1 | Every record of the agent `&lt;type>:&lt;id>`, `id` its own or a unique prefix of it, over every caller's log; none without a… | `packages/agent-factory/src/agents/agent-runs.ts:73-80` |
| [`isHandOverAskDue`](agents/hand-over.ts.md#interface-isHandOverAskDue) | constant | ×1 | ×1 | Whether a turn that ended by itself is asked for its hand-over: a required one that is missing, once. | `packages/agent-factory/src/agents/hand-over.ts:113-114` |
| [`issueGrant`](agents/tool-server.ts.md#interface-issueGrant) | function | ×1 | ×1 | A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. | `packages/agent-factory/src/agents/tool-server.ts:231-234` |
| [`lastSessionEntry`](agents/agent-runs.ts.md#interface-lastSessionEntry) | function | ×1 | ×1 | The last of `sessionEntries(path, customType)`, found by reading backwards from the file's end in growing steps, so an… | `packages/agent-factory/src/agents/agent-runs.ts:110-138` |
| [`launchFindingCategories`](agents/thread-launch.ts.md#interface-launchFindingCategories) | function | ×1 | ×1 | The finding categories of a factory agent of `role` working in the checkout `workspace`. | `packages/agent-factory/src/agents/thread-launch.ts:201-209` |
| [`liveScouts`](agents/scouts.ts.md#interface-liveScouts) | function | ×1 | ×1 | The scouts (of `caller`, default all) with a live runner that have not ended; only a held lock's record is read. | `packages/agent-factory/src/agents/scouts.ts:373-381` |
| [`loadThreadRole`](agents/thread-agent.ts.md#interface-loadThreadRole) | function | ×1 | ×1 | The role a thread of `role` starts from: its definition with the role's server tools less `withheldTools`; throws… | `packages/agent-factory/src/agents/thread-agent.ts:79-85` |
| [`mapTextState`](agents/map-use.ts.md#interface-mapTextState) | function | ×1 | ×1 | A map view's state, of a file or a directory, as this log records it. | `packages/agent-factory/src/agents/map-use.ts:30-32` |
| [`messageHistory`](agents/message-client.ts.md#interface-messageHistory) | function | ×1 | ×1 | Every message still stored, oldest first; like `pendingPosts` it starts no tool server without a store. | `packages/agent-factory/src/agents/message-client.ts:61-64` |
| [`modelCall`](agents/metrics.ts.md#interface-modelCall) | function | ×1 | ×2 | The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's;… | `packages/agent-factory/src/agents/metrics.ts:23-28` |
| [`namedFindingIds`](agents/context-map.ts.md#interface-namedFindingIds) | function | ×1 | ×1 | The ids (`finding-7`) of the findings of a findings log that `text` names by number. | `packages/agent-factory/src/agents/context-map.ts:323-326` |
| [`notedWaitEnd`](agents/rate-limit-wait.ts.md#interface-notedWaitEnd) | function | ×1 | ×1 | When the last noted wait of `session` ends or ended, in ms; null: it never waited. | `packages/agent-factory/src/agents/rate-limit-wait.ts:132-135` |
| [`openHandOver`](agents/hand-over.ts.md#interface-openHandOver) | function | ×1 | ×2 | Before the turn is sent; null: it expects none. Replaces what an earlier turn of the session expected. | `packages/agent-factory/src/agents/hand-over.ts:98-100` |
| [`outputBeforeFirstFileChange`](agents/session-figures.ts.md#interface-outputBeforeFirstFileChange) | function | ×1 | ×1 | The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without… | `packages/agent-factory/src/agents/session-figures.ts:245-255` |
| [`perTask`](agents/metrics.ts.md#interface-perTask) | function | ×1 | ×1 | `plans`: newest first. | `packages/agent-factory/src/agents/metrics.ts:144-157` |
| [`planScouts`](agents/scouts.ts.md#interface-planScouts) | function | ×1 | ×1 | Every scout of `plan` (its store), oldest first. | `packages/agent-factory/src/agents/scouts.ts:427-442` |
| [`rangedReadDecision`](agents/thread-agent.ts.md#interface-rangedReadDecision) | function | ×1 | ×1 | Allows a call, an unranged `read` ranged from the file start. | `packages/agent-factory/src/agents/thread-agent.ts:73-76` |
| [`rateLimitWait`](agents/rate-limit-wait.ts.md#interface-rateLimitWait) | function | ×1 | ×1 | The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up. | `packages/agent-factory/src/agents/rate-limit-wait.ts:61-78` |
| [`readMapReport`](agents/map-use.ts.md#interface-readMapReport) | function | ×1 | ×1 | The map report last written for `store`; null before any. | `packages/agent-factory/src/agents/map-use.ts:141-144` |
| [`readMapUse`](agents/map-use.ts.md#interface-readMapUse) | function | ×1 | ×1 | The uses in `plan`'s file, or with null those of all day files; oldest first. | `packages/agent-factory/src/agents/map-use.ts:104-108` |
| [`recordAgentLaunch`](agents/agent-runs.ts.md#interface-recordAgentLaunch) | function | ×1 | ×1 | Appends the record with one write, so launches from different processes never tear a line. | `packages/agent-factory/src/agents/agent-runs.ts:39-42` |
| [`recordContext`](agents/agent-contexts.ts.md#interface-recordContext) | function | ×1 | ×1 | Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes. | `packages/agent-factory/src/agents/agent-contexts.ts:41-44` |
| [`recordScoutState`](agents/scouts.ts.md#interface-recordScoutState) | function | ×1 | ×2 | Sets the scout's state unless it is final already; a stale read is read again. | `packages/agent-factory/src/agents/scouts.ts:255-275` |
| [`recordSessionThread`](agents/agent-runs.ts.md#interface-recordSessionThread) | function | ×1 | ×1 | Appends `thread` to the session's threads unless it is already the last; null drops its entry. | `packages/agent-factory/src/agents/agent-runs.ts:158-166` |
| [`recordThreadLaunch`](agents/thread-launch.ts.md#interface-recordThreadLaunch) | function | ×1 | ×1 | Writes the records of `launch`; call it before the agent's first turn. | `packages/agent-factory/src/agents/thread-launch.ts:67-89` |
| [`recordToolFailure`](agents/tool-failures.ts.md#interface-recordToolFailure) | function | ×1 | ×1 | Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded). | `packages/agent-factory/src/agents/tool-failures.ts:26-44` |
| [`revokeGrant`](agents/tool-server.ts.md#interface-revokeGrant) | function | ×1 | ×1 | Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound… | `packages/agent-factory/src/agents/tool-server.ts:248-250` |
| [`revokeSession`](agents/tool-server.ts.md#interface-revokeSession) | function | ×1 | ×1 | Drops every token bound to the session, on both servers, and its supervisor binding. | `packages/agent-factory/src/agents/tool-server.ts:253-255` |
| [`scoutDir`](agents/scouts.ts.md#interface-scoutDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:144-146` |
| [`scoutDirOf`](agents/scouts.ts.md#interface-scoutDirOf) | function | ×1 | ×1 | The folder of the scout whose id is `id` or starts with it. | `packages/agent-factory/src/agents/scouts.ts:594-596` |
| [`scoutFacts`](agents/scouts.ts.md#interface-scoutFacts) | function | ×1 | ×1 | The scout's view without its usage: reads the scout's own files, never its session. A done scout whose report cannot be… | `packages/agent-factory/src/agents/scouts.ts:332-364` |
| [`scoutLockPath`](agents/scouts.ts.md#interface-scoutLockPath) | function | ×1 | ×1 | The scout runner's pid lock. | `packages/agent-factory/src/agents/scouts.ts:149-151` |
| [`scoutsDir`](agents/scouts.ts.md#interface-scoutsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:140-142` |
| [`sessionFigures`](agents/session-figures.ts.md#interface-sessionFigures) | function | ×1 | ×1 | The figures of one or several sessions' entries, concatenated. | `packages/agent-factory/src/agents/session-figures.ts:82-96` |
| [`sessionRounds`](agents/session-figures.ts.md#interface-sessionRounds) | function | ×1 | ×1 | The rounds of a task's session with their times and the cost of their model calls. | `packages/agent-factory/src/agents/session-figures.ts:176-197` |
| [`sessionTime`](agents/session-figures.ts.md#interface-sessionTime) | function | ×1 | ×1 | The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a… | `packages/agent-factory/src/agents/session-figures.ts:143-167` |
| [`shownTargets`](agents/map-use.ts.md#interface-shownTargets) | function | ×1 | ×1 | The directory or file `entry` shows at `level`, none for an unknown one; a test path has no state, as the map keeps no… | `packages/agent-factory/src/agents/map-use.ts:43-52` |
| [`startThread`](agents/thread-launch.ts.md#interface-startThread) | function | ×1 | ×1 | Starts a new thread with its first turn and adds it to its session's, waiting while the engine service is too old for… | `packages/agent-factory/src/agents/thread-launch.ts:117-140` |
| [`stopEarlierThread`](agents/role-child.ts.md#interface-stopEarlierThread) | function | ×1 | ×1 | Ends for good the thread of an earlier call, whose launcher may have died while it ran. | `packages/agent-factory/src/agents/role-child.ts:477-481` |
| [`subagentParams`](agents/scouts.ts.md#interface-subagentParams) | function | ×1 | ×1 | The given parameters of a `scouts.start` call, null ones left out: refused where `type` does not take one or its value… | `packages/agent-factory/src/agents/scouts.ts:457-468` |
| [`supervisorBindingPath`](agents/tool-server.ts.md#interface-supervisorBindingPath) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:136-138` |
| [`supervisorBindingsDir`](agents/tool-server.ts.md#interface-supervisorBindingsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:132-134` |
| [`takeBackPending`](agents/thread-launch.ts.md#interface-takeBackPending) | function | ×1 | ×1 | Takes the thread's pending messages back, so none of them starts a turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:226-239` |
| [`taskUsage`](agents/metrics.ts.md#interface-taskUsage) | function | ×1 | ×1 | A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records). | `packages/agent-factory/src/agents/metrics.ts:104-106` |
| [`threadActivityPath`](agents/thread-transcript.ts.md#interface-threadActivityPath) | constant | ×1 | ×1 | The session's activity marker: an empty file whose mtime tells when its threads last had news. | `packages/agent-factory/src/agents/thread-transcript.ts:325` |
| [`threadRecordPath`](agents/tool-server.ts.md#interface-threadRecordPath) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:128-130` |
| [`timeText`](agents/rate-limit-wait.ts.md#interface-timeText) | constant | ×1 | ×1 | A time as a person on this machine reads it: `2026-12-27 14:05 CET`. | `packages/agent-factory/src/agents/rate-limit-wait.ts:138-139` |
| [`waitForQuota`](agents/rate-limit-wait.ts.md#interface-waitForQuota) | function | ×1 | ×1 | Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false… | `packages/agent-factory/src/agents/rate-limit-wait.ts:91-100` |
| [`waitForScout`](agents/scouts.ts.md#interface-waitForScout) | function | ×1 | ×2 | Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest. | `packages/agent-factory/src/agents/scouts.ts:478-486` |
| [`waveFlow`](agents/wave-flow.ts.md#interface-waveFlow) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/wave-flow.ts:30-39` |
| [`waveTime`](agents/metrics.ts.md#interface-waveTime) | function | ×1 | ×1 | Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's `reviewing` and… | `packages/agent-factory/src/agents/metrics.ts:166-181` |
| [`wholeMap`](agents/context-map.ts.md#interface-wholeMap) | function | ×1 | ×1 | The map of the whole repository: the index and the reduced view of every directory, without lines for files. | `packages/agent-factory/src/agents/context-map.ts:253-262` |
| [`writeMapReport`](agents/map-use.ts.md#interface-writeMapReport) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:146-148` |
| [`writeScoutDeclaration`](agents/scouts.ts.md#interface-writeScoutDeclaration) | function | ×1 | ×1 | Stores the scout as queued in `dir`; refused where one is stored already. | `packages/agent-factory/src/agents/scouts.ts:219-227` |
| [`writeThreadRecord`](agents/thread-launch.ts.md#interface-writeThreadRecord) | function | ×1 | ×1 | Writes the thread's record; what its start alone knows (finding categories, session, contracts) stays when `record`… | `packages/agent-factory/src/agents/thread-launch.ts:212-216` |
| [`writtenLog`](agents/scouts.ts.md#interface-writtenLog) | function | ×1 | ×2 | The log of the scout's map writes, one item per accepted overview or note and per confirmed note path. | `packages/agent-factory/src/agents/scouts.ts:311-313` |

**`sumKnown`** · `packages/agent-factory/src/agents/metrics.ts:62-65` · function · ×12 files · ×31 uses

```ts
export function sumKnown(values: readonly (number | null)[]): number | null
```

The sum of the known values; null when none is known.

**`AgentSession`** · `packages/agent-factory/src/agents/agent-contexts.ts:34` · type · ×11 files · ×22 uses

```ts
export type AgentSession
```

An agent's Pi session: its folder and session id.

**`postAddress`** · `packages/agent-factory/src/agents/messages.ts:67-78` · function · ×11 files · ×24 uses

```ts
export function postAddress(post: PostRef): PostAddress
```

**`sessionFile`** · `packages/agent-factory/src/agents/agent-runs.ts:83-86` · function · ×9 files · ×17 uses

```ts
export async function sessionFile(session: AgentSession): Promise<string | null>
```

The session's file `<time>_<id>.jsonl` in its dir, null before it exists.

**`ScoutView`** · `packages/agent-factory/src/agents/scouts.ts:133-138` · interface · ×7 files · ×20 uses

```ts
export interface ScoutView extends PublishedScoutView
```

A scout as this package answers it: clients of `answers.ts` read all but `answer`.

**`cost`** · `packages/agent-factory/src/agents/metrics.ts:78-80` · function · ×7 files · ×17 uses

```ts
export function cost(runs: readonly Pick<AgentRun, "usage">[]): number | null
```

The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names it.

**`known`** · `packages/agent-factory/src/agents/metrics.ts:183-185` · function · ×7 files · ×18 uses

```ts
export function known(values: readonly (number | null)[]): number[]
```

**`parsePool`** · `packages/agent-factory/src/agents/messages.ts:81-108` · function · ×7 files · ×18 uses

```ts
export function parsePool(name: string): PoolRef | null
```

null for a name of no known form.

**`parsePost`** · `packages/agent-factory/src/agents/messages.ts:111-131` · function · ×7 files · ×14 uses

```ts
export function parsePost(address: string): PostRef | null
```

null for an address of no known form.

**`poolName`** · `packages/agent-factory/src/agents/messages.ts:50-65` · function · ×7 files · ×12 uses

```ts
export function poolName(pool: PoolRef): string
```

**`readThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:155-157` · function · ×7 files · ×12 uses

```ts
export function readThreadRecord(session: string): Promise<ThreadRecord | null>
```

The thread record of the engine session; null when it has none.

**`sessionEntries`** · `packages/agent-factory/src/agents/agent-runs.ts:93-96` · function · ×7 files · ×11 uses

```ts
export async function sessionEntries(path: string | null, customType?: string): Promise<Record<string, unknown>[]>
```

The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line
is skipped. With `customType` a line is parsed only if it holds the type's name: most of a session is tool output, and
every state read would parse all of it.

**`PendingMessage`** · `packages/agent-factory/src/agents/message-host.ts:33` · type · ×6 files · ×24 uses

```ts
export type PendingMessage
```

An undelivered message with what its agent reads. `isLateReturn`: it starts no turn.

**`checkOf`** · `packages/agent-factory/src/agents/hand-over.ts:41-43` · function · ×6 files · ×6 uses

```ts
export function checkOf<T>(contract: AgentContract<T>, check: HandOverCheck<T>): HandOverCheck<unknown>
```

`check` for any stored value: it gets the value of an older thread as the contract reads it now.

**`compose`** · `packages/agent-factory/src/agents/context-launcher.ts:154-165` · function · ×6 files · ×6 uses

```ts
export async function compose(role: ContextRole, inputs: ContextInputs): Promise<{ system: string; first: string; parts: ContextPartRecord[] }>
```

The `role`'s system prompt and first message from `inputs`, and their parts.

**`messageData`** · `packages/agent-factory/src/agents/messages.ts:153-160` · function · ×6 files · ×6 uses

```ts
export function messageData(message: Pick<PoolMessage, "data">): FactoryMessageData
```

The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error.

**`readAgentRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:45-47` · function · ×6 files · ×8 uses

```ts
export async function readAgentRecords(caller: AgentCaller): Promise<AgentRecord[]>
```

The caller's records in file order; none without a log.

**`recordMapUse`** · `packages/agent-factory/src/agents/map-use.ts:82-89` · function · ×6 files · ×9 uses

```ts
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void>
```

Append `uses` to `plan`'s log, or to today's file without a plan or its store folder; never throws.

**`AgentCaller`** · `packages/agent-factory/src/agents/agent-runs.ts:26` · re-export · ×5 files · ×8 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-AgentCaller)

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:240` · type · ×5 files · ×5 uses

```ts
export type AgentRole
```

**`MESSAGE_TOOL_NAME`** · `packages/agent-factory/src/agents/session-figures.ts:25` · constant · ×5 files · ×6 uses

```ts
export const MESSAGE_TOOL_NAME
```

The message pools' tool in the threads of every role.

**`ToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:23` · type · ×5 files · ×14 uses

```ts
export type ToolFailure
```

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:293-295` · function · ×5 files · ×6 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries (`readSessionEntries`); its file's only while the engine is unreachable.

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:60-62` · function · ×5 files · ×5 uses

```ts
export function deliveredUses(delivered: readonly MapUseTarget[], user: MapUser): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

**`fiveNumbers`** · `packages/agent-factory/src/agents/metrics.ts:188-192` · function · ×5 files · ×14 uses

```ts
export function fiveNumbers(values: readonly number[]): FiveNumbers | null
```

Min, quartiles (`quantile`) and max of `values`; null for none.

**`pendingMessages`** · `packages/agent-factory/src/agents/message-client.ts:32-34` · function · ×5 files · ×6 uses

```ts
export function pendingMessages(post: PostAddress): Promise<PendingMessage[]>
```

Undelivered messages of `post`, oldest first, each with what its agent reads.

**`unknownRuns`** · `packages/agent-factory/src/agents/metrics.ts:83-85` · function · ×5 files · ×5 uses

```ts
export function unknownRuns(runs: readonly Pick<AgentRun, "id" | "usage">[]): Unknown[]
```

The runs whose usage is unknown, named.

**`AgentRecord`** · `packages/agent-factory/src/agents/agent-runs.ts:28` · type · ×4 files · ×10 uses

```ts
export type AgentRecord
```

`handle`: `<type>:<id>` (`contexts.get`'s handle); `at`: the launch, ISO.

**`FORMER_AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:243` · constant · ×4 files · ×5 uses

```ts
export const FORMER_AGENT_ROLES
```

The roles that no longer run, for readers of stored records alone: those keep the names as they were written.

**`MapReport`** · `packages/agent-factory/src/agents/map-use.ts:128-136` · type · ×4 files · ×8 uses

```ts
export type MapReport
```

The plan's use of the repository map (contract plans-report).

**`SPAWN_SUBAGENT_TOOL_NAME`** · `packages/agent-factory/src/agents/subagents.ts:107` · constant · ×4 files · ×4 uses

```ts
export const SPAWN_SUBAGENT_TOOL_NAME
```

**`ToolRole`** · `packages/agent-factory/src/agents/agent-roles.ts:251` · type · ×4 files · ×13 uses

```ts
export type ToolRole
```

A role that sees tools: an agent role, or the user's own pi.

**`agentSessions`** · `packages/agent-factory/src/agents/agent-runs.ts:60-62` · function · ×4 files · ×4 uses

```ts
export function agentSessions(records: readonly AgentRecord[], handle: string): AgentSession[]
```

The distinct sessions the records of `handle` name, in order of their first launch.

**`callUsage`** · `packages/agent-factory/src/agents/metrics.ts:31-33` · function · ×4 files · ×5 uses

```ts
export function callUsage(entry: Entry): Usage | null
```

The usage of the model call `entry` holds, null for any other entry.

**`cancelScouts`** · `packages/agent-factory/src/agents/scouts.ts:401-409` · function · ×4 files · ×5 uses

```ts
export async function cancelScouts(caller: AgentCaller, isKept: (declaration: ScoutDeclaration) => boolean = () => false): Promise<string[]>
```

Cancels every scout of `caller` that has not ended (a cancelled task or wave), except those `isKept` holds for. One that
could not be cancelled keeps no other from it: it is logged and answered with its error, as it may still run and spend.

**`composedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:283` · constant · ×4 files · ×4 uses

```ts
export const composedPrompt
```

**`newPathRows`** · `packages/agent-factory/src/agents/reads.ts:19-20` · constant · ×4 files · ×5 uses

```ts
export const newPathRows
```

The card row naming the paths `newPathsOf` found; none when all exist.

**`readSupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:165-167` · function · ×4 files · ×7 uses

```ts
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null>
```

The supervisor binding of the engine session; null when it has none.

**`requireReads`** · `packages/agent-factory/src/agents/reads.ts:9-16` · function · ×4 files · ×4 uses

```ts
export function requireReads(reads: Reads, where: string): void
```

Refuses a blank or repeated path as `invalid`; `where` names the field, e.g. `tasks[0].reads`.

**`runsUsage`** · `packages/agent-factory/src/agents/metrics.ts:73-75` · function · ×4 files · ×5 uses

```ts
export function runsUsage(runs: readonly { usage: Usage | null }[]): Usage | null
```

The known usages summed; null when none is known.

**`sessionRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:50-57` · function · ×4 files · ×4 uses

```ts
export function sessionRecords(records: readonly AgentRecord[]): AgentRecord[]
```

The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session.

**`sessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:153-155` · function · ×4 files · ×5 uses

```ts
export async function sessionThread(session: AgentSession): Promise<SessionId | null>
```

The session's last engine thread, the one a run resumes; null when it has none.

**`withRoleSlot`** · `packages/agent-factory/src/agents/role-child.ts:205-220` · function · ×4 files · ×4 uses

```ts
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null>
```

Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
`run` gets the folder its prompts name and read: the request's session folder, else the leased one.

**`ComposedPrompt`** · `packages/agent-factory/src/agents/role-child.ts:281` · type · ×3 files · ×5 uses

```ts
export type ComposedPrompt
```

A composed message and its volatile parts, to record with the launch.

**`HandOverId`** · `packages/agent-factory/src/agents/hand-over.ts:17` · type · ×3 files · ×3 uses

```ts
export type HandOverId
```

**`MapUseTarget`** · `packages/agent-factory/src/agents/map-use.ts:40` · type · ×3 files · ×5 uses

```ts
export type MapUseTarget
```

The folder or file a use shows: its full repository-relative path ("" = the root); `level` null: written before levels were recorded.

**`PoolKind`** · `packages/agent-factory/src/agents/messages.ts:17-19` · interface · ×3 files · ×7 uses

```ts
export interface PoolKind extends PoolOwner
```

Who is in the pools whose names start with `<name>/`.

**`SUBAGENT_START_PARAMS`** · `packages/agent-factory/src/agents/subagents.ts:63-68` · constant · ×3 files · ×3 uses

```ts
export const SUBAGENT_START_PARAMS
```

**`agentSessionIds`** · `packages/agent-factory/src/agents/agent-runs.ts:65-67` · function · ×3 files · ×3 uses

```ts
export function agentSessionIds(records: readonly AgentRecord[], handle: string): string[]
```

The Pi session ids of the distinct sessions of `handle`, oldest first.

**`confirmMessages`** · `packages/agent-factory/src/agents/message-client.ts:37-39` · function · ×3 files · ×4 uses

```ts
export async function confirmMessages(post: PostAddress, ids: MessageId[]): Promise<void>
```

Records messages of `post` as delivered; idempotent.

**`isProbe`** · `packages/agent-factory/src/agents/session-figures.ts:55-62` · function · ×3 files · ×3 uses

```ts
export function isProbe(toolName: string, text: string): boolean
```

Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`),
an `ls`/`cat` of a missing path, or a read of a missing file. Its error text must hold the bash exit status line.

**`newPathsOf`** · `packages/agent-factory/src/agents/reads.ts:23-35` · function · ×3 files · ×4 uses

```ts
export async function newPathsOf(repo: string, commit: string, paths: readonly string[]): Promise<string[]>
```

Those of `paths` that `commit` of `repo` holds neither as file nor as folder, each once, as given. Also right for paths the map leaves out.

**`openQuestions`** · `packages/agent-factory/src/agents/message-client.ts:47-49` · function · ×3 files · ×3 uses

```ts
export function openQuestions(to: Address): Promise<PoolQuestion[]>
```

Questions to `to` that have no answer and did not go back, oldest first, delivered or not.

**`postMessage`** · `packages/agent-factory/src/agents/message-client.ts:41-44` · function · ×3 files · ×4 uses

```ts
export function postMessage(message: NewPoolMessage): Promise<PoolMessage>
```

**`readDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:170-172` · function · ×3 files · ×3 uses

```ts
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null>
```

The delivery record of the engine session; null when it has none.

**`runRoleChild`** · `packages/agent-factory/src/agents/role-child.ts:228-246` · function · ×3 files · ×3 uses

```ts
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null>
```

A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early.
- A run that ends on a rate limit runs again in the same session and slot after a wait (`rateLimitWait`); once its
  retries are used up, or for a used-up limit with `skipsResetWait`, the last run is answered as it is
- Null: cancelled between runs

**`sessionThreads`** · `packages/agent-factory/src/agents/agent-runs.ts:148-150` · function · ×3 files · ×5 uses

```ts
export async function sessionThreads(session: AgentSession): Promise<SessionId[]>
```

Every engine thread of the session, oldest first; none when it has none.

**`sumAll`** · `packages/agent-factory/src/agents/metrics.ts:68-70` · function · ×3 files · ×6 uses

```ts
export function sumAll(values: readonly (number | null)[]): number | null
```

The sum, null as soon as one value is unknown: a mean over it must not leave a member out.

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:228-232` · function · ×3 files · ×3 uses

```ts
export async function taskMap(dir: string, files: readonly string[], options: { reads?: Reads; commit?: string } = {}): Promise<MapContext>
```

The map of a task's `files` (repository-relative files or directories) and `reads`, and the writer instructions.
- The directory of one of `files`: itself or, for a file, the one that holds it; then its nearest ancestor that is a
  directory of the map, so a folder the task creates counts as its existing parent

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:52-60` · function · ×3 files · ×3 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId, skip = 0): Promise<TranscriptItem[]>
```

The thread's transcript items after the first `skip`, oldest first, over all their pages.

**`AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:241` · constant · ×2 files · ×3 uses

```ts
export const AGENT_ROLES
```

**`AgentContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:31` · type · ×2 files · ×4 uses

```ts
export type AgentContext
```

One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens.

**`CHARS_PER_TOKEN`** · `packages/agent-factory/src/agents/agent-contexts.ts:13` · constant · ×2 files · ×2 uses

```ts
export const CHARS_PER_TOKEN
```

Estimated characters per token: the factory's one token estimate, no tokenizer runs.

**`FlowTask`** · `packages/agent-factory/src/agents/wave-flow.ts:14-19` · interface · ×2 files · ×3 uses

```ts
export interface FlowTask
```

**`Kept`** · `packages/agent-factory/src/agents/metrics.ts:50-56` · interface · ×2 files · ×8 uses

```ts
export interface Kept
```

A final wave's kept record: its runs and task facts, not sums, and its table. `began`: its start event, else its declaration; `ended`: its final stage.

**`PI_MESSAGE_TOOL_NAME`** · `packages/agent-factory/src/agents/session-figures.ts:27` · constant · ×2 files · ×2 uses

```ts
export const PI_MESSAGE_TOOL_NAME
```

Its name in a user's own Pi, where another extension may hold `intercom` (`pi-intercom`), and in the logs of older threads.

**`PoolRef`** · `packages/agent-factory/src/agents/messages.ts:23-30` · type · ×2 files · ×3 uses

```ts
export type PoolRef
```

**`PostRef`** · `packages/agent-factory/src/agents/messages.ts:32-38` · type · ×2 files · ×3 uses

```ts
export type PostRef
```

`pool` of a supervisor: the name of the private pool (`orchestrator/...`, `coder/...` or `architect/...`) it supervises.

**`ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:128-238` · constant · ×2 files · ×2 uses

```ts
export const ROLES
```

**`RecordedAgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:245` · type · ×2 files · ×4 uses

```ts
export type RecordedAgentRole
```

A role as a stored record names it.

**`RoleLaunch`** · `packages/agent-factory/src/agents/role-child.ts:101-139` · interface · ×2 files · ×3 uses

```ts
export interface RoleLaunch
```

A read-only role child in a reading folder it may read, not change.

**`RoleRun`** · `packages/agent-factory/src/agents/role-child.ts:146-153` · interface · ×2 files · ×6 uses

```ts
export interface RoleRun
```

A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
`isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
`handOver`: what a launch with `handOver` got; `missing` too for a cancelled run or one that changed its folder.

**`SERVER_TOOL_PREFIX`** · `packages/agent-factory/src/agents/thread-transcript.ts:47` · constant · ×2 files · ×4 uses

```ts
export const SERVER_TOOL_PREFIX
```

How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi.

**`ScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:104-127` · interface · ×2 files · ×2 uses

```ts
export interface ScoutDeclaration
```

**`ThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:97-107` · type · ×2 files · ×3 uses

```ts
export type ThreadRecord
```

The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).
`factoryRoot`: the factory root of the release that launched the run; its tool calls run from there.
Absent on a thread of an older release:
- `findingCategories`: what the agent may report a finding as
- `session`: the factory session the thread belongs to, where its opened turn is found (`hand-over.ts`)
- `contracts`: the hand-over contracts the thread was started with, as they were then

**`bareToolName`** · `packages/agent-factory/src/agents/thread-transcript.ts:106` · constant · ×2 files · ×6 uses

```ts
export const bareToolName
```

**`callPoolTool`** · `packages/agent-factory/src/agents/message-client.ts:76-78` · function · ×2 files · ×2 uses

```ts
export function callPoolTool(session: string, input: unknown, signal?: AbortSignal): Promise<{ text: string; isError: boolean }>
```

A call of the pool tool by an agent whose process has no tool server grant; `signal` ends the wait for the answer.

**`describeSubagentsOrFault`** · `packages/agent-factory/src/agents/subagents.ts:98-105` · function · ×2 files · ×2 uses

```ts
export function describeSubagentsOrFault(without?: Properties): string
```

`describeSubagents`, or which definition is faulty: for a text whose failure would take the other actions or tools with it.

**`dropDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:201-203` · function · ×2 files · ×5 uses

```ts
export async function dropDeliveryRecord(session: string): Promise<void>
```

Ends the delivery to the session outside its own process.

**`isMessageAsk`** · `packages/agent-factory/src/agents/session-figures.ts:99-101` · function · ×2 files · ×2 uses

```ts
export function isMessageAsk(call: Entry): boolean
```

Whether a call is an `ask` of the message tool; false when its arguments are not known.

**`isMessageTool`** · `packages/agent-factory/src/agents/session-figures.ts:32` · constant · ×2 files · ×4 uses

```ts
export const isMessageTool
```

Whether `name`, without a server's prefix, is the message tool under either name.

**`missingHandOverPrompt`** · `packages/agent-factory/src/agents/hand-over.ts:117` · constant · ×2 files · ×3 uses

```ts
export const missingHandOverPrompt
```

Asks an agent that has the tool `name` for the hand-over its turn ended without.

**`openMessageHost`** · `packages/agent-factory/src/agents/message-host.ts:48-114` · function · ×2 files · ×2 uses

```ts
export async function openMessageHost(options: {
  kinds: readonly PoolKind[];
  engine: Engine;
  stateDir: string;
  /**
   * Called for each stored message to a post, once its kind's first `onStored` call ended. A hint: not repeated after a
   * restart, and called again when the kind's failed call is repeated.
   */
  arrived?: (message: PoolMessage) => void;
}): Promise<MessageHost>
```

**`pendingPosts`** · `packages/agent-factory/src/agents/message-client.ts:55-58` · function · ×2 files · ×2 uses

```ts
export async function pendingPosts(): Promise<PostAddress[]>
```

Every post with undelivered messages. One whose messages all go back when fetched is listed too. Every look asks
this, so it starts no tool server on a machine that never stored a message.

**`pointClientAt`** · `packages/agent-factory/src/agents/message-client.ts:27-29` · function · ×2 files · ×5 uses

```ts
export function pointClientAt(host: Pick<MessageHost, "answer"> | null): void
```

The client of this process talks to `host` instead of the tool server; null: the tool server again. For tests.

**`readAgentContexts`** · `packages/agent-factory/src/agents/agent-contexts.ts:47-64` · function · ×2 files · ×3 uses

```ts
export async function readAgentContexts(session: AgentSession): Promise<AgentContext[]>
```

The session's launches in file order; lines before any launch are skipped.

**`readHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:103-110` · function · ×2 files · ×2 uses

```ts
export async function readHandOver<T>(session: AgentSession, contract: AgentContract<T>): Promise<HandOverOutcome<T>>
```

What the opened turn handed over. Repeatable, also by another process after a crash; marks nothing.

**`readScout`** · `packages/agent-factory/src/agents/scouts.ts:288-292` · function · ×2 files · ×2 uses

```ts
export async function readScout(dir: string): Promise<Scout>
```

**`readSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:302-322` · function · ×2 files · ×2 uses

```ts
export async function readSessionEntries(session: AgentSession): Promise<{ entries: Entry[]; isComplete: boolean }>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.
`isComplete`: false when the engine was unreachable, so that the threads' messages are missing.

**`readToolFailures`** · `packages/agent-factory/src/agents/tool-failures.ts:47-52` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

**`realPath`** · `packages/agent-factory/src/agents/scouts.ts:448-454` · function · ×2 files · ×2 uses

```ts
export function realPath(path: string): string
```

`path` with its symlinks resolved; as given (absolute) when it does not exist.

**`recordDelivery`** · `packages/agent-factory/src/agents/tool-server.ts:180-190` · function · ×2 files · ×3 uses

```ts
export async function recordDelivery(session: string): Promise<void>
```

Records this process as the one delivering the session's notices, and starts the tool server that follows it when
none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.

**`roleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:323-328` · function · ×2 files · ×2 uses

```ts
export function roleTools(role: ToolRole): RoleTools
```

The tools and `factory` actions a role may use.

**`say`** · `packages/agent-factory/src/agents/message-client.ts:88-100` · function · ×2 files · ×2 uses

```ts
export async function say(message: { pool: string; from: PostAddress; to: PostAddress; text: string; author?: "owner" | "supervisor"; question?: MessageId | null; id?: MessageId }): Promise<{ stored: PoolMessage; answered: PoolQuestion | null }>
```

What a person or a supervisor says to `to` through a factory action. It answers the open question of `to` to `from`:
the one `question` names, else the newest, in that question's pool; without one it is a plain message in `pool`.
- `question` null: a plain message although a question is open, as it answers one the pools do not know
- `author` absent: the holder of `from` speaks itself
- `id`: a derived id, for a takeover that may be repeated. A repeated call stores nothing and answers the stored
  message, `answered` null then: a stored answer names its question

**`scoutDirs`** · `packages/agent-factory/src/agents/scouts.ts:162-169` · function · ×2 files · ×2 uses

```ts
export async function scoutDirs(caller?: AgentCaller): Promise<string[]>
```

**`scoutView`** · `packages/agent-factory/src/agents/scouts.ts:367-370` · function · ×2 files · ×3 uses

```ts
export async function scoutView(dir: string): Promise<ScoutView>
```

The scout's view; `usage.cost` in dollars, unrounded.

**`sendScout`** · `packages/agent-factory/src/agents/scouts.ts:563-591` · function · ×2 files · ×2 uses

```ts
export async function sendScout(request: ScoutRequest, env?: RunnerEnv): Promise<{ dir: string; joined: boolean; newPaths: string[] }>
```

The scout for `request`: the one of its type and its repository's map working on the task (joined), else a new one.
`dir`: the scout's directory. `newPaths`: those of its `reads` that the folder of this request does not hold.

**`standingChanged`** · `packages/agent-factory/src/agents/message-client.ts:71-73` · function · ×2 files · ×2 uses

```ts
export async function standingChanged(address: Address): Promise<void>
```

Someone ended, or who is in charge changed. A hint for speed: correctness never depends on it.

**`storyFormat`** · `packages/agent-factory/src/agents/context-launcher.ts:29-31` · function · ×2 files · ×2 uses

```ts
export function storyFormat(): Promise<string | null>
```

The text of `~/.agents/prompts/story-format.md`, null when the file is missing.

**`sumFigures`** · `packages/agent-factory/src/agents/session-figures.ts:258-277` · function · ×2 files · ×2 uses

```ts
export function sumFigures(figures: readonly SessionFigures[]): SessionFigures | null
```

Several agents' figures as one, `peakContext` the largest; null for none.

**`takeHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:137-159` · function · ×2 files · ×3 uses

```ts
export async function takeHandOver(
  session: AgentSession,
  contract: AgentContract<unknown>,
  value: unknown,
  check: (value: unknown, given: Json | null) => Awaitable<string | void>,
): Promise<{ isAccepted: boolean; text: string }>
```

Takes what the agent hands over: stores it when the opened turn expects `contract`, the value fits its schema and
`check` lets it pass. The text is for the agent; a refusal of a call the turn does not expect counts nothing.

**`taskCost`** · `packages/agent-factory/src/agents/metrics.ts:108-110` · function · ×2 files · ×2 uses

```ts
export function taskCost(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): number | null
```

**`taskCount`** · `packages/agent-factory/src/agents/metrics.ts:99-101` · function · ×2 files · ×3 uses

```ts
export function taskCount(tasks: readonly { state: State | "pending" }[]): { done: number; total: number }
```

Done tasks, and every task but the cancelled ones: the one rule for a look and a kept record alike.

**`threadContract`** · `packages/agent-factory/src/agents/tool-server.ts:160-162` · function · ×2 files · ×3 uses

```ts
export function threadContract(record: ThreadRecord | null, name: string): AgentContract<unknown> | undefined
```

The contract `name` as the thread of `record` was started with it; undefined when it has no such tool.

**`toolServerPaths`** · `packages/agent-factory/src/agents/tool-server.ts:113-126` · function · ×2 files · ×2 uses

```ts
export function toolServerPaths()
```

The tool server's files: control socket, kit state, kept port, message store, pid lock and log.

**`wakeExplainers`** · `packages/agent-factory/src/agents/explainers.ts:108-115` · function · ×2 files · ×2 uses

```ts
export async function wakeExplainers(repo?: string, env: RunnerEnv = process.env): Promise<WokenExplainers>
```

Starts the explainer of `repo` (a primary checkout) where it has work and does not run; without `repo` that of every repository woken before.

**`withChangedExports`** · `packages/agent-factory/src/agents/changed-exports.ts:22-28` · function · ×2 files · ×2 uses

```ts
export async function withChangedExports(map: MapContext, dir: string, diff: Pick<TaskDiff, "base" | "paths">): Promise<MapContext>
```

`map` with the usages of the exports `diff` changes added after its views; `dir` is a checkout of the diff's new side.

**`CACHE_RETENTION`** · `packages/agent-factory/src/agents/agent-roles.ts:331` · constant · ×1 files · ×2 uses

```ts
export const CACHE_RETENTION: "short" | "long"
```

The prompt cache retention that `stats/cold-resumes.ts` assumes for every agent; it sets none.

**`CALL_PARAMS`** · `packages/agent-factory/src/agents/subagents.ts:36-39` · constant · ×1 files · ×2 uses

```ts
export const CALL_PARAMS
```

The parameters of every type that say how a call is made: no part of the agent's brief or of its record, and not a factory agent's to give.

**`ContextInputs`** · `packages/agent-factory/src/agents/context-launcher.ts:72` · type · ×1 files · ×1 uses

```ts
export type ContextInputs
```

`withheldTools`: the factory tools of the role's row this launch is not offered.

**`ContextPartRecord`** · `packages/agent-factory/src/agents/agent-contexts.ts:18` · type · ×1 files · ×1 uses

```ts
export type ContextPartRecord
```

One rendered part of an agent's first context, as the agent got it.

**`DoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:113` · type · ×1 files · ×4 uses

```ts
export type DoneTasks
```

Done tasks summed: how many, their own cost (dollars) and time (ms); a sum with an unknown member is null.

**`FILE_CHANGE_TOOLS`** · `packages/agent-factory/src/agents/session-figures.ts:22` · constant · ×1 files · ×1 uses

```ts
export const FILE_CHANGE_TOOLS: readonly string[]
```

The tools whose call changes a file.

**`FactoryMessageData`** · `packages/agent-factory/src/agents/messages.ts:21` · type · ×1 files · ×1 uses

```ts
export type FactoryMessageData
```

What the factory puts into `data` of a pool message.

**`FlowState`** · `packages/agent-factory/src/agents/wave-flow.ts:13` · type · ×1 files · ×3 uses

```ts
export type FlowState
```

**`HandOverCheck`** · `packages/agent-factory/src/agents/hand-over.ts:38` · type · ×1 files · ×1 uses

```ts
export type HandOverCheck<T>
```

What only the receiver can check: throws a `FactoryError` with the text the agent reads; a returned note is added to the
text of the accepted call. Only reads, and may run several times.

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:45` · type · ×1 files · ×2 uses

```ts
export type MapContext
```

The map parts of a launch context and the views they hold.

**`MapUse`** · `packages/agent-factory/src/agents/map-use.ts:54-57` · type · ×1 files · ×1 uses

```ts
export type MapUse
```

**`MapUseEntry`** · `packages/agent-factory/src/agents/map-use.ts:58` · type · ×1 files · ×2 uses

```ts
export type MapUseEntry
```

**`MapUser`** · `packages/agent-factory/src/agents/map-use.ts:37` · type · ×1 files · ×1 uses

```ts
export type MapUser
```

Who used the map: `session` its own session id, `run` the id of what it works for ("" for a supervisor).

**`MessageHost`** · `packages/agent-factory/src/agents/message-host.ts:38-46` · type · ×1 files · ×2 uses

```ts
export type MessageHost
```

**`MessageTrace`** · `packages/agent-factory/src/agents/message-host.ts:36` · type · ×1 files · ×2 uses

```ts
export type MessageTrace
```

A stored message without what it says.

**`NoteOutcome`** · `packages/agent-factory/src/agents/map-use.ts:34` · type · ×1 files · ×1 uses

```ts
export type NoteOutcome
```

**`PI_MESSAGE_TOOL_NOTE`** · `packages/agent-factory/src/agents/session-figures.ts:29` · constant · ×1 files · ×1 uses

```ts
export const PI_MESSAGE_TOOL_NOTE
```

Begins the description of the tool under `PI_MESSAGE_TOOL_NAME`.

**`PROMPT_CODER_TIERS`** · `packages/agent-factory/src/agents/prompts.ts:54-55` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER_TIERS
```

Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task.
It names the tiers `roles.coder` allows (a repository's `factory.yaml`): change both together.

**`PerTask`** · `packages/agent-factory/src/agents/metrics.ts:133-141` · interface · ×1 files · ×1 uses

```ts
export interface PerTask
```

Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
`allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.

**`PlanScout`** · `packages/agent-factory/src/agents/scouts.ts:424` · type · ×1 files · ×1 uses

```ts
export type PlanScout
```

A scout started for a plan, whoever started it.

**`PlanTasks`** · `packages/agent-factory/src/agents/metrics.ts:127` · type · ×1 files · ×1 uses

```ts
export type PlanTasks
```

A plan as `perTask` reads it: its done tasks, its whole cost (dollars) and its duration (ms).

**`PoolQuestion`** · `packages/agent-factory/src/agents/message-client.ts:19` · type · ×1 files · ×1 uses

```ts
export type PoolQuestion
```

**`RATE_LIMIT_RERUN_MESSAGE`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:27` · constant · ×1 files · ×3 uses

```ts
export const RATE_LIMIT_RERUN_MESSAGE
```

What a rerun sends to the thread that already holds the agent's message.

**`RoleHandOver`** · `packages/agent-factory/src/agents/role-child.ts:98` · type · ×1 files · ×1 uses

```ts
export type RoleHandOver
```

What a run hands over. `apply` takes an accepted value once per id and refuses by throwing a `FactoryError`, which the
thread is told; a dead process's hand-over is read with `readHandOver` before launching again. The
receiver's check is the tool's (`HAND_OVER_CHECKS`).

**`SCOUT_LIMIT`** · `packages/agent-factory/src/agents/scouts.ts:55` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LIMIT
```

**`SCOUT_MEMORY_SECTION`** · `packages/agent-factory/src/agents/prompts.ts:79` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_MEMORY_SECTION
```

The report's last section, appended by the scout runner from its written log, never asked of the model.

**`SCOUT_REPORT_HEAD_COUNT`** · `packages/agent-factory/src/agents/prompts.ts:77` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_HEAD_COUNT
```

**`SCOUT_REPORT_SECTIONS`** · `packages/agent-factory/src/agents/prompts.ts:74` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_SECTIONS
```

The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.

**`SCOUT_SNAPSHOT_REFS`** · `packages/agent-factory/src/agents/scouts.ts:82` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_SNAPSHOT_REFS
```

Where the refs of the scouts' snapshots are: each is deleted when its scout ends.

**`SCRATCH_FOLDER`** · `packages/agent-factory/src/agents/prompts.ts:47` · constant · ×1 files · ×1 uses

```ts
export const SCRATCH_FOLDER
```

The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it.

**`SUPERVISOR_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:258-309` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_TOOLS
```

The user's own pi: it loads the plugin directly, without the visibility filter.
The rest is reached by `help {about}` and the CLI; it holds every action the factory calls itself as "supervisor".
The `factory` tool leaves out the repair-marked ones (`offeredActions`); they stay callable.

**`SUPERVISOR_UNLISTED`** · `packages/agent-factory/src/agents/agent-roles.ts:312-315` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_UNLISTED: ReadonlySet<string>
```

Actions the user's own pi may call but its `factory` tool does not list: agents hardly ever need them, the app and the CLI do.

**`Span`** · `packages/agent-factory/src/agents/wave-flow.ts:12` · type · ×1 files · ×2 uses

```ts
export type Span
```

**`TOOL_SERVER_NAME`** · `packages/agent-factory/src/agents/tool-server.ts:47` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_NAME
```

**`TaskFact`** · `packages/agent-factory/src/agents/metrics.ts:41-47` · interface · ×1 files · ×1 uses

```ts
export interface TaskFact
```

A task's fact: `time` from its first state to done (or to its last state), all states, ms; `pending`: never started.

**`ThreadFollower`** · `packages/agent-factory/src/agents/thread-transcript.ts:534-694` · class · ×1 files · ×3 uses

```ts
export class ThreadFollower
```

Follows a thread's runs, delivering their Pi events while they go on.

**`addDoneTasks`** · `packages/agent-factory/src/agents/metrics.ts:122-124` · function · ×1 files · ×1 uses

```ts
export function addDoneTasks(parts: readonly DoneTasks[]): DoneTasks
```

Several waves' done tasks as one.

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:276-293` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
directories) and one part per directory a goal or task may name (`on-demand`), each rendered exactly as `taskMap` and
`goalMap` render a directory named alone.
- A map that cannot be read answers no parts and a `note` naming the error

**`askThreadFor`** · `packages/agent-factory/src/agents/thread-transcript.ts:378-391` · function · ×1 files · ×1 uses

```ts
export async function askThreadFor<T>(engine: Engine, session: AgentSession, contract: AgentContract<T>, question: string, log: (line: string) => void): Promise<T | null>
```

What the session's last thread answers `question` with outside its conversation, as a value of `contract`; null, logged, when it has no thread or gives no value that fits.

**`attachAsCreated`** · `packages/agent-factory/src/agents/thread-launch.ts:242-250` · function · ×1 files · ×1 uses

```ts
export async function attachAsCreated(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void>
```

Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good.

**`bindGrant`** · `packages/agent-factory/src/agents/tool-server.ts:240-242` · function · ×1 files · ×1 uses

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

**`callerKey`** · `packages/agent-factory/src/agents/agent-runs.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function callerKey(caller: AgentCaller): string
```

The caller's file and directory name: `<kind>-<id URI-encoded>` (`none` for a caller without id).

**`canHandOverAgain`** · `packages/agent-factory/src/agents/hand-over.ts:92-95` · function · ×1 files · ×1 uses

```ts
export async function canHandOverAgain(session: AgentSession): Promise<boolean>
```

Whether the opened turn may still take a hand-over: its refusals have not reached the limit.

**`cancelScout`** · `packages/agent-factory/src/agents/scouts.ts:390-395` · function · ×1 files · ×1 uses

```ts
export async function cancelScout(dir: string): Promise<void>
```

Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped.

**`checkSubmitReport`** · `packages/agent-factory/src/agents/scouts.ts:57-59` · constant · ×1 files · ×1 uses

```ts
export const checkSubmitReport
```

**`cleanUpFindings`** · `packages/agent-factory/src/agents/explainers.ts:140-156` · function · ×1 files · ×1 uses

```ts
export async function cleanUpFindings(repo: string, env: RunnerEnv = process.env): Promise<ExplainerState>
```

Requests a clean-up of all findings of `repo` (a primary checkout) and starts its explainer; `refused` while one is unfinished.

**`contextPart`** · `packages/agent-factory/src/agents/agent-contexts.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function contextPart(name: string, source: string, stable: boolean, text: string): ContextPartRecord
```

**`deliveryRecordsDir`** · `packages/agent-factory/src/agents/tool-server.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function deliveryRecordsDir(): string
```

**`derivedMessageId`** · `packages/agent-factory/src/agents/messages.ts:44-48` · function · ×1 files · ×1 uses

```ts
export function derivedMessageId(...parts: string[]): MessageId
```

The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once.

**`describeSpawnSubagentTool`** · `packages/agent-factory/src/agents/subagents.ts:110-119` · function · ×1 files · ×1 uses

```ts
export function describeSpawnSubagentTool(): string
```

The supervisor's form; a factory agent is not offered `CALL_PARAMS`.

**`directoryPath`** · `packages/agent-factory/src/agents/scouts.ts:73-76` · function · ×1 files · ×2 uses

```ts
export function directoryPath(path: string): string
```

`path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root ("").

**`doneTasks`** · `packages/agent-factory/src/agents/metrics.ts:116-119` · function · ×1 files · ×2 uses

```ts
export function doneTasks(tasks: readonly { state: State | "pending"; cost: number | null; time: number | null }[]): DoneTasks
```

The done ones of `tasks`, summed.

**`endLeftRun`** · `packages/agent-factory/src/agents/thread-launch.ts:219-223` · function · ×1 files · ×2 uses

```ts
export async function endLeftRun(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts.

**`ensureDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:193-198` · function · ×1 files · ×1 uses

```ts
export async function ensureDeliveryRecord(session: string): Promise<void>
```

Has the tool server look for the session's notices, unless a binding or a record says already who does.

**`explainerState`** · `packages/agent-factory/src/agents/explainers.ts:81-99` · function · ×1 files · ×1 uses

```ts
export async function explainerState(repo: string): Promise<ExplainerState>
```

The state of the explainer of the repository with the primary checkout `repo`.

**`factParts`** · `packages/agent-factory/src/agents/context-launcher.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function factParts(parts: readonly ContextPartRecord[]): PromptPart[]
```

Recorded context parts as run-fact parts, each in exactly one kind.

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:373-383` · function · ×1 files · ×1 uses

```ts
export async function goalMap(dir: string, goal: string, { reads = [], commit }: { reads?: Reads; commit?: string } = {}): Promise<MapContext>
```

The map of a goal: the index and the views of its `reads`, without any those `goalViews` chooses by its text.

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:389-396` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so its text alone gives `goalMap` views to start from; false when
the map cannot be read, as `goalMap` then gives none.

**`handOverRefusals`** · `packages/agent-factory/src/agents/hand-over.ts:127-131` · function · ×1 files · ×1 uses

```ts
export async function handOverRefusals(session: AgentSession): Promise<{ malformed: number; refused: number }>
```

How often the opened turn's calls were refused: `malformed` by the schema, `refused` by the check or the effect.

**`handedOver`** · `packages/agent-factory/src/agents/role-child.ts:156-164` · function · ×1 files · ×1 uses

```ts
export function handedOver<T>(role: ReadOnlyRole, run: RoleRun | null, contract: AgentContract<T>): T
```

What a plan agent's run handed over; throws why there is nothing.

**`handleRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:73-80` · function · ×1 files · ×1 uses

```ts
export async function handleRecords(handle: string): Promise<AgentRecord[]>
```

Every record of the agent `<type>:<id>`, `id` its own or a unique prefix of it, over every caller's log; none without
a match. A prefix that matches more than one handle is `invalid`.

**`isHandOverAskDue`** · `packages/agent-factory/src/agents/hand-over.ts:113-114` · constant · ×1 files · ×1 uses

```ts
export const isHandOverAskDue
```

Whether a turn that ended by itself is asked for its hand-over: a required one that is missing, once.

**`issueGrant`** · `packages/agent-factory/src/agents/tool-server.ts:231-234` · function · ×1 files · ×1 uses

```ts
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }>
```

A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks.

**`lastSessionEntry`** · `packages/agent-factory/src/agents/agent-runs.ts:110-138` · function · ×1 files · ×1 uses

```ts
export async function lastSessionEntry(path: string | null, customType: string): Promise<Record<string, unknown> | undefined>
```

The last of `sessionEntries(path, customType)`, found by reading backwards from the file's end in growing steps, so an
entry near the end costs one small read however large the file is.

**`launchFindingCategories`** · `packages/agent-factory/src/agents/thread-launch.ts:201-209` · function · ×1 files · ×1 uses

```ts
export async function launchFindingCategories(workspace: string, role: AgentRole): Promise<FindingCategories>
```

The finding categories of a factory agent of `role` working in the checkout `workspace`.

**`liveScouts`** · `packages/agent-factory/src/agents/scouts.ts:373-381` · function · ×1 files · ×1 uses

```ts
export async function liveScouts(caller?: AgentCaller): Promise<{ dir: string; scout: Scout }[]>
```

The scouts (of `caller`, default all) with a live runner that have not ended; only a held lock's record is read.

**`loadThreadRole`** · `packages/agent-factory/src/agents/thread-agent.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function loadThreadRole(role: AgentRole, withheldTools?: readonly string[]): Role
```

The role a thread of `role` starts from: its definition with the role's server tools less `withheldTools`; throws `PlaceError` for a faulty one.

**`mapTextState`** · `packages/agent-factory/src/agents/map-use.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function mapTextState(state: FileState): MapTextState
```

A map view's state, of a file or a directory, as this log records it.

**`messageHistory`** · `packages/agent-factory/src/agents/message-client.ts:61-64` · function · ×1 files · ×1 uses

```ts
export async function messageHistory(): Promise<MessageTrace[]>
```

Every message still stored, oldest first; like `pendingPosts` it starts no tool server without a store.

**`modelCall`** · `packages/agent-factory/src/agents/metrics.ts:23-28` · function · ×1 files · ×2 uses

```ts
export function modelCall(entry: Entry): Entry | null
```

The record of the model call `entry` holds (its `usage`, `provider`, `model`): the message's or the `usage` entry's; null for any other entry.

**`namedFindingIds`** · `packages/agent-factory/src/agents/context-map.ts:323-326` · function · ×1 files · ×1 uses

```ts
export function namedFindingIds(text: string): Set<string>
```

The ids (`finding-7`) of the findings of a findings log that `text` names by number.

**`notedWaitEnd`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:132-135` · function · ×1 files · ×1 uses

```ts
export async function notedWaitEnd(session: AgentSession): Promise<number | null>
```

When the last noted wait of `session` ends or ended, in ms; null: it never waited.

**`openHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:98-100` · function · ×1 files · ×2 uses

```ts
export async function openHandOver(session: AgentSession, turn: TurnHandOver<unknown> | null): Promise<void>
```

Before the turn is sent; null: it expects none. Replaces what an earlier turn of the session expected.

**`outputBeforeFirstFileChange`** · `packages/agent-factory/src/agents/session-figures.ts:245-255` · function · ×1 files · ×1 uses

```ts
export function outputBeforeFirstFileChange(entries: readonly Entry[]): number
```

The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without one.

**`perTask`** · `packages/agent-factory/src/agents/metrics.ts:144-157` · function · ×1 files · ×1 uses

```ts
export function perTask(plans: readonly PlanTasks[], window: Window): PerTask
```

`plans`: newest first.

**`planScouts`** · `packages/agent-factory/src/agents/scouts.ts:427-442` · function · ×1 files · ×1 uses

```ts
export async function planScouts(plan: string): Promise<PlanScout[]>
```

Every scout of `plan` (its store), oldest first.

**`rangedReadDecision`** · `packages/agent-factory/src/agents/thread-agent.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function rangedReadDecision(call: ToolCallRequest): ToolDecision
```

Allows a call, an unranged `read` ranged from the file start.

**`rateLimitWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:61-78` · function · ×1 files · ×1 uses

```ts
export async function rateLimitWait(model: string, retriesUsed: number): Promise<RateLimitWait | null>
```

The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up.

**`readMapReport`** · `packages/agent-factory/src/agents/map-use.ts:141-144` · function · ×1 files · ×1 uses

```ts
export async function readMapReport(store: string): Promise<MapReport | null>
```

The map report last written for `store`; null before any.

**`readMapUse`** · `packages/agent-factory/src/agents/map-use.ts:104-108` · function · ×1 files · ×1 uses

```ts
export async function readMapUse(plan: string | null): Promise<MapUseEntry[]>
```

The uses in `plan`'s file, or with null those of all day files; oldest first.

**`recordAgentLaunch`** · `packages/agent-factory/src/agents/agent-runs.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function recordAgentLaunch(record: AgentRecord): Promise<void>
```

Appends the record with one write, so launches from different processes never tear a line.

**`recordContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function recordContext(session: AgentSession, entry: ContextEntry): Promise<void>
```

Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes.

**`recordScoutState`** · `packages/agent-factory/src/agents/scouts.ts:255-275` · function · ×1 files · ×2 uses

```ts
export async function recordScoutState(dir: string, state: ScoutState, error?: string): Promise<void>
```

Sets the scout's state unless it is final already; a stale read is read again.

**`recordSessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:158-166` · function · ×1 files · ×1 uses

```ts
export async function recordSessionThread(session: AgentSession, thread: SessionId | null): Promise<void>
```

Appends `thread` to the session's threads unless it is already the last; null drops its entry.

**`recordThreadLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:67-89` · function · ×1 files · ×1 uses

```ts
export async function recordThreadLaunch(launch: ThreadLaunch): Promise<RecordedLaunch>
```

Writes the records of `launch`; call it before the agent's first turn.

**`recordToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:26-44` · function · ×1 files · ×1 uses

```ts
export async function recordToolFailure(
  call: { tool: string; args: unknown; result: unknown; agent: string },
  attribute: () => Promise<{ role: string; plan: string | null } | null>,
): Promise<void>
```

Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded).

**`revokeGrant`** · `packages/agent-factory/src/agents/tool-server.ts:248-250` · function · ×1 files · ×1 uses

```ts
export async function revokeGrant(grant: string): Promise<void>
```

Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound
before then goes with `revokeSession` only.

**`revokeSession`** · `packages/agent-factory/src/agents/tool-server.ts:253-255` · function · ×1 files · ×1 uses

```ts
export async function revokeSession(session: string): Promise<void>
```

Drops every token bound to the session, on both servers, and its supervisor binding.

**`scoutDir`** · `packages/agent-factory/src/agents/scouts.ts:144-146` · function · ×1 files · ×1 uses

```ts
export function scoutDir(caller: AgentCaller, id: string): string
```

**`scoutDirOf`** · `packages/agent-factory/src/agents/scouts.ts:594-596` · function · ×1 files · ×1 uses

```ts
export async function scoutDirOf(id: string): Promise<string>
```

The folder of the scout whose id is `id` or starts with it.

**`scoutFacts`** · `packages/agent-factory/src/agents/scouts.ts:332-364` · function · ×1 files · ×1 uses

```ts
export async function scoutFacts(dir: string): Promise<Omit<ScoutView, "usage">>
```

The scout's view without its usage: reads the scout's own files, never its session. A done scout whose report cannot be
read says why in `error`, and still names the file while there is one.

**`scoutLockPath`** · `packages/agent-factory/src/agents/scouts.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function scoutLockPath(dir: string): string
```

The scout runner's pid lock.

**`scoutsDir`** · `packages/agent-factory/src/agents/scouts.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function scoutsDir(): string
```

**`sessionFigures`** · `packages/agent-factory/src/agents/session-figures.ts:82-96` · function · ×1 files · ×1 uses

```ts
export function sessionFigures(entries: readonly Entry[]): SessionFigures
```

The figures of one or several sessions' entries, concatenated.

**`sessionRounds`** · `packages/agent-factory/src/agents/session-figures.ts:176-197` · function · ×1 files · ×1 uses

```ts
export function sessionRounds(entries: readonly Entry[]): CoderTime["rounds"]
```

The rounds of a task's session with their times and the cost of their model calls.

**`sessionTime`** · `packages/agent-factory/src/agents/session-figures.ts:143-167` · function · ×1 files · ×1 uses

```ts
export function sessionTime(entries: readonly Entry[]): Pick<CoderTime, "modelMs" | "toolsMs">
```

The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a model call.

**`shownTargets`** · `packages/agent-factory/src/agents/map-use.ts:43-52` · function · ×1 files · ×1 uses

```ts
export function shownTargets(entry: MapViewEntry, level: MapDetail): MapUseTarget[]
```

The directory or file `entry` shows at `level`, none for an unknown one; a test path has no state, as the map keeps no text of it.

**`startThread`** · `packages/agent-factory/src/agents/thread-launch.ts:117-140` · function · ×1 files · ×1 uses

```ts
export async function startThread(engine: Engine, start: ThreadStart): Promise<RoleRun<unknown> | null>
```

Starts a new thread with its first turn and adds it to its session's, waiting while the engine service is too old for
it; null: cancelled during that wait. Throws at once when this release is too old for the engine service.

**`stopEarlierThread`** · `packages/agent-factory/src/agents/role-child.ts:477-481` · function · ×1 files · ×1 uses

```ts
export async function stopEarlierThread(engine: Engine, thread: SessionId): Promise<void>
```

Ends for good the thread of an earlier call, whose launcher may have died while it ran.

**`subagentParams`** · `packages/agent-factory/src/agents/scouts.ts:457-468` · function · ×1 files · ×1 uses

```ts
export function subagentParams(type: SubagentType, given: Readonly<Record<string, unknown>> = {}): SubagentParams
```

The given parameters of a `scouts.start` call, null ones left out: refused where `type` does not take one or its value is wrong.

**`supervisorBindingPath`** · `packages/agent-factory/src/agents/tool-server.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingPath(session: string): string
```

**`supervisorBindingsDir`** · `packages/agent-factory/src/agents/tool-server.ts:132-134` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingsDir(): string
```

**`takeBackPending`** · `packages/agent-factory/src/agents/thread-launch.ts:226-239` · function · ×1 files · ×1 uses

```ts
export async function takeBackPending(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn; answers their texts.

**`taskUsage`** · `packages/agent-factory/src/agents/metrics.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function taskUsage(runs: readonly Pick<AgentRun, "task" | "usage">[], reviews: readonly { usage: Usage | null }[], taskId: string): Usage | null
```

A task's whole usage: its own run and its scouts' (the runs of its id) and its review records (contract review-records).

**`threadActivityPath`** · `packages/agent-factory/src/agents/thread-transcript.ts:325` · constant · ×1 files · ×1 uses

```ts
export const threadActivityPath
```

The session's activity marker: an empty file whose mtime tells when its threads last had news.

**`threadRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function threadRecordPath(session: string): string
```

**`timeText`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:138-139` · constant · ×1 files · ×1 uses

```ts
export const timeText
```

A time as a person on this machine reads it: `2026-12-27 14:05 CET`.

**`waitForQuota`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:91-100` · function · ×1 files · ×1 uses

```ts
export async function waitForQuota(wait: RateLimitWait, model: string, cancelled: () => boolean): Promise<boolean>
```

Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false once `cancelled()`.

**`waitForScout`** · `packages/agent-factory/src/agents/scouts.ts:478-486` · function · ×1 files · ×2 uses

```ts
export async function waitForScout(dir: string, signal?: AbortSignal): Promise<{ scout: ScoutView; timedOut: boolean }>
```

Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest.

**`waveFlow`** · `packages/agent-factory/src/agents/wave-flow.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function waveFlow(input: FlowInput): WaveFlow
```

**`waveTime`** · `packages/agent-factory/src/agents/metrics.ts:166-181` · function · ×1 files · ×1 uses

```ts
export function waveTime(wave: WaveSpans, tasks: readonly Partial<Record<State | "gates", number>>[]): WaveTime
```

Where the wave's wall time went. `tasks`: each started task's time by state (`spentUntil`). The wave's
`reviewing` and `merging` time not spent in its gates or reviews is its rebase and landing (`merge`); `queued` counts nowhere.

**`wholeMap`** · `packages/agent-factory/src/agents/context-map.ts:253-262` · function · ×1 files · ×1 uses

```ts
export async function wholeMap(dir: string, commit?: string): Promise<MapContext>
```

The map of the whole repository: the index and the reduced view of every directory, without lines for files.

**`writeMapReport`** · `packages/agent-factory/src/agents/map-use.ts:146-148` · function · ×1 files · ×1 uses

```ts
export async function writeMapReport(store: string, report: MapReport): Promise<void>
```

**`writeScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:219-227` · function · ×1 files · ×1 uses

```ts
export async function writeScoutDeclaration(dir: string, declaration: NewScout): Promise<void>
```

Stores the scout as queued in `dir`; refused where one is stored already.

**`writeThreadRecord`** · `packages/agent-factory/src/agents/thread-launch.ts:212-216` · function · ×1 files · ×1 uses

```ts
export async function writeThreadRecord(thread: SessionId, record: ThreadRecord): Promise<void>
```

Writes the thread's record; what its start alone knows (finding categories, session, contracts) stays when `record` does not name it.

**`writtenLog`** · `packages/agent-factory/src/agents/scouts.ts:311-313` · function · ×1 files · ×2 uses

```ts
export function writtenLog(dir: string): Log<typeof written.fields>
```

The log of the scout's map writes, one item per accepted overview or note and per confirmed note path.
