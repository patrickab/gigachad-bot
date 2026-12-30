# `packages/agent-factory/src/agents/prompts.ts`

Loads the factory's own prompt texts for its agent roles and declares the scout's report format.

A fragment is mostly a file in the package's `protocol/` folder: `<role>.md` is what the factory adds to the general prompt of that role's definition (`agents/<role>.md` at the repository's root), any other file is a concern kept apart, such as a rule several roles share. Which role gets which fragment, and in which order, is declared in the role table.

Consumes:
- The files in the package's `protocol/` folder, read when the module loads

Provides:
- The factory's fixed instructions of every role, one exported string per fragment
- The wording of which model tier a coder gets, which the orchestrator's prompt carries after its protocol
- The scout report's section names and order, how many of them form its head, and the budget text per report length, with and without a report form of the caller's
- The name of the coder's scratch folder, which `task/prepare-branch.ts` creates

Invariants:
- Every section name of the scout report must stand on its own line in `protocol/scout.md`; otherwise loading this module throws
- `protocol/coder.md` must name the scratch folder; otherwise loading this module throws
- No definition is read as this module loads: every Pi session loads it
- The scout's budget comes after its questions, so its system prompt stays a shared cache prefix

Facts:
- A missing protocol file fails the import, not just that role's launch
- The report's MEMORY section is appended by the scout runner, where no report form is given, and never asked of the model
- Factory agents start without Pi's context file discovery, which would give them the user's whole global prompt; the repository's `AGENTS.md` reaches them as a declared part

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCOUT_MEMORY_SECTION`](#interface-SCOUT_MEMORY_SECTION) | constant | ×2 | ×2 | The report's last section, appended by the scout runner from its written log, never asked of the model. | `packages/agent-factory/src/agents/prompts.ts:79` |
| [`CODER_REQUEST_LINE`](#interface-CODER_REQUEST_LINE) | constant | ×1 | ×1 | The line every coder's first message ends with. | `packages/agent-factory/src/agents/prompts.ts:68` |
| [`MAP_READ_LINE`](#interface-MAP_READ_LINE) | constant | ×1 | ×6 | The line every role's map parts carry. | `packages/agent-factory/src/agents/prompts.ts:65` |
| [`PROMPT_ARCHITECT`](#interface-PROMPT_ARCHITECT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:41` |
| [`PROMPT_ASKING`](#interface-PROMPT_ASKING) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:23` |
| [`PROMPT_CODER`](#interface-PROMPT_CODER) | constant | ×1 | ×1 | One role's or lane's own | `packages/agent-factory/src/agents/prompts.ts:38` |
| [`PROMPT_CODER_TIERS`](#interface-PROMPT_CODER_TIERS) | constant | ×1 | ×1 | Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task. It… | `packages/agent-factory/src/agents/prompts.ts:54-55` |
| [`PROMPT_CONTRACTS`](#interface-PROMPT_CONTRACTS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:26` |
| [`PROMPT_EFFORT`](#interface-PROMPT_EFFORT) | constant | ×1 | ×3 |  | `packages/agent-factory/src/agents/prompts.ts:25` |
| [`PROMPT_EVERY_TASK`](#interface-PROMPT_EVERY_TASK) | constant | ×1 | ×2 | For whoever works on a task, in the fast lane too. | `packages/agent-factory/src/agents/prompts.ts:33` |
| [`PROMPT_FAST_LANE`](#interface-PROMPT_FAST_LANE) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:39` |
| [`PROMPT_GOAL_LINKS`](#interface-PROMPT_GOAL_LINKS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:27` |
| [`PROMPT_HAND_OVER`](#interface-PROMPT_HAND_OVER) | constant | ×1 | ×6 | Shared by several roles | `packages/agent-factory/src/agents/prompts.ts:22` |
| [`PROMPT_MAP`](#interface-PROMPT_MAP) | constant | ×1 | ×6 |  | `packages/agent-factory/src/agents/prompts.ts:24` |
| [`PROMPT_NO_FULL_SUITES`](#interface-PROMPT_NO_FULL_SUITES) | constant | ×1 | ×3 | For every role with a shell. | `packages/agent-factory/src/agents/prompts.ts:29` |
| [`PROMPT_ORCHESTRATOR`](#interface-PROMPT_ORCHESTRATOR) | constant | ×1 | ×1 | The orchestrator's protocol, then the choice of a task's tier. | `packages/agent-factory/src/agents/prompts.ts:58-62` |
| [`PROMPT_READ_ONLY_SHELL`](#interface-PROMPT_READ_ONLY_SHELL) | constant | ×1 | ×1 | For the roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule. | `packages/agent-factory/src/agents/prompts.ts:31` |
| [`PROMPT_REVIEWER`](#interface-PROMPT_REVIEWER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:40` |
| [`PROMPT_SCOUT`](#interface-PROMPT_SCOUT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:42` |
| [`PROMPT_SCOUT_NOTES`](#interface-PROMPT_SCOUT_NOTES) | constant | ×1 | ×1 | For a scout that may write the map. | `packages/agent-factory/src/agents/prompts.ts:44` |
| [`PROMPT_TASK_AGENT`](#interface-PROMPT_TASK_AGENT) | constant | ×1 | ×1 | For whoever works on a task outside the fast lane. | `packages/agent-factory/src/agents/prompts.ts:35` |
| [`SCOUT_BRIEF_INSTRUCTION`](#interface-SCOUT_BRIEF_INSTRUCTION) | constant | ×1 | ×1 | The scout's closing line, the last part of its first message. | `packages/agent-factory/src/agents/prompts.ts:100` |
| [`SCOUT_FORM_REPORT_BUDGETS`](#interface-SCOUT_FORM_REPORT_BUDGETS) | constant | ×1 | ×1 | The same for a report in a form of its caller's: the length alone, as the usual sections are not asked for. | `packages/agent-factory/src/agents/prompts.ts:93-97` |
| [`SCOUT_REPORT_BUDGETS`](#interface-SCOUT_REPORT_BUDGETS) | constant | ×1 | ×1 | The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix. | `packages/agent-factory/src/agents/prompts.ts:86-90` |
| [`SCOUT_REPORT_HEAD_COUNT`](#interface-SCOUT_REPORT_HEAD_COUNT) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:77` |
| [`SCOUT_REPORT_SECTIONS`](#interface-SCOUT_REPORT_SECTIONS) | constant | ×1 | ×2 | The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its… | `packages/agent-factory/src/agents/prompts.ts:74` |
| [`SCRATCH_FOLDER`](#interface-SCRATCH_FOLDER) | constant | ×1 | ×1 | The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it. | `packages/agent-factory/src/agents/prompts.ts:47` |

<a id="interface-SCOUT_MEMORY_SECTION"></a>

**`SCOUT_MEMORY_SECTION`** · `packages/agent-factory/src/agents/prompts.ts:79` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_MEMORY_SECTION
```

The report's last section, appended by the scout runner from its written log, never asked of the model.

<a id="interface-CODER_REQUEST_LINE"></a>

**`CODER_REQUEST_LINE`** · `packages/agent-factory/src/agents/prompts.ts:68` · constant · ×1 files · ×1 uses

```ts
export const CODER_REQUEST_LINE
```

The line every coder's first message ends with.

<a id="interface-MAP_READ_LINE"></a>

**`MAP_READ_LINE`** · `packages/agent-factory/src/agents/prompts.ts:65` · constant · ×1 files · ×6 uses

```ts
export const MAP_READ_LINE
```

The line every role's map parts carry.

<a id="interface-PROMPT_ARCHITECT"></a>

**`PROMPT_ARCHITECT`** · `packages/agent-factory/src/agents/prompts.ts:41` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ARCHITECT
```

<a id="interface-PROMPT_ASKING"></a>

**`PROMPT_ASKING`** · `packages/agent-factory/src/agents/prompts.ts:23` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_ASKING
```

<a id="interface-PROMPT_CODER"></a>

**`PROMPT_CODER`** · `packages/agent-factory/src/agents/prompts.ts:38` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER
```

One role's or lane's own

<a id="interface-PROMPT_CODER_TIERS"></a>

**`PROMPT_CODER_TIERS`** · `packages/agent-factory/src/agents/prompts.ts:54-55` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER_TIERS
```

Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task.
It names the tiers `roles.coder` allows (a repository's `factory.yaml`): change both together.

<a id="interface-PROMPT_CONTRACTS"></a>

**`PROMPT_CONTRACTS`** · `packages/agent-factory/src/agents/prompts.ts:26` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_CONTRACTS
```

<a id="interface-PROMPT_EFFORT"></a>

**`PROMPT_EFFORT`** · `packages/agent-factory/src/agents/prompts.ts:25` · constant · ×1 files · ×3 uses

```ts
export const PROMPT_EFFORT
```

<a id="interface-PROMPT_EVERY_TASK"></a>

**`PROMPT_EVERY_TASK`** · `packages/agent-factory/src/agents/prompts.ts:33` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_EVERY_TASK
```

For whoever works on a task, in the fast lane too.

<a id="interface-PROMPT_FAST_LANE"></a>

**`PROMPT_FAST_LANE`** · `packages/agent-factory/src/agents/prompts.ts:39` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_FAST_LANE
```

<a id="interface-PROMPT_GOAL_LINKS"></a>

**`PROMPT_GOAL_LINKS`** · `packages/agent-factory/src/agents/prompts.ts:27` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_GOAL_LINKS
```

<a id="interface-PROMPT_HAND_OVER"></a>

**`PROMPT_HAND_OVER`** · `packages/agent-factory/src/agents/prompts.ts:22` · constant · ×1 files · ×6 uses

```ts
export const PROMPT_HAND_OVER
```

Shared by several roles

<a id="interface-PROMPT_MAP"></a>

**`PROMPT_MAP`** · `packages/agent-factory/src/agents/prompts.ts:24` · constant · ×1 files · ×6 uses

```ts
export const PROMPT_MAP
```

<a id="interface-PROMPT_NO_FULL_SUITES"></a>

**`PROMPT_NO_FULL_SUITES`** · `packages/agent-factory/src/agents/prompts.ts:29` · constant · ×1 files · ×3 uses

```ts
export const PROMPT_NO_FULL_SUITES
```

For every role with a shell.

<a id="interface-PROMPT_ORCHESTRATOR"></a>

**`PROMPT_ORCHESTRATOR`** · `packages/agent-factory/src/agents/prompts.ts:58-62` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ORCHESTRATOR
```

The orchestrator's protocol, then the choice of a task's tier.

<a id="interface-PROMPT_READ_ONLY_SHELL"></a>

**`PROMPT_READ_ONLY_SHELL`** · `packages/agent-factory/src/agents/prompts.ts:31` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_READ_ONLY_SHELL
```

For the roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule.

<a id="interface-PROMPT_REVIEWER"></a>

**`PROMPT_REVIEWER`** · `packages/agent-factory/src/agents/prompts.ts:40` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_REVIEWER
```

<a id="interface-PROMPT_SCOUT"></a>

**`PROMPT_SCOUT`** · `packages/agent-factory/src/agents/prompts.ts:42` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_SCOUT
```

<a id="interface-PROMPT_SCOUT_NOTES"></a>

**`PROMPT_SCOUT_NOTES`** · `packages/agent-factory/src/agents/prompts.ts:44` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_SCOUT_NOTES
```

For a scout that may write the map.

<a id="interface-PROMPT_TASK_AGENT"></a>

**`PROMPT_TASK_AGENT`** · `packages/agent-factory/src/agents/prompts.ts:35` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_TASK_AGENT
```

For whoever works on a task outside the fast lane.

<a id="interface-SCOUT_BRIEF_INSTRUCTION"></a>

**`SCOUT_BRIEF_INSTRUCTION`** · `packages/agent-factory/src/agents/prompts.ts:100` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_BRIEF_INSTRUCTION
```

The scout's closing line, the last part of its first message.

<a id="interface-SCOUT_FORM_REPORT_BUDGETS"></a>

**`SCOUT_FORM_REPORT_BUDGETS`** · `packages/agent-factory/src/agents/prompts.ts:93-97` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_FORM_REPORT_BUDGETS: Record<ScoutLength, string>
```

The same for a report in a form of its caller's: the length alone, as the usual sections are not asked for.

<a id="interface-SCOUT_REPORT_BUDGETS"></a>

**`SCOUT_REPORT_BUDGETS`** · `packages/agent-factory/src/agents/prompts.ts:86-90` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_REPORT_BUDGETS: Record<ScoutLength, string>
```

The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix.

<a id="interface-SCOUT_REPORT_HEAD_COUNT"></a>

**`SCOUT_REPORT_HEAD_COUNT`** · `packages/agent-factory/src/agents/prompts.ts:77` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_HEAD_COUNT
```

<a id="interface-SCOUT_REPORT_SECTIONS"></a>

**`SCOUT_REPORT_SECTIONS`** · `packages/agent-factory/src/agents/prompts.ts:74` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_SECTIONS
```

The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.

<a id="interface-SCRATCH_FOLDER"></a>

**`SCRATCH_FOLDER`** · `packages/agent-factory/src/agents/prompts.ts:47` · constant · ×1 files · ×1 uses

```ts
export const SCRATCH_FOLDER
```

The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it.
