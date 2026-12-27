# `packages/agent-factory/src/agents/prompts.ts`

Holds the factory's own prompt texts: the rules for each agent role and the scout's report format.

Each role's text is its protocol: what the factory adds to the general prompt of the role's definition (`agents/<role>.md` at the repository's root), which comes before it. Coder, documenter and fast-lane rules are written here; the read-only roles' protocols, the shell rules and the rules on links between goals are read from files in the package's `protocol/` folder. Which role gets which text, and in which order, is declared in the role table.

Consumes:
- The protocol files, the shared shell rules and the goal-link rules in the package's `protocol/` folder, read when the module loads

Provides:
- The factory's fixed instructions of every role
- What a task agent's handoff holds, one wording for its prompt and for the stop at its output limit (`task/output-limits.ts`)
- The scout report's section names and order, how many of them form its head, and the budget text per report length
- The name of the coder's scratch folder, which the coder's prompt names and `task/prepare-branch.ts` creates

Invariants:
- Every section name of the scout report must stand on its own line in `protocol/scout.md`; otherwise loading this module throws
- A general rule of a role belongs into its definition, not here
- No definition is read as this module loads: every Pi session loads it
- The scout's budget comes after its questions, so its system prompt stays a shared cache prefix
- The rule against full test suites stands once in the system prompt of each role with a shell: read-only roles get it with the shell rules, coder and documenter with the task agent rules, the fast lane in its own text
- What task agents are told about the end of their turn must match what the factory returns them for: missing header comments only; map notes and overviews are not their work

Facts:
- A missing protocol file fails the import, not just that role's launch
- The rule on how to put a decision into `data.ask` exists twice, here for the coder's asks to its partner and in `protocol/orchestrator.md`: change both
- The report's MEMORY section is appended by the scout runner and never asked of the model
- Factory agents start without Pi's context file discovery, which would give them the user's whole global prompt; the repository's `AGENTS.md` reaches them as a declared part

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/scout-params.ts`](scout-params.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCOUT_MEMORY_SECTION`](#interface-SCOUT_MEMORY_SECTION) | constant | ×2 | ×2 | The report's last section, appended by the scout runner from its written log, never asked of the model. | `packages/agent-factory/src/agents/prompts.ts:170` |
| [`CODER_REQUEST_LINE`](#interface-CODER_REQUEST_LINE) | constant | ×1 | ×1 | The line every coder's first message ends with. | `packages/agent-factory/src/agents/prompts.ts:159` |
| [`MAP_READ_LINE`](#interface-MAP_READ_LINE) | constant | ×1 | ×6 | The line every role's map parts carry. | `packages/agent-factory/src/agents/prompts.ts:156` |
| [`PROMPT_ARCHITECT`](#interface-PROMPT_ARCHITECT) | constant | ×1 | ×1 | The architect (src/plan/architect.ts; owner decision 2026-12-01: tier big, thinking medium, its inputs injected into… | `packages/agent-factory/src/agents/prompts.ts:125` |
| [`PROMPT_CODER`](#interface-PROMPT_CODER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:86-99` |
| [`PROMPT_CODER_TIERS`](#interface-PROMPT_CODER_TIERS) | constant | ×1 | ×1 | Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task. It… | `packages/agent-factory/src/agents/prompts.ts:114-115` |
| [`PROMPT_COMMITTER`](#interface-PROMPT_COMMITTER) | constant | ×1 | ×1 | The commit-message writer's role (`task/commit-writer.ts`). | `packages/agent-factory/src/agents/prompts.ts:135` |
| [`PROMPT_DOCUMENTER`](#interface-PROMPT_DOCUMENTER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:101-106` |
| [`PROMPT_EXPLAINER`](#interface-PROMPT_EXPLAINER) | constant | ×1 | ×1 | The explainer's role and how it may work; what to do comes with its concern. | `packages/agent-factory/src/agents/prompts.ts:141` |
| [`PROMPT_FAST_LANE`](#interface-PROMPT_FAST_LANE) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:146-153` |
| [`PROMPT_GOAL_LINKS`](#interface-PROMPT_GOAL_LINKS) | constant | ×1 | ×3 | What a link between goals is for, and how to read and change the graph: in the system prompt of every role that sets… | `packages/agent-factory/src/agents/prompts.ts:132` |
| [`PROMPT_HANDOFF_CONTENT`](#interface-PROMPT_HANDOFF_CONTENT) | constant | ×1 | ×1 | What a task agent's handoff holds, asked at the end of its work and by the stop at its output limit. | `packages/agent-factory/src/agents/prompts.ts:45-46` |
| [`PROMPT_ORCHESTRATOR`](#interface-PROMPT_ORCHESTRATOR) | constant | ×1 | ×1 | The orchestrator's role, its way of cutting tasks and the shape of a task, then the choice of a task's tier. | `packages/agent-factory/src/agents/prompts.ts:118-122` |
| [`PROMPT_PLANNER`](#interface-PROMPT_PLANNER) | constant | ×1 | ×1 | The planner's role: it reduces the links between the goals of open plans. | `packages/agent-factory/src/agents/prompts.ts:128` |
| [`PROMPT_READ_ONLY_SHELL`](#interface-PROMPT_READ_ONLY_SHELL) | constant | ×1 | ×6 | The roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule. | `packages/agent-factory/src/agents/prompts.ts:144` |
| [`PROMPT_REVIEWER`](#interface-PROMPT_REVIEWER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:108` |
| [`PROMPT_SCOUT`](#interface-PROMPT_SCOUT) | constant | ×1 | ×1 | The scout's role, how it works and its report's shape. | `packages/agent-factory/src/agents/prompts.ts:138` |
| [`ROLES_DIR`](#interface-ROLES_DIR) | constant | ×1 | ×1 | The read-only roles' role files (harness-bridge's role file format) and the files they load as context. | `packages/agent-factory/src/agents/prompts.ts:17` |
| [`SCOUT_BRIEF_INSTRUCTION`](#interface-SCOUT_BRIEF_INSTRUCTION) | constant | ×1 | ×1 | The scout's closing line, the last part of its first message. | `packages/agent-factory/src/agents/prompts.ts:180` |
| [`SCOUT_REPORT_BUDGETS`](#interface-SCOUT_REPORT_BUDGETS) | constant | ×1 | ×1 | The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix. | `packages/agent-factory/src/agents/prompts.ts:173-177` |
| [`SCOUT_REPORT_HEAD_COUNT`](#interface-SCOUT_REPORT_HEAD_COUNT) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:168` |
| [`SCOUT_REPORT_SECTIONS`](#interface-SCOUT_REPORT_SECTIONS) | constant | ×1 | ×2 | The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its… | `packages/agent-factory/src/agents/prompts.ts:165` |
| [`SCRATCH_FOLDER`](#interface-SCRATCH_FOLDER) | constant | ×1 | ×1 | The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it. | `packages/agent-factory/src/agents/prompts.ts:34` |
| [`PROMPT_ESCALATE_DISPROPORTIONATE`](#interface-PROMPT_ESCALATE_DISPROPORTIONATE) | constant | ×0 | ×0 | One wording for the roles that turn requirements into work: the orchestrator, the architect and the coder. | `packages/agent-factory/src/agents/prompts.ts:27-28` |
| [`PROMPT_NO_FULL_SUITES`](#interface-PROMPT_NO_FULL_SUITES) | constant | ×0 | ×0 | For every role with a shell, once in its system prompt. | `packages/agent-factory/src/agents/prompts.ts:31` |

<a id="interface-SCOUT_MEMORY_SECTION"></a>

**`SCOUT_MEMORY_SECTION`** · `packages/agent-factory/src/agents/prompts.ts:170` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_MEMORY_SECTION
```

The report's last section, appended by the scout runner from its written log, never asked of the model.

<a id="interface-CODER_REQUEST_LINE"></a>

**`CODER_REQUEST_LINE`** · `packages/agent-factory/src/agents/prompts.ts:159` · constant · ×1 files · ×1 uses

```ts
export const CODER_REQUEST_LINE
```

The line every coder's first message ends with.

<a id="interface-MAP_READ_LINE"></a>

**`MAP_READ_LINE`** · `packages/agent-factory/src/agents/prompts.ts:156` · constant · ×1 files · ×6 uses

```ts
export const MAP_READ_LINE
```

The line every role's map parts carry.

<a id="interface-PROMPT_ARCHITECT"></a>

**`PROMPT_ARCHITECT`** · `packages/agent-factory/src/agents/prompts.ts:125` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ARCHITECT
```

The architect (src/plan/architect.ts; owner decision 2026-12-01: tier big, thinking medium, its inputs injected into its brief).

<a id="interface-PROMPT_CODER"></a>

**`PROMPT_CODER`** · `packages/agent-factory/src/agents/prompts.ts:86-99` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER
```

<a id="interface-PROMPT_CODER_TIERS"></a>

**`PROMPT_CODER_TIERS`** · `packages/agent-factory/src/agents/prompts.ts:114-115` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER_TIERS
```

Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task.
It names the tiers `roles.coder` allows (a repository's `factory.yaml`): change both together.

<a id="interface-PROMPT_COMMITTER"></a>

**`PROMPT_COMMITTER`** · `packages/agent-factory/src/agents/prompts.ts:135` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_COMMITTER
```

The commit-message writer's role (`task/commit-writer.ts`).

<a id="interface-PROMPT_DOCUMENTER"></a>

**`PROMPT_DOCUMENTER`** · `packages/agent-factory/src/agents/prompts.ts:101-106` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_DOCUMENTER
```

<a id="interface-PROMPT_EXPLAINER"></a>

**`PROMPT_EXPLAINER`** · `packages/agent-factory/src/agents/prompts.ts:141` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_EXPLAINER
```

The explainer's role and how it may work; what to do comes with its concern.

<a id="interface-PROMPT_FAST_LANE"></a>

**`PROMPT_FAST_LANE`** · `packages/agent-factory/src/agents/prompts.ts:146-153` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_FAST_LANE
```

<a id="interface-PROMPT_GOAL_LINKS"></a>

**`PROMPT_GOAL_LINKS`** · `packages/agent-factory/src/agents/prompts.ts:132` · constant · ×1 files · ×3 uses

```ts
export const PROMPT_GOAL_LINKS
```

What a link between goals is for, and how to read and change the graph: in the system prompt of every role that sets
links (architect, orchestrator, planner), which therefore do not repeat it.

<a id="interface-PROMPT_HANDOFF_CONTENT"></a>

**`PROMPT_HANDOFF_CONTENT`** · `packages/agent-factory/src/agents/prompts.ts:45-46` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_HANDOFF_CONTENT
```

What a task agent's handoff holds, asked at the end of its work and by the stop at its output limit.

<a id="interface-PROMPT_ORCHESTRATOR"></a>

**`PROMPT_ORCHESTRATOR`** · `packages/agent-factory/src/agents/prompts.ts:118-122` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ORCHESTRATOR
```

The orchestrator's role, its way of cutting tasks and the shape of a task, then the choice of a task's tier.

<a id="interface-PROMPT_PLANNER"></a>

**`PROMPT_PLANNER`** · `packages/agent-factory/src/agents/prompts.ts:128` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_PLANNER
```

The planner's role: it reduces the links between the goals of open plans.

<a id="interface-PROMPT_READ_ONLY_SHELL"></a>

**`PROMPT_READ_ONLY_SHELL`** · `packages/agent-factory/src/agents/prompts.ts:144` · constant · ×1 files · ×6 uses

```ts
export const PROMPT_READ_ONLY_SHELL
```

The roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule.

<a id="interface-PROMPT_REVIEWER"></a>

**`PROMPT_REVIEWER`** · `packages/agent-factory/src/agents/prompts.ts:108` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_REVIEWER
```

<a id="interface-PROMPT_SCOUT"></a>

**`PROMPT_SCOUT`** · `packages/agent-factory/src/agents/prompts.ts:138` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_SCOUT
```

The scout's role, how it works and its report's shape.

<a id="interface-ROLES_DIR"></a>

**`ROLES_DIR`** · `packages/agent-factory/src/agents/prompts.ts:17` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIR
```

The read-only roles' role files (harness-bridge's role file format) and the files they load as context.

<a id="interface-SCOUT_BRIEF_INSTRUCTION"></a>

**`SCOUT_BRIEF_INSTRUCTION`** · `packages/agent-factory/src/agents/prompts.ts:180` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_BRIEF_INSTRUCTION
```

The scout's closing line, the last part of its first message.

<a id="interface-SCOUT_REPORT_BUDGETS"></a>

**`SCOUT_REPORT_BUDGETS`** · `packages/agent-factory/src/agents/prompts.ts:173-177` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_REPORT_BUDGETS: Record<ScoutLength, string>
```

The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix.

<a id="interface-SCOUT_REPORT_HEAD_COUNT"></a>

**`SCOUT_REPORT_HEAD_COUNT`** · `packages/agent-factory/src/agents/prompts.ts:168` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_HEAD_COUNT
```

<a id="interface-SCOUT_REPORT_SECTIONS"></a>

**`SCOUT_REPORT_SECTIONS`** · `packages/agent-factory/src/agents/prompts.ts:165` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_SECTIONS
```

The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.

<a id="interface-SCRATCH_FOLDER"></a>

**`SCRATCH_FOLDER`** · `packages/agent-factory/src/agents/prompts.ts:34` · constant · ×1 files · ×1 uses

```ts
export const SCRATCH_FOLDER
```

The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it.

<a id="interface-PROMPT_ESCALATE_DISPROPORTIONATE"></a>

**`PROMPT_ESCALATE_DISPROPORTIONATE`** · `packages/agent-factory/src/agents/prompts.ts:27-28` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_ESCALATE_DISPROPORTIONATE
```

One wording for the roles that turn requirements into work: the orchestrator, the architect and the coder.

<a id="interface-PROMPT_NO_FULL_SUITES"></a>

**`PROMPT_NO_FULL_SUITES`** · `packages/agent-factory/src/agents/prompts.ts:31` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_NO_FULL_SUITES
```

For every role with a shell, once in its system prompt.
