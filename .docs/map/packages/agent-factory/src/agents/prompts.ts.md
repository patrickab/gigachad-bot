# `packages/agent-factory/src/agents/prompts.ts`

The factory's own prompt fragments, one constant each: its rules and fixed texts per role. Which role gets which, in…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIR`](#interface-ROLES_DIR) | constant | ×2 | ×2 | The read-only roles' role files (harness-bridge's role file format) and the files they load as context. | `packages/agent-factory/src/agents/prompts.ts:16` |
| [`SCOUT_MEMORY_SECTION`](#interface-SCOUT_MEMORY_SECTION) | constant | ×2 | ×2 | The report's last section, appended by the scout runner from its written log, never asked of the model. | `packages/agent-factory/src/agents/prompts.ts:135` |
| [`CODER_REQUEST_LINE`](#interface-CODER_REQUEST_LINE) | constant | ×1 | ×1 | The line every coder's first message ends with. | `packages/agent-factory/src/agents/prompts.ts:124` |
| [`MAP_READ_LINE`](#interface-MAP_READ_LINE) | constant | ×1 | ×6 | The line every role's map parts carry. | `packages/agent-factory/src/agents/prompts.ts:121` |
| [`PROMPT_ARCHITECT`](#interface-PROMPT_ARCHITECT) | constant | ×1 | ×1 | The architect (src/plan/architect.ts; owner decision 2026-12-01: tier big, thinking medium, its inputs injected into… | `packages/agent-factory/src/agents/prompts.ts:100` |
| [`PROMPT_CODER`](#interface-PROMPT_CODER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:74-85` |
| [`PROMPT_COMMITTER`](#interface-PROMPT_COMMITTER) | constant | ×1 | ×1 | The commit-message writer's role (`task/commit-writer.ts`). | `packages/agent-factory/src/agents/prompts.ts:103` |
| [`PROMPT_DOCUMENTER`](#interface-PROMPT_DOCUMENTER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:87-92` |
| [`PROMPT_FAST_LANE`](#interface-PROMPT_FAST_LANE) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:112-118` |
| [`PROMPT_ORCHESTRATOR`](#interface-PROMPT_ORCHESTRATOR) | constant | ×1 | ×1 | The orchestrator's role, its way of cutting tasks and the shape of a task. | `packages/agent-factory/src/agents/prompts.ts:97` |
| [`PROMPT_READ_ONLY_SHELL`](#interface-PROMPT_READ_ONLY_SHELL) | constant | ×1 | ×4 | The roles that never write: their `bash` refuses a writing command (`pi/read-only-bash.ts`), this says why. Every… | `packages/agent-factory/src/agents/prompts.ts:110` |
| [`PROMPT_REVIEWER`](#interface-PROMPT_REVIEWER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/prompts.ts:94` |
| [`PROMPT_SCOUT`](#interface-PROMPT_SCOUT) | constant | ×1 | ×1 | The scout's role, how it works and its report's shape. | `packages/agent-factory/src/agents/prompts.ts:106` |
| [`SCOUT_BRIEF_INSTRUCTION`](#interface-SCOUT_BRIEF_INSTRUCTION) | constant | ×1 | ×1 | The scout's closing line, the last part of its first message. | `packages/agent-factory/src/agents/prompts.ts:145` |
| [`SCOUT_REPORT_BUDGETS`](#interface-SCOUT_REPORT_BUDGETS) | constant | ×1 | ×1 | The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix. | `packages/agent-factory/src/agents/prompts.ts:138-142` |
| [`SCOUT_REPORT_HEAD_COUNT`](#interface-SCOUT_REPORT_HEAD_COUNT) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/prompts.ts:133` |
| [`SCOUT_REPORT_SECTIONS`](#interface-SCOUT_REPORT_SECTIONS) | constant | ×1 | ×2 | The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its… | `packages/agent-factory/src/agents/prompts.ts:130` |
| [`PROMPT_ESCALATE_DISPROPORTIONATE`](#interface-PROMPT_ESCALATE_DISPROPORTIONATE) | constant | ×0 | ×0 | One wording for the roles that turn requirements into work: the orchestrator, the architect and the coder. | `packages/agent-factory/src/agents/prompts.ts:26-27` |

<a id="interface-ROLES_DIR"></a>

**`ROLES_DIR`** · `packages/agent-factory/src/agents/prompts.ts:16` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIR
```

The read-only roles' role files (harness-bridge's role file format) and the files they load as context.

<a id="interface-SCOUT_MEMORY_SECTION"></a>

**`SCOUT_MEMORY_SECTION`** · `packages/agent-factory/src/agents/prompts.ts:135` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_MEMORY_SECTION
```

The report's last section, appended by the scout runner from its written log, never asked of the model.

<a id="interface-CODER_REQUEST_LINE"></a>

**`CODER_REQUEST_LINE`** · `packages/agent-factory/src/agents/prompts.ts:124` · constant · ×1 files · ×1 uses

```ts
export const CODER_REQUEST_LINE
```

The line every coder's first message ends with.

<a id="interface-MAP_READ_LINE"></a>

**`MAP_READ_LINE`** · `packages/agent-factory/src/agents/prompts.ts:121` · constant · ×1 files · ×6 uses

```ts
export const MAP_READ_LINE
```

The line every role's map parts carry.

<a id="interface-PROMPT_ARCHITECT"></a>

**`PROMPT_ARCHITECT`** · `packages/agent-factory/src/agents/prompts.ts:100` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ARCHITECT
```

The architect (src/plan/architect.ts; owner decision 2026-12-01: tier big, thinking medium, its inputs injected into its brief).

<a id="interface-PROMPT_CODER"></a>

**`PROMPT_CODER`** · `packages/agent-factory/src/agents/prompts.ts:74-85` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_CODER
```

<a id="interface-PROMPT_COMMITTER"></a>

**`PROMPT_COMMITTER`** · `packages/agent-factory/src/agents/prompts.ts:103` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_COMMITTER
```

The commit-message writer's role (`task/commit-writer.ts`).

<a id="interface-PROMPT_DOCUMENTER"></a>

**`PROMPT_DOCUMENTER`** · `packages/agent-factory/src/agents/prompts.ts:87-92` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_DOCUMENTER
```

<a id="interface-PROMPT_FAST_LANE"></a>

**`PROMPT_FAST_LANE`** · `packages/agent-factory/src/agents/prompts.ts:112-118` · constant · ×1 files · ×2 uses

```ts
export const PROMPT_FAST_LANE
```

<a id="interface-PROMPT_ORCHESTRATOR"></a>

**`PROMPT_ORCHESTRATOR`** · `packages/agent-factory/src/agents/prompts.ts:97` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_ORCHESTRATOR
```

The orchestrator's role, its way of cutting tasks and the shape of a task.

<a id="interface-PROMPT_READ_ONLY_SHELL"></a>

**`PROMPT_READ_ONLY_SHELL`** · `packages/agent-factory/src/agents/prompts.ts:110` · constant · ×1 files · ×4 uses

```ts
export const PROMPT_READ_ONLY_SHELL
```

The roles that never write: their `bash` refuses a writing command (`pi/read-only-bash.ts`), this says why. Every
read-only role file loads it as a context file.

<a id="interface-PROMPT_REVIEWER"></a>

**`PROMPT_REVIEWER`** · `packages/agent-factory/src/agents/prompts.ts:94` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_REVIEWER
```

<a id="interface-PROMPT_SCOUT"></a>

**`PROMPT_SCOUT`** · `packages/agent-factory/src/agents/prompts.ts:106` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_SCOUT
```

The scout's role, how it works and its report's shape.

<a id="interface-SCOUT_BRIEF_INSTRUCTION"></a>

**`SCOUT_BRIEF_INSTRUCTION`** · `packages/agent-factory/src/agents/prompts.ts:145` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_BRIEF_INSTRUCTION
```

The scout's closing line, the last part of its first message.

<a id="interface-SCOUT_REPORT_BUDGETS"></a>

**`SCOUT_REPORT_BUDGETS`** · `packages/agent-factory/src/agents/prompts.ts:138-142` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_REPORT_BUDGETS: Record<ScoutLength, string>
```

The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix.

<a id="interface-SCOUT_REPORT_HEAD_COUNT"></a>

**`SCOUT_REPORT_HEAD_COUNT`** · `packages/agent-factory/src/agents/prompts.ts:133` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_HEAD_COUNT
```

<a id="interface-SCOUT_REPORT_SECTIONS"></a>

**`SCOUT_REPORT_SECTIONS`** · `packages/agent-factory/src/agents/prompts.ts:130` · constant · ×1 files · ×2 uses

```ts
export const SCOUT_REPORT_SECTIONS
```

The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.

<a id="interface-PROMPT_ESCALATE_DISPROPORTIONATE"></a>

**`PROMPT_ESCALATE_DISPROPORTIONATE`** · `packages/agent-factory/src/agents/prompts.ts:26-27` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_ESCALATE_DISPROPORTIONATE
```

One wording for the roles that turn requirements into work: the orchestrator, the architect and the coder.
