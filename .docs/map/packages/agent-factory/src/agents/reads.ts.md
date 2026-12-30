# `packages/agent-factory/src/agents/reads.ts`

Checks the `reads` of a start: refuses blank or repeated paths, and names the paths a commit does not hold, which count…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`newPathsOf`](#interface-newPathsOf) | function | ×5 | ×6 | Those of `paths` that `commit` of `repo` holds neither as file nor as folder, each once, as given. Also right for paths… | `packages/agent-factory/src/agents/reads.ts:23-35` |
| [`newPathRows`](#interface-newPathRows) | constant | ×4 | ×5 | The card row naming the paths `newPathsOf` found; none when all exist. | `packages/agent-factory/src/agents/reads.ts:19-20` |
| [`requireReads`](#interface-requireReads) | function | ×4 | ×4 | Refuses a blank or repeated path as `invalid`; `where` names the field, e.g. `tasks[0].reads`. | `packages/agent-factory/src/agents/reads.ts:9-16` |

<a id="interface-newPathsOf"></a>

**`newPathsOf`** · `packages/agent-factory/src/agents/reads.ts:23-35` · function · ×5 files · ×6 uses

```ts
export async function newPathsOf(repo: string, commit: string, paths: readonly string[]): Promise<string[]>
```

Those of `paths` that `commit` of `repo` holds neither as file nor as folder, each once, as given. Also right for paths the map leaves out.

<a id="interface-newPathRows"></a>

**`newPathRows`** · `packages/agent-factory/src/agents/reads.ts:19-20` · constant · ×4 files · ×5 uses

```ts
export const newPathRows
```

The card row naming the paths `newPathsOf` found; none when all exist.

<a id="interface-requireReads"></a>

**`requireReads`** · `packages/agent-factory/src/agents/reads.ts:9-16` · function · ×4 files · ×4 uses

```ts
export function requireReads(reads: Reads, where: string): void
```

Refuses a blank or repeated path as `invalid`; `where` names the field, e.g. `tasks[0].reads`.
