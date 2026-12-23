# `packages/harness-bridge/src/roles/runRole.ts`

Starts a session from a Role on any Engine and answers it with the role's handoff.

Resolves the place, checks the harness (and structuredOutput when the role has a handoff), issues tool grants, creates the session and sends the first turn with task and briefing.

Consumes:
- Engine, places resolver, tool server grants

Provides:
- runRole

Invariants:
- Harness and capabilities are checked before createSession, so a refused run leaves no session
- Per-run data (task, briefing) travels only in the first send; the definition is built from the role alone

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](../places/layer.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](role.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 |  | `packages/harness-bridge/src/roles/runRole.ts:36-66` |

<a id="interface-runRole"></a>

**`runRole`** · `packages/harness-bridge/src/roles/runRole.ts:36-66` · function · ×0 files · ×0 uses

```ts
export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>>
```
