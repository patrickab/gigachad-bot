# `packages/agent-factory/src/scenarios/scenario-kit.ts`

The scenario kit: a factory run end to end in a temp dir of its own. Real git, the real runners, the real `pi` with the…

## Directory

- [`packages/agent-factory/src/scenarios/`](../scenarios.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store-test-kit.ts`](../base/store-test-kit.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](../pi/notifier.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Case`](#interface-Case) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:41-57` |
| [`ModelCall`](#interface-ModelCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:29-35` |
| [`Reply`](#interface-Reply) | type | ×0 | ×0 | One assistant message: tool calls, or text that ends the turn. | `packages/agent-factory/src/scenarios/scenario-kit.ts:38` |
| [`Role`](#interface-Role) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:28` |
| [`Script`](#interface-Script) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:39` |
| [`Setup`](#interface-Setup) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:146-155` |
| [`ToolCall`](#interface-ToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:36` |
| [`bash`](#interface-bash) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:80` |
| [`events`](#interface-events) | constant | ×0 | ×0 | The events of `notices`: `&lt;task\|wave>:&lt;id>:&lt;event>`, each key without its count. | `packages/agent-factory/src/scenarios/scenario-kit.ts:129` |
| [`scenario`](#interface-scenario) | function | ×0 | ×0 | A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,… | `packages/agent-factory/src/scenarios/scenario-kit.ts:161-235` |
| [`terminate`](#interface-terminate) | function | ×0 | ×0 | SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it. | `packages/agent-factory/src/scenarios/scenario-kit.ts:132-137` |
| [`verdict`](#interface-verdict) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:81-83` |
| [`write`](#interface-write) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:79` |
| [`writesNamed`](#interface-writesNamed) | constant | ×0 | ×0 | The coder writes the file its request names (`WRITE &lt;path>`); the reviewer approves. | `packages/agent-factory/src/scenarios/scenario-kit.ts:86-90` |

<a id="interface-Case"></a>

**`Case`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:41-57` · interface · ×0 files · ×0 uses

```ts
export interface Case
```

<a id="interface-ModelCall"></a>

**`ModelCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:29-35` · interface · ×0 files · ×0 uses

```ts
export interface ModelCall
```

<a id="interface-Reply"></a>

**`Reply`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:38` · type · ×0 files · ×0 uses

```ts
export type Reply
```

One assistant message: tool calls, or text that ends the turn.

<a id="interface-Role"></a>

**`Role`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:28` · type · ×0 files · ×0 uses

```ts
export type Role
```

<a id="interface-Script"></a>

**`Script`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:39` · type · ×0 files · ×0 uses

```ts
export type Script
```

<a id="interface-Setup"></a>

**`Setup`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:146-155` · interface · ×0 files · ×0 uses

```ts
export interface Setup
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:36` · type · ×0 files · ×0 uses

```ts
export type ToolCall
```

<a id="interface-bash"></a>

**`bash`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:80` · constant · ×0 files · ×0 uses

```ts
export const bash
```

<a id="interface-events"></a>

**`events`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:129` · constant · ×0 files · ×0 uses

```ts
export const events
```

The events of `notices`: `<task|wave>:<id>:<event>`, each key without its count.

<a id="interface-scenario"></a>

**`scenario`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:161-235` · function · ×0 files · ×0 uses

```ts
export function scenario(name: string, script: Script, body: (c: Case) => Promise<void>, setup: Setup = {}, timeoutMs = 90_000): void
```

A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,
`timeoutMs` less `CLEANUP_MARGIN_MS` after its start, so the cleanup runs before the test's timeout cuts it off.

<a id="interface-terminate"></a>

**`terminate`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:132-137` · function · ×0 files · ×0 uses

```ts
export async function terminate(id: string): Promise<void>
```

SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it.

<a id="interface-verdict"></a>

**`verdict`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:81-83` · constant · ×0 files · ×0 uses

```ts
export const verdict
```

<a id="interface-write"></a>

**`write`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:79` · constant · ×0 files · ×0 uses

```ts
export const write
```

<a id="interface-writesNamed"></a>

**`writesNamed`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:86-90` · constant · ×0 files · ×0 uses

```ts
export const writesNamed: Script
```

The coder writes the file its request names (`WRITE <path>`); the reviewer approves.
