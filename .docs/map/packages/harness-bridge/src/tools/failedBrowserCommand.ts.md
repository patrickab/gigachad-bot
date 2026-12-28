# `packages/harness-bridge/src/tools/failedBrowserCommand.ts`

Words what an agent reads after a browser command that failed on the page: the error and the page as it is now.

Shared by the tools that run agent-browser commands; it runs none itself.

Provides:
- The entry `harness-bridge/failed-browser-command`

Invariants:
- It loads no other module: the factory loads it in the process of every tool call, which must not load the tool server

Facts:
- Only commands that look for or act on an element get the page: a failed navigation has none worth showing
- A long page loses its middle, since dialogs and menus stand at its end

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FAILURE_SNAPSHOT_ARGS`](#interface-FAILURE_SNAPSHOT_ARGS) | constant | ×0 | ×0 | The arguments of the snapshot to show: interactive elements, compact. | `packages/harness-bridge/src/tools/failedBrowserCommand.ts:5` |
| [`withPageAfterFailure`](#interface-withPageAfterFailure) | function | ×0 | ×0 | `error`, followed by the page `readPage` answers when `commandName` acts on an element and the page can be read. | `packages/harness-bridge/src/tools/failedBrowserCommand.ts:13-18` |

<a id="interface-FAILURE_SNAPSHOT_ARGS"></a>

**`FAILURE_SNAPSHOT_ARGS`** · `packages/harness-bridge/src/tools/failedBrowserCommand.ts:5` · constant · ×0 files · ×0 uses

```ts
export const FAILURE_SNAPSHOT_ARGS
```

The arguments of the snapshot to show: interactive elements, compact.

<a id="interface-withPageAfterFailure"></a>

**`withPageAfterFailure`** · `packages/harness-bridge/src/tools/failedBrowserCommand.ts:13-18` · function · ×0 files · ×0 uses

```ts
export async function withPageAfterFailure(commandName: string, error: string, readPage: () => Promise<string>): Promise<string>
```

`error`, followed by the page `readPage` answers when `commandName` acts on an element and the page can be read.
