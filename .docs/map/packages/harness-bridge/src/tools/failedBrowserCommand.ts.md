# `packages/harness-bridge/src/tools/failedBrowserCommand.ts`

What an agent reads after a browser command that failed on the page: the error and the page as it is now, so the next…

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FAILURE_SNAPSHOT_ARGS`](#interface-FAILURE_SNAPSHOT_ARGS) | constant | ×0 | ×0 | The arguments of the snapshot to show: interactive elements, compact. | `packages/harness-bridge/src/tools/failedBrowserCommand.ts:11` |
| [`withPageAfterFailure`](#interface-withPageAfterFailure) | function | ×0 | ×0 | `error` of the failed `commandName`, followed by the page `readPage` answers where that helps. | `packages/harness-bridge/src/tools/failedBrowserCommand.ts:19-24` |

<a id="interface-FAILURE_SNAPSHOT_ARGS"></a>

**`FAILURE_SNAPSHOT_ARGS`** · `packages/harness-bridge/src/tools/failedBrowserCommand.ts:11` · constant · ×0 files · ×0 uses

```ts
export const FAILURE_SNAPSHOT_ARGS
```

The arguments of the snapshot to show: interactive elements, compact.

<a id="interface-withPageAfterFailure"></a>

**`withPageAfterFailure`** · `packages/harness-bridge/src/tools/failedBrowserCommand.ts:19-24` · function · ×0 files · ×0 uses

```ts
export async function withPageAfterFailure(commandName: string, error: string, readPage: () => Promise<string>): Promise<string>
```

`error` of the failed `commandName`, followed by the page `readPage` answers where that helps.
