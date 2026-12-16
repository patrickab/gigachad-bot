# `src/frontend/hooks/useBusyCount.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBusyCount`](#interface-useBusyCount) | function | ×1 | ×1 | Count of in-flight `track`ed tasks: `busy` while at least one runs, whether it resolves or throws. | `src/frontend/hooks/useBusyCount.ts:6-17` |

<a id="interface-useBusyCount"></a>

**`useBusyCount`** · `src/frontend/hooks/useBusyCount.ts:6-17` · function · ×1 files · ×1 uses

```ts
export function useBusyCount(): { busy: boolean; track: <T>(work: () => Promise<T>) => Promise<T> }
```

Count of in-flight `track`ed tasks: `busy` while at least one runs, whether it resolves or throws.
