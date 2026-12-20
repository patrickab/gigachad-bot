# `src/frontend/features/factory/useFactoryRepos.ts`

The repositories registered with the factory, read once while enabled; empty while the backend is down.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryRepos`](#interface-useFactoryRepos) | function | ×1 | ×1 | Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down. | `src/frontend/features/factory/useFactoryRepos.ts:16-29` |

<a id="interface-useFactoryRepos"></a>

**`useFactoryRepos`** · `src/frontend/features/factory/useFactoryRepos.ts:16-29` · function · ×1 files · ×1 uses

```ts
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string>
```

Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down.
