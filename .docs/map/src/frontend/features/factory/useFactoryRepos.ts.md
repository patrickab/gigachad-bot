# `src/frontend/features/factory/useFactoryRepos.ts`

Finds the factory's registered repository for a folder, registering the folder first when needed

Consumes:
- Factory commands `repos.list` and `repos.add`

Provides:
- A lookup from a directory to the path the factory knows it by

State:
- The list of registered repositories, loaded while enabled and replaced after a registration

Facts:
- Calling the lookup can change the factory: an unknown directory is registered
- The lookup returns the factory's spelling of the path; trailing slashes are ignored when comparing
- A failed list load is silent, so every directory then counts as unknown and is sent to `repos.add`

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryRepos`](#interface-useFactoryRepos) | function | ×1 | ×1 | Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet. | `src/frontend/features/factory/useFactoryRepos.ts:13-25` |

<a id="interface-useFactoryRepos"></a>

**`useFactoryRepos`** · `src/frontend/features/factory/useFactoryRepos.ts:13-25` · function · ×1 files · ×1 uses

```ts
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string>
```

Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet.
