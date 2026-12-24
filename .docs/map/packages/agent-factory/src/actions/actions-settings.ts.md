# `packages/agent-factory/src/actions/actions-settings.ts`

Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml

A repository must be registered and carry a `factory.yaml`, the file with its checks and settings, before the factory works on it. These actions serve that setup, including a drafted file for a repository that has none.

Consumes:
- The committed `factory.yaml` on the repository's default branch, for settings
- The working copy's `factory.yaml` in the primary checkout, for the file itself

Provides:
- Settings as stored, resolved over the defaults, and the defaults alone, with the commit they came from
- A checked write of `factory.yaml` that is never committed

Invariants:
- Text that is no valid factory.yaml is never written, an existing file is replaced only on request, and the repository must be registered

Facts:
- Setting settings is always refused: it stays declared only because clients read its parameters
- Reading the file and reading the settings can disagree, since one reads the working copy and the other the committed default branch
- A written factory.yaml has no effect on the settings answer until it is committed on the default branch
- Setting the models replaces the whole list

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/draft.ts`](../base/draft.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SETTINGS`](#interface-SETTINGS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/actions-settings.ts:50-199` |

<a id="interface-SETTINGS"></a>

**`SETTINGS`** · `packages/agent-factory/src/actions/actions-settings.ts:50-199` · constant · ×1 files · ×1 uses

```ts
export const SETTINGS
```
