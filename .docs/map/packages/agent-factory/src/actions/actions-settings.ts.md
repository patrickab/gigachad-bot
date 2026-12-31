# `packages/agent-factory/src/actions/actions-settings.ts`

Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml

A repository is registered with the factory and described by its `factory.yaml`, the file with its checks and settings. These actions serve that setup, through a form that commits the file or by writing its text uncommitted, and also report what merges changed and what one session landed.

Consumes:
- The committed `factory.yaml` on the repository's default branch, for settings
- The working copy's `factory.yaml` in the primary checkout, else the committed one, for the file itself
- The setup form's reading and committing of `factory.yaml` in `workspace/config-form.ts`
- Which repositories have a brainstorm, from the brainstorm store
- The machine's changelog store of the repository, for the list of merges
- The merged waves and landed workspaces of a session, from `views/session-landings.ts`

Provides:
- The registered repositories and, in `with_brainstorm`, those of them that have a brainstorm
- Settings as stored, resolved over the defaults, and the defaults alone, with the commit they came from
- A setup form whose save commits `factory.yaml` alone on the default branch and registers the repository
- A checked write of `factory.yaml` that is never committed
- The newest 200 merges the factory made on this machine, as markdown grouped by day
- What a session landed, across repositories

Invariants:
- `config.write` never writes text that is no valid factory.yaml, replaces an existing file only on request and needs a registered repository
- A path inside a repository stands for its primary checkout, which is what gets registered, read and written

Facts:
- Reading the file and reading the settings can disagree, since one reads the working copy and the other the committed default branch
- A file written by `config.write` has no effect on the settings answer until it is committed on the default branch
- Setting the models replaces the whole list
- The merge list holds merges whatever the repository's `changelog` key says; that key decides whether merges are also committed to CHANGELOG.md

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/draft.ts`](../base/draft.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/session-landings.ts`](../views/session-landings.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SETTINGS`](#interface-SETTINGS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-settings.ts:57-242` |

<a id="interface-SETTINGS"></a>

**`SETTINGS`** · `packages/agent-factory/src/actions/actions-settings.ts:57-242` · constant · ×0 files · ×0 uses

```ts
export const SETTINGS
```
