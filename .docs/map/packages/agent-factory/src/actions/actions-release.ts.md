# `packages/agent-factory/src/actions/actions-release.ts`

Actions to check whether the factory's own installed release is out of date and to promote a newer one

The factory runs from a released copy of its own repository, not from the working checkout. These actions compare that copy with master and switch it in the background once the scenario tests and the promotion's later steps pass.

Consumes:
- The factory's own repository; any other one is refused

Provides:
- The release status, including whether a promotion is possible now
- A promotion started in the background

Facts:
- Promotion is refused while any task or wave runs, while another promotion started by this action runs, and when master has no commit for the factory that the release lacks; one started by the release script itself is not seen
- The start answers at once; the outcome is read from the status
- Open Pi sessions keep the release they started with until reloaded

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RELEASE`](#interface-RELEASE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-release.ts:11-43` |

<a id="interface-RELEASE"></a>

**`RELEASE`** · `packages/agent-factory/src/actions/actions-release.ts:11-43` · constant · ×0 files · ×0 uses

```ts
export const RELEASE
```
