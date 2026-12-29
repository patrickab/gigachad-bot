# `src/frontend/features/factory/panel/setup/useSetupQuestion.ts`

Asks the user to set up the factory before a session starts and waits for the answer

Consumes:
- Browser storage, to remember a declined repository

Provides:
- An `ask` that resolves to saved, later or cancelled, and the properties for the setup dialog

State:
- "Not now" is stored per repository in this browser; `ask` then answers later at once

Facts:
- Closing the dialog is `cancelled` and is not remembered
- Unmounting or asking again resolves a pending question as cancelled

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imports

- [`src/frontend/lib/storage.ts`](../../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../../../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSetupQuestion`](#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |
| [`SetupAnswer`](#interface-SetupAnswer) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:8` |

<a id="interface-useSetupQuestion"></a>

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```

<a id="interface-SetupAnswer"></a>

**`SetupAnswer`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:8` · type · ×0 files · ×0 uses

```ts
export type SetupAnswer
```
