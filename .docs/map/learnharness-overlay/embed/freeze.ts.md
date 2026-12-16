# `learnharness-overlay/embed/freeze.ts`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imports

- [`learnharness-overlay/embed/drive.ts`](drive.ts.md)
- [`learnharness-overlay/embed/routes.ts`](routes.ts.md)

## Imported by

- [`learnharness-overlay/embed/model.tsx`](model.tsx.md)
- [`learnharness-overlay/embed/session-picker.tsx`](session-picker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelUnavailable`](#interface-ModelUnavailable) | type | ×1 | ×1 | True when session *sessionId*'s model is known to be unavailable. A failed read answers false: the freeze holds. | `learnharness-overlay/embed/freeze.ts:35` |
| [`freezeSessionPicker`](#interface-freezeSessionPicker) | function | ×1 | ×1 | Swallow the session picker's keyboard events on `/chat/&lt;id>` pages, and the model menu everywhere in drive mode.… | `learnharness-overlay/embed/freeze.ts:86-121` |
| [`onModelOpen`](#interface-onModelOpen) | function | ×1 | ×1 | Where the freeze sends model menu requests in drive mode (`./model.tsx` posts `model-open`), returns the unregister. | `learnharness-overlay/embed/freeze.ts:43-48` |
| [`readJson`](#interface-readJson) | function | ×1 | ×5 |  | `learnharness-overlay/embed/freeze.ts:58-62` |
| [`sessionModelUnavailable`](#interface-sessionModelUnavailable) | constant | ×1 | ×1 | Upstream's own test (`setup-cta.tsx` `selectedModelUnavailable`) on the model the session runs on: its stamped model,… | `learnharness-overlay/embed/freeze.ts:68-83` |
| [`FreezeDrive`](#interface-FreezeDrive) | type | ×0 | ×0 | Drive mode as the freeze sees it: whether the shell drives, and where upstream's model menu requests go then. | `learnharness-overlay/embed/freeze.ts:38` |
| [`SESSION_PICKER_EVENTS`](#interface-SESSION_PICKER_EVENTS) | constant | ×0 | ×0 | A learn session keeps the model and thinking level it was stamped with: the shell groups sessions by what they ran on,… | `learnharness-overlay/embed/freeze.ts:23` |

<a id="interface-ModelUnavailable"></a>

**`ModelUnavailable`** · `learnharness-overlay/embed/freeze.ts:35` · type · ×1 files · ×1 uses

```ts
export type ModelUnavailable
```

True when session *sessionId*'s model is known to be unavailable. A failed read answers false: the freeze holds.

<a id="interface-freezeSessionPicker"></a>

**`freezeSessionPicker`** · `learnharness-overlay/embed/freeze.ts:86-121` · function · ×1 files · ×1 uses

```ts
export function freezeSessionPicker(
  win: FreezeWindow,
  unavailable: ModelUnavailable = sessionModelUnavailable,
  drive: FreezeDrive = shellDrive,
): () => void
```

Swallow the session picker's keyboard events on `/chat/<id>` pages, and the model menu everywhere in drive mode. Returns the stop.

<a id="interface-onModelOpen"></a>

**`onModelOpen`** · `learnharness-overlay/embed/freeze.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function onModelOpen(opener: (sessionId: string | null) => void): () => void
```

Where the freeze sends model menu requests in drive mode (`./model.tsx` posts `model-open`), returns the unregister.

<a id="interface-readJson"></a>

**`readJson`** · `learnharness-overlay/embed/freeze.ts:58-62` · function · ×1 files · ×5 uses

```ts
export async function readJson<T>(path: string): Promise<T>
```

<a id="interface-sessionModelUnavailable"></a>

**`sessionModelUnavailable`** · `learnharness-overlay/embed/freeze.ts:68-83` · constant · ×1 files · ×1 uses

```ts
export const sessionModelUnavailable: ModelUnavailable
```

Upstream's own test (`setup-cta.tsx` `selectedModelUnavailable`) on the model the session runs on: its stamped model,
else the strong tier for a legacy unstamped session (`model-picker.tsx`, as `resolveConversationSpec` resolves it).

<a id="interface-FreezeDrive"></a>

**`FreezeDrive`** · `learnharness-overlay/embed/freeze.ts:38` · type · ×0 files · ×0 uses

```ts
export type FreezeDrive
```

Drive mode as the freeze sees it: whether the shell drives, and where upstream's model menu requests go then.

<a id="interface-SESSION_PICKER_EVENTS"></a>

**`SESSION_PICKER_EVENTS`** · `learnharness-overlay/embed/freeze.ts:23` · constant · ×0 files · ×0 uses

```ts
export const SESSION_PICKER_EVENTS
```

A learn session keeps the model and thinking level it was stamped with: the shell groups sessions by what they ran on,
and only LearnHarness's draft surfaces (home, `/chat/new`) pick the strong tier for the next one.

`overrides/components/model-picker.tsx` disables the session's pills. Upstream's keyboard paths reach the control by
window events instead (`components/model-picker.tsx`: ⌘K opens the model menu, ⇧⇥ cycles the thinking level), so they
are swallowed while a session page is open. Capture listeners on the target run before upstream's bubble listeners.

One way out: a session whose model gigachad no longer serves cannot run another turn. Upstream's send guard then opens
the model menu with the same event (`setup-cta.tsx` `openModelPicker`). The menu is portaled out of the disabled
pills, so once the session's model is confirmed unavailable the event is dispatched again and let through, and the
learner picks a served model for the session.

While the shell drives the frame (`./drive`) its model selector stands in for the hidden pills, whose menu would still
portal out of its hidden wrapper onto the page. So the model menu event is swallowed on every page and goes to the
shell as `model-open` instead (`./model.tsx`): at once on a draft surface, after the same unavailable check in a
session. The thinking cycle keeps its non-drive path: upstream's hidden control writes the strong tier on a draft
surface, a session swallows it.
