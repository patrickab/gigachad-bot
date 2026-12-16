# `src/frontend/packages/chat-ui/src/hints.ts`

Keyboard click hints, like Vimium's `f`: label every visible clickable, typing a label activates it.

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`installClickHints`](#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:190-207` |
| [`hintLabels`](#interface-hintLabels) | function | ×0 | ×0 | Prefix-free labels for `count` targets, as short as the alphabet allows. | `src/frontend/packages/chat-ui/src/hints.ts:54-62` |

<a id="interface-installClickHints"></a>

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:190-207` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

<a id="interface-hintLabels"></a>

**`hintLabels`** · `src/frontend/packages/chat-ui/src/hints.ts:54-62` · function · ×0 files · ×0 uses

```ts
export function hintLabels(count: number, alphabet = HINT_ALPHABET): string[]
```

Prefix-free labels for `count` targets, as short as the alphabet allows.

>>> hintLabels(3, "ab")
["b", "aa", "ab"]
