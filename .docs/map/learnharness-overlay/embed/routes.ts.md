# `learnharness-overlay/embed/routes.ts`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/chrome.tsx`](chrome.tsx.md)
- [`learnharness-overlay/embed/freeze.ts`](freeze.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionIdOf`](#interface-sessionIdOf) | function | ×3 | ×5 | LearnHarness session shown at *pathname*: the id of `/chat/&lt;id>`, null for `/chat/new`, a malformed id and every other… | `learnharness-overlay/embed/routes.ts:7-16` |
| [`pathFor`](#interface-pathFor) | function | ×1 | ×3 | Page the shell's navigation message opens. A new session takes upstream's own entries: Teaching `/chat/new`, Practice… | `learnharness-overlay/embed/routes.ts:21-30` |

<a id="interface-sessionIdOf"></a>

**`sessionIdOf`** · `learnharness-overlay/embed/routes.ts:7-16` · function · ×3 files · ×5 uses

```ts
export function sessionIdOf(pathname: string): string | null
```

LearnHarness session shown at *pathname*: the id of `/chat/<id>`, null for `/chat/new`, a malformed id and every other page.

<a id="interface-pathFor"></a>

**`pathFor`** · `learnharness-overlay/embed/routes.ts:21-30` · function · ×1 files · ×3 uses

```ts
export function pathFor(message: NavigationMessage): string
```

Page the shell's navigation message opens. A new session takes upstream's own entries: Teaching `/chat/new`, Practice `?mode=practice`.
