# `genai-host/extensions/zettelkasten.ts`

Pi extension that lets an agent's file tools open note paths and marks notes the agent changed as unread.

Consumes:
- The zettelkasten's folder (ZK_ROOT, by default `~/zettelkasten`) and the unread marking of a note's header, both from `src/zettelkasten/noteFile.ts`

Provides:
- `ZK_ROOT` set for the agent's shell
- `$ZK_ROOT` expanded in file tool paths
- `unread: true` in the header of a note changed by `edit` or `write`

Facts:
- It runs in Pi's Node process and cannot import the Bun note store, so what it shares with the store lies in noteFile.ts, which needs no Bun
- Changes made through bash are not marked
- A header that holds no entries is left alone
- A failed marking is only logged

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Imports

- [`genai-host/src/zettelkasten/noteFile.ts`](../src/zettelkasten/noteFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/zettelkasten.ts:15-41` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/zettelkasten.ts:15-41` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
