# `genai-host/extensions/zettelkasten.ts`

Pi extension that lets an agent's file tools open note paths and marks notes the agent changed as unread.

Consumes:
- ZK_ROOT, by default `~/zettelkasten`, set for the agent's shell

Provides:
- `$ZK_ROOT` expanded in file tool paths
- `unread: true` in the header of a note changed by `edit` or `write`

Facts:
- It runs in Pi's Node process and cannot import the Bun note store, so default root and header handling are written again here
- Changes made through bash are not marked
- A header it does not understand is left alone
- A failed marking is only logged

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/zettelkasten.ts:25-50` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/zettelkasten.ts:25-50` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
