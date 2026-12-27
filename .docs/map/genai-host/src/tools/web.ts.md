# `genai-host/src/tools/web.ts`

The agent tools for searching the web and reading a web page as Markdown.

They port the search and fetch of the Pi package pi-web-access, so agents on every harness search the way a Pi in the terminal does. Search tries the providers the user configured in order, skips one without a key and moves on for the kinds of failure the configuration names.

Consumes:
- web-search.json in Pi's agent directory: provider order, fallback kinds, keys, output limit
- OPENAI_API_KEY, EXA_API_KEY and BRAVE_API_KEY where the file sets no key
- The OpenAI, Exa and Brave search services

Provides:
- Search answers with sources, several queries at once
- Readable page text in slices, continued by a character offset

Invariants:
- A provider key is cut out of a provider's error text before it reaches a result
- A chat's fetch reaches public addresses only, through `publicFetch.ts`

Facts:
- An agent's fetch has no protection against internal addresses: loopback included
- The structured result is returned to chats only
- Search fails without a searchRouting entry, or when it names a provider not supported here; page fetching needs neither
- Key values starting with ! or $ are refused, which ends the query instead of moving to the next provider
- Failure kinds are guessed from the status or wording in the error message, so rewording those messages changes the fallback
- Each further slice downloads the page again
- A page declaring more than 5 MB is refused unread; otherwise the body is cancelled once past 5 MB
- PDF, images, audio, video, zip and octet-stream answers are refused by content type
- Configuration is read on every call

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/chatTools.ts`](chatTools.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/publicFetch.ts`](publicFetch.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`webTools`](#interface-webTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/web.ts:619-648` |

<a id="interface-webTools"></a>

**`webTools`** · `genai-host/src/tools/web.ts:619-648` · constant · ×1 files · ×1 uses

```ts
export const webTools: ToolFactory
```
