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
- A provider key is cut out of a provider's error text before it reaches a result; the parse error of a broken web-search.json is passed on as it is

Facts:
- There is no protection against internal addresses: any http or https URL is fetched, loopback included
- Search fails without a searchRouting entry in the file, or when it names a provider not supported here; page fetching needs neither
- Key values starting with ! or $ are refused, and that refusal ends the query instead of moving to the next provider
- Failure kinds are guessed from the status or wording in the error message, so rewording those messages changes the fallback
- Each further slice downloads the page again, so a changing page can shift between slices
- A page declaring more than 5 MB in content-length is refused unread; otherwise the body is streamed and cancelled once past 5 MB, and the error then names the size read, not the page's full size
- PDF, images, audio, video, zip and octet-stream answers are refused by their declared content type; any other type is read as text
- Configuration is read on every call, so changes need no restart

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
