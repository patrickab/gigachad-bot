# `genai-host/src/tools/web.ts`

The agent tools for searching the web and reading a web page as Markdown.

They port the search and fetch of the Pi package pi-web-access, so agents on every harness search the way a Pi in the terminal does. Search tries the configured providers in order, skips one without a key and moves on for the kinds of failure the configuration names.

Consumes:
- web-search.json in Pi's agent folder: provider order, fallback kinds, keys, output limit
- OPENAI_API_KEY, EXA_API_KEY and BRAVE_API_KEY where the file sets no key
- The OpenAI, Exa and Brave search services
- The htmlToMarkdown.ts worker thread, which turns a fetched HTML page into Markdown

Provides:
- `web_search`: answers with sources, several queries at once
- `web_fetch`: readable page text in slices, continued by a character offset

Invariants:
- A provider key must never reach a result, a log or an error text; error bodies and messages are redacted
- The shape of the config, the failure kinds and the cut of a page mirror pi-web-access (`web_search`, `fetch_content`), so that every harness behaves like terminal Pi
- Config and keys are read on every call
- A thread's fetch has no SSRF protection on purpose, because agents have the host anyway; only a chat's goes through publicFetch.ts

Facts:
- HTML is converted in a new worker thread per page, as a large page takes hundreds of milliseconds; the worker is terminated when the conversion ends or the call is aborted
- Not taken over from pi-web-access: Pi-login auth for OpenAI, Exa's keyless MCP endpoint, PDF and image extraction, fetch fallbacks
- An oversized page without `content-length` is cancelled past the limit, so its error names the size read, not the page's full size; the limit is 5 MB
- Key values starting with ! or $ are refused, which ends the query instead of moving to the next provider
- The failure kind comes from the HTTP status, else from the provider's wording
- Each further slice downloads the page again
- PDF, images, audio, video, zip and octet-stream answers are refused by content type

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
| [`webTools`](#interface-webTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/web.ts:605-634` |

<a id="interface-webTools"></a>

**`webTools`** · `genai-host/src/tools/web.ts:605-634` · constant · ×1 files · ×1 uses

```ts
export const webTools: ToolFactory
```
