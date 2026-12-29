# `genai-host/src/zettelkasten/routes.ts`

genai-host's HTTP routes for the user's notes: list, search, read and change notes, folders and images.

Consumes:
- The note store beside it (store.ts), which does the reading, checking and changing
- The answer shape of answer-schemas.ts

Provides:
- The routes under /zettelkasten/; any other path is left to the caller
- A refusal of the store as {code, message} with status 404, 409 or 400; other errors are thrown
- A blank search query answers the full list

Facts:
- A body that is no JSON object, or a field that is no string, reaches the store as an empty string rather than failing here
- Folder names are trimmed, note names, sources and image data are not

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleZettelkasten`](#interface-handleZettelkasten) | function | ×1 | ×1 | The answer to a `/zettelkasten/*` request, `undefined` for any other path. | `genai-host/src/zettelkasten/routes.ts:48-58` |

<a id="interface-handleZettelkasten"></a>

**`handleZettelkasten`** · `genai-host/src/zettelkasten/routes.ts:48-58` · function · ×1 files · ×1 uses

```ts
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined>
```

The answer to a `/zettelkasten/*` request, `undefined` for any other path.
