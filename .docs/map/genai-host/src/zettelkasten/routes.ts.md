# `genai-host/src/zettelkasten/routes.ts`

The app's routes to the zettelkasten (`store.ts`), behind the full token by `server.ts`.

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleZettelkasten`](#interface-handleZettelkasten) | function | ×1 | ×1 | The answer to a `/zettelkasten/*` request, `undefined` for any other path. | `genai-host/src/zettelkasten/routes.ts:43-53` |

<a id="interface-handleZettelkasten"></a>

**`handleZettelkasten`** · `genai-host/src/zettelkasten/routes.ts:43-53` · function · ×1 files · ×1 uses

```ts
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined>
```

The answer to a `/zettelkasten/*` request, `undefined` for any other path.
