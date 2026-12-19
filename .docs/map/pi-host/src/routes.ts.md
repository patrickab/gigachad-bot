# `pi-host/src/routes.ts`

Parses /sessions/:id/<action> paths and enforces each action's HTTP method.

Consumes:
- Request URL and method

Provides:
- sessionRoute: close, turns/:entry/delete, archive, restore, pin, entries, matches, bare DELETE

## Directory

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](catalog/index.ts.md)
- [`pi-host/src/supervisor/host.ts`](supervisor/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionRoute`](#interface-sessionRoute) | function | ×2 | ×2 | The route of a `/sessions/:id/…` path, undefined for another path; 405 for another method, 400 for an id that is not… | `pi-host/src/routes.ts:15-26` |
| [`SessionRoute`](#interface-SessionRoute) | type | ×0 | ×0 |  | `pi-host/src/routes.ts:12` |

<a id="interface-sessionRoute"></a>

**`sessionRoute`** · `pi-host/src/routes.ts:15-26` · function · ×2 files · ×2 uses

```ts
export function sessionRoute(url: URL, method: string): SessionRoute | Response | undefined
```

The route of a `/sessions/:id/…` path, undefined for another path; 405 for another method, 400 for an id that is not valid percent-encoding.

<a id="interface-SessionRoute"></a>

**`SessionRoute`** · `pi-host/src/routes.ts:12` · type · ×0 files · ×0 uses

```ts
export type SessionRoute
```
