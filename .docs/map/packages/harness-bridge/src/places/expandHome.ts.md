# `packages/harness-bridge/src/places/expandHome.ts`

Expands a leading `~` in a path to the home directory.

Provides:
- The one `~` expansion of the package: `~` and `~/...` only, any other path as written

Facts:
- The result is not normalized: the merge compares paths as text, so a caller that needs a normalized path resolves the result itself

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](../pi/service/toolHooks.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](piAgentDir.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](piExtras.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`expandHome`](#interface-expandHome) | function | ×5 | ×6 | `path` with a leading `~` or `~/` replaced by the home directory; any other path, `~name` included, as written. | `packages/harness-bridge/src/places/expandHome.ts:9-12` |

<a id="interface-expandHome"></a>

**`expandHome`** · `packages/harness-bridge/src/places/expandHome.ts:9-12` · function · ×5 files · ×6 uses

```ts
export function expandHome(path: string): string
```

`path` with a leading `~` or `~/` replaced by the home directory; any other path, `~name` included, as written.
