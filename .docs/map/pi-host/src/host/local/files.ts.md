# `pi-host/src/host/local/files.ts`

`@` completion candidates of a cwd on this machine (M7).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listFiles`](#interface-listFiles) | function | ×1 | ×1 | Candidate files of `cwd`, relative paths, cached for a few seconds. | `pi-host/src/host/local/files.ts:62-71` |

<a id="interface-listFiles"></a>

**`listFiles`** · `pi-host/src/host/local/files.ts:62-71` · function · ×1 files · ×1 uses

```ts
export function listFiles(cwd: string): Promise<string[]>
```

Candidate files of `cwd`, relative paths, cached for a few seconds.
