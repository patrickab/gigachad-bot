# `learnharness-overlay/embed/drive.ts`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/chrome.tsx`](chrome.tsx.md)
- [`learnharness-overlay/embed/freeze.ts`](freeze.ts.md)
- [`learnharness-overlay/overrides/components/model-picker.tsx`](../overrides/components/model-picker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isShellDrive`](#interface-isShellDrive) | function | ×2 | ×2 | Whether the shell drives the frame right now. | `learnharness-overlay/embed/drive.ts:27-29` |
| [`useShellDrive`](#interface-useShellDrive) | function | ×2 | ×2 | True while the shell drives the frame (`html.cf-shell-drive`): hide-and-drive overrides render their hidden form only… | `learnharness-overlay/embed/drive.ts:37-39` |
| [`setShellDrive`](#interface-setShellDrive) | function | ×1 | ×2 | Enter or leave drive mode: `embed/bridge.tsx` calls it on every `hello`, true only when the shell speaks this frame's… | `learnharness-overlay/embed/drive.ts:19-24` |
| [`DRIVE_CLASS`](#interface-DRIVE_CLASS) | constant | ×0 | ×0 | Class on &lt;html> while the shell drives the frame: its model selector and chrome stand in for upstream's, which stay… | `learnharness-overlay/embed/drive.ts:7` |

<a id="interface-isShellDrive"></a>

**`isShellDrive`** · `learnharness-overlay/embed/drive.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function isShellDrive(): boolean
```

Whether the shell drives the frame right now.

<a id="interface-useShellDrive"></a>

**`useShellDrive`** · `learnharness-overlay/embed/drive.ts:37-39` · function · ×2 files · ×2 uses

```ts
export function useShellDrive(): boolean
```

True while the shell drives the frame (`html.cf-shell-drive`): hide-and-drive overrides render their hidden form only then.

<a id="interface-setShellDrive"></a>

**`setShellDrive`** · `learnharness-overlay/embed/drive.ts:19-24` · function · ×1 files · ×2 uses

```ts
export function setShellDrive(next: boolean, root: DriveRoot = document.documentElement): void
```

Enter or leave drive mode: `embed/bridge.tsx` calls it on every `hello`, true only when the shell speaks this
frame's protocol version. A mismatched shell leaves upstream's UI fully visible.

<a id="interface-DRIVE_CLASS"></a>

**`DRIVE_CLASS`** · `learnharness-overlay/embed/drive.ts:7` · constant · ×0 files · ×0 uses

```ts
export const DRIVE_CLASS
```

Class on <html> while the shell drives the frame: its model selector and chrome stand in for upstream's,
which stay mounted but hidden. The hook for every drive-only rule in `custom/theme/`, never set outside a frame.
