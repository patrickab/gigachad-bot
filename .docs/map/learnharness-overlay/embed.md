# `learnharness-overlay/embed`

?

## Parent

- [`learnharness-overlay/`](../learnharness-overlay.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`bridge.tsx`](embed/bridge.tsx.md)                 | ? |
| [`channel.ts`](embed/channel.ts.md)                 | ? |
| [`chrome.tsx`](embed/chrome.tsx.md)                 | ? |
| [`drive.ts`](embed/drive.ts.md)                     | ? |
| [`freeze.ts`](embed/freeze.ts.md)                   | ? |
| [`mode.tsx`](embed/mode.tsx.md)                     | ? |
| [`model.tsx`](embed/model.tsx.md)                   | ? |
| [`routes.ts`](embed/routes.ts.md)                   | ? |
| [`session-picker.tsx`](embed/session-picker.tsx.md) | ? |
| [`settings.ts`](embed/settings.ts.md)               | The Providers settings section stays hidden: provider keys live in gigachad-bot and reach LearnHarness through the… |
| [`theme.ts`](embed/theme.ts.md)                     | ? |

## Imported by

- [`learnharness-overlay/overrides/components/`](overrides/components.md)
- [`learnharness-overlay/overrides/components/ai-elements/`](overrides/components/ai-elements.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShellFrame`](embed/chrome.tsx.md#interface-AppShellFrame) | function | ×1 | ×0 | `AppShell` of `overrides/components/sidebar.tsx`: upstream's app frame inside a `data-cf-app-shell` marker (`display:… | `learnharness-overlay/embed/chrome.tsx:570-588` |
| [`DriveSidebarToggle`](embed/chrome.tsx.md#interface-DriveSidebarToggle) | function | ×1 | ×0 | `SidebarToggle` of `overrides/components/sidebar.tsx`: upstream's reopen button, hidden (`theme/chrome.css`) and inert… | `learnharness-overlay/embed/chrome.tsx:594-601` |
| [`isEmbedded`](embed/mode.tsx.md#interface-isEmbedded) | function | ×1 | ×1 | True inside a frame, i.e. inside gigachad-bot's shell. | `learnharness-overlay/embed/mode.tsx:9-11` |
| [`useModelState`](embed/model.tsx.md#interface-useModelState) | function | ×1 | ×1 | Post what the model control with *chatId* shows as `model`, on every change. Called by the `ModelControl` override, so… | `learnharness-overlay/embed/model.tsx:153-190` |
| [`useSessionTitleBar`](embed/chrome.tsx.md#interface-useSessionTitleBar) | function | ×1 | ×1 | The session title bar's part in drive mode (`overrides/components/top-bar.tsx`): marks it for hiding, posts whether it… | `learnharness-overlay/embed/chrome.tsx:500-522` |
| [`useShellDrive`](embed/drive.ts.md#interface-useShellDrive) | function | ×1 | ×1 | True while the shell drives the frame (`html.cf-shell-drive`): hide-and-drive overrides render their hidden form only… | `learnharness-overlay/embed/drive.ts:37-39` |

**`AppShellFrame`** · `learnharness-overlay/embed/chrome.tsx:570-588` · function · ×1 files · ×0 uses

```tsx
export function AppShellFrame({ children, ...props }: ComponentProps<typeof UpstreamAppShell>)
```

`AppShell` of `overrides/components/sidebar.tsx`: upstream's app frame inside a `data-cf-app-shell` marker
(`display: contents`, the layout stays upstream's). The sessions sidebar is marked `data-cf-sessions-sidebar` and
hidden in drive mode by `theme/chrome.css`: it stays mounted, its list, settings dialog, shortcuts and "Background
agents" feed keep running, and `AppShellChromeBridge` posts what it showed.

**`DriveSidebarToggle`** · `learnharness-overlay/embed/chrome.tsx:594-601` · function · ×1 files · ×0 uses

```tsx
export function DriveSidebarToggle(props: PropsOf<typeof UpstreamSidebarToggle>)
```

`SidebarToggle` of `overrides/components/sidebar.tsx`: upstream's reopen button, hidden (`theme/chrome.css`) and inert in drive mode.

**`isEmbedded`** · `learnharness-overlay/embed/mode.tsx:9-11` · function · ×1 files · ×1 uses

```tsx
export function isEmbedded(): boolean
```

True inside a frame, i.e. inside gigachad-bot's shell.

**`useModelState`** · `learnharness-overlay/embed/model.tsx:153-190` · function · ×1 files · ×1 uses

```tsx
export function useModelState(chatId: string | undefined): void
```

Post what the model control with *chatId* shows as `model`, on every change. Called by the `ModelControl` override,
so every surface that mounts the control reports it. Reads like upstream's `readRecord`, on mount and on the models signal.

**`useSessionTitleBar`** · `learnharness-overlay/embed/chrome.tsx:500-522` · function · ×1 files · ×1 uses

```tsx
export function useSessionTitleBar(root: RefObject<HTMLElement | null>)
```

The session title bar's part in drive mode (`overrides/components/top-bar.tsx`): marks it for hiding, posts whether
it shows a Plan chip (`session-plan`) and opens upstream's Plan popup for a `plan` panel by clicking that chip.

**`useShellDrive`** · `learnharness-overlay/embed/drive.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function useShellDrive(): boolean
```

True while the shell drives the frame (`html.cf-shell-drive`): hide-and-drive overrides render their hidden form only then.
