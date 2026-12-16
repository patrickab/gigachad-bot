# `learnharness-overlay/embed/chrome.tsx`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imports

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/drive.ts`](drive.ts.md)
- [`learnharness-overlay/embed/mode.tsx`](mode.tsx.md)
- [`learnharness-overlay/embed/routes.ts`](routes.ts.md)
- [`learnharness-overlay/embed/settings.ts`](settings.ts.md)

## Imported by

- [`learnharness-overlay/overrides/components/sidebar.tsx`](../overrides/components/sidebar.tsx.md)
- [`learnharness-overlay/overrides/components/top-bar.tsx`](../overrides/components/top-bar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShellFrame`](#interface-AppShellFrame) | function | ×1 | ×0 | `AppShell` of `overrides/components/sidebar.tsx`: upstream's app frame inside a `data-cf-app-shell` marker (`display:… | `learnharness-overlay/embed/chrome.tsx:570-588` |
| [`DriveSidebarToggle`](#interface-DriveSidebarToggle) | function | ×1 | ×0 | `SidebarToggle` of `overrides/components/sidebar.tsx`: upstream's reopen button, hidden (`theme/chrome.css`) and inert… | `learnharness-overlay/embed/chrome.tsx:594-601` |
| [`useSessionTitleBar`](#interface-useSessionTitleBar) | function | ×1 | ×1 | The session title bar's part in drive mode (`overrides/components/top-bar.tsx`): marks it for hiding, posts whether it… | `learnharness-overlay/embed/chrome.tsx:500-522` |
| [`ChromeBridge`](#interface-ChromeBridge) | function | ×0 | ×0 | Mounted once by `root.tsx`, outside upstream's providers: the `modal` post and `close-modal`, the settings guard, the… | `learnharness-overlay/embed/chrome.tsx:527-534` |
| [`HIDDEN_CHROME_ACTIONS`](#interface-HIDDEN_CHROME_ACTIONS) | constant | ×0 | ×0 | Upstream shortcuts that act on the hidden sidebar and title bar: in drive mode they go to the shell's chrome instead. | `learnharness-overlay/embed/chrome.tsx:315` |
| [`PANEL_HOST`](#interface-PANEL_HOST) | constant | ×0 | ×0 | Where each `open-panel` opens, exhaustive: a new panel fails `tsc` until it has a host. | `learnharness-overlay/embed/chrome.tsx:355-359` |
| [`PANEL_WAIT_MS`](#interface-PANEL_WAIT_MS) | constant | ×0 | ×0 | A session panel waits this long for its session's page (the shell navigates the frame first), then it is dropped. | `learnharness-overlay/embed/chrome.tsx:365` |
| [`PanelRequest`](#interface-PanelRequest) | type | ×0 | ×0 |  | `learnharness-overlay/embed/chrome.tsx:362` |
| [`SESSIONS_SIDEBAR_CONTENT`](#interface-SESSIONS_SIDEBAR_CONTENT) | constant | ×0 | ×0 | Upstream's sessions sidebar: the `&lt;aside>` holding its "Teaching" new-session entry (`sidebar.tsx`). | `learnharness-overlay/embed/chrome.tsx:546` |
| [`SESSION_TITLE_CONTENT`](#interface-SESSION_TITLE_CONTENT) | constant | ×0 | ×0 | Upstream's session title bar: its phase chip (every session's title bar shows one, `chat.tsx`). | `learnharness-overlay/embed/chrome.tsx:476` |
| [`SessionMeta`](#interface-SessionMeta) | type | ×0 | ×0 |  | `learnharness-overlay/embed/chrome.tsx:49` |
| [`SessionMetaPoster`](#interface-SessionMetaPoster) | type | ×0 | ×0 | Posts the session metas that changed since the last post. | `learnharness-overlay/embed/chrome.tsx:117-122` |
| [`activityItemOf`](#interface-activityItemOf) | function | ×0 | ×0 | One "Background agents" row as the section shows it: the session title, then the activity line or the process label. | `learnharness-overlay/embed/chrome.tsx:231-234` |
| [`changedMetas`](#interface-changedMetas) | function | ×0 | ×0 | The metas of *chats* that differ from *posted*, which is updated to them. | `learnharness-overlay/embed/chrome.tsx:85-95` |
| [`closeModal`](#interface-closeModal) | function | ×0 | ×0 | Close the open modal dialog the way Escape inside it does (`close-modal`, the shell's dimmed chrome was clicked):… | `learnharness-overlay/embed/chrome.tsx:286-288` |
| [`createSessionMetaPoster`](#interface-createSessionMetaPoster) | function | ×0 | ×0 | *post* every changed meta, *removed* the sessions a read no longer lists: deleted, by the shell's session menu (through… | `learnharness-overlay/embed/chrome.tsx:128-167` |
| [`currentPanel`](#interface-currentPanel) | function | ×0 | ×0 | The open request for *host*, null while there is none. | `learnharness-overlay/embed/chrome.tsx:385-387` |
| [`leaveUnknownSection`](#interface-leaveUnknownSection) | function | ×0 | ×0 | An open settings dialog showing no section (a section name upstream does not know, from `open-settings`) is moved to… | `learnharness-overlay/embed/chrome.tsx:263-269` |
| [`markSessionTitleBar`](#interface-markSessionTitleBar) | function | ×0 | ×0 | Mark *root* (a `data-cf-top-bar`) as the session title bar when it holds one's content, true when it does. Keyed to… | `learnharness-overlay/embed/chrome.tsx:490-494` |
| [`markSessionsSidebar`](#interface-markSessionsSidebar) | function | ×0 | ×0 | Mark *root*'s sessions sidebar child for hiding, true when it found it. Keyed to its content: another `&lt;aside>`… | `learnharness-overlay/embed/chrome.tsx:555-562` |
| [`modalOpen`](#interface-modalOpen) | function | ×0 | ×0 | Whether a modal dialog is open in *doc*. | `learnharness-overlay/embed/chrome.tsx:275-277` |
| [`panelLive`](#interface-panelLive) | function | ×0 | ×0 | Whether a session panel request still waits for its page. | `learnharness-overlay/embed/chrome.tsx:390-392` |
| [`removedSessions`](#interface-removedSessions) | function | ×0 | ×0 | The sessions of *posted* that *chats* no longer lists (deleted), dropped from *posted*. | `learnharness-overlay/embed/chrome.tsx:98-103` |
| [`requestPanel`](#interface-requestPanel) | function | ×0 | ×0 | Ask for *message*'s panel, replacing any earlier request. | `learnharness-overlay/embed/chrome.tsx:372-375` |
| [`sessionMetaOf`](#interface-sessionMetaOf) | function | ×0 | ×0 | What the session's sidebar row and title bar show: title, kind, phase (the summary's is the header's, `phaseAt3Lh`),… | `learnharness-overlay/embed/chrome.tsx:68-79` |
| [`sessionStatusOf`](#interface-sessionStatusOf) | function | ×0 | ×0 | The sidebar row's state line (`sidebar.tsx` `sessionMeta`), most urgent first, null when it shows only the time. | `learnharness-overlay/embed/chrome.tsx:60-65` |
| [`settlePanel`](#interface-settlePanel) | function | ×0 | ×0 | Drop *request* once its host opened it (or gave up), a newer request stays. | `learnharness-overlay/embed/chrome.tsx:378-382` |
| [`swallowHiddenChrome`](#interface-swallowHiddenChrome) | function | ×0 | ×0 | While the shell drives, swallow the hidden chrome's shortcut events and hand them to the shell (`chrome-key`): its… | `learnharness-overlay/embed/chrome.tsx:328-345` |
| [`trackChrome`](#interface-trackChrome) | function | ×0 | ×0 | Post `modal` on every change and keep the settings dialog on a section, returns the stop. | `learnharness-overlay/embed/chrome.tsx:291-304` |
| [`usePanelRequest`](#interface-usePanelRequest) | function | ×0 | ×0 | The open panel request for *host*, re-rendering on every change. | `learnharness-overlay/embed/chrome.tsx:400-402` |

<a id="interface-AppShellFrame"></a>

**`AppShellFrame`** · `learnharness-overlay/embed/chrome.tsx:570-588` · function · ×1 files · ×0 uses

```tsx
export function AppShellFrame({ children, ...props }: ComponentProps<typeof UpstreamAppShell>)
```

`AppShell` of `overrides/components/sidebar.tsx`: upstream's app frame inside a `data-cf-app-shell` marker
(`display: contents`, the layout stays upstream's). The sessions sidebar is marked `data-cf-sessions-sidebar` and
hidden in drive mode by `theme/chrome.css`: it stays mounted, its list, settings dialog, shortcuts and "Background
agents" feed keep running, and `AppShellChromeBridge` posts what it showed.

<a id="interface-DriveSidebarToggle"></a>

**`DriveSidebarToggle`** · `learnharness-overlay/embed/chrome.tsx:594-601` · function · ×1 files · ×0 uses

```tsx
export function DriveSidebarToggle(props: PropsOf<typeof UpstreamSidebarToggle>)
```

`SidebarToggle` of `overrides/components/sidebar.tsx`: upstream's reopen button, hidden (`theme/chrome.css`) and inert in drive mode.

<a id="interface-useSessionTitleBar"></a>

**`useSessionTitleBar`** · `learnharness-overlay/embed/chrome.tsx:500-522` · function · ×1 files · ×1 uses

```tsx
export function useSessionTitleBar(root: RefObject<HTMLElement | null>)
```

The session title bar's part in drive mode (`overrides/components/top-bar.tsx`): marks it for hiding, posts whether
it shows a Plan chip (`session-plan`) and opens upstream's Plan popup for a `plan` panel by clicking that chip.

<a id="interface-ChromeBridge"></a>

**`ChromeBridge`** · `learnharness-overlay/embed/chrome.tsx:527-534` · function · ×0 files · ×0 uses

```tsx
export function ChromeBridge()
```

Mounted once by `root.tsx`, outside upstream's providers: the `modal` post and `close-modal`, the settings guard, the keyboard handover.

<a id="interface-HIDDEN_CHROME_ACTIONS"></a>

**`HIDDEN_CHROME_ACTIONS`** · `learnharness-overlay/embed/chrome.tsx:315` · constant · ×0 files · ×0 uses

```tsx
export const HIDDEN_CHROME_ACTIONS
```

Upstream shortcuts that act on the hidden sidebar and title bar: in drive mode they go to the shell's chrome instead.

<a id="interface-PANEL_HOST"></a>

**`PANEL_HOST`** · `learnharness-overlay/embed/chrome.tsx:355-359` · constant · ×0 files · ×0 uses

```tsx
export const PANEL_HOST
```

Where each `open-panel` opens, exhaustive: a new panel fails `tsc` until it has a host.

- `title-bar`: the hidden title bar's own control is clicked (`useSessionTitleBar`), upstream's popup shows
- `chrome-panel`: upstream's component in a floating card (`ChromePanel`)

<a id="interface-PANEL_WAIT_MS"></a>

**`PANEL_WAIT_MS`** · `learnharness-overlay/embed/chrome.tsx:365` · constant · ×0 files · ×0 uses

```tsx
export const PANEL_WAIT_MS
```

A session panel waits this long for its session's page (the shell navigates the frame first), then it is dropped.

<a id="interface-PanelRequest"></a>

**`PanelRequest`** · `learnharness-overlay/embed/chrome.tsx:362` · type · ×0 files · ×0 uses

```tsx
export type PanelRequest
```

<a id="interface-SESSIONS_SIDEBAR_CONTENT"></a>

**`SESSIONS_SIDEBAR_CONTENT`** · `learnharness-overlay/embed/chrome.tsx:546` · constant · ×0 files · ×0 uses

```tsx
export const SESSIONS_SIDEBAR_CONTENT
```

Upstream's sessions sidebar: the `<aside>` holding its "Teaching" new-session entry (`sidebar.tsx`).

<a id="interface-SESSION_TITLE_CONTENT"></a>

**`SESSION_TITLE_CONTENT`** · `learnharness-overlay/embed/chrome.tsx:476` · constant · ×0 files · ×0 uses

```tsx
export const SESSION_TITLE_CONTENT
```

Upstream's session title bar: its phase chip (every session's title bar shows one, `chat.tsx`).

<a id="interface-SessionMeta"></a>

**`SessionMeta`** · `learnharness-overlay/embed/chrome.tsx:49` · type · ×0 files · ×0 uses

```tsx
export type SessionMeta
```

<a id="interface-SessionMetaPoster"></a>

**`SessionMetaPoster`** · `learnharness-overlay/embed/chrome.tsx:117-122` · type · ×0 files · ×0 uses

```tsx
export type SessionMetaPoster
```

Posts the session metas that changed since the last post.

<a id="interface-activityItemOf"></a>

**`activityItemOf`** · `learnharness-overlay/embed/chrome.tsx:231-234` · function · ×0 files · ×0 uses

```tsx
export function activityItemOf(blob: ActivityBlob): LearnActivityItem
```

One "Background agents" row as the section shows it: the session title, then the activity line or the process label.

<a id="interface-changedMetas"></a>

**`changedMetas`** · `learnharness-overlay/embed/chrome.tsx:85-95` · function · ×0 files · ×0 uses

```tsx
export function changedMetas(posted: Map<string, SessionMeta>, chats: readonly MetaSource[]): SessionMeta[]
```

The metas of *chats* that differ from *posted*, which is updated to them.

<a id="interface-closeModal"></a>

**`closeModal`** · `learnharness-overlay/embed/chrome.tsx:286-288` · function · ×0 files · ×0 uses

```tsx
export function closeModal(doc: ModalDocument): void
```

Close the open modal dialog the way Escape inside it does (`close-modal`, the shell's dimmed chrome was clicked):
upstream's dialogs close on a document Escape, after their own open menus (the layered dismiss).

<a id="interface-createSessionMetaPoster"></a>

**`createSessionMetaPoster`** · `learnharness-overlay/embed/chrome.tsx:128-167` · function · ×0 files · ×0 uses

```tsx
export function createSessionMetaPoster(
  post: (meta: SessionMeta) => void,
  load: () => Promise<MetaSource[] | null> = loadChats,
  removed: (sessionIds: string[]) => void = () => {},
): SessionMetaPoster
```

*post* every changed meta, *removed* the sessions a read no longer lists: deleted, by the shell's session menu
(through gigachad's backend) or elsewhere.

<a id="interface-currentPanel"></a>

**`currentPanel`** · `learnharness-overlay/embed/chrome.tsx:385-387` · function · ×0 files · ×0 uses

```tsx
export function currentPanel(host: PanelHost): PanelRequest | null
```

The open request for *host*, null while there is none.

<a id="interface-leaveUnknownSection"></a>

**`leaveUnknownSection`** · `learnharness-overlay/embed/chrome.tsx:263-269` · function · ×0 files · ×0 uses

```tsx
export function leaveUnknownSection(doc: ChromeDocument): boolean
```

An open settings dialog showing no section (a section name upstream does not know, from `open-settings`) is moved to
the landing section, true when it did. The hidden Providers section is `./settings`'s guard.

<a id="interface-markSessionTitleBar"></a>

**`markSessionTitleBar`** · `learnharness-overlay/embed/chrome.tsx:490-494` · function · ×0 files · ×0 uses

```tsx
export function markSessionTitleBar(root: TitleBarElement, sessionId: string | null): boolean
```

Mark *root* (a `data-cf-top-bar`) as the session title bar when it holds one's content, true when it does. Keyed to
content, not to the page: another top bar on a session page stays visible, and a title bar upstream reshapes stops
matching and shows (fail visible).

<a id="interface-markSessionsSidebar"></a>

**`markSessionsSidebar`** · `learnharness-overlay/embed/chrome.tsx:555-562` · function · ×0 files · ×0 uses

```tsx
export function markSessionsSidebar(root: ShellElement): boolean
```

Mark *root*'s sessions sidebar child for hiding, true when it found it. Keyed to its content: another `<aside>` upstream
adds to the app frame stays visible, and a sidebar without its new-session entry shows (fail visible).

<a id="interface-modalOpen"></a>

**`modalOpen`** · `learnharness-overlay/embed/chrome.tsx:275-277` · function · ×0 files · ×0 uses

```tsx
export function modalOpen(doc: ChromeDocument): boolean
```

Whether a modal dialog is open in *doc*.

<a id="interface-panelLive"></a>

**`panelLive`** · `learnharness-overlay/embed/chrome.tsx:390-392` · function · ×0 files · ×0 uses

```tsx
export function panelLive(request: PanelRequest, now: number = Date.now()): boolean
```

Whether a session panel request still waits for its page.

<a id="interface-removedSessions"></a>

**`removedSessions`** · `learnharness-overlay/embed/chrome.tsx:98-103` · function · ×0 files · ×0 uses

```tsx
export function removedSessions(posted: Map<string, SessionMeta>, chats: readonly Pick<ChatListItem, "id">[]): string[]
```

The sessions of *posted* that *chats* no longer lists (deleted), dropped from *posted*.

<a id="interface-requestPanel"></a>

**`requestPanel`** · `learnharness-overlay/embed/chrome.tsx:372-375` · function · ×0 files · ×0 uses

```tsx
export function requestPanel(message: LearnShellMessageOf<"open-panel">, now: number = Date.now()): void
```

Ask for *message*'s panel, replacing any earlier request.

<a id="interface-sessionMetaOf"></a>

**`sessionMetaOf`** · `learnharness-overlay/embed/chrome.tsx:68-79` · function · ×0 files · ×0 uses

```tsx
export function sessionMetaOf(chat: MetaSource): SessionMeta
```

What the session's sidebar row and title bar show: title, kind, phase (the summary's is the header's, `phaseAt3Lh`), state, age.

<a id="interface-sessionStatusOf"></a>

**`sessionStatusOf`** · `learnharness-overlay/embed/chrome.tsx:60-65` · function · ×0 files · ×0 uses

```tsx
export function sessionStatusOf(chat: Pick<MetaSource, "kind" | "busy" | "compacting" | "pendingQuestion" | "pendingProblem">): LearnSessionStatus | null
```

The sidebar row's state line (`sidebar.tsx` `sessionMeta`), most urgent first, null when it shows only the time.

<a id="interface-settlePanel"></a>

**`settlePanel`** · `learnharness-overlay/embed/chrome.tsx:378-382` · function · ×0 files · ×0 uses

```tsx
export function settlePanel(request: PanelRequest): void
```

Drop *request* once its host opened it (or gave up), a newer request stays.

<a id="interface-swallowHiddenChrome"></a>

**`swallowHiddenChrome`** · `learnharness-overlay/embed/chrome.tsx:328-345` · function · ×0 files · ×0 uses

```tsx
export function swallowHiddenChrome(
  win: SwallowWindow,
  driven: () => boolean = isShellDrive,
  post: (message: LearnFrameMessageOf<"chrome-key">) => void = postToFrameShell,
): () => void
```

While the shell drives, swallow the hidden chrome's shortcut events and hand them to the shell (`chrome-key`): its
sidebar toggles (⌘B), its learn filter opens (⌘⇧F), its rename of the open session starts (F2). Returns the stop.
Capture listeners on the target run before upstream's (`SidebarProvider`, the sessions sidebar, the chat header).

<a id="interface-trackChrome"></a>

**`trackChrome`** · `learnharness-overlay/embed/chrome.tsx:291-304` · function · ×0 files · ×0 uses

```tsx
export function trackChrome(doc: Document, post: (message: LearnFrameMessageOf<"modal">) => void): () => void
```

Post `modal` on every change and keep the settings dialog on a section, returns the stop.

<a id="interface-usePanelRequest"></a>

**`usePanelRequest`** · `learnharness-overlay/embed/chrome.tsx:400-402` · function · ×0 files · ×0 uses

```tsx
export function usePanelRequest(host: PanelHost): PanelRequest | null
```

The open panel request for *host*, re-rendering on every change.
