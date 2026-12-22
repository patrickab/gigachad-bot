# `src/frontend/features/pi/ThreadView.tsx`

One agent thread's view (docked in a side panel or filling a Pi tab): header, transcript and composer on any harness.

Used by the workbench drawer (docked) and the Pi tab (layout "tab", composer lifted while empty). Reads the thread through the thread hooks of features/threads over the data layer and draws it with the Pi tab's components; later features plug into optional seam props.

Consumes:
- useThreadSelector, useThreadActions (features/threads/useThread), useHarnesses (features/threads/threadLists), useThreadSecrets
- modelRefFor, selectableHarnesses from @/lib/domain/threads
- withLead, sendModeOf from @/lib/workbenchLead
- fetchThreadCommands, LiveThreadState (statusLines, pending, notices) and the thread types from @/lib/client
- ThreadTranscript, PiComposer (and its Notice type), PiTopBar types, SecretRequestCard, isBtwCommand
- useComposerDraft, piDraftKey (refill the draft after a failed edit)
- useLiveOpenFileRequests (openFile.tsx) with the tab's useOpenFile

Provides:
- ThreadView, ThreadViewProps, ThreadHeaderProps (PiTopBarHeader + summary), ThreadFollowUps
- threadModelControls, piModelOf, fixedHarness, PendingPrompt

Invariants:
- The chrome reads only selected fields; only LiveThreadTranscript reads the transcript, so a streamed delta re-renders neither header nor composer
- Selectors must return stable values (fields or primitives), never new objects
- threadModelControls finds a picked model by provider and id
- Send mode: prompt while idle, else steer, or followUp with Alt+Enter (held by `followUps` when given)
- `lead` leads the next non-command prompt once
- A listed /command runs through actions.command; /compact with Alt+Enter while running waits for the turn to end
- Without `onShell`, `!` commands are refused with a notice
- A rejected fork, edit or delete shows as the view's error notice; a rejected edit also refills the composer draft, only when the draft is empty
- No harness-name check: the composer's status lines, notices and queue come from the thread's live state on every harness

Facts:
- Composer statusLines are thread.statusLines (engine status items merged with tool-server lines); the `agent-proc` key renders as PiComposer's inline running control
- Composer queue: pending `steer` messages as steering; followUp is the view-held followUps.texts, then pending `queue` messages
- Composer notices: the view's own (offline, read error, send/edit/delete failure) first, then LiveThreadState.notices (6 s toasts from the data layer)
- A notice's `command` action runs actions.command(name, args ?? "") (failure shown as a notice); a `url` action opens a new tab with noopener
- editorText stays null: harness-bridge exposes no neutral set-editor-text item
- The context readout takes `contextBreakdown` as a prop from PiTab; no charsPerToken reaches the transcript, so pruned/folded estimates use 4 characters per token on every harness
- Seams: followUps, turnActions (fork, edit, delete), search, onSideQuestion, onShell, contextBreakdown, composerRoster, aside; DocumentChat passes none of turnActions/search/contextBreakdown/followUps

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ComposerDock.tsx`](../chat/ComposerDock.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/openFile.tsx`](openFile.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../threads/useThreadSecrets.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadHeaderProps`](#interface-ThreadHeaderProps) | type | ×2 | ×3 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:51` |
| [`ThreadView`](#interface-ThreadView) | function | ×2 | ×2 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:277-481` |
| [`PendingPrompt`](#interface-PendingPrompt) | function | ×1 | ×1 | A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card. | `src/frontend/features/pi/ThreadView.tsx:217-230` |
| [`ThreadViewProps`](#interface-ThreadViewProps) | interface | ×1 | ×1 |  | `src/frontend/features/pi/ThreadView.tsx:232-268` |
| [`piModelOf`](#interface-piModelOf) | function | ×1 | ×1 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/ThreadView.tsx:72-76` |
| [`threadModelControls`](#interface-threadModelControls) | function | ×1 | ×2 | Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches… | `src/frontend/features/pi/ThreadView.tsx:88-122` |
| [`ThreadFollowUps`](#interface-ThreadFollowUps) | interface | ×0 | ×0 | Follow-ups the view holds while the thread runs, listed above the composer and sent when the turn ends. | `src/frontend/features/pi/ThreadView.tsx:54-60` |
| [`fixedHarness`](#interface-fixedHarness) | function | ×0 | ×0 | A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness. | `src/frontend/features/pi/ThreadView.tsx:79-81` |

<a id="interface-ThreadHeaderProps"></a>

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:51` · type · ×2 files · ×3 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

<a id="interface-ThreadView"></a>

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:277-481` · function · ×2 files · ×2 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, pendingPrompt = null, onPromptShown, onShell, onSideQuestion, followUps, turnActions, search,
  contextBreakdown, composerRoster, aside,
}: ThreadViewProps)
```

One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.

- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
- A refused or failed send keeps the draft and shows why with the composer's notices

<a id="interface-PendingPrompt"></a>

**`PendingPrompt`** · `src/frontend/features/pi/ThreadView.tsx:217-230` · function · ×1 files · ×1 uses

```tsx
export function PendingPrompt({ text, fileLinks, paddingBottom }: { text: string; fileLinks: FileLinks; paddingBottom?: number })
```

A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card.

<a id="interface-ThreadViewProps"></a>

**`ThreadViewProps`** · `src/frontend/features/pi/ThreadView.tsx:232-268` · interface · ×1 files · ×1 uses

```tsx
export interface ThreadViewProps
```

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/pi/ThreadView.tsx:72-76` · function · ×1 files · ×1 uses

```tsx
export function piModelOf(harness: Harness, model: Model): PiModel
```

A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash.

<a id="interface-threadModelControls"></a>

**`threadModelControls`** · `src/frontend/features/pi/ThreadView.tsx:88-122` · function · ×1 files · ×2 uses

```tsx
export function threadModelControls(
  harnesses: Harness[], current: ModelRef | null, onChange: (model: ModelRef) => void,
): { controls: PiModelControls; harnessChoice?: HarnessChoice }
```

Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches `onChange`.

A model pick keeps the thinking level where the new model offers it; a harness pick starts on that harness's first model.

<a id="interface-ThreadFollowUps"></a>

**`ThreadFollowUps`** · `src/frontend/features/pi/ThreadView.tsx:54-60` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadFollowUps
```

Follow-ups the view holds while the thread runs, listed above the composer and sent when the turn ends.

<a id="interface-fixedHarness"></a>

**`fixedHarness`** · `src/frontend/features/pi/ThreadView.tsx:79-81` · function · ×0 files · ×0 uses

```tsx
export function fixedHarness(choice: HarnessChoice): HarnessChoice
```

A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness.
