# `src/frontend/features/pi/ThreadView.tsx`

One agent thread's view (docked in a side panel or filling a Pi tab): header, transcript and composer on any harness.

Used by the workbench drawer (docked) and the Pi tab (layout "tab", composer lifted while empty). Reads the thread through the thread hooks of features/threads over the data layer and draws it with the Pi tab's components; later features plug into optional seam props.

Consumes:
- useThreadSelector, useThreadActions (features/threads/useThread), useHarnesses (features/threads/threadLists), useThreadSecrets
- modelRefFor, selectableHarnesses from @/lib/domain/threads (the catalog's model rules shared with the phone)
- withLead, sendModeOf from @/lib/workbenchLead (the file lead rules shared with the phone's document chat)
- fetchThreadCommands, LiveThreadState and the thread types from @/lib/client (the data layer)
- ThreadTranscript, PiComposer, PiTopBar types, SecretRequestCard, isBtwCommand
- useComposerDraft, piDraftKey (the composer's stored draft, to refill it after a failed edit)
- useLiveOpenFileRequests (openFile.tsx) with the tab's useOpenFile: a Pi /files pick arriving live opens in the file panel

Provides:
- ThreadView, ThreadViewProps, ThreadHeaderProps (PiTopBarHeader + summary), ThreadFollowUps
- threadModelControls, piModelOf, PendingPrompt

Invariants:
- The view's chrome reads only selected fields; only LiveThreadTranscript reads the transcript, so a streamed delta re-renders neither header nor composer (PiStreamingRenders test)
- Selectors must return stable values (fields or primitives), never new objects
- threadModelControls finds a picked model by provider and id, so a control kept from an earlier render still applies
- Send mode: prompt while idle, else steer, or followUp with Alt+Enter (held by `followUps` when given)
- `lead` leads the next non-command prompt once; a lead already sent never leads a second prompt before the owner clears it, then onLeadSent
- A listed /command runs through actions.command; /compact with Alt+Enter while running waits for the turn to end
- Without `onShell`, `!` commands are refused with a notice
- turnActions.onFork/onEdit may return a promise: a rejection shows in the error notice; handlers returning nothing are unaffected
- A rejected onEdit also puts its text into the composer draft, only when the draft is empty; a rejected onFork only shows the notice
- Connection is the data layer's state: the header tone is idle unless it is `open`; the closed notice shows only while `offline`

Facts:
- Seams: followUps, turnActions (wrapped to report rejections, then passed to ThreadTranscript), search, onSideQuestion, onShell, contextBreakdown, composerRoster, aside
- The transcript's charsPerToken (token counts of pruned and folded context) is contextBreakdown.totalChars / usedTokens, absent until Pi has measured
- The transcript is rendered `interactive`: Alt+V switches the tab's factory events here, unlike a read-only session file (TaskSession)
- firstSubmit is submitted once after the thread is loaded; pendingPrompt shows until the transcript holds a user item, then onPromptShown

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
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
| [`ThreadHeaderProps`](#interface-ThreadHeaderProps) | type | ×2 | ×3 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:47` |
| [`ThreadView`](#interface-ThreadView) | function | ×2 | ×2 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:255-446` |
| [`PendingPrompt`](#interface-PendingPrompt) | function | ×1 | ×1 | A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card. | `src/frontend/features/pi/ThreadView.tsx:195-208` |
| [`ThreadViewProps`](#interface-ThreadViewProps) | interface | ×1 | ×1 |  | `src/frontend/features/pi/ThreadView.tsx:210-246` |
| [`piModelOf`](#interface-piModelOf) | function | ×1 | ×1 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/ThreadView.tsx:71-75` |
| [`threadModelControls`](#interface-threadModelControls) | function | ×1 | ×2 | Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches… | `src/frontend/features/pi/ThreadView.tsx:87-121` |
| [`ThreadFollowUps`](#interface-ThreadFollowUps) | interface | ×0 | ×0 | Follow-ups the view holds while the thread runs, listed above the composer and sent when the turn ends. | `src/frontend/features/pi/ThreadView.tsx:50-56` |
| [`fixedHarness`](#interface-fixedHarness) | function | ×0 | ×0 | A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness. | `src/frontend/features/pi/ThreadView.tsx:78-80` |

<a id="interface-ThreadHeaderProps"></a>

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:47` · type · ×2 files · ×3 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

<a id="interface-ThreadView"></a>

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:255-446` · function · ×2 files · ×2 uses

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

**`PendingPrompt`** · `src/frontend/features/pi/ThreadView.tsx:195-208` · function · ×1 files · ×1 uses

```tsx
export function PendingPrompt({ text, fileLinks, paddingBottom }: { text: string; fileLinks: FileLinks; paddingBottom?: number })
```

A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card.

<a id="interface-ThreadViewProps"></a>

**`ThreadViewProps`** · `src/frontend/features/pi/ThreadView.tsx:210-246` · interface · ×1 files · ×1 uses

```tsx
export interface ThreadViewProps
```

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/pi/ThreadView.tsx:71-75` · function · ×1 files · ×1 uses

```tsx
export function piModelOf(harness: Harness, model: Model): PiModel
```

A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash.

<a id="interface-threadModelControls"></a>

**`threadModelControls`** · `src/frontend/features/pi/ThreadView.tsx:87-121` · function · ×1 files · ×2 uses

```tsx
export function threadModelControls(
  harnesses: Harness[], current: ModelRef | null, onChange: (model: ModelRef) => void,
): { controls: PiModelControls; harnessChoice?: HarnessChoice }
```

Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches `onChange`.

A model pick keeps the thinking level where the new model offers it; a harness pick starts on that harness's first model.

<a id="interface-ThreadFollowUps"></a>

**`ThreadFollowUps`** · `src/frontend/features/pi/ThreadView.tsx:50-56` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadFollowUps
```

Follow-ups the view holds while the thread runs, listed above the composer and sent when the turn ends.

<a id="interface-fixedHarness"></a>

**`fixedHarness`** · `src/frontend/features/pi/ThreadView.tsx:78-80` · function · ×0 files · ×0 uses

```tsx
export function fixedHarness(choice: HarnessChoice): HarnessChoice
```

A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness.
