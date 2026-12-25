# `src/frontend/features/pi/ThreadView.tsx`

The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel.

Connects a live thread to the Pi tab's components, so every harness (the agent program that runs a thread) is used through the same interface. What the user submits is sorted here into messages, commands, shell runs, side questions and held follow-ups. Owners such as the Pi tab or a workbench chat add their extras (roster, search, side panels) through optional props.

Consumes:
- The thread's live state and actions from the threads feature; the command list is the one thing it fetches directly
- The harness list, for the model, thinking and harness controls
- The composer draft store, to give text back after a failed edit

Provides:
- A docked layout for side panels and a tab layout that lifts the composer under the greeting while the thread is empty
- Model controls built from any harness's models, handed to the caller's header
- A launched prompt shown as a turn card until the thread itself holds it or its send failed
- A first message that failed stands in this thread's composer, text and images
- The thread's live notices above the composer, whose action runs a harness command or opens a link

Invariants:
- The view renders from single fields of the live state, and of the items only from whether there are any and whether one is a prompt; besides, an effect watches the items for files Pi asks to open. Only the transcript child renders them, so a streamed delta re-renders neither header nor composer
- While the thread runs in a tab that is not shown, the transcript child keeps the transcript it had; the run's end and showing the tab bring the current one
- A lead text goes out with one prompt only, even if its owner has not cleared it yet; commands never carry it
- The first message is submitted once per mounted view, only after the thread is loaded, and reported to the owner before it settles, so a view mounted again does not send it twice
- With images attached, a text opening with / is decided on the command list as read, never on the empty one shown while it loads

State:
- The notice, the pending compact, the message returned to the composer and the lead already sent are kept in the component; the draft lives in the shared draft store under the thread's id

Facts:
- A command call carries no images: with images a prompt or skill command goes out as an ordinary message, an extension command is refused
- /compact sent with Alt+Enter during a turn waits for the turn's end, because compacting at once would abort it
- The engine queues steers and follow-ups itself; the view holds a message when the engine refuses it as outdated or while an earlier held one waits after a failed send, and only when the owner supports follow-ups
- Interrupting puts messages the agent had not read back into the composer, with their images unless taking one off the queue failed, which leaves its text; follow-ups held in the browser come back whole, on Stop and on Take back
- Everything one Stop or Take back returns goes in as a single insertion, because the composer holds one at a time and a second would replace the first; it precedes an insertion from the owner
- A failed edit gives its text back only when the draft is empty
- A started thread shows its harness but offers no other: the engine refuses to move a thread between harnesses
- Without a shell handler, ! commands are refused with a notice and the draft stays
- Secret requests show as cards above the composer, not as its dialog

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
- [`src/frontend/features/threads/PendingMessages.tsx`](../threads/PendingMessages.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../threads/skillText.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../threads/useThreadSecrets.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadHeaderProps`](#interface-ThreadHeaderProps) | type | ×2 | ×3 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:57` |
| [`ThreadView`](#interface-ThreadView) | function | ×2 | ×2 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:280-523` |
| [`PendingPrompt`](#interface-PendingPrompt) | function | ×1 | ×1 | A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card. | `src/frontend/features/pi/ThreadView.tsx:220-233` |
| [`ThreadViewProps`](#interface-ThreadViewProps) | interface | ×1 | ×1 |  | `src/frontend/features/pi/ThreadView.tsx:235-271` |
| [`piModelOf`](#interface-piModelOf) | function | ×1 | ×1 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/ThreadView.tsx:78-82` |
| [`threadModelControls`](#interface-threadModelControls) | function | ×1 | ×2 | Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches… | `src/frontend/features/pi/ThreadView.tsx:94-128` |
| [`ThreadFollowUps`](#interface-ThreadFollowUps) | interface | ×0 | ×0 | Messages the engine could not take yet, held by the view, listed above the composer and sent once it can. | `src/frontend/features/pi/ThreadView.tsx:60-70` |
| [`fixedHarness`](#interface-fixedHarness) | function | ×0 | ×0 | A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness. | `src/frontend/features/pi/ThreadView.tsx:85-87` |

<a id="interface-ThreadHeaderProps"></a>

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:57` · type · ×2 files · ×3 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

<a id="interface-ThreadView"></a>

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:280-523` · function · ×2 files · ×2 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, pendingPrompt = null, onPromptSettled, onShell, onSideQuestion, followUps, turnActions, search,
  contextBreakdown, composerRoster, aside,
}: ThreadViewProps)
```

One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.

- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
- A refused or failed send keeps the draft and shows why with the composer's notices

<a id="interface-PendingPrompt"></a>

**`PendingPrompt`** · `src/frontend/features/pi/ThreadView.tsx:220-233` · function · ×1 files · ×1 uses

```tsx
export function PendingPrompt({ text, fileLinks, paddingBottom }: { text: string; fileLinks: FileLinks; paddingBottom?: number })
```

A prompt sent before its thread holds it (a chat's launch), shown as the transcript's own first turn card.

<a id="interface-ThreadViewProps"></a>

**`ThreadViewProps`** · `src/frontend/features/pi/ThreadView.tsx:235-271` · interface · ×1 files · ×1 uses

```tsx
export interface ThreadViewProps
```

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/pi/ThreadView.tsx:78-82` · function · ×1 files · ×1 uses

```tsx
export function piModelOf(harness: Harness, model: Model): PiModel
```

A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash.

<a id="interface-threadModelControls"></a>

**`threadModelControls`** · `src/frontend/features/pi/ThreadView.tsx:94-128` · function · ×1 files · ×2 uses

```tsx
export function threadModelControls(
  harnesses: Harness[], current: ModelRef | null, onChange: (model: ModelRef) => void,
): { controls: PiModelControls; harnessChoice?: HarnessChoice }
```

Model, thinking and harness controls over `harnesses`, showing `current` (none: nothing picked yet); a pick reaches `onChange`.

A model pick keeps the thinking level where the new model offers it; a harness pick starts on that harness's first model.

<a id="interface-ThreadFollowUps"></a>

**`ThreadFollowUps`** · `src/frontend/features/pi/ThreadView.tsx:60-70` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadFollowUps
```

Messages the engine could not take yet, held by the view, listed above the composer and sent once it can.

<a id="interface-fixedHarness"></a>

**`fixedHarness`** · `src/frontend/features/pi/ThreadView.tsx:85-87` · function · ×0 files · ×0 uses

```tsx
export function fixedHarness(choice: HarnessChoice): HarnessChoice
```

A started thread's harness, shown but not offered for a switch: the engine refuses to move a thread to another harness.
