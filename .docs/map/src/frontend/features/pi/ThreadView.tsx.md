# `src/frontend/features/pi/ThreadView.tsx`

The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel.

Connects a live thread to the Pi tab's components, so every harness (the agent program that runs a thread) is used through the same interface. What the user submits is sorted here into messages, commands, shell runs and side questions. Owners such as the Pi tab or a workbench chat add their extras through optional props.

Consumes:
- The thread's live state and actions, and its slash commands, read only when asked for
- The thread's held follow-ups, through which messages are sent, and its deferred compaction
- The harness list, for the model, thinking and harness controls
- The composer draft store

Provides:
- A docked layout for side panels and a tab layout that lifts the composer while the thread is empty
- Model controls built from any harness's models, handed to the caller's header
- The session overview over the conversation, which stays mounted beneath
- A first message that failed stands in this thread's composer
- The thread's live notices above the composer
- The marks that end the performance records of opening a session, creating one and sending a message, while the view's tab is in front

Invariants:
- Of the parts that draw, only the transcript child follows a streamed delta; the recording child reads the items too but draws nothing
- While the thread runs in a tab that is not shown, the transcript child keeps the transcript it had
- A switch of tabs must not render the view: what follows the tab in front sits in a small component of its own or reads it in a handler
- A lead text goes out with one prompt only; commands never carry it
- The first message is submitted once per mounted view, after the thread is loaded
- Showing a thread requests no command list, as reading it starts the thread's harness process: it is requested at the first typed edit or such a send
- A sent text opening with / or calling a `$` skill waits for the command list

State:
- The notice, returned message, sent lead, command list request and the wait for a sent message, in the component; the draft in the shared draft store

Facts:
- A message sent into a running turn is no `send` record: it is neither started nor watched, and its failure leaves an earlier message's wait running
- The record `new_session` ends right before the first message is submitted, so that message's request carries the trace of `send`
- The wait for an answer is given up when the send fails or is held back, turns out to be an extension command or a side question, or its message is taken back
- Until the thread is loaded the transcript is empty and the composer disabled
- A shown transcript asks for its older items in the background
- A turn waiting for an answer counts as running
- Escape on a text input dialog cancels it through an escape layer registered here
- A command call cannot carry images, so with images a prompt or skill command goes as a message and an extension command is refused
- /compact sent with Alt+Enter during a turn waits for the turn's end
- Interrupting puts unread messages back into the composer as one insertion
- A failed edit gives its text back only when the draft is empty
- A started thread shows its harness but offers no other
- Without a shell handler, ! commands are refused
- Secret requests show as cards above the composer

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../conversation/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../conversation/answerPassage.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/conversation/useConversationRecording.ts`](../conversation/useConversationRecording.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](ThreadAsk.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](openFile.tsx.md)
- [`src/frontend/features/pi/piModels.ts`](piModels.ts.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/session-page/shownOverviews.ts`](session-page/shownOverviews.ts.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](../threads/PendingMessages.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../threads/skillText.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadCommands.ts`](../threads/useThreadCommands.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../threads/useThreadSecrets.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadHeaderProps`](#interface-ThreadHeaderProps) | type | ×2 | ×1 | `summary` is null until the thread is first read. | `src/frontend/features/pi/ThreadView.tsx:57` |
| [`ThreadView`](#interface-ThreadView) | function | ×2 | ×2 | One agent thread with its header, transcript, composer and open secret requests. A refused or failed send keeps the… | `src/frontend/features/pi/ThreadView.tsx:286-589` |
| [`ThreadViewProps`](#interface-ThreadViewProps) | interface | ×1 | ×2 |  | `src/frontend/features/pi/ThreadView.tsx:248-280` |
| [`threadModelControls`](#interface-threadModelControls) | function | ×1 | ×2 | Model, thinking and harness controls that show `current`; null: nothing picked yet. | `src/frontend/features/pi/ThreadView.tsx:72-106` |
| [`fixedHarness`](#interface-fixedHarness) | function | ×0 | ×0 | `choice` offering no other harness: the engine refuses to move a started thread to another one. | `src/frontend/features/pi/ThreadView.tsx:63-65` |

<a id="interface-ThreadHeaderProps"></a>

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:57` · type · ×2 files · ×1 uses

```tsx
export type ThreadHeaderProps
```

`summary` is null until the thread is first read.

<a id="interface-ThreadView"></a>

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:286-589` · function · ×2 files · ×2 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, brainstormRef, composerTrailing, insertion, onInserted, lead: ownLead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, outgoing = null, onShell, onSideQuestion, turnActions, search,
  contextBreakdown, aside,
}: ThreadViewProps)
```

One agent thread with its header, transcript, composer and open secret requests. A refused or failed send keeps the draft
and shows why above the composer.

<a id="interface-ThreadViewProps"></a>

**`ThreadViewProps`** · `src/frontend/features/pi/ThreadView.tsx:248-280` · interface · ×1 files · ×2 uses

```tsx
export interface ThreadViewProps
```

<a id="interface-threadModelControls"></a>

**`threadModelControls`** · `src/frontend/features/pi/ThreadView.tsx:72-106` · function · ×1 files · ×2 uses

```tsx
export function threadModelControls(
  harnesses: Harness[], current: ModelRef | null, onChange: (model: ModelRef) => void,
): { controls: PiModelControls; harnessChoice?: HarnessChoice }
```

Model, thinking and harness controls that show `current`; null: nothing picked yet.

A model pick keeps the thinking level where the new model offers it; a harness pick starts on that harness's first model.

<a id="interface-fixedHarness"></a>

**`fixedHarness`** · `src/frontend/features/pi/ThreadView.tsx:63-65` · function · ×0 files · ×0 uses

```tsx
export function fixedHarness(choice: HarnessChoice): HarnessChoice
```

`choice` offering no other harness: the engine refuses to move a started thread to another one.
