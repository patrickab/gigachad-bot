// A Pi tab: one agent thread (`ThreadView` in tab layout, data through features/threads), or the new-thread launcher over the engine's
// harness catalog, or a placeholder for a tab still naming a pre-thread Pi session (`LegacySessionTab`).
// - The tab's controls render into the tab bar's slots (`PiTopBar`): harness, thinking, model, context use; cost and cached share sit
//   in the composer's row (`ThreadComposerUsage`), with the factory agents' cost in brackets
// - `ThreadTab` plugs the thread parts (contract thread-tab-parts) into `ThreadView`: shell, turn actions, /btw,
//   factory agents and cost, browser and preview panels (each with its tab in the file panel), workspace controls, context
//   breakdown, search focus. Re-render trap: a streamed delta must re-render
//   neither the top bar nor the composer, so hooks that read the transcript's items sit in `ThreadTabView` over a memoized
//   `ThreadView`, or in their own component (cost readout); `ThreadTab` itself reads no items
// - Publishes its thread as the front one (`frontThread.ts`) for the sidebar's overviews: Fix in the findings appends its message to the thread's composer; an insertion of the tab's owner waits meanwhile
// - A thread a turn action opens (fork, edit before the first turn) and the thread a pre-switch tab's session became replace the tab's view
// - A folder picked in an empty chat opens the launcher at once, with the chat's draft; the launcher hands it back the same way (`onFolder`)
// - The first message of a thread the launcher created is kept here across the switch to the thread and sent once it is read
// - A first message that fails is put into the composer the user is left with, text and images: the launcher's when no thread
//   was created, else the created thread's (`ThreadView`)
// - The performance record `new_session` runs from the launcher's send until `ThreadView` has the thread ready for the first message
// - The launcher holds no model default of its own: it shows the backend's default for its repo (`GET /api/threads/defaults`) and
//   creates a thread without a model unless one was picked (the chat's or most recently used model counts as picked), so the thread
//   follows later default changes (contract thread-config)
// - The most recently used model never goes over one set by the project or the picked agent: a message sent before the defaults
//   were read waits for them, and does not start a thread when they cannot be read
"use client"

import { GitBranch } from "lucide-react"
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useMarkTabActivity } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { loadMarkdownRenderer } from "@/components/content/markdown/loadRenderer"
import { CommandPicker } from "@/components/ui/CommandPicker"
import { useLoaded } from "@/hooks/useLoaded"
import { FactorySetupDialog } from "@/features/factory/panel/setup/FactorySetupDialog"
import { useSetupQuestion } from "@/features/factory/panel/setup/useSetupQuestion"
import { WorktreeNote } from "./WorktreeNote"
import { createThread, fetchThreadBranches, fetchThreadDefaults, type LiveThreadState, type Harness, type ModelRef, type ThreadSummary } from "@/lib/client"
import { piSessionFolder, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { startBranchOf, useThreadBranches } from "@/features/threads/useThreadBranches"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { choiceOnServedHarness, firstNamedModel, isModelSetByPlace, modelRefFor, PI_HARNESS, selectableHarnesses, type AgentChoice, type ThreadDefaults } from "@/lib/domain/threads"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadShell } from "@/features/threads/useThreadShell"
import type { Attachment, PiView } from "@/lib/domain/types"
import { ComposerDock, useComposerDock } from "@/features/conversation/ComposerDock"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { piDraftKey } from "./composerInput"
import { AgentPicker, ThreadAgentLabel } from "./AgentPicker"
import { COMPOSER_PICKER_PANEL_CLASS, COMPOSER_PICKER_TRIGGER_CLASS, HostPicker } from "./HostPicker"
import { PiWorkspacePicker } from "./PiWorkspacePicker"
import { LegacySessionTab } from "./LegacySessionTab"
import { PiComposer, type Notice, type PiInsertion, type PiSubmit } from "./PiComposer"
import { piModelFor, piModelOf } from "./piModels"
import { PiRepoLabel, PiTopBar, ThreadComposerUsage, type HarnessChoice, type PiCatalogProps, type PiModelControls, type PiTopBarSlots } from "./PiTopBar"
import { useThreadSearch } from "./searchFocus"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import { threadModelControls, ThreadView, type ThreadHeaderProps, type ThreadViewProps } from "./ThreadView"
import { useThreadBrowser } from "./useThreadBrowser"
import { useThreadContextBreakdown } from "./useThreadContextBreakdown"
import { useThreadWork, type ThreadWork } from "./useThreadWork"
import { PublishFrontThread } from "./frontThread"
import { findingsView } from "./findings/snapFindingsView"
import { toggleToolByKey } from "@/components/ui/snap-view/sidebarTools"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { useThreadPreview } from "./useThreadPreview"
import { ThreadWidgets } from "./ThreadWidgets"
import { useThreadSideQuestion } from "./useThreadSideQuestion"
import { useThreadTurnActions } from "./useThreadTurnActions"
import { useThreadWorkspace } from "./useThreadWorkspace"
import type { PiCommand } from "./types"
import { describeError } from "@/lib/utils"

/** Why a folder is not switched yet: the composer that uploads goes with the old one. */
export const UPLOAD_RUNNING = "A file is still uploading: pick the folder again once it is attached"

/** What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. */
export interface CarriedDraft {
  /** Images only. */
  attachments: Attachment[]
  /** The model picked in the chat, as its catalog names it; the launcher starts on the Pi model it maps to. */
  model?: string | null
  /** The chat's thinking level, applies only with `model`. */
  thinking?: string
  /** The model picked in the launcher of another folder; goes before `model`. */
  launchModel?: ModelRef | null
  /** The agent picked in the launcher of another folder. */
  agent?: AgentChoice | null
}

/** The harness an empty chat's first message starts its session on, picked in the chat's bar. */
export interface LaunchHarness {
  /** Null until the catalog lists a harness to start. */
  choice: HarnessChoice | null
  /** The picked harness's thinking and model controls; null on Pi, which starts on the chat's own model and thinking. */
  controls: PiModelControls | null
  /** The picked harness's model; null on Pi. */
  modelRef: ModelRef | null
}

/** The empty chat's harness choice: Pi by default, on the chat's own model; another harness brings its own model list. */

/**
 * The harness and model a new thread starts on, picked in the model dropdown's Manage models.
 *
 * The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
 * A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
 * (`choiceOnServedHarness`), the setting itself stays until the user picks.
 */
export function useLaunchHarness(): LaunchHarness {
  const { harnesses } = useHarnessCatalog()
  const [launchModel] = useUserSetting("launch_model")
  const setPicked = useCallback((next: ModelRef | null) => setUserSetting("launch_model", next), [])
  const selectable = selectableHarnesses(harnesses)
  if (selectable.length === 0) return { choice: null, controls: null, modelRef: null }
  const stored = launchModel && choiceOnServedHarness({ ...launchModel, thinking: launchModel.thinking ?? null }, harnesses)
  const picked = stored && selectable.some(({ id }) => id === stored.harness) ? stored : null
  const choice: HarnessChoice = {
    harness: picked?.harness ?? PI_HARNESS,
    harnesses: selectable.map(({ id, label }) => ({ id, label })),
    onHarness: (harnessId) => {
      const harness = selectable.find((candidate) => candidate.id === harnessId)
      const model = harness && harness.id !== PI_HARNESS ? firstNamedModel(harness) : undefined
      setPicked(harness && model ? modelRefFor(harness, model, null) : null)
    },
  }
  if (!picked) return { choice, controls: null, modelRef: null }
  return { choice, controls: threadModelControls(harnesses, picked, setPicked).controls, modelRef: picked }
}

/** The composer key of the launcher in `repo`. */
export function newThreadSessionKey(repo: string): string {
  return `new:${repo}`
}

const NO_STATUS_LINES = {}
const NO_COMMANDS: PiCommand[] = []
const NO_NOTICES: Notice[] = []
const NO_SLOTS: PiTopBarSlots = { thinking: null, model: null, usage: null }

/**
 * A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.
 *
 * - A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
 * - A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
 *   `onViewChange` and is sent once the thread is read
 * - `carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat), with the images to carry
 */
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, carried = null, onCarriedTaken, onFolder, onOpenThread }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  carried?: CarriedDraft | null
  onCarriedTaken?: () => void
  onFolder: (folder: string | null, draft: CarriedDraft) => void
  onOpenThread: (thread: ThreadSummary) => void
}) {
  // The first message of the thread this tab started, kept across the switch from launcher to thread
  const [started, setStarted] = useState<{ threadId: string; submit: PiSubmit } | null>(null)
  const { threadId, sessionId, repo } = view
  const clearFirstSubmit = useCallback(() => setStarted(null), [])
  // Stable across the owner's renders: turn actions and the memoized thread view depend on it
  const onViewChangeRef = useRef(onViewChange)
  useEffect(() => { onViewChangeRef.current = onViewChange }, [onViewChange])
  const openThread = useCallback((openedThreadId: string) => onViewChangeRef.current({ repo, threadId: openedThreadId }), [repo])
  const onStarted = useCallback((newThreadId: string, submit: PiSubmit) => {
    setStarted({ threadId: newThreadId, submit })
    openThread(newThreadId)
  }, [openThread])

  if (threadId) {
    return (
      <ThreadTab
        key={threadId}
        threadId={threadId}
        repo={repo}
        slots={slots}
        modelProps={modelProps}
        firstSubmit={started?.threadId === threadId ? started.submit : null}
        onFirstSubmitted={clearFirstSubmit}
        openThread={openThread}
      />
    )
  }
  if (sessionId) return <LegacySessionTab sessionId={sessionId} topBar={<PiTopBar slots={slots} header={null} modelProps={modelProps} />} onOpened={openThread} />
  return <NewThreadTab key={repo} repo={repo} slots={slots} modelProps={modelProps} carried={carried} onCarriedTaken={onCarriedTaken} onFolder={onFolder} onOpenThread={onOpenThread} onStarted={onStarted} />
}

const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null

/** A thread view's header with the factory's active agents, which the top bar's readout counts. */
function withFactoryHeader(header: ThreadHeaderProps, { activeAgents }: Pick<ThreadWork, "activeAgents">): ThreadHeaderProps {
  const activeCount = activeAgents?.length ?? 0
  const stats = activeCount > 0 ? { ...header.controls.stats, subActive: activeCount } : header.controls.stats
  return { ...header, activeAgents, controls: { ...header.controls, stats } }
}

const MemoizedThreadView = memo(ThreadView)

/** The thread view with the parts that read the transcript's items: the memoized view re-renders only when they change. */
function ThreadTabView({ threadId, ...props }: Omit<ThreadViewProps, "contextBreakdown" | "search">) {
  const contextBreakdown = useThreadContextBreakdown(threadId)
  const search = useThreadSearch(threadId)
  return <MemoizedThreadView threadId={threadId} contextBreakdown={contextBreakdown} search={search} {...props} />
}

/**
 * A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, its agent, the repo, its state and its workspace's controls
 * left in the composer's row, cost and cache share right; /btw, browser, preview and workspace diff panels beside it. `openThread` puts a thread a turn action opened in its place.
 */
export function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit = null, onFirstSubmitted, openThread, insertion, onInserted, ...fileChat }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
  openThread: (threadId: string) => void
} & Pick<ThreadViewProps, "insertion" | "onInserted" | "outgoing" | "lead" | "onLeadSent">) {
  useEffect(loadMarkdownRenderer, []) // while the transcript is on its way
  const cwd = useThreadSelector(threadId, selectCwd)
  useTabWorkingDirectory(cwd ?? undefined)
  const onShell = useThreadShell(threadId)
  const turnActions = useThreadTurnActions(threadId, openThread)
  const sideQuestion = useThreadSideQuestion(threadId)
  const factory = useThreadWork(threadId)
  const workspace = useThreadWorkspace(threadId)
  const preview = useThreadPreview(threadId)
  const browser = useThreadBrowser(threadId, preview.pageButton)
  const [fixInsertion, setFixInsertion] = useState<PiInsertion | null>(null)
  const insertFix = useCallback((text: string) => setFixInsertion({ id: Date.now(), text }), [])
  const repositories = usePiRepositories()
  usePlainKeys({ i: () => toggleToolByKey(findingsView) })
  return (
    <ThreadWidgets threadId={threadId}>
      <ThreadTabView
        threadId={threadId}
        cwd={cwd ?? repo}
        files={{ repo }}
        layout="tab"
        renderHeader={(header) => <PiTopBar slots={slots} header={withFactoryHeader(header, factory)} modelProps={modelProps} />}
        composerLeading={(header) => <span className="flex min-w-0 items-center"><ThreadAgentLabel threadId={threadId} /><PiRepoLabel repo={piSessionFolder({ cwd: repo }, repositories)} tone={header.tone} />{workspace.controls}<WorktreeNote threadId={threadId} cwd={cwd} />{preview.button}</span>}
        composerTrailing={() => <ThreadComposerUsage threadId={threadId} subCost={factory.cost} />}
        firstSubmit={firstSubmit}
        onFirstSubmitted={onFirstSubmitted}
        onShell={onShell}
        onSideQuestion={sideQuestion.onSideQuestion}
        turnActions={turnActions}
        insertion={fixInsertion ?? insertion}
        onInserted={fixInsertion ? () => setFixInsertion(null) : onInserted}
        {...fileChat}
        aside={<>{sideQuestion.panel}{browser}{preview.panel}{workspace.panel}<PublishFrontThread threadId={threadId} repo={repo} insert={insertFix} /></>}
      />
    </ThreadWidgets>
  )
}


/** The model of a chat where Pi offers it, at the chat's thinking; null leaves it to the backend's default. */
function chatModelRef(harnesses: Harness[], chat: Pick<CarriedDraft, "model" | "thinking">): ModelRef | null {
  const pi = selectableHarnesses(harnesses).find((candidate) => candidate.id === PI_HARNESS)
  if (!pi || !chat.model) return null
  const controlModels = pi.models.map((model) => piModelOf(pi, model))
  const picked = piModelFor(controlModels, chat.model)
  if (!picked) return null
  return modelRefFor(pi, pi.models[controlModels.indexOf(picked)], chat.thinking || null)
}

/** The branch a new thread's workspace starts from and merges back into. */
function BranchSelector({ branches, selected, onSelect }: { branches: string[]; selected: string | null; onSelect: (branch: string) => void }) {
  return (
    <CommandPicker
      triggerLabel={`Branch: ${selected ?? "none"}`}
      triggerContent={<><GitBranch aria-hidden className="h-3.5 w-3.5 shrink-0" /><span className="max-w-40 truncate text-[13px]">{selected ?? "Branch"}</span></>}
      triggerClassName={COMPOSER_PICKER_TRIGGER_CLASS}
      placement="below"
      label="Start from branch"
      groups={[{ key: "branches", items: branches }]}
      itemKey={(branch) => branch}
      initialKey={selected ?? undefined}
      renderItem={(branch) => <span className="flex-1 truncate">{branch}</span>}
      searchPlaceholder="Search branches"
      searchText={(branch) => branch}
      onPick={(branch) => { onSelect(branch); return true }}
      panelClassName={COMPOSER_PICKER_PANEL_CLASS}
    />
  )
}

/**
 * A Pi tab without a thread: the chat's empty state (greeting over the lifted composer) and the harness, model and thinking level to
 * start on, from the engine's harness catalog, and where its thread gets a workspace of its own the branch it starts from. Its draft is kept per repo, a failed start shows with the composer's notices.
 *
 * The composer's row picks the agent, the folder, the branch and the host; another host opens its own gigachad (`HostPicker`).
 *
 * The selector shows the pick, else the harness kept in `launch_model`, else the model brought from the chat, else the backend's default for `repo` and the agent when the project or the agent sets the model,
 * else the most recently used model, else the backend's default; only a pick or the chat's model is sent.
 */
function NewThreadTab({ repo, slots, modelProps, carried: offered, onCarriedTaken, onFolder, onOpenThread, onStarted }: {
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  carried: CarriedDraft | null
  onCarriedTaken?: () => void
  onFolder: (folder: string | null, draft: CarriedDraft) => void
  onOpenThread: (thread: ThreadSummary) => void
  onStarted: (threadId: string, submit: PiSubmit) => void
}) {
  const { harnesses } = useHarnessCatalog()
  const launchHarness = useLaunchHarness()
  const inputRef = useRef<ChatInputHandle>(null)
  // Taken once: the owner drops it, so a launcher opened in this tab later does not get it again
  const [carried] = useState(offered)
  useEffect(() => { if (offered) onCarriedTaken?.() }, [offered, onCarriedTaken])
  const [agent, setAgent] = useState<AgentChoice | null>(carried?.agent ?? null)
  const agentId = agent?.id
  const loadDefaults = useCallback((cwd: string) => fetchThreadDefaults(cwd, agentId), [agentId])
  const { value: threadDefaults } = useLoaded(repo, loadDefaults)
  const { branches, readAgain: readBranchesAgain } = useThreadBranches(repo)
  const [pickedBranch, setPickedBranch] = useState<string | null>(null)
  const folder = piSessionFolder({ cwd: repo }, usePiRepositories())
  const [picked, setPicked] = useState<ModelRef | null>(carried?.launchModel ?? null)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [insertion, setInsertion] = useState<PiInsertion | null>(() => carried && { id: Date.now(), text: "", attachments: carried.attachments })
  const insertText = useCallback((text: string) => setInsertion({ id: Date.now(), text }), [])
  // Without a pick a new thread starts on the user's most recently used model, where Pi offers it, unless the project or the agent sets one
  const [lastModel] = useUserSetting("last_model")
  const markActivity = useMarkTabActivity()
  const pickedModel = picked ?? launchHarness.modelRef ?? (carried?.model ? chatModelRef(harnesses, carried) : null)
  const lastUsedModel = carried?.model ? null : chatModelRef(harnesses, { model: lastModel })
  /** The model to send, given the defaults: none where they set one of their own. */
  const ownModelFor = (defaults: ThreadDefaults) => pickedModel ?? (isModelSetByPlace(defaults) ? null : lastUsedModel)
  // Until the defaults are read the last used model shows, but not for an agent, which may set its own
  const modelBeforeDefaults = pickedModel ?? (agent ? null : lastUsedModel)
  const defaultModel = threadDefaults ? { harness: threadDefaults.harness, model: threadDefaults.model, thinking: threadDefaults.thinking } : null
  const shownModel = (threadDefaults ? ownModelFor(threadDefaults) : modelBeforeDefaults) ?? defaultModel
  const { controls, harnessChoice } = threadModelControls(harnesses, shownModel, setPicked)
  const dock = useComposerDock(true)
  const { mountColumn } = dock

  const switchFolder = (next: string | null) => {
    if (inputRef.current?.isUploading()) return setError(UPLOAD_RUNNING)
    onFolder(next, { ...carried, attachments: inputRef.current?.attachments() ?? [], launchModel: picked, agent })
  }

  const setup = useSetupQuestion(repo)
  const start = async (submit: PiSubmit): Promise<boolean> => {
    // Before the first wait: a second message sent meanwhile would start a second thread
    setStarting(true)
    // Asked before anything is timed or marked: the answer may take the user minutes
    const known = branches === undefined ? await fetchThreadBranches(repo).catch(() => null) : branches
    // A picked branch has a setup of its own
    const answer = known?.no_worktree === "unconfigured" && pickedBranch === null ? await setup.ask() : "later"
    if (answer === "cancelled") {
      setStarting(false)
      cancelInteraction("send")
      return false
    }
    startInteraction("new_session")
    // Only the last used model depends on what the defaults set
    const needsDefaults = !threadDefaults && !pickedModel && lastUsedModel !== null
    markActivity()
    setError(null)
    try {
      // Sent before the defaults were read: wait for them, so the thread starts as the composer would show it
      const [offered, defaults] = await Promise.all([
        answer === "saved" ? fetchThreadBranches(repo) : known,
        needsDefaults ? loadDefaults(repo) : threadDefaults,
      ])
      const model = defaults ? ownModelFor(defaults) : pickedModel
      const branch = startBranchOf(offered, pickedBranch)
      const thread = await createThread({ cwd: repo, ...(agent && { agent: agent.id }), ...(model && { model }), ...(branch && { branch }) })
      onStarted(thread.threadId, submit)
      return true
    } catch (reason) {
      cancelInteraction("new_session")
      cancelInteraction("send")
      setError(describeError(reason))
      readBranchesAgain()
      return false
    } finally {
      setStarting(false)
    }
  }

  return (
    <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      <PublishFrontThread threadId={null} repo={repo} insert={insertText} />
      <PiTopBar slots={slots} header={null} controls={controls} harnessChoice={harnessChoice} modelProps={modelProps} />
      <FactorySetupDialog {...setup.dialog} />
      <ComposerDock dock={dock} animate={false}>
        <PiComposer
          inputRef={inputRef}
          sessionKey={newThreadSessionKey(repo)}
          files={{ repo }}
          running={false}
          disabled={starting}
          commands={NO_COMMANDS}
          dialog={undefined}
          notices={error ? [{ id: "start", text: error, tone: "error" }] : NO_NOTICES}
          statusLines={NO_STATUS_LINES}
          editorText={null}
          insertion={insertion}
          onInserted={() => setInsertion(null)}
          leading={<span className="flex min-w-0 items-center">
            <AgentPicker agent={agent} onChange={setAgent} />
            <PiWorkspacePicker folder={folder} onChange={switchFolder} onOpenThread={onOpenThread} />
            {branches && branches.branches.length > 0 && <BranchSelector branches={branches.branches} selected={startBranchOf(branches, pickedBranch)} onSelect={setPickedBranch} />}
            <HostPicker repo={folder} draftKey={piDraftKey(newThreadSessionKey(repo))} />
          </span>}
          onSubmit={start}
          onAbort={async () => []}
          onAnswerDialog={() => {}}
        />
      </ComposerDock>
    </section>
  )
}
