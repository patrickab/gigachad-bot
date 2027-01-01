// A Pi tab in one of three states: an agent thread, the new-thread launcher, or a tab naming only a Pi session (saved before agent threads).
// A streamed delta must re-render neither the top bar nor the composer: hooks that read the transcript's items sit in
// `ThreadTabView` or in their own component, `ThreadTab` reads none.
"use client"

import { GitBranch } from "lucide-react"
import { memo, useCallback, useEffect, useRef, useState } from "react"
import { useMarkTabActivity } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { ReadsAfterFirstPaint } from "@/contexts/FirstPaintContext"
import { loadMarkdownRenderer } from "@/components/content/markdown/loadRenderer"
import { CommandPicker } from "@/components/ui/CommandPicker"
import { IconButton } from "@/components/ui/IconButton"
import { useLoaded } from "@/hooks/useLoaded"
import { FactorySetupDialog } from "@/features/factory/panel/setup/FactorySetupDialog"
import { useSetupQuestion } from "@/features/factory/panel/setup/useSetupQuestion"
import { WorktreeNote } from "./WorktreeNote"
import { createThread, fetchThreadBranches, fetchThreadDefaults, type LiveThreadState, type Harness, type ModelRef, type ThreadSummary } from "@/lib/client"
import { piSessionFolder, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { startBranchOf, useThreadBranches } from "@/features/threads/useThreadBranches"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { AnnouncedThread, newThreadOf } from "@/features/threads/threadStart"
import { choiceOnServedHarness, firstNamedModel, isModelSetByPlace, modelRefFor, PI_HARNESS, selectableHarnesses, type AgentChoice, type ThreadBranches, type ThreadDefaults } from "@/lib/domain/threads"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadShell } from "@/features/threads/useThreadShell"
import type { Attachment, PiView } from "@/lib/domain/types"
import { ComposerDock, useComposerDock } from "@/features/conversation/ComposerDock"
import type { ChatInputHandle, SendOutcome } from "@/features/conversation/composer/ChatInput"
import { useHasDraftText } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey, newThreadSessionKey } from "./composerInput"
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
import { threadModelControls, ThreadView, type ThreadViewProps } from "./ThreadView"
import { useThreadBrowser } from "./useThreadBrowser"
import { useThreadContextBreakdown } from "./useThreadContextBreakdown"
import { useThreadWork } from "./useThreadWork"
import { PublishFrontThread } from "./frontThread"
import { pickedElementChip, type PickedElement } from "./previewPick"
import { factoryView } from "./factory/snapFactoryView"
import { findingsView } from "./findings/snapFindingsView"
import { toggleMode } from "@/components/ui/snap-view/sidebarTools"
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
  /** The model picked in the chat, as its catalog names it. */
  model?: string | null
  /** The chat's thinking level, applies only with `model`. */
  thinking?: string
  /** The model picked in the launcher of another folder; goes before `model`. */
  launchModel?: ModelRef | null
  agent?: AgentChoice | null
}

/** The harness an empty chat's first message starts its session on, picked in the chat's bar. */
export interface LaunchHarness {
  /** Null until the catalog lists a harness to start. */
  choice: HarnessChoice | null
  /** The picked harness's thinking and model controls; null on Pi, which starts on the chat's own model and thinking. */
  controls: PiModelControls | null
  /** Null on Pi. */
  modelRef: ModelRef | null
}

/**
 * The harness and model a new thread starts on, from the user's `launch_model` setting.
 * Pi without one, or when its harness is no longer offered.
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

const NO_STATUS_LINES = {}
const NO_COMMANDS: PiCommand[] = []
const NO_NOTICES: Notice[] = []
const NO_SLOTS: PiTopBarSlots = { thinking: null, model: null, usage: null }

/**
 * The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.
 * `carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat).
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
      <ReadsAfterFirstPaint key={threadId}>
        <ThreadTab
          threadId={threadId}
          repo={repo}
          slots={slots}
          modelProps={modelProps}
          firstSubmit={started?.threadId === threadId ? started.submit : null}
          onFirstSubmitted={clearFirstSubmit}
        />
      </ReadsAfterFirstPaint>
    )
  }
  if (sessionId) return <LegacySessionTab sessionId={sessionId} topBar={<PiTopBar slots={slots} header={null} modelProps={modelProps} />} onOpened={openThread} />
  return <NewThreadTab key={repo} repo={repo} slots={slots} modelProps={modelProps} carried={carried} onCarriedTaken={onCarriedTaken} onFolder={onFolder} onOpenThread={onOpenThread} onStarted={onStarted} />
}

const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null

const MemoizedThreadView = memo(ThreadView)

function ThreadTabView({ threadId, ...props }: Omit<ThreadViewProps, "contextBreakdown" | "search">) {
  const contextBreakdown = useThreadContextBreakdown(threadId)
  const search = useThreadSearch(threadId)
  return <MemoizedThreadView threadId={threadId} contextBreakdown={contextBreakdown} search={search} {...props} />
}

/** Opens and closes the session's own plans, also over a project's factory view. */
function FactoryButton() {
  return <IconButton icon={factoryView.icon} label="Factory" onClick={() => toggleMode(factoryView, { isOfRepo: true })} />
}

/** A thread with the Pi tab's top bar, composer row and side panels. */
export function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit = null, onFirstSubmitted, insertion, onInserted, ...fileChat }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
} & Pick<ThreadViewProps, "insertion" | "onInserted" | "outgoing" | "lead" | "onLeadSent">) {
  useEffect(loadMarkdownRenderer, []) // while the transcript is on its way
  const cwd = useThreadSelector(threadId, selectCwd)
  useTabWorkingDirectory(cwd ?? undefined)
  const onShell = useThreadShell(threadId)
  const turnActions = useThreadTurnActions(threadId)
  const sideQuestion = useThreadSideQuestion(threadId)
  const factory = useThreadWork(threadId)
  const workspace = useThreadWorkspace(threadId)
  // A Fix from the findings or an element of the preview takes the composer first, the owner's `insertion` waits meanwhile
  const [panelInsertion, setPanelInsertion] = useState<PiInsertion | null>(null)
  const insertFix = useCallback((text: string) => setPanelInsertion({ id: Date.now(), text }), [])
  const insertPicked = useCallback((element: PickedElement) => setPanelInsertion({ id: Date.now(), ...pickedElementChip(element) }), [])
  const preview = useThreadPreview(threadId, insertPicked)
  const browser = useThreadBrowser(threadId, preview.pageButton)
  const repositories = usePiRepositories()
  usePlainKeys({ i: () => toggleMode(findingsView) })
  return (
    <ThreadWidgets threadId={threadId}>
      <ThreadTabView
        threadId={threadId}
        cwd={cwd ?? repo}
        files={{ repo }}
        layout="tab"
        renderHeader={(header) => <PiTopBar slots={slots} header={{ ...header, factory }} modelProps={modelProps} />}
        composerLeading={(header) => <span className="flex min-w-0 items-center"><ThreadAgentLabel threadId={threadId} /><PiRepoLabel repo={piSessionFolder({ cwd: repo }, repositories)} tone={header.tone} />{workspace.controls}<WorktreeNote threadId={threadId} cwd={cwd} />{preview.button}{factory.isFactorySession && <FactoryButton />}</span>}
        composerTrailing={() => <ThreadComposerUsage threadId={threadId} subCost={factory.cost} factory={factory} />}
        firstSubmit={firstSubmit}
        onFirstSubmitted={onFirstSubmitted}
        onShell={onShell}
        onSideQuestion={sideQuestion.onSideQuestion}
        turnActions={turnActions}
        insertion={panelInsertion ?? insertion}
        onInserted={panelInsertion ? () => setPanelInsertion(null) : onInserted}
        {...fileChat}
        aside={<>{sideQuestion.panel}{browser}{preview.panel}{workspace.panel}<PublishFrontThread threadId={threadId} repo={repo} isFactorySession={factory.isFactorySession} insert={insertFix} /></>}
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
 * A Pi tab without a thread: the composer whose first message creates one.
 * Without a pick, a chat model or a most recently used one, no model is sent, so the thread follows later default changes.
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
  const [lastModel] = useUserSetting("last_model")
  const markActivity = useMarkTabActivity()
  const pickedModel = picked ?? launchHarness.modelRef ?? (carried?.model ? chatModelRef(harnesses, carried) : null)
  const lastUsedModel = carried?.model ? null : chatModelRef(harnesses, { model: lastModel })
  // The most recently used model never goes over one the project or the agent sets
  const ownModelFor = (defaults: ThreadDefaults) => pickedModel ?? (isModelSetByPlace(defaults) ? null : lastUsedModel)
  // Until the defaults are read the last used model shows, but not for an agent, which may set its own
  const modelBeforeDefaults = pickedModel ?? (agent ? null : lastUsedModel)
  const defaultModel = threadDefaults ? { harness: threadDefaults.harness, model: threadDefaults.model, thinking: threadDefaults.thinking } : null
  const shownModel = (threadDefaults ? ownModelFor(threadDefaults) : modelBeforeDefaults) ?? defaultModel
  const { controls, harnessChoice } = threadModelControls(harnesses, shownModel, setPicked)
  const threadToStart = (offeredBranches: ThreadBranches | null | undefined, defaults: ThreadDefaults | undefined) => newThreadOf({
    cwd: repo, agent: agentId, model: defaults ? ownModelFor(defaults) : pickedModel, branch: startBranchOf(offeredBranches, pickedBranch),
  })
  const draftKey = piDraftKey(newThreadSessionKey(repo))
  const hasText = useHasDraftText(draftKey)
  const isStartKnown = branches !== undefined && harnesses.length > 0 && (pickedModel !== null || threadDefaults !== undefined)
  const dock = useComposerDock(true)
  const { mountColumn } = dock

  const switchFolder = (next: string | null) => {
    if (inputRef.current?.isUploading()) return setError(UPLOAD_RUNNING)
    onFolder(next, { ...carried, attachments: inputRef.current?.attachments() ?? [], launchModel: picked, agent })
  }

  const setup = useSetupQuestion(repo)
  const start = async (submit: PiSubmit): Promise<SendOutcome> => {
    // Before the first wait: a second message sent meanwhile would start a second thread
    setStarting(true)
    const known = branches === undefined ? await fetchThreadBranches(repo).catch(() => null) : branches
    // A picked branch has a setup of its own
    const isQuestionShown = known?.no_worktree === "unconfigured" && pickedBranch === null && !setup.isPutOff()
    const answer = isQuestionShown ? await setup.ask() : "later"
    if (answer === "cancelled") {
      setStarting(false)
      cancelInteraction("send")
      return "refused"
    }
    // The answer may take the user minutes: the composer's `send` starts over, before `new_session` so that the creation keeps that trace
    if (isQuestionShown && submit.action.kind === "prompt") startInteraction("send")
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
      const thread = await createThread(threadToStart(offered, defaults))
      onStarted(thread.threadId, submit)
      return "sent"
    } catch (reason) {
      cancelInteraction("new_session")
      cancelInteraction("send")
      setError(describeError(reason))
      readBranchesAgain()
      return "refused"
    } finally {
      setStarting(false)
    }
  }

  return (
    <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      <AnnouncedThread thread={hasText && isStartKnown ? threadToStart(branches, threadDefaults) : null} />
      <PublishFrontThread threadId={null} repo={repo} isFactorySession={false} insert={insertText} />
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
          insertion={insertion}
          onInserted={() => setInsertion(null)}
          leading={<span className="flex min-w-0 items-center">
            {/* Folder and host first, as on an empty chat: switching to a folder only adds to the row */}
            <PiWorkspacePicker folder={folder} onChange={switchFolder} onOpenThread={onOpenThread} />
            <HostPicker repo={folder} draftKey={draftKey} />
            {branches && branches.branches.length > 0 && <BranchSelector branches={branches.branches} selected={startBranchOf(branches, pickedBranch)} onSelect={setPickedBranch} />}
            <AgentPicker agent={agent} onChange={setAgent} />
          </span>}
          onSubmit={start}
          onAbort={async () => []}
          onAnswerDialog={() => {}}
        />
      </ComposerDock>
    </section>
  )
}
