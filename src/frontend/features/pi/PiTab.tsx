// A Pi tab: one agent thread (`ThreadView` in tab layout, data through features/threads), or the new-thread launcher over the engine's
// harness catalog, or a placeholder for a tab still naming a pre-thread Pi session (`LegacySessionTab`).
// - The tab's controls render into the tab bar's slots (`PiTopBar`): harness, thinking, model, context use; cost and cached share sit
//   in the composer's row (`ThreadComposerUsage`), with the subagents' and factory agents' cost in brackets
// - `ThreadTab` plugs the thread parts (contract thread-tab-parts) into `ThreadView`: shell, held follow-ups, turn actions, /btw,
//   subagent roster, factory panel and header, browser panel, workspace controls (they place themselves in the bar) and preview (its panel goes into the aside), context
//   breakdown, search focus. Re-render trap: a streamed delta must re-render
//   neither the top bar nor the composer, so hooks that read the transcript's items sit in `ThreadTabView` over a memoized
//   `ThreadView`, or in their own component (roster, cost readout); `ThreadTab` itself reads no items
// - A thread a turn action opens (fork, edit before the first turn) and the thread a pre-switch tab's session became replace the tab's view
// - The first message of a thread the launcher created is kept here across the switch to the thread and sent once it is read
// - A first message that fails is put into the composer the user is left with, text and images: the launcher's when no thread
//   was created (a chat's launch keeps its model for the resend), else the created thread's (`ThreadView`)
// - The launcher holds no model default of its own: it shows the backend's default for its repo (`GET /api/threads/defaults`) and
//   creates a thread without a model unless one was picked (the launch's or most recently used model counts as picked), so the thread
//   follows later default changes (contract thread-config)
"use client"

import { GitBranch } from "lucide-react"
import { memo, useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react"
import { useMarkTabActivity } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { CommandPicker } from "@/components/ui/CommandPicker"
import { useLoaded } from "@/hooks/useLoaded"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useOpenFile } from "@/features/editor/FilePanel"
import { createThread, fetchThreadBranches, fetchThreadDefaults, type LiveThreadState, type Harness, type ModelRef } from "@/lib/client"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { choiceOnServedHarness, firstNamedModel, modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { useThreadShell } from "@/features/threads/useThreadShell"
import type { Attachment, PiView } from "@/lib/domain/types"
import { ComposerDock, useComposerDock } from "@/features/chat/ComposerDock"
import { LegacySessionTab } from "./LegacySessionTab"
import { imageOf, imagesAmong, PiComposer, returnedMessage, type Notice, type PiInsertion, type PiSubmit } from "./PiComposer"
import { piModelFor, PiRepoLabel, PiTopBar, ThreadComposerUsage, type HarnessChoice, type PiCatalogProps, type PiModelControls, type PiTopBarSlots } from "./PiTopBar"
import { useThreadSearch } from "./searchFocus"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import type { SubagentRow } from "./subagents"
import { PendingPrompt, piModelOf, threadModelControls, ThreadView, type ThreadHeaderProps, type ThreadViewProps } from "./ThreadView"
import { useThreadBrowser } from "./useThreadBrowser"
import { useThreadContextBreakdown } from "./useThreadContextBreakdown"
import { useThreadFactory, type ThreadFactory } from "./useThreadFactory"
import { useThreadPreview } from "./useThreadPreview"
import { ThreadWidgets } from "./ThreadWidgets"
import { useThreadRoster } from "./useThreadRoster"
import { useThreadSideQuestion } from "./useThreadSideQuestion"
import { useThreadSubagents } from "./useThreadSubagents"
import { useThreadTurnActions } from "./useThreadTurnActions"
import { piSessionFolder, usePiRepositories } from "./usePiSidebar"
import { useThreadWorkspace } from "./useThreadWorkspace"
import type { PiCommand } from "./types"
import { describeError } from "@/lib/utils"

/** First message of a Pi tab started from a chat, sent once the tab's thread exists. */
export interface PiLaunch {
  text: string
  attachments: Attachment[]
  /** The chat's selected model, as its catalog names it; the thread starts on the Pi model it maps to, else on the backend's default. */
  model?: string | null
  /** The chat's thinking level; applies only with a `model` Pi offers: without one the thread starts at the backend's default thinking. */
  thinking?: string
  /** The harness and model picked in the chat for a harness other than Pi; it replaces `model` and `thinking`. */
  modelRef?: ModelRef | null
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

const NO_STATUS_LINES = {}
const EMPTY_QUEUE = { steering: [], followUp: [] }
const NO_COMMANDS: PiCommand[] = []
const NO_NOTICES: Notice[] = []
const NO_SLOTS: PiTopBarSlots = { thinking: null, model: null, usage: null, brainstorm: null }

/**
 * What the subagents of `rows` cost, null while none reported a cost.
 *
 * A subagent's cost is kept at its highest seen, so dismissing a finished child or the next run's clearing of the roster does not lower the total.
 */
function useSubagentsCost(rows: readonly SubagentRow[]): number | null {
  const [seen, setSeen] = useState<Record<string, number>>({})
  let highest = seen
  for (const row of rows) {
    if ((row.cost ?? 0) > (highest[row.id] ?? 0)) highest = { ...highest, [row.id]: row.cost ?? 0 }
  }
  // Adjusted while rendering: a child's cost rose
  if (highest !== seen) setSeen(highest)
  const costs = Object.values(highest)
  return costs.length === 0 ? null : costs.reduce((total, cost) => total + cost, 0)
}

/**
 * A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.
 *
 * - A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
 * - A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
 *   `onViewChange` and is sent once the thread is read
 * - `launch` (a chat's first message) starts a thread like a send; its card shows until the thread holds the prompt or the launch failed, then `onLaunched`
 */
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, launch = null, onLaunched }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  launch?: PiLaunch | null
  onLaunched?: () => void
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
        pendingPrompt={launch?.text ?? null}
        onPromptSettled={onLaunched}
        openThread={openThread}
      />
    )
  }
  if (sessionId) return <LegacySessionTab sessionId={sessionId} topBar={<PiTopBar slots={slots} header={null} modelProps={modelProps} />} onOpened={openThread} />
  return <NewThreadTab key={repo} repo={repo} slots={slots} modelProps={modelProps} launch={launch} onLaunched={onLaunched} onStarted={onStarted} />
}

const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null

/** The thread's subagent roster; its own component, so the transcript's updates re-render the roster only. */
function ThreadRoster({ threadId }: { threadId: string }) {
  return useThreadRoster(threadId) ?? null
}

/** The thread's cost and cached share, with what its subagents and `factoryCost` cost in brackets (none while neither is known). */
function ThreadUsageReadout({ threadId, factoryCost }: { threadId: string; factoryCost: number | null }) {
  const subagentsCost = useSubagentsCost(useThreadSubagents(threadId))
  const knownCosts = [subagentsCost, factoryCost].filter((cost) => cost !== null)
  const subCost = knownCosts.length === 0 ? null : knownCosts.reduce((total, cost) => total + cost, 0)
  return <ThreadComposerUsage threadId={threadId} subCost={subCost} />
}

/** A thread view's header with the factory's Factory button and active agents, which the top bar's readout counts. */
function withFactoryHeader(header: ThreadHeaderProps, { activeAgents, onOpenFactory }: ThreadFactory["header"]): ThreadHeaderProps {
  const activeCount = activeAgents?.length ?? 0
  const stats = activeCount > 0 ? { ...header.controls.stats, subActive: activeCount } : header.controls.stats
  return { ...header, activeAgents, onOpenFactory, controls: { ...header.controls, stats } }
}

const MemoizedThreadView = memo(ThreadView)

/** The thread view with the parts that read the transcript's items: the memoized view re-renders only when they change. */
function ThreadTabView({ threadId, ...props }: Omit<ThreadViewProps, "contextBreakdown" | "search">) {
  const contextBreakdown = useThreadContextBreakdown(threadId)
  const search = useThreadSearch(threadId)
  return <MemoizedThreadView threadId={threadId} contextBreakdown={contextBreakdown} search={search} {...props} />
}

/**
 * A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, the repo, its state and its workspace's controls
 * left in the composer's row, cost and cache share right; factory, /btw, browser, preview and workspace diff panels beside it. `openThread` puts a thread a turn action opened in its place.
 */
function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit, onFirstSubmitted, pendingPrompt, onPromptSettled, openThread }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit: PiSubmit | null
  onFirstSubmitted: () => void
  pendingPrompt: string | null
  onPromptSettled?: () => void
  openThread: (threadId: string) => void
}) {
  const cwd = useThreadSelector(threadId, selectCwd)
  useTabWorkingDirectory(cwd ?? undefined)
  const onShell = useThreadShell(threadId)
  const followUps = useThreadFollowUps(threadId)
  const turnActions = useThreadTurnActions(threadId, openThread)
  const sideQuestion = useThreadSideQuestion(threadId)
  const factory = useThreadFactory(threadId, repo)
  const browser = useThreadBrowser(threadId)
  const workspace = useThreadWorkspace(threadId)
  const preview = useThreadPreview(threadId)
  const repositories = usePiRepositories()
  const composerRoster = useMemo(() => <ThreadRoster threadId={threadId} />, [threadId])
  return (
    <ThreadWidgets threadId={threadId}>
      <ThreadTabView
        threadId={threadId}
        cwd={cwd ?? repo}
        files={{ repo }}
        layout="tab"
        renderHeader={(header) => <PiTopBar slots={slots} header={withFactoryHeader(header, factory.header)} modelProps={modelProps} />}
        composerLeading={(header) => <span className="flex min-w-0 items-center"><PiRepoLabel repo={piSessionFolder({ cwd: repo }, repositories)} tone={header.tone} />{workspace.controls}</span>}
        composerTrailing={() => <ThreadUsageReadout threadId={threadId} factoryCost={factory.header.cost} />}
        firstSubmit={firstSubmit}
        onFirstSubmitted={onFirstSubmitted}
        pendingPrompt={pendingPrompt}
        onPromptSettled={onPromptSettled}
        onShell={onShell}
        onSideQuestion={sideQuestion.onSideQuestion}
        followUps={followUps}
        turnActions={turnActions}
        composerRoster={composerRoster}
        aside={<>{factory.aside}{sideQuestion.panel}{browser.panel}{preview.panel}{workspace.panel}</>}
      />
    </ThreadWidgets>
  )
}


/** The model a chat's launch picks: the harness and model picked in the chat, else the chat's model where Pi offers it, at the chat's thinking; null leaves it to the backend's default. */
function launchModelRef(harnesses: Harness[], launch: Pick<PiLaunch, "model" | "thinking" | "modelRef">): ModelRef | null {
  if (launch.modelRef) return launch.modelRef
  const pi = selectableHarnesses(harnesses).find((candidate) => candidate.id === PI_HARNESS)
  if (!pi || !launch.model) return null
  const controlModels = pi.models.map((model) => piModelOf(pi, model))
  const picked = piModelFor(controlModels, launch.model)
  if (!picked) return null
  return modelRefFor(pi, pi.models[controlModels.indexOf(picked)], launch.thinking || null)
}

/** The branch a new thread's workspace starts from and merges back into. */
function BranchSelector({ branches, selected, onSelect }: { branches: string[]; selected: string | null; onSelect: (branch: string) => void }) {
  return (
    <CommandPicker
      triggerLabel={`Branch: ${selected ?? "none"}`}
      triggerContent={<><GitBranch aria-hidden className="h-3.5 w-3.5 shrink-0" /><span className="max-w-40 truncate">{selected ?? "Branch"}</span></>}
      label="Start from branch"
      groups={[{ key: "branches", items: branches }]}
      itemKey={(branch) => branch}
      initialKey={selected ?? undefined}
      renderItem={(branch) => <span className="flex-1 truncate">{branch}</span>}
      searchPlaceholder="Search branches"
      searchText={(branch) => branch}
      onPick={(branch) => { onSelect(branch); return true }}
      panelClassName="w-80 max-w-[90vw]"
    />
  )
}

/**
 * A Pi tab without a thread: the chat's empty state (greeting over the lifted composer) and the harness, model and thinking level to
 * start on, from the engine's harness catalog, and where its thread gets a workspace of its own the branch it starts from. Its draft is kept per repo, a failed start shows with the composer's notices.
 *
 * The selector shows the pick, else the launch's model, else the backend's default for `repo` when the project's place sets the model,
 * else the most recently used model, else the backend's default; only a pick or the chat's model is sent.
 */
function NewThreadTab({ repo, slots, modelProps, launch, onLaunched, onStarted }: {
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  launch: PiLaunch | null
  onLaunched?: () => void
  onStarted: (threadId: string, submit: PiSubmit) => void
}) {
  const { harnesses, isSettled: isCatalogSettled } = useHarnessCatalog()
  const { value: threadDefaults } = useLoaded(repo, fetchThreadDefaults)
  const { value: branches } = useLoaded(repo, fetchThreadBranches)
  const [pickedBranch, setPickedBranch] = useState<string | null>(null)
  const repositories = usePiRepositories()
  const [picked, setPicked] = useState<ModelRef | null>(null)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // A launch whose thread could not be created: its message waits in the composer and still starts on its model
  const [failedLaunch, setFailedLaunch] = useState<PiLaunch | null>(null)
  const [returned, setReturned] = useState<PiInsertion | null>(null)
  // Without a launch a new thread starts on the user's most recently used model, where Pi offers it, unless the project's place sets one
  const [lastModel] = useUserSetting("last_model")
  const markActivity = useMarkTabActivity()
  const isProjectModel = threadDefaults?.modelPlace === "project" || threadDefaults?.modelPlace === "thread"
  const modelLaunch = launch ?? failedLaunch
  const chatModel = modelLaunch ? launchModelRef(harnesses, modelLaunch) : isProjectModel ? null : launchModelRef(harnesses, { model: lastModel })
  const defaultModel = threadDefaults ? { harness: threadDefaults.harness, model: threadDefaults.model, thinking: threadDefaults.thinking } : null
  const shownModel = picked ?? chatModel ?? defaultModel
  const { controls, harnessChoice } = threadModelControls(harnesses, shownModel, setPicked)
  const dock = useComposerDock(launch === null)
  const { mountColumn } = dock
  const openFile = useOpenFile()
  const fileLinks = useMemo<FileLinks>(() => ({ base: repo, open: openFile }), [repo, openFile])

  const start = async (submit: PiSubmit, model: ModelRef | null = picked ?? chatModel): Promise<boolean> => {
    markActivity()
    setError(null)
    setStarting(true)
    try {
      // Sent before the branches were read: wait for them, so the thread starts on the branch the composer would show
      const offered = branches === undefined ? await fetchThreadBranches(repo).catch(() => null) : branches
      const branch = pickedBranch ?? offered?.current
      const thread = await createThread({ cwd: repo, ...(model && { model }), ...(branch && { branch }) })
      onStarted(thread.threadId, submit)
      return true
    } catch (reason) {
      setError(describeError(reason))
      return false
    } finally {
      setStarting(false)
    }
  }

  const startLaunch = useEffectEvent(async (launched: PiLaunch) => {
    const action = { kind: "prompt", text: launched.text } as const
    const imageAttachments = imagesAmong(launched.attachments)
    const images = await Promise.all(imageAttachments.map(imageOf)).catch((reason: unknown) => {
      setError(`Could not read an attached image: ${describeError(reason)}`)
      return null
    })
    const isStarted = images !== null && await start({ action, images, mode: "steer" }, launchModelRef(harnesses, launched))
    if (isStarted) return
    setFailedLaunch(launched)
    setReturned(returnedMessage(action, imageAttachments))
    onLaunched?.()
  })
  const isLaunchStarted = useRef(false)
  useEffect(() => {
    // Only once the catalog answered or failed: the chat's model is looked up in it
    if (!launch || isLaunchStarted.current || !isCatalogSettled) return
    isLaunchStarted.current = true
    void startLaunch(launch)
  }, [launch, isCatalogSettled])

  return (
    <section ref={mountColumn} className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      <PiTopBar slots={slots} header={null} controls={controls} harnessChoice={harnessChoice} modelProps={modelProps} />
      {launch && <PendingPrompt text={launch.text} fileLinks={fileLinks} paddingBottom={dock.paddingBottom} />}
      <ComposerDock dock={dock} animate={launch !== null}>
        <PiComposer
          sessionKey={`new:${repo}`}
          files={{ repo }}
          running={false}
          disabled={starting || launch !== null}
          commands={NO_COMMANDS}
          dialog={undefined}
          queue={EMPTY_QUEUE}
          notices={error ? [{ id: "start", text: error, tone: "error" }] : NO_NOTICES}
          statusLines={NO_STATUS_LINES}
          editorText={null}
          insertion={returned}
          onInserted={() => setReturned(null)}
          leading={<span className="flex min-w-0 items-center">
            <PiRepoLabel repo={piSessionFolder({ cwd: repo }, repositories)} />
            {branches && branches.branches.length > 0 && <BranchSelector branches={branches.branches} selected={pickedBranch ?? branches.current} onSelect={setPickedBranch} />}
          </span>}
          onSubmit={(submit) => start(submit)}
          onAbort={async () => []}
          onAnswerDialog={() => {}}
        />
      </ComposerDock>
    </section>
  )
}
