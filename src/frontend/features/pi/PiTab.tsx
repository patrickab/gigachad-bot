// A Pi tab: one agent thread (`ThreadView` in tab layout, data through features/threads), or the new-thread launcher over the engine's
// harness catalog, or a placeholder for a tab still naming a pre-thread Pi session (`LegacySessionTab`).
// - The tab's controls render into the tab bar's slots (`PiTopBar`): harness, thinking, model, context use; cost and cached share sit
//   in the composer's row (`ThreadComposerUsage`), with the subagents' and factory agents' cost in brackets
// - `ThreadTab` plugs the thread parts (contract thread-tab-parts) into `ThreadView`: shell, held follow-ups, turn actions, /btw,
//   subagent roster, factory panel and header, browser panel, context breakdown, search focus. Re-render trap: a streamed delta must re-render
//   neither the top bar nor the composer, so hooks that read the transcript's items sit in `ThreadTabView` over a memoized
//   `ThreadView`, or in their own component (roster, cost readout); `ThreadTab` itself reads no items
// - A thread a turn action opens (fork, edit before the first turn) and the thread a pre-switch tab's session became replace the tab's view
// - The first message of a thread the launcher created is kept here across the switch to the thread and sent once it is read
// - The launcher holds no model default of its own: it shows the backend's default for its repo (`GET /api/threads/defaults`) and
//   creates a thread without a model unless one was picked, so the thread follows later default changes (contract thread-config)
"use client"

import { memo, useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react"
import { useMarkTabActivity } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { useLoaded } from "@/hooks/useLoaded"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useOpenFile } from "@/features/editor/FilePanel"
import { createThread, fetchThreadDefaults, type LiveThreadState, type Harness, type ModelRef } from "@/lib/client"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { firstNamedModel, modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { useThreadShell } from "@/features/threads/useThreadShell"
import type { Attachment, PiView } from "@/lib/domain/types"
import { ComposerDock, useComposerDock } from "@/features/chat/ComposerDock"
import { LegacySessionTab } from "./LegacySessionTab"
import { imageOf, PiComposer, type Notice, type PiSubmit } from "./PiComposer"
import { piModelFor, PiRepoLabel, PiTopBar, ThreadComposerUsage, type HarnessChoice, type PiCatalogProps, type PiModelControls, type PiTopBarSlots } from "./PiTopBar"
import { useThreadSearch } from "./searchFocus"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import type { SubagentRow } from "./subagents"
import { PendingPrompt, piModelOf, threadModelControls, ThreadView, type ThreadHeaderProps, type ThreadViewProps } from "./ThreadView"
import { useThreadBrowser } from "./useThreadBrowser"
import { useThreadContextBreakdown } from "./useThreadContextBreakdown"
import { useThreadFactory, type ThreadFactory } from "./useThreadFactory"
import { useThreadRoster } from "./useThreadRoster"
import { useThreadSideQuestion } from "./useThreadSideQuestion"
import { useThreadSubagents } from "./useThreadSubagents"
import { useThreadTurnActions } from "./useThreadTurnActions"
import type { PiCommand } from "./types"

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
 * A kept harness the engine no longer offers falls back to Pi.
 */
export function useLaunchHarness(): LaunchHarness {
  const { harnesses } = useHarnessCatalog()
  const [launchModel] = useUserSetting("launch_model")
  const stored: ModelRef | null = launchModel && { ...launchModel, thinking: launchModel.thinking ?? null }
  const setPicked = useCallback((next: ModelRef | null) => setUserSetting("launch_model", next), [])
  const selectable = selectableHarnesses(harnesses)
  if (selectable.length === 0) return { choice: null, controls: null, modelRef: null }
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
 * - `launch` (a chat's first message) starts a thread like a send; its card shows until the thread holds the prompt, then `onLaunched`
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
        onPromptShown={onLaunched}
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
 * A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, the repo and its state left in the composer's
 * row, cost and cache share right; factory, /btw and browser panels beside it. `openThread` puts a thread a turn action opened in its place.
 */
function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit, onFirstSubmitted, pendingPrompt, onPromptShown, openThread }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit: PiSubmit | null
  onFirstSubmitted: () => void
  pendingPrompt: string | null
  onPromptShown?: () => void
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
  const composerRoster = useMemo(() => <ThreadRoster threadId={threadId} />, [threadId])
  return (
    <ThreadTabView
      threadId={threadId}
      cwd={cwd ?? repo}
      files={{ repo }}
      layout="tab"
      renderHeader={(header) => <PiTopBar slots={slots} header={withFactoryHeader(header, factory.header)} modelProps={modelProps} />}
      composerLeading={(header) => <PiRepoLabel repo={repo} tone={header.tone} />}
      composerTrailing={() => <ThreadUsageReadout threadId={threadId} factoryCost={factory.header.cost} />}
      firstSubmit={firstSubmit}
      onFirstSubmitted={onFirstSubmitted}
      pendingPrompt={pendingPrompt}
      onPromptShown={onPromptShown}
      onShell={onShell}
      onSideQuestion={sideQuestion.onSideQuestion}
      followUps={followUps}
      turnActions={turnActions}
      composerRoster={composerRoster}
      aside={<>{factory.aside}{sideQuestion.panel}{browser.panel}</>}
    />
  )
}


<<<<<<< 35142327639a9bbe0bb7a976c80375eda6232880
/** The model a chat's launch picks: the harness and model picked in the chat, else the chat's model where Pi offers it, at the chat's thinking; null leaves it to the backend's default. */
function launchModelRef(harnesses: Harness[], launch: PiLaunch): ModelRef | null {
=======
/** What a new thread starts on before the user picks: Pi when it can, else the first selectable harness; that harness's first named model at thinking medium; null without a harness. */
function defaultModelRef(harnesses: Harness[]): ModelRef | null {
  const selectable = selectableHarnesses(harnesses)
  const harness = selectable.find((candidate) => candidate.id === PI_HARNESS) ?? selectable[0]
  const model = harness ? firstNamedModel(harness) : undefined
  return harness && model ? modelRefFor(harness, model, null) : null
}

/** The model a chat's launch starts on: the harness and model picked in the chat, else the chat's model where the default harness offers it, else that harness's default; its thinking. */
function launchModelRef(harnesses: Harness[], launch: Pick<PiLaunch, "model" | "thinking" | "modelRef">): ModelRef | null {
>>>>>>> dbbc0557109065b465f9401aabbf51bc9052cf15
  if (launch.modelRef) return launch.modelRef
  const pi = selectableHarnesses(harnesses).find((candidate) => candidate.id === PI_HARNESS)
  if (!pi || !launch.model) return null
  const controlModels = pi.models.map((model) => piModelOf(pi, model))
  const picked = piModelFor(controlModels, launch.model)
  if (!picked) return null
  return modelRefFor(pi, pi.models[controlModels.indexOf(picked)], launch.thinking || null)
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

/**
 * A Pi tab without a thread: the chat's empty state (greeting over the lifted composer) and the harness, model and thinking level to
 * start on, from the engine's harness catalog. Its draft is kept per repo, a failed start shows with the composer's notices.
 *
 * The selector shows the pick, else the launch's model, else the backend's default for `repo`; only a pick or a launch's model is sent.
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
  const [picked, setPicked] = useState<ModelRef | null>(null)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
<<<<<<< 35142327639a9bbe0bb7a976c80375eda6232880
  const shownModel = picked ?? (launch && launchModelRef(harnesses, launch)) ?? threadDefaults ?? null
=======
  // The selector shows the launch's model while the thread starts, instead of the default
  // Without a launch a new thread starts on the user's most recently used model, where the default harness offers it
  const [lastModel] = useUserSetting("last_model")
  const markActivity = useMarkTabActivity()
  const shownModel = picked ?? launchModelRef(harnesses, launch ?? { model: lastModel })
>>>>>>> dbbc0557109065b465f9401aabbf51bc9052cf15
  const { controls, harnessChoice } = threadModelControls(harnesses, shownModel, setPicked)
  const dock = useComposerDock(launch === null)
  const { mountColumn } = dock
  const openFile = useOpenFile()
  const fileLinks = useMemo<FileLinks>(() => ({ base: repo, open: openFile }), [repo, openFile])

<<<<<<< 35142327639a9bbe0bb7a976c80375eda6232880
  const start = async (submit: PiSubmit, model: ModelRef | null = picked): Promise<boolean> => {
=======
  const start = async (submit: PiSubmit, model: ModelRef | null = shownModel): Promise<boolean> => {
    if (!model) {
      setError(catalogError ?? NO_HARNESS)
      return false
    }
    markActivity()
>>>>>>> dbbc0557109065b465f9401aabbf51bc9052cf15
    setError(null)
    setStarting(true)
    try {
      const thread = await createThread(model ? { cwd: repo, model } : { cwd: repo })
      onStarted(thread.threadId, submit)
      return true
    } catch (reason) {
      setError(messageOf(reason))
      return false
    } finally {
      setStarting(false)
    }
  }

  const startLaunch = useEffectEvent(async (launched: PiLaunch) => {
    const images = await Promise.all(launched.attachments.filter((attachment) => attachment.mime.startsWith("image/")).map(imageOf))
    const prompt: PiSubmit = { action: { kind: "prompt", text: launched.text }, images, mode: "steer" }
    return start(prompt, launchModelRef(harnesses, launched))
  })
  const isLaunchStarted = useRef(false)
  useEffect(() => {
    // Only once the catalog answered or failed: the chat's model is looked up in it
    if (!launch || isLaunchStarted.current || !isCatalogSettled) return
    isLaunchStarted.current = true
    startLaunch(launch)
      .then((isStarted) => { if (!isStarted) onLaunched?.() })
      .catch(() => onLaunched?.())
  }, [launch, isCatalogSettled, onLaunched])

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
          leading={<PiRepoLabel repo={repo} />}
          onSubmit={(submit) => start(submit)}
          onAbort={async () => []}
          onAnswerDialog={() => {}}
        />
      </ComposerDock>
    </section>
  )
}
