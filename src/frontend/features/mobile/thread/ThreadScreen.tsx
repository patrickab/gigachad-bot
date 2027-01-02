// One agent thread on the phone (`/m/thread`): its chat and, for a session that has them, the changes of its worktree and
// the factory work it supervises. The title switches sessions, the menu names the agent and holds the session's actions.
"use client"

import { useRouter } from "next/navigation"
import { useEffect, useState } from "react"
import { Bot, Folder, MoreHorizontal, Plus } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { SignInButton } from "@/features/sign-in/SignInControl"
import { SessionDot } from "@/components/ui/SessionDot"
import { selectMessageCount } from "@/features/threads/recordedContent"
import { useWatchedStandings } from "@/features/threads/sessionStandings"
import { sessionStatusMark, useSessionRows } from "@/features/threads/threadSessions"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useThreadConfiguration, useThreadSelector } from "@/features/threads/useThread"
import { useThreadShell } from "@/features/threads/useThreadShell"
import { useNowMs } from "@/hooks/useNowMs"
import { usePageVisible } from "@/hooks/usePolling"
import { ApiError, markThreadRead, type LiveThreadState } from "@/lib/client"
import { isTurnInProgress, threadAgentName } from "@/lib/domain/threads"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { abbreviatePath, baseName, shortPath } from "@/lib/paths"
import { cn, describeError } from "@/lib/utils"
import { MobileScreen } from "../MobileScreen"
import { folderHref, newSessionHref, SESSIONS_HREF, threadHref } from "../routes"
import { SessionActions } from "../sessions/SessionActions"
import { BottomSheet, ICON_BUTTON, IssueLine, Segments, SheetRow, startSessionOpening, useShownSurface } from "../ui"
import { ThreadChanges } from "./ThreadChanges"
import { ThreadConversation } from "./ThreadConversation"
import { replaceScreen } from "../screenTrail"
import { OpenShownContext, useShown } from "./shown"
import { ShownView } from "./ShownView"
import { ThreadFactory } from "./ThreadFactory"
import { useThreadWork } from "@/features/threads/useThreadWork"
import { AgentList, listedSubagents } from "@/features/threads/ThreadAgents"
import { useThreadSubagents } from "@/features/threads/useThreadSubagents"

type ThreadView = "chat" | "changes" | "factory" | "subagents"

const RECENT_COUNT = 12

const selectTitle = (state: LiveThreadState) => state.summary?.title ?? null
const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null
const selectUpdatedAt = (state: LiveThreadState) => state.summary?.updatedAt ?? null
const selectAgentName = (state: LiveThreadState) => state.summary && threadAgentName(state.summary)
const selectHasOwnAgent = (state: LiveThreadState) => !!state.summary?.agent
const selectIsRunning = (state: LiveThreadState) => isTurnInProgress(state.thread.transcript.status)
const selectShownCount = (state: LiveThreadState) => state.isLoaded ? selectMessageCount(state) : undefined

// Apart from the screen, so that a new item re-renders only this
function SessionSurface({ threadId }: { threadId: string }) {
  const count = useThreadSelector(threadId, selectShownCount)
  useShownSurface("session", { count, isReady: count !== undefined })
  return null
}

export function ThreadScreen({ threadId }: { threadId: string }) {
  const router = useRouter()
  const title = useThreadSelector(threadId, selectTitle)
  const cwd = useThreadSelector(threadId, selectCwd)
  const updatedAt = useThreadSelector(threadId, selectUpdatedAt)
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  const { state: workspaceState } = useThreadWorkspaceState(threadId)
  const work = useThreadWork(threadId)
  const onShell = useThreadShell(threadId)
  const { rows } = useSessionRows()
  const row = rows.find((candidate) => candidate.thread.threadId === threadId)
  const [chosen, setView] = useState<ThreadView>("chat")
  const { shown, open, close } = useShown()
  const [sheet, setSheet] = useState<"switch" | "menu" | null>(null)

  const workspace = workspaceState?.workspace
  const subagents = useThreadSubagents(threadId)
  const hasSubagents = subagents.length > 0
  const hasFactory = work.waves.length > 0 || work.activeAgents.length > 0
  const isOffered = { chat: true, changes: !!workspace, factory: hasFactory, subagents: hasSubagents }[chosen]
  const view = isOffered ? chosen : "chat"
  const listedAt = row?.updatedAt
  const isPageVisible = usePageVisible()
  // A locked phone shows nobody the result: read on one device counts for all
  useEffect(() => { if (isPageVisible) markThreadRead(threadId) }, [isPageVisible, threadId, updatedAt, listedAt, isRunning])

  const closeSheet = () => setSheet(null)
  const showView = (next: ThreadView) => {
    if (next === "changes" && view !== "changes") startInteraction("open_diff")
    else if (next !== "changes") cancelInteraction("open_diff")
    setView(next)
  }
  const folder = workspace?.path ?? cwd
  return (
    <MobileScreen
      title={title || "Thread"}
      subtitle={cwd && (workspace ? `${baseName(workspace.repo)} · ${workspace.branch}` : abbreviatePath(shortPath(cwd)))}
      onTitle={() => setSheet("switch")}
      back={SESSIONS_HREF}
      actions={<button type="button" aria-label="Session actions" onClick={() => setSheet("menu")} className={ICON_BUTTON}><MoreHorizontal className="h-5 w-5" aria-hidden="true" /></button>}
    >
      <SessionSurface threadId={threadId} />
      <div className="flex h-full flex-col">
        {(workspace || hasFactory || hasSubagents) && (
          <Segments label="Thread view" value={view} onChange={showView} options={[
            { value: "chat", label: "Chat" },
            ...(workspace ? [{ value: "changes" as const, label: "Changes" }] : []),
            ...(hasFactory ? [{ value: "factory" as const, label: "Factory", count: work.activeAgents.length }] : []),
            ...(hasSubagents ? [{ value: "subagents" as const, label: "Subagents", count: subagents.length }] : []),
          ]} />
        )}
        <div className={cn("min-h-0 flex-1", view !== "chat" && "hidden")}><OpenShownContext value={open}><ThreadConversation threadId={threadId} onShell={onShell} /></OpenShownContext></div>
        {view === "changes" && <div className="min-h-0 flex-1 overflow-y-auto"><ThreadChanges threadId={threadId} isRunning={isRunning} onPreview={() => open({ kind: "preview" })} /></div>}
        {view === "factory" && <div className="min-h-0 flex-1 overflow-y-auto"><ThreadFactory work={work} /></div>}
        {view === "subagents" && <div className="min-h-0 flex-1 overflow-y-auto p-2"><AgentList agents={listedSubagents(threadId, subagents)} /></div>}
      </div>
      {shown && <ShownView shown={shown} threadId={threadId} onClose={close} />}
      <BottomSheet title="Recent sessions" isOpen={sheet === "switch"} onClose={closeSheet}>
        <RecentSessions currentId={threadId} onPick={(id) => {
          closeSheet()
          if (id === threadId) return
          startSessionOpening(id)
          replaceScreen(router, threadHref(id))
        }} />
      </BottomSheet>
      <BottomSheet title="Session" isOpen={sheet === "menu"} onClose={closeSheet}>
        <SessionAgent threadId={threadId} />
        {folder && <SheetRow icon={Folder} label="Browse files" detail={shortPath(folder)} onClick={() => { closeSheet(); router.push(folderHref(folder)) }} />}
        {cwd && <SheetRow icon={Plus} label="New session here" onClick={() => { closeSheet(); router.push(newSessionHref({ kind: "agent", repo: workspace?.repo ?? cwd })) }} />}
        {row && <SessionActions row={row} onDone={closeSheet} onGone={() => replaceScreen(router, SESSIONS_HREF)} />}
      </BottomSheet>
    </MobileScreen>
  )
}

function SessionAgent({ threadId }: { threadId: string }) {
  const name = useThreadSelector(threadId, selectAgentName)
  const hasOwnAgent = useThreadSelector(threadId, selectHasOwnAgent)
  const { configuration, error, readAgain } = useThreadConfiguration(name === null ? null : threadId)
  if (name === null) return null
  // An older thread without an agent has no configuration record, which is no failure to show
  const isMissingRecord = !hasOwnAgent && error instanceof ApiError && error.status === 404
  return (
    <div className="flex min-h-12 items-center gap-3 px-3 py-2">
      <Bot className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm text-ink"><span className="sr-only">Agent: </span>{name}</p>
        {configuration?.issues.map((issue) => <IssueLine key={issue.text} text={issue.text}
          action={issue.kind === "sign_in" && <SignInButton login={issue.login} onChanged={readAgain} />} />)}
        <ErrorText>{error && !isMissingRecord ? describeError(error) : null}</ErrorText>
      </div>
    </div>
  )
}

function RecentSessions({ currentId, onPick }: { currentId: string; onPick: (threadId: string) => void }) {
  const { rows } = useSessionRows()
  const recent = rows.slice(0, RECENT_COUNT)
  const { statusOf } = useWatchedStandings(recent)
  const nowMs = useNowMs()
  return recent.map((row) => {
    const mark = sessionStatusMark(statusOf(row), nowMs)
    const { threadId } = row.thread
    return <SheetRow key={row.key} label={row.title} detail={abbreviatePath(shortPath(row.cwd))} selected={threadId === currentId} onClick={() => onPick(threadId)}
      trailing={mark && <span className="flex items-center gap-1.5 text-xs text-ink-subtle"><SessionDot state={mark.state} />{mark.label}</span>} />
  })
}
