// One agent thread on the phone (`/m/thread`): its chat, the changes of its worktree and the factory work it supervises as
// views of one screen. The title switches to another recent session, the menu names its agent and holds the session's
// actions and its files.
// - The chat stays mounted under the other views, so its place and draft survive looking at the changes
// - Changes and Factory show only for a session that has them
// - Widgets, files and the app preview it shows open above it (`shown.tsx`)
// - Seeing the thread clears its unread mark
// - In the performance records it is the surface `session`, sized by its loaded items; opening the Changes view starts `open_diff`
// - The agent's name is the summary's, so it stays when the agent was deleted; the configuration read then says why.
//   An issue that a sign-in settles offers it beside its text
"use client"

import { useRouter } from "next/navigation"
import { useEffect, useState } from "react"
import { Bot, Folder, MoreHorizontal, Plus } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { SignInControl } from "@/features/sign-in/SignInControl"
import { sessionStatusMark, useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useThreadConfiguration, useThreadSelector } from "@/features/threads/useThread"
import { useNowMs } from "@/hooks/useNowMs"
import { markThreadRead, type LiveThreadState } from "@/lib/client"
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
import { useThreadWork } from "@/features/pi/useThreadWork"

type ThreadView = "chat" | "changes" | "factory"

const RECENT_COUNT = 12

const selectTitle = (state: LiveThreadState) => state.summary?.title ?? null
const selectCwd = (state: LiveThreadState) => state.summary?.cwd ?? null
const selectUpdatedAt = (state: LiveThreadState) => state.summary?.updatedAt ?? null
const selectAgentName = (state: LiveThreadState) => state.summary && threadAgentName(state.summary)
const selectHasOwnAgent = (state: LiveThreadState) => !!state.summary?.agent
const selectIsRunning = (state: LiveThreadState) => isTurnInProgress(state.thread.transcript.status)
const selectItemCount = (state: LiveThreadState) => state.isLoaded ? state.thread.transcript.items.length : undefined

/** Draws nothing: apart from the screen so that a new item re-renders only this. */
function SessionSurface({ threadId }: { threadId: string }) {
  const count = useThreadSelector(threadId, selectItemCount)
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
  const { rows } = useSessionRows()
  const row = rows.find((candidate) => candidate.thread.threadId === threadId)
  const [chosen, setView] = useState<ThreadView>("chat")
  const { shown, open, close } = useShown()
  const [sheet, setSheet] = useState<"switch" | "menu" | null>(null)

  const workspace = workspaceState?.workspace
  const hasFactory = work.waves.length > 0 || work.activeAgents.length > 0
  const isOffered = chosen === "chat" || (chosen === "changes" ? !!workspace : hasFactory)
  const view = isOffered ? chosen : "chat"
  const listedAt = row?.updatedAt
  useEffect(() => { markThreadRead(threadId) }, [threadId, updatedAt, listedAt, isRunning])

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
        {(workspace || hasFactory) && (
          <Segments label="Thread view" value={view} onChange={showView} options={[
            { value: "chat", label: "Chat" },
            ...(workspace ? [{ value: "changes" as const, label: "Changes" }] : []),
            ...(hasFactory ? [{ value: "factory" as const, label: "Factory", count: work.activeAgents.length }] : []),
          ]} />
        )}
        <div className={cn("min-h-0 flex-1", view !== "chat" && "hidden")}><OpenShownContext value={open}><ThreadConversation threadId={threadId} /></OpenShownContext></div>
        {view === "changes" && <div className="min-h-0 flex-1 overflow-y-auto"><ThreadChanges threadId={threadId} isRunning={isRunning} onPreview={() => open({ kind: "preview" })} /></div>}
        {view === "factory" && <div className="min-h-0 flex-1 overflow-y-auto"><ThreadFactory work={work} /></div>}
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

/** The agent the session runs with and what does not work with it now, read whenever the sheet opens. */
function SessionAgent({ threadId }: { threadId: string }) {
  const name = useThreadSelector(threadId, selectAgentName)
  const hasOwnAgent = useThreadSelector(threadId, selectHasOwnAgent)
  const { configuration, error, readAgain } = useThreadConfiguration(name === null ? null : threadId)
  if (name === null) return null
  return (
    <div className="flex min-h-12 items-center gap-3 px-3 py-2">
      <Bot className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm text-ink"><span className="sr-only">Agent: </span>{name}</p>
        {configuration?.issues.map((issue) => <IssueLine key={issue.text} text={issue.text}
          action={issue.kind === "sign_in" && <SignInControl login={issue.login} compact onChanged={readAgain} />} />)}
        {/* Without an agent a failed read says nothing about one: an older thread has no record to read */}
        <ErrorText>{hasOwnAgent && error ? describeError(error) : null}</ErrorText>
      </div>
    </div>
  )
}

function RecentSessions({ currentId, onPick }: { currentId: string; onPick: (threadId: string) => void }) {
  const { rows } = useSessionRows()
  const statuses = useSessionStatuses(rows)
  const nowMs = useNowMs()
  return rows.slice(0, RECENT_COUNT).map((row) => {
    const status = statuses.get(row.key)
    const mark = status ? sessionStatusMark(status, nowMs) : null
    const { threadId } = row.thread
    return <SheetRow key={row.key} label={row.title} detail={abbreviatePath(shortPath(row.cwd))} selected={threadId === currentId} onClick={() => onPick(threadId)}
      trailing={mark && <span className="flex items-center gap-1.5 text-xs text-ink-subtle"><StatusDot tone={mark.tone} hollow={mark.hollow} />{mark.label}</span>} />
  })
}
