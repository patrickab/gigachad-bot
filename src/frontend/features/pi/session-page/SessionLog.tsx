// What one session works on and did: its running orchestrators, then what got done, was decided and landed, newest first.
// An orchestrator unfolds to its specification, a landing to its changelog entry; the graph of its plans is the other view.
"use client"

import { useMemo, useState, type ReactNode } from "react"
import type { SessionLanding } from "agent-factory/answers"
import { GitMerge, ListChecks, MessageSquare, Workflow } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryNote, LibraryPageHead, LibraryScroll } from "@/components/ui/Library"
import { showContent } from "@/components/ui/snap-view/content"
import { useOpenItem } from "@/components/ui/snap-view/SnapContent"
import { Spinner } from "@/components/ui/Spinner"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { threadItem } from "@/contexts/TabContext"
import { OVERVIEW_TAB, type DocumentTarget } from "@/features/factory/panel/brainstormDocument"
import { isOwnedBy, type PlanCard } from "@/features/factory/panel/brainstormOverview"
import { FactoryGraphPage } from "@/features/factory/panel/FactoryGraphPage"
import { ConventionalTitle } from "@/features/factory/panel/PlanTree"
import { usePlanPages } from "@/features/factory/panel/usePlanPages"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useSessionRows } from "@/features/threads/threadSessions"
import { useRefreshed } from "@/hooks/useRefreshed"
import { callFactory, fetchSessionLog, fetchThreadUsage } from "@/lib/client"
import { shortPath } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { itemPath } from "../factory/factoryPaths"
import { factoryItemView } from "../factory/snapFactoryView"
import { formatSessionCost } from "../PiTopBar"
import { useThreadWork } from "../useThreadWork"
import { Orchestrators } from "./Orchestrators"
import { logDays, type LogEvent } from "./sessionLog"

const REFRESH_MS = 10_000
const VIEWS = [["work", "Work"], ["graph", "Graph"]] as const
type View = (typeof VIEWS)[number][0]
/** Each read starts a factory process on the host. */
const FACTORY_REFRESH_MS = 60_000

export function SessionLog({ threadId, isShown }: { threadId: string; isShown: boolean }) {
  const { rows } = useSessionRows()
  const repositories = usePiRepositories()
  const openItem = useOpenItem()
  const [view, setView] = useState<View>("work")
  const { origin, otherOwnIds, waves, brainstorm: brainstormRef, cost: waveCost } = useThreadWork(threadId)
  const pages = usePlanPages(brainstormRef, origin, isShown)
  const ownIds = useMemo(() => [origin, ...otherOwnIds], [origin, otherOwnIds])
  const ownPlans = useMemo(() => {
    const owners = new Set(ownIds)
    return pages.cards.filter((card): card is PlanCard => card.kind === "plan" && isOwnedBy(card, owners))
  }, [pages.cards, ownIds])
  const row = rows.find(({ key }) => key === threadId)
  const thread = row?.thread
  const { value: log, error: logError } = useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal),
    { intervalMs: REFRESH_MS, active: isShown, fallback: "Could not read the session's log" })
  const { value: landings, error: landingsError } = useRefreshed(ownIds.join(" "), async () => (await callFactory<{ landings: SessionLanding[] }>("repos.landings", { origins: ownIds })).landings,
    { intervalMs: FACTORY_REFRESH_MS, active: isShown && thread !== undefined, fallback: "Could not read what landed" })
  const { value: usage } = useRefreshed(threadId, (signal) => fetchThreadUsage(threadId, signal),
    { intervalMs: FACTORY_REFRESH_MS, active: isShown && thread !== undefined, fallback: "Could not read the cost" })

  // The landings may fail alone, as without a factory
  const isLoaded = log !== undefined && (landings !== undefined || landingsError !== null)
  if (!row || !isLoaded) return <div className={cn(LIBRARY_CLASS, "flex-col")}>{logError ? <ErrorText className="p-4">{logError}</ErrorText> : <Spinner label="Loading the log" />}</div>

  const openRecord = (target: DocumentTarget, title: string, repo = row.cwd) =>
    void showContent(factoryItemView, { path: itemPath({ brainstormRef: brainstormRef ?? { repo, store: repo }, threadId }, target), title })
  const viewSwitch = brainstormRef && <ViewSwitch label="Show the session's" value={view} onChange={setView} options={VIEWS} {...ROW_SWITCH_CLASSES} />
  if (view === "graph" && brainstormRef) return <FactoryGraphPage brainstormRef={brainstormRef} origin={origin} ownIds={ownIds} isShown={isShown} onOpenItem={openRecord} viewSwitch={viewSwitch} />

  const ownCost = usage?.costUsd ?? null
  const cost = ownCost === null ? null : formatSessionCost(ownCost, waveCost ?? 0)
  const days = logDays(log.entries, log.decisions, landings ?? [], ownPlans)
  const facts = [`Since ${new Date(row.thread.createdAt).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}`, landings?.length ? `${landings.length} landed` : null, cost]
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <LibraryPageHead place={piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)}
        actions={<><IconButton icon={MessageSquare} label="Open the session" className={LIBRARY_ICON_CLASS} onClick={() => openItem(threadItem(row.thread, null))} />{viewSwitch}</>} />
      <LibraryScroll>
        <div className="mx-auto w-full max-w-2xl px-2">
          <h1 className="text-pretty text-lg font-medium leading-snug text-ink">{row.title}</h1>
          <p className="mt-1 text-xs tabular-nums text-ink-faint">{facts.filter(Boolean).join(" · ")}</p>
          <ErrorText className="pt-2">{landingsError ?? logError}</ErrorText>
          <Orchestrators waves={waves} plans={pages.cards} brainstorm={pages.brainstorm} onOpenRecord={openRecord} />
          {days.length === 0 && <div className="-mx-2 pt-6"><LibraryNote>Nothing done yet</LibraryNote></div>}
          {days.map(({ day, events }) => (
            <section key={day} aria-label={day} className="pt-6">
              <h2 className="pb-1.5 text-xs font-medium text-ink-subtle">{day}</h2>
              <ol className="space-y-1">{events.map((event, index) => <Row key={`${event.at}-${index}`} at={event.at}><Event event={event} onOpenRecord={openRecord} /></Row>)}</ol>
            </section>
          ))}
        </div>
      </LibraryScroll>
    </div>
  )
}

function Row({ at, children }: { at: string; children: ReactNode }) {
  return (
    <li className="grid grid-cols-[2.75rem_minmax(0,1fr)]">
      <time dateTime={at} className="pt-1.5 text-[11px] tabular-nums leading-4 text-ink-faint">{new Date(at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}</time>
      {children}
    </li>
  )
}

type OpenRecord = (target: DocumentTarget, title: string, repo?: string) => void

function Event({ event, onOpenRecord }: { event: LogEvent; onOpenRecord: OpenRecord }) {
  if (event.kind === "landing") return <Landing landing={event.landing} onOpenRecord={onOpenRecord} />
  if (event.kind === "plan") return <LandedPlan plan={event.plan} onOpenRecord={onOpenRecord} />
  if (event.kind === "decision") {
    const { question, answer } = event.decision
    return <p className="text-pretty pb-2 pt-1 text-sm leading-snug text-ink-muted">{question} <span className="font-medium text-ink">{answer}</span></p>
  }
  const { status, done } = event.report
  return (
    <div className="pb-2 pt-1">
      <p className="text-pretty text-sm font-medium leading-snug text-ink">{status}</p>
      <div className="mt-1 text-sm text-ink-muted"><LaTeXMarkdown content={done} compact /></div>
    </div>
  )
}

function Landing({ landing: { repo, title, text, wave }, onOpenRecord }: { landing: SessionLanding; onOpenRecord: OpenRecord }) {
  return (
    <Disclosure icon={GitMerge} summary={<ConventionalTitle title={title} />} contentClassName="pb-2 pl-5 text-xs text-ink-muted"
      actions={wave && <IconButton icon={Workflow} label={`Open the wave of ${title}`} className={LIBRARY_ICON_CLASS} onClick={() => onOpenRecord({ documentId: wave.id, tab: OVERVIEW_TAB }, title, repo)} />}>
      <LaTeXMarkdown content={text} compact />
    </Disclosure>
  )
}

/** Unfolds to its specifications, each a way to its text. */
function LandedPlan({ plan, onOpenRecord }: { plan: PlanCard; onOpenRecord: OpenRecord }) {
  const open = (tab: string) => onOpenRecord({ documentId: plan.id, tab }, plan.title)
  return (
    <Disclosure icon={ListChecks} summary={<span className="min-w-0 truncate font-medium text-ink">{plan.title}</span>} contentClassName="pb-2 pl-5"
      actions={<IconButton icon={Workflow} label={`Open the plan ${plan.title}`} className={LIBRARY_ICON_CLASS} onClick={() => open(OVERVIEW_TAB)} />}>
      <ul>{plan.specifications.map(({ specification: { id, title } }) => (
        <li key={id}><button type="button" onClick={() => open(id)} className="py-0.5 text-left text-xs text-ink-muted underline-offset-2 hover:text-ink hover:underline">{title}</button></li>
      ))}</ul>
    </Disclosure>
  )
}
