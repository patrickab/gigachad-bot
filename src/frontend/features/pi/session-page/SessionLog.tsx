// What one session works on and did: what waits for the user, the news and its running orchestrators.
// Its history by topic and what landed stay folded until asked for.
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
import { isWaveFinal } from "@/features/factory/panel/waveTone"
import { usePlanPages } from "@/features/factory/panel/usePlanPages"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { handledBetween, historyOf, newsOf, openDecisionsOf, type Handled } from "@/features/threads/sessionHistory"
import { HandledItems, SessionHistory } from "@/features/threads/SessionHistory"
import { useSessionRows } from "@/features/threads/threadSessions"
import { useRefreshed } from "@/hooks/useRefreshed"
import { fetchThreadUsage } from "@/lib/client"
import { shortPath } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { itemPath } from "../factory/factoryPaths"
import { factoryItemView } from "../factory/snapFactoryView"
import { formatSessionCost } from "../PiTopBar"
import { useThreadWork } from "../useThreadWork"
import { News } from "./News"
import { OpenDecisions } from "./OpenDecisions"
import { Orchestrators } from "./Orchestrators"
import { landedWork, workKey, type LandedWork } from "./sessionLog"
import { leaveOverview } from "./shownOverviews"
import { FACTORY_REFRESH_MS, useSessionLandings } from "./useSessionLandings"
import { useSessionLog } from "./useSessionLog"

const VIEWS = [["work", "Work"], ["graph", "Graph"]] as const
type View = (typeof VIEWS)[number][0]

export function SessionLog({ threadId, isShown, viewSwitch: outerSwitch }: {
  threadId: string
  isShown: boolean
  /** Leads to the views of the page around the log, in place of the log's own graph. */
  viewSwitch?: ReactNode
}) {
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
  const { value: log, error: logError } = useSessionLog(threadId, isShown)
  const { value: landings, error: landingsError } = useSessionLandings(ownIds, isShown && thread !== undefined)
  const { value: usage } = useRefreshed(threadId, (signal) => fetchThreadUsage(threadId, signal),
    { intervalMs: FACTORY_REFRESH_MS, active: isShown && thread !== undefined, fallback: "Could not read the cost" })

  // The landings may fail alone, as without a factory
  const isLoaded = log !== undefined && (landings !== undefined || landingsError !== null)
  if (!row || !isLoaded) return <div className={cn(LIBRARY_CLASS, "flex-col")}>{outerSwitch && <LibraryPageHead actions={outerSwitch} />}{logError ? <ErrorText className="p-4">{logError}</ErrorText> : <Spinner label="Loading the log" />}</div>

  const recordsRef = brainstormRef ?? { repo: row.cwd, store: row.cwd }
  const openRecord = (target: DocumentTarget, title: string, repo = row.cwd) =>
    void showContent(factoryItemView, { path: itemPath({ brainstormRef: brainstormRef ?? { repo, store: repo }, threadId }, target), title })
  const openSession = () => {
    leaveOverview(threadId)
    openItem(threadItem(row.thread, null))
  }
  const viewSwitch = outerSwitch ?? (brainstormRef && <ViewSwitch label="Show the session's" value={view} onChange={setView} options={VIEWS} {...ROW_SWITCH_CLASSES} />)
  if (view === "graph" && brainstormRef) return <FactoryGraphPage brainstormRef={brainstormRef} origin={origin} ownIds={ownIds} isShown={isShown} onOpenItem={openRecord} viewSwitch={viewSwitch} />

  const ownCost = usage?.costUsd ?? null
  const cost = ownCost === null ? null : formatSessionCost(ownCost, waveCost ?? 0)
  const landed = landedWork(landings ?? [], ownPlans)
  const landedAt = landings?.at(0)?.at
  const hasHistory = landed.length > 0 || historyOf(log, landedAt).length > 0
  const news = newsOf(log)
  const isNothingNew = news.length === 0 && openDecisionsOf(log).length === 0 && !waves.some((wave) => !isWaveFinal(wave))
  /** What led to a landing: all since the one before it. */
  const handledUntil = (work: LandedWork): Handled | null => {
    if (work.kind !== "landing" || !landings) return null
    return handledBetween(log, landings[landings.indexOf(work.landing) + 1]?.at, work.at)
  }
  const facts = [`Since ${new Date(row.thread.createdAt).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}`, landings?.length ? `${landings.length} landed` : null, cost]
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <LibraryPageHead place={piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)}
        actions={<><IconButton icon={MessageSquare} label="Open the session" className={LIBRARY_ICON_CLASS} onClick={openSession} />{viewSwitch}</>} />
      <LibraryScroll>
        <div className="mx-auto w-full max-w-2xl px-2">
          <h1 className="text-pretty text-lg font-medium leading-snug text-ink">{row.title}</h1>
          <p className="mt-1 text-xs tabular-nums text-ink-faint">{facts.filter(Boolean).join(" · ")}</p>
          <ErrorText className="pt-2">{landingsError ?? logError}</ErrorText>
          <OpenDecisions threadId={threadId} brainstormRef={recordsRef} log={log} className="pt-5" />
          <News threadId={threadId} reports={news} className="pt-5" />
          <Orchestrators waves={waves} plans={pages.cards} brainstorm={pages.brainstorm} onOpenRecord={openRecord} />
          {isNothingNew && <div className="-mx-2 pt-6"><LibraryNote>{hasHistory ? "Nothing new" : "Nothing done yet"}</LibraryNote></div>}
          {hasHistory && (
            <Disclosure summary="History" className="pt-5" summaryClassName="text-sm font-medium" contentClassName="space-y-5 pt-2 pl-3">
              <SessionHistory log={log} landedAt={landedAt} />
              {landed.length > 0 && <section aria-label="Landed">{landed.map((work) => <Landed key={workKey(work)} work={work} handled={handledUntil(work)} onOpenRecord={openRecord} />)}</section>}
            </Disclosure>
          )}
        </div>
      </LibraryScroll>
    </div>
  )
}

type OpenRecord = (target: DocumentTarget, title: string, repo?: string) => void

const Landed = ({ work, handled, onOpenRecord }: { work: LandedWork; handled: Handled | null; onOpenRecord: OpenRecord }) =>
  work.kind === "landing" ? <Landing landing={work.landing} handled={handled} onOpenRecord={onOpenRecord} /> : <LandedPlan plan={work.plan} onOpenRecord={onOpenRecord} />

function Landing({ landing: { repo, title, text, wave }, handled, onOpenRecord }: { landing: SessionLanding; handled: Handled | null; onOpenRecord: OpenRecord }) {
  return (
    <Disclosure icon={GitMerge} summary={<ConventionalTitle title={title} />} contentClassName="pb-2 pl-5 text-xs text-ink-muted"
      actions={wave && <IconButton icon={Workflow} label={`Open the wave of ${title}`} className={LIBRARY_ICON_CLASS} onClick={() => onOpenRecord({ documentId: wave.id, tab: OVERVIEW_TAB }, title, repo)} />}>
      <LaTeXMarkdown content={text} compact />
      {handled && <HandledItems handled={handled} />}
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
