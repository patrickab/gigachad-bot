// The factory's notices that woke a thread (`contextInjected` items of its tool server, read by `lib/domain/factoryNotices.ts`).
// - Closed: one line, however many notices came in a row. Open: each notice with its facts, its reason and its text as Markdown
// - Several notices open to one line each, so a long question does not bury the others
// - A notice being read stays open when the next one joins its row: one and several share the outer `Disclosure`
// - A merged wave's summary is for the user: it stands below the row, open or closed, and never inside it
// Used by `ThreadTranscript` (neighbouring items as one row, `WaveSummary` in a collapsed turn), the phone's transcript
// (`FactoryNoticeBody`, `WaveSummaries`) and `FactoryCard` (`WaveSummary`).
"use client"

import { useRef, useState } from "react"
import { Factory } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { factoryNoticesLabel, hasWaveSummary, type FactoryNotice } from "@/lib/domain/factoryNotices"
import { cn } from "@/lib/utils"
import { holdInPlace } from "./PrunedContext"

/** A merged wave's summary, whole; `title` names the wave where no row above does. */
export function WaveSummary({ title, text }: { title?: string; text: string }) {
  return (
    <div className="min-w-0 pb-2 pl-5">
      {title && <p className="break-words text-xs text-ink-subtle">{title}</p>}
      <LaTeXMarkdown content={text} compact />
    </div>
  )
}

/** The summaries among `notices`, for below their row. */
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] }) {
  const isSingle = notices.length === 1
  return notices.filter(hasWaveSummary).map((notice, index) => <WaveSummary key={index} title={isSingle ? undefined : notice.title} text={notice.body} />)
}

/** What a notice says beyond its title and a merged wave's summary. */
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice }) {
  const facts = [...notice.facts, ...(notice.id ? [notice.id] : [])]
  return (
    <div className="flex min-w-0 flex-col gap-1 pb-2 text-xs text-ink-muted">
      {facts.length > 0 && <p className="text-ink-subtle">{facts.join(" · ")}</p>}
      {notice.rows.map((row) => (
        <p key={row.label} className="break-words"><span className="text-ink-subtle">{row.label}</span> {row.text}</p>
      ))}
      {notice.body && !hasWaveSummary(notice) && <LaTeXMarkdown content={notice.body} compact />}
    </div>
  )
}

/** The headline of a row: cut to one line while closed, whole while open. */
const ROW_CLASS = "group aria-expanded:h-auto aria-expanded:min-h-7"

function Summary({ title, facts, needsAttention }: { title: string; facts: readonly string[]; needsAttention: boolean }) {
  return (
    <>
      <span className={cn("min-w-0 truncate group-aria-expanded:whitespace-normal", needsAttention && "text-ink")}>{title}</span>
      {facts.length > 0 && <span className="shrink-0 text-ink-subtle">{facts.join(" · ")}</span>}
    </>
  )
}

/** Only what tells one notice from the next at a glance: progress and cost. */
const glanceFacts = (notice: FactoryNotice) => notice.facts.filter((fact) => /^\$|^\d+\/\d+ /.test(fact))

function NoticeRow({ notice, defaultOpen }: { notice: FactoryNotice; defaultOpen: boolean }) {
  return (
    <Disclosure defaultOpen={defaultOpen} summary={<Summary title={notice.title} facts={glanceFacts(notice)} needsAttention={notice.needsAttention} />} summaryClassName={ROW_CLASS} contentClassName="pl-5">
      <FactoryNoticeBody notice={notice} />
    </Disclosure>
  )
}

export function FactoryNoticeRows({ notices }: { notices: readonly FactoryNotice[] }) {
  const root = useRef<HTMLDivElement>(null)
  const [isFirstRead, setIsFirstRead] = useState(false)
  const isSingle = notices.length === 1
  return (
    <>
      <div ref={root} className="my-1" data-factory-notices onClickCapture={() => { if (root.current) holdInPlace(root.current) }}>
        <Disclosure
          icon={Factory}
          summary={<Summary title={factoryNoticesLabel(notices)} facts={isSingle ? glanceFacts(notices[0]) : []} needsAttention={notices.some((notice) => notice.needsAttention)} />}
          onOpenChange={(open) => setIsFirstRead(open && isSingle)}
          summaryClassName={ROW_CLASS}
          contentClassName="pl-5"
        >
          {isSingle
            ? <FactoryNoticeBody notice={notices[0]} />
            : notices.map((notice, index) => <NoticeRow key={index} notice={notice} defaultOpen={index === 0 && isFirstRead} />)}
        </Disclosure>
      </div>
      <WaveSummaries notices={notices} />
    </>
  )
}
