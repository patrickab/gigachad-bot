// A session's reports as the user reads them: the news one line each, and what they have seen as short lists by topic that unfold to the originals.
"use client"

import type { ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure, StaticRow } from "@/components/ui/Disclosure"
import type { SessionDecision, SessionLog, SessionLogEntry } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { BulletLine } from "./BulletLine"
import { historyOf, type Handled, type TopicHistory } from "./sessionHistory"

const shortDate = (at: string): string => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })
const counted = (count: number, noun: string): string | null => count === 0 ? null : `${count} ${noun}${count === 1 ? "" : "s"}`

/** The unread `reports`, one line each. */
export function SessionNews({ reports, action, touch = false }: { reports: SessionLogEntry[]; action?: ReactNode; touch?: boolean }) {
  if (reports.length === 0) return null
  return (
    <>
      <div className="flex items-start justify-between gap-3">
        <h3 className="gc-markdown font-semibold">Since your last message</h3>
        {action}
      </div>
      <div className="mt-1.5 flex flex-col gap-0.5">{reports.map(({ at, status, done }) => (
        <article key={at} aria-label={status}>
          <BulletLine name={status} touch={touch} details={done && <LaTeXMarkdown content={done} />}>
            <p className={cn("gc-markdown min-w-0 flex-1 text-pretty px-1", touch && "px-2")}>{status}</p>
          </BulletLine>
        </article>
      ))}</div>
    </>
  )
}

/** The history by topic since the session's last landing, at `landedAt`: what came before belongs to its landing. */
export function SessionHistory({ log, landedAt, className }: { log: SessionLog; landedAt?: string; className?: string }) {
  const topics = historyOf(log, landedAt)
  if (topics.length === 0) return null
  return <section aria-label="History" className={cn("space-y-5", className)}>{topics.map((topic) => <Topic key={topic.title} topic={topic} />)}</section>
}

/** Reports and answered decisions, folded behind their count. Nothing without any. */
export function HandledItems({ handled: { reports, decisions } }: { handled: Handled }) {
  const count = [counted(reports.length, "report"), counted(decisions.length, "decision")].filter(Boolean).join(", ")
  if (!count) return null
  return (
    <Disclosure summary={count} summaryClassName="text-ink-faint" contentClassName="pb-1 pl-3">
      {reports.map((report) => <Report key={report.at} report={report} />)}
      {decisions.map((decision) => <AnsweredDecision key={decision.code} decision={decision} />)}
    </Disclosure>
  )
}

function Topic({ topic }: { topic: TopicHistory }) {
  const { title, lines, updatedAt } = topic
  return (
    <article aria-label={title || "Earlier"}>
      <h3 className="flex items-baseline justify-between gap-3 text-sm font-medium text-ink-muted">
        <span className="min-w-0 text-pretty">{title || "Earlier"}</span>
        {title && <time dateTime={updatedAt} className="shrink-0 text-[11px] font-normal tabular-nums text-ink-faint">{shortDate(updatedAt)}</time>}
      </h3>
      {lines.length > 0 && <div className="mt-0.5 text-sm text-ink-muted"><LaTeXMarkdown content={lines.map((line) => `- ${line}`).join("\n")} compact /></div>}
      <HandledItems handled={topic} />
    </article>
  )
}

function Report({ report: { at, status, done } }: { report: SessionLogEntry }) {
  const summary = <><span className="min-w-0 flex-1 truncate" title={status}>{status}</span><time dateTime={at} className="shrink-0 text-[11px] tabular-nums text-ink-faint">{shortDate(at)}</time></>
  if (!done) return <StaticRow summary={summary} />
  return <Disclosure summary={summary} contentClassName="pb-2 pl-5 text-xs text-ink-muted"><LaTeXMarkdown content={done} compact /></Disclosure>
}

function AnsweredDecision({ decision: { code, question, answer } }: { decision: SessionDecision }) {
  return (
    <Disclosure summary={<span className="min-w-0 truncate">{code} · {answer}</span>} contentClassName="pb-2 pl-5 text-xs text-ink-muted">
      <p className="text-pretty">{question} <span className="font-medium">{answer}</span></p>
    </Disclosure>
  )
}
