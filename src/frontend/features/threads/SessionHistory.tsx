// A session's reports as the user reads them: the news in full, and what they have seen as short lists by topic that unfold to the originals.
"use client"

import type { ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure, StaticRow } from "@/components/ui/Disclosure"
import type { SessionDecision, SessionLog, SessionLogEntry } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { historyOf, type TopicHistory } from "./sessionHistory"

const shortDate = (at: string): string => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })
const counted = (count: number, noun: string): string | null => count === 0 ? null : `${count} ${noun}${count === 1 ? "" : "s"}`

/** The newest of the `reports` in full, the others folded below it. */
export function SessionNews({ reports: [latest, ...others], action }: { reports: SessionLogEntry[]; action?: ReactNode }) {
  if (!latest) return null
  return (
    <>
      <div className="flex items-start justify-between gap-3">
        <h2 className="gc-markdown text-pretty font-semibold">{latest.status}</h2>
        {action}
      </div>
      {latest.done && <div className="mt-1"><LaTeXMarkdown content={latest.done} /></div>}
      {others.length > 0 && <div className="mt-2">{others.map((report) => <Report key={report.at} report={report} />)}</div>}
    </>
  )
}

export function SessionHistory({ log, className }: { log: SessionLog; className?: string }) {
  const topics = historyOf(log)
  if (topics.length === 0) return null
  return <section aria-label="History" className={cn("space-y-5", className)}>{topics.map((topic) => <Topic key={topic.title} topic={topic} />)}</section>
}

function Topic({ topic: { title, lines, updatedAt, reports, decisions } }: { topic: TopicHistory }) {
  const originals = [counted(reports.length, "report"), counted(decisions.length, "decision")].filter(Boolean).join(", ")
  return (
    <article aria-label={title || "Earlier"}>
      <h3 className="flex items-baseline justify-between gap-3 text-sm font-medium text-ink-muted">
        <span className="min-w-0 text-pretty">{title || "Earlier"}</span>
        {title && <time dateTime={updatedAt} className="shrink-0 text-[11px] font-normal tabular-nums text-ink-faint">{shortDate(updatedAt)}</time>}
      </h3>
      {lines.length > 0 && <div className="mt-0.5 text-sm text-ink-muted"><LaTeXMarkdown content={lines.map((line) => `- ${line}`).join("\n")} compact /></div>}
      <Disclosure summary={originals} summaryClassName="text-ink-faint" contentClassName="pb-1 pl-3">
        {reports.map((report) => <Report key={report.at} report={report} />)}
        {decisions.map((decision) => <AnsweredDecision key={decision.code} decision={decision} />)}
      </Disclosure>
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
