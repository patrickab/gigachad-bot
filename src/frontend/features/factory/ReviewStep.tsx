// The rows a task's timeline and a wave's outcome share: a review, a verdict, a foldable output and the classes of a row.
"use client"

import type { ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { formatCost, formatDuration } from "@/lib/domain/factory"
import { isRejecting, type Severity } from "@/lib/domain/severities"
import { cn } from "@/lib/utils"
import { formatUsage } from "./usage"

export const ROW_CLASS = "flex items-baseline gap-2"
export const KIND_CLASS = "w-14 shrink-0 text-ink-subtle"
export const METER_CLASS = "shrink-0 tabular-nums text-ink-faint"
export const SUMMARY_CLASS = "cursor-pointer text-ink-subtle hover:text-ink"
const OUTPUT_CLASS = "mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-surface-elevated p-2 font-mono text-[10px] text-ink-muted scrollbar-thin"

const REVIEW_FAILURE_LABELS: Record<string, string> = {
  malformed: "malformed verdict",
  aborted: "aborted",
  failed: "failed",
  no_diff: "no diff",
}

/** Why a review ended without a verdict; an unknown `status` as it is. */
export function reviewFailure(status: string): string {
  return REVIEW_FAILURE_LABELS[status] ?? (status || "failed")
}

export function Verdict({ ok, children }: { ok: boolean; children: string }) {
  return <span className={cn("shrink-0", ok ? "text-diff-added" : "text-diff-removed")}>{children}</span>
}

export function OutputDisclosure({ summary, output }: { summary: string; output: string }) {
  return (
    <details className="mt-1">
      <summary className={SUMMARY_CLASS}>{summary}</summary>
      <pre className={OUTPUT_CLASS}>{output}</pre>
    </details>
  )
}

export interface ShownReview {
  model: string | null
  usage: { input: number; output: number; cost: number } | null
  wallMs: number
  isApproved: boolean
  /** The verdict's word: approved, rejected, or why the review failed. */
  outcome: string
  findings: readonly { severity: Severity; file: string; line: number | null; text: string }[]
}

/** A review as a row with `action` at its end, its findings below, unfolded when `open`. */
export function ReviewStep({ review, open, action }: { review: ShownReview; open: boolean; action?: ReactNode }) {
  const { findings, usage } = review
  const count = findings.length
  return (
    <li className="group">
      <div className={ROW_CLASS}>
        <span className={KIND_CLASS}>review</span>
        <span className="min-w-0 flex-1 truncate text-ink-muted">{review.model ?? ""}</span>
        <span className={METER_CLASS}>
          {usage && `${formatUsage(usage)} · ${formatCost(usage.cost)} · `}{formatDuration(review.wallMs)}
        </span>
        <Verdict ok={review.isApproved}>{review.outcome}</Verdict>
        {action}
      </div>
      {count > 0 && (
        <details className="mt-1" open={open}>
          <summary className={SUMMARY_CLASS}>{count} {count === 1 ? "finding" : "findings"}</summary>
          <ul className="mt-1 flex flex-col gap-1.5">
            {findings.map((finding, index) => (
              <li key={index}>
                <div className={ROW_CLASS}>
                  <code className="min-w-0 flex-1 truncate font-mono text-ink-muted">{finding.line === null ? finding.file : `${finding.file}:${finding.line}`}</code>
                  <span className={cn("shrink-0", isRejecting(finding.severity) ? "text-diff-removed" : "text-ink-subtle")}>{finding.severity}</span>
                </div>
                <div className="break-words text-ink-muted"><LaTeXMarkdown content={finding.text} compact /></div>
              </li>
            ))}
          </ul>
        </details>
      )}
    </li>
  )
}
