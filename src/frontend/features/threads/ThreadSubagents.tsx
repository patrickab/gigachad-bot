// The report or error of a subagent a thread started.
"use client"

import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useResourceOnMount } from "@/hooks/useResource"
import { subagentReportResource } from "@/lib/client"
import type { Subagent } from "@/lib/domain/threads"

/** Whether there is a report or an error to show. */
export const hasSubagentDetails = ({ state }: Subagent) => state === "completed" || state === "failed"

export function SubagentDetails({ threadId, subagent }: { threadId: string; subagent: Subagent }) {
  if (subagent.state === "failed") return <p className="text-ink-muted">{subagent.error}</p>
  return <SubagentReport threadId={threadId} subagentId={subagent.id} />
}

function SubagentReport({ threadId, subagentId }: { threadId: string; subagentId: string }) {
  const { value: report, error } = useResourceOnMount(subagentReportResource(`${threadId}/${subagentId}`))
  if (error) return <ErrorText>{error}</ErrorText>
  return report === undefined ? null : <LaTeXMarkdown content={report.text} compact />
}
