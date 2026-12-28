// The one notice of a workbench: why the latest thing beside the editor did not work.
"use client"

import { useCallback, useState } from "react"

/** Report what went wrong in `source`, null once its next attempt worked. */
export type ReportNotice = (source: string, notice: string | null) => void

export interface WorkbenchNoticeChannel {
  notice: string | null
  report: ReportNotice
}

/** The latest notice wins. Reporting null clears it only when it came from the same source. */
export function useWorkbenchNotice(): WorkbenchNoticeChannel {
  const [shown, setShown] = useState<{ source: string; notice: string } | null>(null)
  const report = useCallback<ReportNotice>((source, notice) => {
    setShown((current) => notice !== null ? { source, notice } : current?.source === source ? null : current)
  }, [])
  return { notice: shown?.notice ?? null, report }
}
