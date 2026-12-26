// A plot the thread's agent showed (tool `show_plot`): drawn in the transcript under its name.
// - Its figure is read once when it is drawn: a part never changes, a better plot is a new part
"use client"

import { useCallback } from "react"
import { ChartSpline } from "lucide-react"
import { PlotElement } from "@/components/content/PlotElement"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchThreadPlot } from "@/lib/client"

function ThreadPlotFigure({ threadId, callId, title }: { threadId: string; callId: string; title: string }) {
  const { value: figure, error } = useLoaded(callId, useCallback((id: string) => fetchThreadPlot(threadId, id), [threadId]))
  if (figure) return <PlotElement figure={figure} name={title} />
  if (error) return <p className="px-1 text-xs text-danger">The plot could not be loaded.</p>
  return <div className="flex h-64 items-center justify-center text-xs text-ink-faint">Loading plot…</div>
}

export function ThreadPlot({ threadId, callId, title }: { threadId: string; callId: string; title: string }) {
  return (
    <figure className="my-2">
      <figcaption className="flex items-center gap-1.5 px-1 text-xs text-ink-muted">
        <ChartSpline size={12} aria-hidden="true" className="shrink-0" />
        <span className="min-w-0 truncate">{title}</span>
      </figcaption>
      <ThreadPlotFigure threadId={threadId} callId={callId} title={title} />
    </figure>
  )
}
