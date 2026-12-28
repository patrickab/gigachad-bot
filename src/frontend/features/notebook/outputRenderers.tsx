// Shows markdown and Plotly figures in notebooks with the app's own components.
"use client"

import type { IRenderMime } from "@jupyterlab/rendermime-interfaces"
import { Widget } from "@lumino/widgets"
import type { ReactNode } from "react"
import { createRoot, type Root } from "react-dom/client"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PlotElement } from "@/components/content/PlotElement"
import type { PlotFigure } from "@/lib/domain/types"

const MARKDOWN = "text/markdown"
const PLOTLY = "application/vnd.plotly.v1+json"

/** A Lumino widget that shows a React node. */
class AppRenderer extends Widget implements IRenderMime.IRenderer {
  private root: Root | null = null

  constructor(className: string, private readonly contentOf: (data: IRenderMime.IMimeModel["data"]) => ReactNode) {
    super()
    this.addClass(className)
  }

  async renderModel(model: IRenderMime.IMimeModel): Promise<void> {
    this.root ??= createRoot(this.node)
    this.root.render(this.contentOf(model.data))
  }

  dispose(): void {
    // React forbids unmounting a root while it renders
    const root = this.root
    this.root = null
    if (root) queueMicrotask(() => root.unmount())
    super.dispose()
  }
}

/** The lowest rank wins, the library's own renderers have 60 and more. */
const BEFORE_LIBRARY_RANK = 10

/** Markdown whose relative image paths resolve against `notebookDirectory`. */
export function appMarkdownFactory(notebookDirectory: string): IRenderMime.IRendererFactory {
  return {
    safe: true,
    mimeTypes: [MARKDOWN],
    defaultRank: BEFORE_LIBRARY_RANK,
    createRenderer: () => new AppRenderer("gc-nb-markdown", (data) => (
      <LaTeXMarkdown content={String(data[MARKDOWN] ?? "")} imageDirectory={notebookDirectory} />
    )),
  }
}

// The library's own renderer would store a PNG in the output, which changes the notebook file
export const appPlotFactory: IRenderMime.IRendererFactory = {
  safe: true,
  mimeTypes: [PLOTLY],
  defaultRank: BEFORE_LIBRARY_RANK,
  // A copy: Plotly writes into the figure it shows
  createRenderer: () => new AppRenderer("gc-nb-plot", (data) => (
    <PlotElement figure={structuredClone(data[PLOTLY]) as unknown as PlotFigure} />
  )),
}
