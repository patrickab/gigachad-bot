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

/** A Lumino widget whose body is one of the app's own components, so notebook content reads like every other document. */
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
    // Unmount after the current render pass, React forbids unmounting a root while it renders.
    const root = this.root
    this.root = null
    if (root) queueMicrotask(() => root.unmount())
    super.dispose()
  }
}

/**
 * Markdown of a notebook in `notebookDirectory`, whose relative image paths (`images/a.png`) resolve against that folder.
 * Ranks below the library's own markdown renderer (60), so it takes every `text/markdown` cell and output.
 */
export function appMarkdownFactory(notebookDirectory: string): IRenderMime.IRendererFactory {
  return {
    safe: true,
    mimeTypes: [MARKDOWN],
    defaultRank: 10,
    createRenderer: () => new AppRenderer("gc-nb-markdown", (data) => (
      <LaTeXMarkdown content={String(data[MARKDOWN] ?? "")} imageDirectory={notebookDirectory} />
    )),
  }
}

/**
 * Plotly figures. The library's own renderer stays unused: it stores a PNG in the output, which changes the notebook file.
 * Each figure is a copy, since Plotly writes into the one it shows (a trace hidden by its legend).
 */
export const appPlotFactory: IRenderMime.IRendererFactory = {
  safe: true,
  mimeTypes: [PLOTLY],
  defaultRank: 10,
  createRenderer: () => new AppRenderer("gc-nb-plot", (data) => (
    <PlotElement figure={structuredClone(data[PLOTLY]) as unknown as PlotFigure} />
  )),
}
