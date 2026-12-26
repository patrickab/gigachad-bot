// How a saved visual is told from other documents: by the ending of its file name (`VisualActions.tsx` stores them).

export const PLOT_EXTENSION = ".plot.json"
/** Still Markdown to everything that opens it. */
export const DIAGRAM_EXTENSION = ".diagram.md"

export const isPlotPath = (path: string): boolean => path.endsWith(PLOT_EXTENSION)
export const isDiagramPath = (path: string): boolean => path.endsWith(DIAGRAM_EXTENSION)

/** `name` as the user gave it. */
export const visualTitle = (name: string): string => name.replace(/\.(plot\.json|diagram\.md)$/, "")
