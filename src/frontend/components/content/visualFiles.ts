// Tells saved plots and diagrams from other documents by the ending of their file name.

export const PLOT_EXTENSION = ".plot.json"
export const DIAGRAM_EXTENSION = ".diagram.md"

export const isPlotPath = (path: string): boolean => path.endsWith(PLOT_EXTENSION)
export const isDiagramPath = (path: string): boolean => path.endsWith(DIAGRAM_EXTENSION)

/** The file name without the ending of a visual. */
export const visualTitle = (name: string): string => name.replace(/\.(plot\.json|diagram\.md)$/, "")
