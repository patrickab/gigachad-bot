// Read-only body of a document window on the canvas: a markdown note or a Plotly figure. It follows the file and keeps
// the last content until the new one is there.
"use client"

import { HostScaleContext } from "@/contexts/HostScaleContext"
import { withoutToolHeading } from "@/lib/domain/fileContent"
import { errorMessage } from "@/lib/utils"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PlotElement } from "@/components/content/PlotElement"
import { PictureHost } from "@/components/diagram/PictureHost"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { loadRenderedDocument, useFollowedFile } from "@/hooks/useFollowedFile"
import { isToolArtifact } from "@/features/editor/useEditorView"

export function CanvasDocumentAttachment({ path, isGuest, hostScale, plotFrame }: {
  path: string
  /** A share link's visitor may not follow the file. */
  isGuest: boolean
  hostScale: number
  /** Layout width (px) and CSS scale for a plot; null renders it at its window size (fullscreen). */
  plotFrame: { width: number; scale: number } | null
}) {
  const { latest: document, error } = useFollowedFile(path, loadRenderedDocument, { isFollowing: !isGuest })
  // A failed read shows only while nothing else does: a file caught half written is read again once it is complete
  if (!document) {
    if (error === null) return <LoadingPlaceholder size="fill" />
    return <div className="flex h-full items-center justify-center px-3 text-center text-[10px] text-ink-faint">{errorMessage(error, "Failed to load document")}</div>
  }
  if (document.kind === "plot") {
    if (!plotFrame) return <div className="h-full overflow-auto p-2"><PlotElement figure={document.figure} /></div>
    return (
      <div className="relative h-full overflow-hidden">
        <div
          className="overflow-auto p-2"
          style={{
            width: plotFrame.width,
            height: `${100 / plotFrame.scale}%`,
            transform: `scale(${plotFrame.scale})`,
            transformOrigin: "top left",
          }}
        >
          <PlotElement figure={document.figure} />
        </div>
      </div>
    )
  }
  // A generated diagram fills the window and magnifies with the canvas, one inside an ordinary note stays in its text
  const isArtifact = isToolArtifact(path, document.text)
  return <PictureHost isFilled={isArtifact} className="h-full overflow-auto p-3 text-[12px]"><HostScaleContext.Provider value={isArtifact ? hostScale : 1}><LaTeXMarkdown content={withoutToolHeading(document.text)} /></HostScaleContext.Provider></PictureHost>
}
