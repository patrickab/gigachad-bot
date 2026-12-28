// The composer's drawing dialog: a confirmed drawing becomes an attachment, or markdown read from it by the OCR panel.
"use client"

import { useState } from "react"
import { createPortal } from "react-dom"
import { blobToDataUrl } from "@/lib/utils"
import { fetchBytes } from "@/lib/client"
import { useSettings } from "@/contexts/SettingsContext"
import { LazyOCRPanel } from "@/features/editor/LazyOCRPanel"
import type { Attachment } from "@/lib/domain/types"
import { LazyDrawingCanvas } from "./LazyDrawingCanvas"

export type DrawingMode = "attach" | "ocr"

/** Open while `mode` is set: "attach" hands the uploaded drawing to `onAttach`, "ocr" its recognised text to `onUpload` as a markdown file. A failure shows in the dialog, which then stays open. */
export function DrawingAttach({ mode, chatId, slug, onClose, onAttach, onUpload }: {
  mode: DrawingMode | null
  chatId: string
  slug: string | null
  onClose: () => void
  onAttach: (attachment: Attachment) => void
  onUpload: (file: File) => void
}) {
  const { ocrModel } = useSettings()
  const [ocrImage, setOcrImage] = useState<string | null>(null)
  return (
    <>
      {mode && (
        <LazyDrawingCanvas
          chatId={chatId}
          slug={slug}
          onConfirm={async (att) => {
            if (mode === "ocr") setOcrImage(await blobToDataUrl(await fetchBytes(att.url)))
            else onAttach(att)
            onClose()
          }}
          onClose={onClose}
        />
      )}
      {ocrImage && createPortal(
        <div className="fixed inset-0 z-[90]">
          <LazyOCRPanel
            image={ocrImage}
            model={ocrModel}
            onComplete={(output) => {
              setOcrImage(null)
              const blob = new Blob([output], { type: "text/markdown" })
              onUpload(new File([blob], `drawing-ocr-${Date.now()}.md`, { type: "text/markdown" }))
            }}
            onClose={() => setOcrImage(null)}
          />
        </div>,
        document.body,
      )}
    </>
  )
}
