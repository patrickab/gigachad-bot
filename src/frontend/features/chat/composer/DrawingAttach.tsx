// The drawing attach dialog: a confirmed drawing becomes a chat attachment, or goes to the OCR panel as an image.
"use client"

import { useState } from "react"
import { createPortal } from "react-dom"
import { blobToDataUrl } from "@/lib/utils"
import { fetchBytes } from "@/lib/client"
import { useSettings } from "@/contexts/SettingsContext"
import { LazyOCRPanel } from "@/features/editor/LazyOCRPanel"
import type { Attachment } from "@/lib/domain/types"
import { LazyDrawingCanvas } from "./LazyDrawingCanvas"

/** What a confirmed drawing becomes: the image itself, or the markdown the OCR panel reads from it. */
export type DrawingMode = "attach" | "ocr"

/**
 * The composer's drawing flow while `mode` is set, plus the OCR panel an "ocr" drawing opens.
 *
 * - "attach" hands the uploaded drawing to `onAttach`
 * - "ocr" opens the drawing in the OCR panel, whose confirmed output goes to `onUpload` as a markdown file
 */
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
          onConfirm={(att) => {
            onClose()

            // OCR drawings go to the OCR panel instead of being attached directly
            if (mode === "ocr") {
              fetchBytes(att.url)
                .then(blobToDataUrl)
                .then(setOcrImage)
                .catch(() => {})
            } else {
              onAttach(att)
            }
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
