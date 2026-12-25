// Streams the LaTeX OCR of an image with a model; a new image or model restarts it, unmount aborts it.
// - The text shows at the pace of the assistants (`createFlush`); a stream that was replaced or unmounted changes nothing any more
// - A failure is the text's last line, an abort is silent
"use client"

import { useEffect, useState } from "react"
import { createFlush } from "@/components/content/AssistantChat"
import { createOCRStream } from "@/lib/client"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { answerText, appendAnswerLine } from "@/lib/answerSegments"
import { errorMessage } from "@/lib/utils"

/**
 * Stream the LaTeX OCR of `image` with `model` into `output`.
 *
 * - A new image or model restarts the stream, the effect cleanup aborts the running one (also on unmount)
 * - `streaming` holds while there is an image and its stream has not ended
 * - `output` leaves out a reasoning model's `<thought>` blocks
 * - Callers may edit `output` with `setOutput`, text still arriving overwrites it, an ended stream no longer does
 */
export function useOcrStream(image: string | null, model: string) {
  const [output, setOutput] = useState("")
  const [ended, setEnded] = useState(false)
  useResetOnChange(image, () => setEnded(false))
  useResetOnChange(model, () => setEnded(false))

  useEffect(() => {
    if (!image) return
    const stream = createOCRStream(image, model)
    let text = ""
    let isCurrent = true
    const { schedule, final: flush } = createFlush(() => { if (isCurrent) setOutput(text) })

    async function read() {
      try {
        for await (const event of stream) {
          if (event.event === "token") {
            text += event.data
            schedule()
          } else if (event.event === "done") {
            break
          } else if (event.event === "error") {
            text = appendAnswerLine(text, `Error: ${event.data}`)
            schedule()
            break
          }
        }
      } catch (error) {
        if ((error as Error).name === "AbortError") return
        text = appendAnswerLine(text, `Error: ${errorMessage(error, "The model call failed")}`)
        schedule()
      } finally {
        flush()
        if (isCurrent) setEnded(true)
      }
    }
    read()

    return () => {
      isCurrent = false
      stream.abort()
    }
  }, [image, model])

  const streaming = image !== null && !ended
  return { output: answerText(output, streaming), setOutput, streaming }
}
