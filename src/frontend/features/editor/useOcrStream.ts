// Streams the LaTeX OCR of an image with a model; a new image or model restarts it, unmount aborts it.
// - The text shows at the pace of the assistants (`createFlush`, `lib/chatTurn.ts`); a stream that was replaced or unmounted changes nothing any more
// - A failure is told apart from the text, which keeps what was recognised before it; an abort is silent
"use client"

import { useEffect, useState } from "react"
import { createFlush } from "@/lib/chatTurn"
import { createOCRStream } from "@/lib/client"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { answerText } from "@/lib/answerSegments"
import { errorMessage } from "@/lib/utils"

const UNKNOWN_FAILURE = "The model call failed"
const CUT_OFF = "The answer ended early"

/**
 * Stream the LaTeX OCR of `image` with `model` into `output`.
 *
 * - A new image or model restarts the stream, the effect cleanup aborts the running one (also on unmount)
 * - `streaming` holds while there is an image and its stream has not ended
 * - `error` says why the stream failed or was cut off, null otherwise; `output` then holds the text up to there
 * - `output` leaves out a reasoning model's `<thought>` blocks
 * - Callers may edit `output` with `setOutput`, text still arriving overwrites it, an ended stream no longer does
 */
export function useOcrStream(image: string | null, model: string) {
  const [output, setOutput] = useState("")
  const [ended, setEnded] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const restart = () => {
    setEnded(false)
    setError(null)
  }
  useResetOnChange(image, restart)
  useResetOnChange(model, restart)

  useEffect(() => {
    if (!image) return
    const stream = createOCRStream(image, model)
    let text = ""
    let failure: string | null = CUT_OFF
    let isCurrent = true
    const { schedule, final: flush } = createFlush(() => { if (isCurrent) setOutput(text) })

    async function read() {
      try {
        for await (const event of stream) {
          if (event.event === "token") {
            text += event.data
            schedule()
          } else if (event.event === "done") {
            failure = null
            break
          } else if (event.event === "error") {
            failure = event.data || UNKNOWN_FAILURE
            break
          }
        }
      } catch (cause) {
        const isAbort = (cause as Error).name === "AbortError"
        failure = isAbort ? null : errorMessage(cause, UNKNOWN_FAILURE)
      } finally {
        flush()
        if (isCurrent) {
          setError(failure)
          setEnded(true)
        }
      }
    }
    read()

    return () => {
      isCurrent = false
      stream.abort()
    }
  }, [image, model])

  const streaming = image !== null && !ended
  return { output: answerText(output, streaming), setOutput, streaming, error }
}
