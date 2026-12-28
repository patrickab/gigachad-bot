// The live LaTeX text recognition of an image: the text as it arrives and why it failed.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { createFlush } from "@/lib/chatTurn"
import { createOCRStream } from "@/lib/client"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { answerText } from "@/lib/answerSegments"
import { errorMessage } from "@/lib/utils"

const UNKNOWN_FAILURE = "The model call failed"
const CUT_OFF = "The answer ended early"

/**
 * Stream the LaTeX OCR of `image` with `model` into `output`; a new image or model restarts it.
 *
 * - `error` says why the stream failed or was cut off, `output` then holds the text up to there
 * - Text still arriving overwrites edits made with `setOutput`
 * - `stop` ends the stream, after which `output` no longer changes by itself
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
  const stopStreamRef = useRef(() => {})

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

    const stopStream = () => {
      isCurrent = false
      stream.abort()
    }
    stopStreamRef.current = stopStream
    return stopStream
  }, [image, model])

  const stop = useCallback(() => {
    stopStreamRef.current()
    setEnded(true)
  }, [])

  const streaming = image !== null && !ended
  return { output: answerText(output, streaming), setOutput, streaming, error, stop }
}
