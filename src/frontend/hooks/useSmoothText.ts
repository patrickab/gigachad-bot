// Shows streamed text growing steadily instead of in jumps.
"use client"

import { useEffect, useRef, useState } from "react"
import { useReducedMotion } from "framer-motion"

/** About the time between two updates the engine sends of a message, so the text has caught up when the next arrives. */
const CATCH_UP_MS = 250
const STEP_MS = 40
/** Every step renders the whole text anew, too costly for a longer one. */
const MAX_SMOOTH_CHARS = 20_000

/**
 * `text`, growing steadily while it streams in.
 * It shows at once when first seen, when very long, when it changed other than by growing, and under reduced motion.
 */
export function useSmoothText(text: string): string {
  const reduceMotion = useReducedMotion() === true
  const [shown, setShown] = useState(text)
  const target = useRef(text)
  useEffect(() => { target.current = text }, [text])
  const isBehind = shown !== text && text.startsWith(shown) && text.length <= MAX_SMOOTH_CHARS && !reduceMotion
  if (!isBehind && shown !== text) setShown(text)
  useEffect(() => {
    if (!isBehind) return
    const timer = setInterval(() => setShown((current) => grown(current, target.current)), STEP_MS)
    return () => clearInterval(timer)
  }, [isBehind])
  return isBehind ? shown : text
}

function grown(shown: string, text: string): string {
  if (!text.startsWith(shown)) return text
  const step = Math.max(2, Math.ceil(((text.length - shown.length) * STEP_MS) / CATCH_UP_MS))
  let end = Math.min(text.length, shown.length + step)
  // Cutting a surrogate pair in half would show a broken character
  const isInsidePair = /[\uDC00-\uDFFF]/.test(text[end] ?? "")
  if (isInsidePair) end += 1
  return text.slice(0, end)
}
