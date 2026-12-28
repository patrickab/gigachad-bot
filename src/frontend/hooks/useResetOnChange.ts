// Resets state when a value changes.
"use client"

import { useState } from "react"

/** Call `reset(value)` during render whenever `value` changes. */
export function useResetOnChange<T>(value: T, reset: (value: T) => void): void {
  const [previous, setPrevious] = useState(value)
  if (!Object.is(value, previous)) {
    setPrevious(value)
    reset(value)
  }
}

export function useResetOnOpen(open: boolean, reset: () => void): void {
  useResetOnChange(open, (isOpen) => { if (isOpen) reset() })
}
