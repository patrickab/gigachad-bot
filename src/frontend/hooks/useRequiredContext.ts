// Reads a context that must have a provider.
"use client"

import { useContext, type Context } from "react"

/** Throws `message` when used outside the provider. */
export function useRequiredContext<T>(context: Context<T | null>, message: string): T {
  const value = useContext(context)
  if (value === null) throw new Error(message)
  return value
}
