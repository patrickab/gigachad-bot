// The folder each tab works in, claimed by the surface it shows: a new terminal, for one, starts there.
import { useEffect, useSyncExternalStore } from "react"
import { useEnclosingTabId } from "@/contexts/TabContext"

const directories = new Map<string, string>()
const listeners = new Set<() => void>()

function setDirectory(tabId: string, directory: string | null): void {
  if (directory === null) directories.delete(tabId)
  else directories.set(tabId, directory)
  listeners.forEach((listener) => listener())
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function tabWorkingDirectory(tabId: string): string | undefined {
  return directories.get(tabId)
}

/** `tabWorkingDirectory` that re-renders when it changes. */
export function useWorkingDirectory(tabId: string | null): string | undefined {
  const read = () => (tabId === null ? undefined : directories.get(tabId))
  return useSyncExternalStore(subscribe, read, read)
}

/** Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab. */
export function useTabWorkingDirectory(directory: string | null | undefined): void {
  const tabId = useEnclosingTabId()
  useEffect(() => {
    if (!tabId || !directory) return
    setDirectory(tabId, directory)
    return () => {
      if (directories.get(tabId) === directory) setDirectory(tabId, null)
    }
  }, [tabId, directory])
}
