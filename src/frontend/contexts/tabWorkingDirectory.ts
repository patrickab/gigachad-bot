// The folder each tab works in, claimed by the surface it shows: a new terminal, for one, starts there.
import { useEffect, useSyncExternalStore } from "react"
import { useEnclosingTabId } from "@/contexts/TabContext"
import { createStore } from "@/lib/store"

const directories = createStore<ReadonlyMap<string, string>>(new Map())

function setDirectory(tabId: string, directory: string | null): void {
  const next = new Map(directories.get())
  if (directory === null) next.delete(tabId)
  else next.set(tabId, directory)
  directories.set(next)
}

export function tabWorkingDirectory(tabId: string): string | undefined {
  return directories.get().get(tabId)
}

/** `tabWorkingDirectory` that re-renders when it changes. */
export function useWorkingDirectory(tabId: string | null): string | undefined {
  const read = () => (tabId === null ? undefined : tabWorkingDirectory(tabId))
  return useSyncExternalStore(directories.subscribe, read, read)
}

/** Makes `directory` the enclosing tab's working directory while the caller is mounted; nothing outside a tab. */
export function useTabWorkingDirectory(directory: string | null | undefined): void {
  const tabId = useEnclosingTabId()
  useEffect(() => {
    if (!tabId || !directory) return
    setDirectory(tabId, directory)
    return () => {
      if (tabWorkingDirectory(tabId) === directory) setDirectory(tabId, null)
    }
  }, [tabId, directory])
}
