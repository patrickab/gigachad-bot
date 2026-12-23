// What a plugin's `page.tsx` gets from the app: the module `gigachad`, and how its compiled code is run.
// - The exports of `gigachad` are a contract with every written plugin: add, never rename. The skill `skills/gigachad-plugin` documents them
// - `useAction` keeps an action's latest result, shared by every component asking for the same input. `refresh` reads the shown ones again
// - A burst of changes costs at most one more read: a change during a read is answered by one read after it
// - The page runs in the app itself, by the user's choice: only `page.html` is sandboxed (`HtmlPage.tsx`)
import * as React from "react"
import * as jsxRuntime from "react/jsx-runtime"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { DataTable } from "@/components/ui/DataTable"
import { callPluginAction, fileViewerRawUrl } from "@/lib/client"

type Input = Record<string, unknown>

export interface ActionState {
  /** The latest result, kept while it is read again and when that fails; undefined before the first. */
  data: unknown
  /** Why the latest read failed, null when it did not. */
  error: string | null
  loading: boolean
}

interface ActionQuery {
  get: () => ActionState
  subscribe: (listener: () => void) => () => void
  refresh: () => void
}

function createActionQuery(read: () => Promise<unknown>): ActionQuery {
  let state: ActionState = { data: undefined, error: null, loading: true }
  let isReading = false
  let isOutdated = false
  const listeners = new Set<() => void>()
  const update = (next: Partial<ActionState>) => {
    state = { ...state, ...next }
    listeners.forEach((listener) => listener())
  }
  const refresh = () => {
    if (isReading) {
      isOutdated = true
      return
    }
    isReading = true
    if (!state.loading) update({ loading: true })
    read()
      .then((data) => ({ data, error: null }), (cause: unknown) => ({ error: cause instanceof Error ? cause.message : String(cause) }))
      .then((outcome) => {
        isReading = false
        const readAgain = isOutdated && listeners.size > 0
        isOutdated = false
        update({ ...outcome, loading: readAgain })
        if (readAgain) refresh()
      })
  }
  return {
    get: () => state,
    subscribe: (listener) => {
      listeners.add(listener)
      if (listeners.size === 1) refresh()
      return () => { listeners.delete(listener) }
    },
    refresh: () => { if (listeners.size > 0) refresh() },
  }
}

export interface PluginHost {
  /** The modules a page may import. */
  modules: Record<string, unknown>
  callAction: (action: string, input?: Input) => Promise<unknown>
  /** Read every shown action again. */
  refresh: () => void
}

/** The app's side of one open page of plugin `name` in project `slug`. */
export function createPluginHost(slug: string, name: string): PluginHost {
  const queries = new Map<string, ActionQuery>()
  const callAction = (action: string, input?: Input) => callPluginAction(slug, name, action, input)
  const queryOf = (action: string, input: Input) => {
    const key = JSON.stringify([action, input])
    const known = queries.get(key)
    if (known) return known
    const query = createActionQuery(() => callAction(action, input))
    queries.set(key, query)
    return query
  }
  const useAction = (action: string, input: Input = {}) => {
    const query = queryOf(action, input)
    return { ...React.useSyncExternalStore(query.subscribe, query.get), reload: query.refresh }
  }
  return {
    modules: {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      gigachad: { useAction, callAction, Table: DataTable, Markdown: LaTeXMarkdown, fileUrl: (path: string) => fileViewerRawUrl(path) },
    },
    callAction,
    refresh: () => queries.forEach((query) => query.refresh()),
  }
}

/** The component `source` (CommonJS, compiled by the backend) exports as default. Throws what the code throws while loading. */
export function pageComponent(source: string, modules: Record<string, unknown>): React.ComponentType {
  const page: { exports: { default?: unknown } } = { exports: {} }
  const require = (id: string) => {
    if (!Object.hasOwn(modules, id)) throw new Error(`page.tsx cannot import "${id}"`)
    return modules[id]
  }
  new Function("require", "module", "exports", source)(require, page, page.exports)
  if (typeof page.exports.default !== "function") throw new Error("page.tsx has no component as its default export")
  return page.exports.default as React.ComponentType
}
