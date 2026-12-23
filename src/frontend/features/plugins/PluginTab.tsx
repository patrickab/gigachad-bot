// A tab showing one plugin's page: loads it, keeps the plugin running while it is open (`watchPlugin`) and loads it again when its files change.
// - A page that does not load or breaks while rendering shows its error here, the app goes on
// - A reload that fails keeps no old page: its author must see that the edit is broken
"use client"

import { createElement, useCallback, useEffect, useRef, useState, type ComponentType } from "react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { loadPluginPage, watchPlugin } from "@/lib/client"
import { createPluginHost, pageComponent, type PluginHost } from "./hostApi"
import { HtmlPage } from "./HtmlPage"

type LoadedPage = { version: number; host: PluginHost } & ({ component: ComponentType } | { html: string })

export function PluginTab({ slug, name, title }: { slug: string; name: string; title: string }) {
  const [version, setVersion] = useState(0)
  const [page, setPage] = useState<LoadedPage | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const changeListeners = useRef(new Set<() => void>())
  const onChanged = useCallback((listener: () => void) => {
    const listeners = changeListeners.current
    listeners.add(listener)
    return () => { listeners.delete(listener) }
  }, [])

  useEffect(() => {
    const loading = new AbortController()
    loadPluginPage(slug, name, loading.signal).then(({ kind, source }) => {
      if (loading.signal.aborted) return
      const host = createPluginHost(slug, name)
      setPage({ version, host, ...(kind === "html" ? { html: source } : { component: pageComponent(source, host.modules) }) })
      setFailure(null)
    }).catch((cause: unknown) => {
      if (!loading.signal.aborted) setFailure(cause instanceof Error ? cause.message : String(cause))
    })
    return () => loading.abort()
  }, [slug, name, version])

  useEffect(() => watchPlugin(slug, name, (event) => {
    if (event === "reload") setVersion((current) => current + 1)
    else changeListeners.current.forEach((listener) => listener())
  }), [slug, name])
  useEffect(() => page ? onChanged(page.host.refresh) : undefined, [page, onChanged])

  if (failure !== null) return (
    <div role="alert" className="flex h-full flex-col items-center justify-center gap-3 p-6">
      <p className="text-sm text-ink-muted">{title} does not load</p>
      <pre className="max-h-[60%] max-w-full select-text overflow-auto whitespace-pre-wrap font-mono text-xs text-ink-subtle">{failure}</pre>
      <button type="button" onClick={() => setVersion((current) => current + 1)} className="rounded-md px-3 py-1 text-xs text-ink hover:bg-surface focus-visible:outline focus-visible:outline-2">Retry</button>
    </div>
  )
  if (!page) return <LoadingPlaceholder />
  if ("html" in page) return <HtmlPage key={page.version} html={page.html} title={title} host={page.host} onChanged={onChanged} />
  return (
    <ErrorBoundary key={page.version} resetLabel="Reload plugin">
      <div className="h-full overflow-auto px-6 pb-8 pt-2 text-sm text-ink">{createElement(page.component)}</div>
    </ErrorBoundary>
  )
}
