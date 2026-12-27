// The notebook editor: JupyterLab's notebook panel wired to this app's file, kernel, theme and toolbar.
// - Each mounted editor has a random id of its own, its key in the library's page-wide store: two editors of one tab, also of one file, never act on each other
// - The library also names its session on the Jupyter Server after that id, one session per name: an id that repeats in another
//   window or after a reload (`useId`) would take over a session there
// - `webpackGlobals` comes before the library, else it throws while loading
// Works with ./useNotebookFile (content), ./useNotebookKernel (kernel), ./NotebookToolbar and ./notebookTextStore (Neovim).
"use client"

import "./webpackGlobals"
import { JupyterReactTheme, Notebook, NotebookCommandIds, notebookStore } from "@datalayer/jupyter-react"
import type { INotebookContent } from "@jupyterlab/nbformat"
import type { NotebookModel } from "@jupyterlab/notebook"
import type { ServiceManager, Session } from "@jupyterlab/services"
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { useEventListener } from "@/hooks/useEventListener"
import { usePaletteKey } from "@/hooks/usePaletteKey"
import { useThemeName } from "@/hooks/useThemeName"
import { dirName } from "@/lib/paths"
import { cancelInteraction, interactionPainted } from "@/lib/perf"
import { appMarkdownFactory, appPlotFactory } from "./outputRenderers"
import type { NotebookTextStore } from "./notebookTextStore"
import { NotebookToolbar } from "./NotebookToolbar"
import { createNotebookServiceManager } from "./serviceManager"
import { NOTEBOOK_EDITOR_EXTENSIONS } from "./syntaxHighlight"
import { useNotebookFile } from "./useNotebookFile"
import type { SharedNotebookLike } from "./notebookSync"
import { useNotebookKernel } from "./useNotebookKernel"
import "./notebook-theme.css"

/** Ctrl or Cmd+S inside `root` saves through the file API: the library's own save command talks to a Jupyter contents API this app does not expose. */
function useSaveShortcut(root: React.RefObject<HTMLElement | null>, save: () => Promise<unknown>) {
  useEventListener("window", "keydown", (event) => {
    if (event.key.toLowerCase() !== "s" || !(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) return
    if (!(event.target instanceof Node) || !root.current?.contains(event.target)) return
    event.preventDefault()
    event.stopPropagation()
    void save()
  }, { capture: true })
}

/** Jupyter's web components read their colors again only when this attribute is written, also with the same value. */
function useJupyterPalette() {
  const paletteKey = usePaletteKey()
  useEffect(() => {
    const name = document.body.getAttribute("data-jp-theme-name")
    if (name !== null) document.body.setAttribute("data-jp-theme-name", name)
  }, [paletteKey])
}

/** One service manager per editor. It polls the proxy, so it is disposed when the editor goes, unless React's development remount brings the editor straight back. */
function useNotebookServiceManager(): ServiceManager {
  const [manager] = useState(() => createNotebookServiceManager())
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      setTimeout(() => { if (!mounted.current) manager.dispose() }, 0)
    }
  }, [manager])
  return manager
}

/** Make the cell at `index` of the notebook `notebookId` active, scroll it into view and run it, without taking the focus. */
function runCellOf(notebookId: string, index: number) {
  const adapter = notebookStore.getState().notebooks.get(notebookId)?.adapter
  if (!adapter || index >= adapter.notebook.widgets.length) return
  adapter.notebook.activeCellIndex = index
  adapter.notebook.deselectAll()
  void adapter.notebook.scrollToItem(index, "auto")
  void adapter.commands.execute(NotebookCommandIds.run)
}

/** One notebook of the file at `path`: JupyterLab's notebook panel on this app's file, kernel and theme. Its model is bound into `textStore` for Neovim. */
export function NotebookEditor({ path, textStore }: { path: string; textStore: NotebookTextStore }) {
  const [notebookId] = useState(() => crypto.randomUUID())
  const file = useNotebookFile(path)
  const kernel = useNotebookKernel(path, file.initial !== null)
  const theme = useThemeName()
  useJupyterPalette()
  const notebookDirectory = dirName(path)
  const renderers = useMemo(() => [appMarkdownFactory(notebookDirectory), appPlotFactory], [notebookDirectory])
  const rootRef = useRef<HTMLDivElement>(null)
  const serviceManager = useNotebookServiceManager()
  useSaveShortcut(rootRef, file.save)

  // The library reads `nbformat` once per model: `initial` never changes, later file changes reach the open model through `bindModel`.
  const initial = file.initial as unknown as INotebookContent | null

  const fileRef = useRef(file)
  useEffect(() => { fileRef.current = file })
  const modelRef = useRef<NotebookModel | null>(null)
  const [shared, setShared] = useState<SharedNotebookLike | null>(null)
  const onModel = useCallback((model: NotebookModel | null) => {
    modelRef.current = model
    const next = model ? model.sharedModel as unknown as SharedNotebookLike : null
    fileRef.current.bindModel(next)
    setShared(next)
  }, [])
  const hasModel = shared !== null
  useEffect(() => {
    if (file.error) cancelInteraction("open_file")
    else if (hasModel) interactionPainted("open_file", "shown", { key: path })
  }, [file.error, hasModel, path])
  useEffect(() => (shared ? textStore.bind(shared, () => fileRef.current.save(), (index) => runCellOf(notebookId, index)) : undefined), [shared, textStore, notebookId])

  const sessionRef = useRef<Session.ISessionConnection | undefined>(undefined)
  const onSession = useCallback((session: Session.ISessionConnection | undefined) => { sessionRef.current = session }, [])

  const { select, kernelName } = kernel
  const startKernelOf = useCallback(async (name: string) => {
    // The backend replaces the kernel under the open session, which the server then drops: end the session first so the library starts a fresh one on the new kernel.
    await sessionRef.current?.shutdown().catch(() => {})
    const spec = await select(name)
    // The choice lives in the notebook, the file hook saves it with the next change.
    if (spec) modelRef.current?.sharedModel.setMetadata("kernelspec", { name: spec.name, display_name: spec.display_name, language: spec.language })
  }, [select])
  const selectKernel = useCallback(async (name: string) => {
    if (name !== kernelName) await startKernelOf(name)
  }, [startKernelOf, kernelName])
  // A kernel that died, or that the Jupyter server lost (it restarts with the backend), cannot restart: a new one of the same spec takes its place.
  const restartKernel = useCallback(async () => {
    const running = sessionRef.current?.kernel
    if (running && running.status !== "dead") {
      try {
        await running.restart()
        return
      } catch { /* gone from the server: start a new one */ }
    }
    if (kernelName) await startKernelOf(kernelName)
  }, [startKernelOf, kernelName])

  if (file.error) return <LoadFailure message={file.error} onRetry={file.reload} />

  return (
    <div ref={rootRef} className="flex h-full min-h-0 flex-col bg-page">
      <NotebookToolbar
        notebookId={notebookId}
        specs={kernel.specs}
        kernelName={kernel.kernelName}
        kernelFailed={kernel.error !== null}
        onSelectKernel={(name) => void selectKernel(name)}
        onRestartKernel={() => void restartKernel()}
      />
      <div className="relative min-h-0 flex-1">
        <ErrorText className="absolute inset-x-0 top-0 z-10 bg-page px-6 py-1.5 text-center">{kernel.error ?? file.saveError}</ErrorText>
        {initial ? (
          <div className="gc-nb absolute inset-0">
            <JupyterReactTheme colormode={theme} useBaseStyles={false} backgroundColor="var(--page)">
              <Notebook
                id={notebookId}
                nbformat={initial}
                serviceManager={serviceManager}
                kernelId={kernel.kernelId ?? undefined}
                renderers={renderers}
                editorExtensions={NOTEBOOK_EDITOR_EXTENSIONS}
                cellSidebarMargin={0}
                height="100%"
                maxHeight="100%"
                onNotebookModelChanged={onModel}
                onSessionConnection={onSession}
              />
            </JupyterReactTheme>
          </div>
        ) : <LoadingPlaceholder />}
      </div>
    </div>
  )
}
