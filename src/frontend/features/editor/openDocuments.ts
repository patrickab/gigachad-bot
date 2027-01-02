// The open document editors and what they hold unsaved. Whatever ends, moves or replaces an editor first saves here, by the document's path: that also saves every editor shown inside that document.
import { createContext, createElement, useCallback, useContext, useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { isPathOfProject } from "@/lib/domain/workbench"

interface OpenEditor {
  /** The path of its document and of everything around it. */
  paths: readonly string[]
  save: () => Promise<boolean>
}

const editors = new Set<OpenEditor>()

const EnclosingPathsContext = createContext<readonly string[]>([])

/** Counts every editor in `children` as shown inside the document at `path`, which may also be the id of a tab or canvas window. */
export function EnclosingDocument({ path, children }: { path: string; children: ReactNode }) {
  const outerPaths = useContext(EnclosingPathsContext)
  const paths = useMemo(() => [...outerPaths, path], [outerPaths, path])
  return createElement(EnclosingPathsContext.Provider, { value: paths }, children)
}

/** Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why. */
export function useSavesOnMove(path: string, save: () => Promise<boolean>) {
  const enclosingPaths = useContext(EnclosingPathsContext)
  const saveNow = useEffectEvent(save)
  // Before the passive effects, in which `useNeovimInEditor` looks for the editor
  useLayoutEffect(() => {
    const editor = { paths: [...enclosingPaths, path], save: () => saveNow() }
    editors.add(editor)
    return () => { editors.delete(editor) }
  }, [path, enclosingPaths])
}

function saveEditorsOf(isSaved: (path: string) => boolean): Promise<boolean> | null {
  const open = [...editors].filter(({ paths }) => paths.some(isSaved))
  if (open.length === 0) return null
  return Promise.all(open.map(({ save }) => save())).then((saved) => saved.every(Boolean))
}

/** `saveOpenDocument`, but null without an open editor, so that leaving can start at once. */
export function saveIfOpen(path: string): Promise<boolean> | null {
  return saveEditorsOf((open) => open === path)
}

/** `saveIfOpen` of several documents. */
export function saveIfAnyOpen(paths: readonly string[]): Promise<boolean> | null {
  return saveEditorsOf((open) => paths.includes(open))
}

/** Save what the open editors of `path` and those inside it hold unsaved. False when one could not: the document then has to stay where it is. */
export async function saveOpenDocument(path: string): Promise<boolean> {
  return await saveIfOpen(path) ?? true
}

/** `saveOpenDocument` of every document a rename of project `slug` moves. Null without an open one, so the rename can start at once. */
export function saveProjectDocuments(slug: string): Promise<boolean> | null {
  return saveEditorsOf((path) => isPathOfProject(path, slug))
}

/**
 * A function that runs `leave`, which ends the editors of the document at `path`, once they are saved, and answers its result.
 *
 * - Without an open editor `leave` runs at once
 * - It does not run, and the answer is null, when a save is refused, whose editor shows why, or when meanwhile the view went on to another document, went away or was asked to leave again
 */
export function useLeaveOnceSaved(path: string | undefined) {
  const shownPath = useRef<string | undefined>(undefined)
  useLayoutEffect(() => {
    shownPath.current = path
    return () => { shownPath.current = undefined }
  }, [path])
  const lastRequest = useRef(0)
  return useCallback(async <Result>(leave: () => Result): Promise<Result | null> => {
    const left = shownPath.current
    if (left === undefined) return null
    const request = ++lastRequest.current
    const saving = saveIfOpen(left)
    if (saving) {
      const isSaved = await saving
      const hasMovedOn = shownPath.current !== left || request !== lastRequest.current
      if (!isSaved || hasMovedOn) return null
    }
    return leave()
  }, [])
}

/**
 * Whether the editor of `path` runs in Neovim. It follows a changed setting, whoever changed it, once `useSavesOnMove` stored the text.
 * A refused save keeps the editor as it is until the setting changes again or the document is opened anew.
 */
export function useNeovimInEditor(path: string): boolean {
  const isWanted = useNeovimSetting().enabled
  const [isOn, setOn] = useState(isWanted)
  const save = useEffectEvent(() => saveOpenDocument(path))
  useEffect(() => {
    if (isWanted === isOn) return
    let isOutdated = false
    void save().then((isSaved) => { if (isSaved && !isOutdated) setOn(isWanted) })
    return () => { isOutdated = true }
  }, [isWanted, isOn])
  return isOn
}
