// Reads a file for a read-only view and again whenever it changes, keeping the last content until the new one is read.
"use client"

import { useCallback, useState } from "react"
import { loadFileViewerText } from "@/lib/client"
import { fileContentOf } from "@/lib/domain/fileContent"
import type { PlotFigure } from "@/lib/domain/types"
import { useFollowFiles } from "./useFollowFiles"
import { useLoaded } from "./useLoaded"
import { useResetOnChange } from "./useResetOnChange"

export type RenderedDocument =
  | { kind: "markdown"; text: string }
  | { kind: "plot"; figure: PlotFigure }

/** The document at `path` as a read-only view renders it. */
export async function loadRenderedDocument(path: string): Promise<RenderedDocument> {
  const text = await loadFileViewerText(path)
  const content = fileContentOf(path, text)
  if (content.kind === "brokenPlot") throw new Error("Malformed plot document")
  return content.kind === "plot" ? content : { kind: "markdown", text }
}

/**
 * What `load(path)` reads of the file, read again on each change unless `isFollowing` is off. `load` must be stable.
 *
 * - `latest` is the last value read of `path`, it also stays when a later read fails
 * - `error` is why the current read failed, else null
 */
export function useFollowedFile<T>(path: string, load: (path: string) => Promise<T>, { isFollowing = true } = {}): { latest: T | null; error: unknown } {
  const [revision, setRevision] = useState(0)
  useFollowFiles(isFollowing ? [path] : [], () => setRevision((current) => current + 1))

  const [latest, setLatest] = useState<{ path: string; value: T } | null>(null)
  const read = useCallback(() => load(path), [path, load])
  const { value, error } = useLoaded(revision, read)
  useResetOnChange(value, (next) => {
    if (next !== undefined) setLatest({ path, value: next })
  })
  return { latest: latest?.path === path ? latest.value : null, error }
}
