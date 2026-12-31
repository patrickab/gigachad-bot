// The graphs of the repositories' maps, shared by the tree, the drawing and the pages, and read again while one of them is on screen.
"use client"

import { useEffect } from "react"
import { useStore } from "@/hooks/useStore"
import { readRepoMapGraph } from "@/lib/client"
import type { MapGraph } from "@/lib/domain/repoMap"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"

const MIN_RELOAD_PAUSE_MS = 10_000
/** A large map is read less often than a small one. */
const RELOAD_PAUSE_PER_READ_DURATION = 10

export interface RepoGraph {
  graph: MapGraph | null
  /** Why the last read failed, null after one that succeeded. */
  error: string | null
}

interface Follower {
  /** Mounted, on screen or not: they hold the graph. */
  viewerCount: number
  /** On screen: only for them it is read again. */
  shownViewerCount: number
  isReading: boolean
  revision: string | null
  timer?: ReturnType<typeof setTimeout>
}

const NOT_LOADED: RepoGraph = { graph: null, error: null }
const graphs = createStore<Readonly<Record<string, RepoGraph>>>({})
const followers = new Map<string, Follower>()

function setGraph(repository: string, change: Partial<RepoGraph>) {
  const current = graphs.get()[repository] ?? NOT_LOADED
  graphs.set({ ...graphs.get(), [repository]: { ...current, ...change } })
}

async function readAndRepeat(repository: string, follower: Follower) {
  const isCurrent = () => followers.get(repository) === follower
  const startMs = performance.now()
  clearTimeout(follower.timer)
  follower.isReading = true
  try {
    const answer = await readRepoMapGraph(repository, follower.revision)
    if (!isCurrent()) return
    if (answer !== null) follower.revision = answer.revision
    setGraph(repository, answer === null ? { error: null } : { graph: answer.value, error: null })
  } catch (error) {
    if (!isCurrent()) return
    setGraph(repository, { error: errorMessage(error, "unknown error") })
  }
  follower.isReading = false
  if (follower.shownViewerCount === 0) return
  const pauseMs = Math.max(MIN_RELOAD_PAUSE_MS, RELOAD_PAUSE_PER_READ_DURATION * (performance.now() - startMs))
  follower.timer = setTimeout(() => void readAndRepeat(repository, follower), pauseMs)
}

/** Holds the graph for one viewer. Returns what ends it. The last graph and its revision end with the last viewer: it holds megabytes. */
function followGraph(repository: string): () => void {
  let follower = followers.get(repository)
  if (!follower) {
    follower = { viewerCount: 0, shownViewerCount: 0, isReading: false, revision: null }
    followers.set(repository, follower)
  }
  const followed = follower
  followed.viewerCount += 1
  return () => {
    followed.viewerCount -= 1
    if (followed.viewerCount > 0) return
    clearTimeout(followed.timer)
    followers.delete(repository)
    graphs.set(Object.fromEntries(Object.entries(graphs.get()).filter(([name]) => name !== repository)))
  }
}

/** Reads the held graph at once and again until the returned function ran for every viewer on screen. */
function showGraph(repository: string): () => void {
  const follower = followers.get(repository)!
  follower.shownViewerCount += 1
  if (follower.shownViewerCount === 1 && !follower.isReading) void readAndRepeat(repository, follower)
  return () => {
    follower.shownViewerCount -= 1
    if (follower.shownViewerCount === 0) clearTimeout(follower.timer)
  }
}

/** The graph of `repository`, kept while mounted and kept current while `isShown`. */
export function useRepoGraph(repository: string, isShown: boolean): RepoGraph {
  useEffect(() => followGraph(repository), [repository])
  // After the effect above, which makes the follower
  useEffect(() => isShown ? showGraph(repository) : undefined, [repository, isShown])
  return useStore(graphs, (current) => current[repository] ?? NOT_LOADED)
}
