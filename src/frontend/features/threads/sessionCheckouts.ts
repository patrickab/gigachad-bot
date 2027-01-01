// Which checkout, folder and worktree a session belongs to, so that every list on desktop and phone names it alike.
"use client"

import { useResourceOnMount } from "@/hooks/useResource"
import { createResource, fetchPiRepositories, type PiRepository, type SessionRow } from "@/lib/client"
import { isInside, relativeIn, shortPath, trimSlash } from "@/lib/paths"

const NO_REPOSITORIES: PiRepository[] = []

const repositoriesResource = createResource<PiRepository[]>(() => fetchPiRepositories())

/** The host's checkouts, empty until read; `isSettled` once a read answered or failed. */
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean } {
  const { value, error } = useResourceOnMount(repositoriesResource)
  return { repositories: value ?? NO_REPOSITORIES, isSettled: value !== undefined || error !== null }
}

/** The host's checkouts, empty until read. */
export function usePiRepositories(): PiRepository[] {
  return usePiRepositoriesRead().repositories
}

/** The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`. */
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined {
  let best: PiRepository | undefined
  let depth = -1
  for (const repository of repositories) {
    // A server older than this app sends no `worktrees_path`
    const home = [repository.path, repository.worktrees_path].find((folder) => folder && isInside(session.cwd, folder))
    if (home !== undefined && trimSlash(home).length > depth) [best, depth] = [repository, trimSlash(home).length]
  }
  return best
}

/** The factory's numbered worktrees, which sessions take in turns: their name says nothing about a session. */
const FACTORY_FOLDER_NAME = /^(slot|read)-\d+$/

function worktreeName(cwd: string, repository: PiRepository | undefined): string | null {
  if (!repository?.worktrees_path || !isInside(cwd, repository.worktrees_path)) return null
  return relativeIn(repository.worktrees_path, cwd).split("/")[0] || null
}

/** The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory. */
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null {
  const name = worktreeName(session.cwd, repository)
  return name === null || FACTORY_FOLDER_NAME.test(name) ? null : name
}

/** The top folder of the checkout or worktree a session works in, its cwd outside of any. */
export function piSessionCheckout(session: { cwd: string }, repositories: readonly PiRepository[]): string {
  const repository = piSessionRepository(session, repositories)
  if (!repository) return session.cwd
  const worktree = worktreeName(session.cwd, repository)
  return worktree === null ? repository.path : `${trimSlash(repository.worktrees_path)}/${worktree}`
}

/** The folder a session is shown under: the main checkout for one in a worktree, else its cwd. */
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string {
  const repository = piSessionRepository(session, repositories)
  return repository && worktreeName(session.cwd, repository) !== null ? repository.path : session.cwd
}

/** Where a session ran, as a list names it: its checkout and named worktree, else its folder. */
export function piSessionPlace(session: { cwd: string }, repositories: readonly PiRepository[]): string {
  const repository = piSessionRepository(session, repositories)
  if (!repository) return shortPath(session.cwd)
  const worktree = piSessionWorktree(session, repository)
  return worktree ? `${repository.name} · ${worktree}` : repository.name
}

/** Whether the checkout of `row`, or its cwd without one, lies inside `directory`. */
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean {
  return isInside(trimSlash(repository?.path ?? row.cwd), directory)
}

export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[] {
  return rows.filter((row) => isSessionInside(row, piSessionRepository(row, repositories), directory))
}
