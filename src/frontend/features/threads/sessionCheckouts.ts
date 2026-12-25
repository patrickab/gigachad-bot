// Which checkout, folder and worktree a session belongs to, and the checkouts under `~/git` these rules read.
// - Shared by the sidebar (`features/pi/usePiSidebar`), the desktop's pickers and the phone, so all name a session alike
// - A worktree lies at `<git home>/worktrees/<repo>/<branch>`, the backend's layout; the factory's numbered ones are never named
"use client"

import { useResourceOnMount } from "@/hooks/useResource"
import { createResource, fetchPiRepositories, type PiRepository, type SessionRow } from "@/lib/client"
import { baseName, dirName, isInside, relativeIn, shortPath, trimSlash } from "@/lib/paths"

const NO_REPOSITORIES: PiRepository[] = []

const repositoriesResource = createResource<PiRepository[]>(() => fetchPiRepositories())

/** The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. */
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean } {
  const { value, error } = useResourceOnMount(repositoriesResource)
  return { repositories: value ?? NO_REPOSITORIES, isSettled: value !== undefined || error !== null }
}

/** The checkouts under `~/git`, empty until read. */
export function usePiRepositories(): PiRepository[] {
  return usePiRepositoriesRead().repositories
}

/** Where the backend puts the worktrees of the checkout at `repositoryPath`. */
function worktreeHome(repositoryPath: string): string {
  return `${dirName(trimSlash(repositoryPath))}/worktrees/${baseName(trimSlash(repositoryPath))}`
}

/** The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`). */
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined {
  let best: PiRepository | undefined
  let depth = -1
  for (const repository of repositories) {
    const home = isInside(session.cwd, repository.path) ? repository.path : isInside(session.cwd, worktreeHome(repository.path)) ? worktreeHome(repository.path) : null
    if (home !== null && trimSlash(home).length > depth) [best, depth] = [repository, trimSlash(home).length]
  }
  return best
}

/** The factory's numbered worktrees (pi-slots, reading folders), which sessions take in turns: their name says nothing about a session. */
const FACTORY_FOLDER_NAME = /^(slot|read)-\d+$/

function worktreeName(cwd: string, repository: PiRepository | undefined): string | null {
  if (!repository || !isInside(cwd, worktreeHome(repository.path))) return null
  return relativeIn(worktreeHome(repository.path), cwd).split("/")[0] || null
}

/** Branch folder of a session that ran in a worktree of its own name, else null. */
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null {
  const name = worktreeName(session.cwd, repository)
  return name === null || FACTORY_FOLDER_NAME.test(name) ? null : name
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

/** Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside it. */
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean {
  return isInside(trimSlash(repository?.path ?? row.cwd), directory)
}

/** Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. */
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[] {
  return rows.filter((row) => isSessionInside(row, piSessionRepository(row, repositories), directory))
}
