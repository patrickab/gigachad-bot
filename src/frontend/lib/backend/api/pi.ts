// Pi agent routes: repositories, `@` completion, pasted videos, Pi packages and pi-host settings (`backend/routes/pi.py`).
import { toQuery } from "../urls"
import { fileForm, request } from "./http"

export interface PiRepository {
  name: string
  path: string
}

/** Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). */
export type PiFileScope = { repo: string } | { cwd: string }

/** Git checkouts directly under `~/git` a Pi session may start in. */
export async function fetchPiRepositories(): Promise<PiRepository[]> {
  return request<PiRepository[]>("/pi/repos")
}

/** Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. */
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]> {
  const where = "repo" in scope ? `repo=${encodeURIComponent(scope.repo)}` : `cwd=${encodeURIComponent(scope.cwd)}`
  const { files } = await request<{ files: { path: string }[] }>(`/pi/files?${where}&limit=500`)
  return files.map((file) => file.path)
}

/** Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). */
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string> {
  const { mention } = await request<{ mention: string }>(`/pi/pastes${toQuery(scope)}`, { method: "POST", body: fileForm(video) })
  return mention
}

/** A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. */
export interface PiInstalledPackage {
  source: string
  npm: string | null
}

export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]> {
  return request<PiInstalledPackage[]>("/pi/packages", { signal })
}
