// Path helpers for architecture sources (`graph/<slug>/<source>.c4`) and the entry a window opens by default.
import type { ArchitectureTreeEntry } from "@/lib/domain/architecture"

export const isArchitecturePath = (path: string) => /^graph\/[^/]+\/(?:[^/]+\/)*[^/]+\.c4$/.test(path)
export const architectureSlug = (path: string) => path.split("/")[1] ?? ""
/** `graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. */
export const architectureSource = (path: string) => path.split("/").slice(2).join("/")
/** The entry a window opens without a file: the first system, else the first entry that has a view. */
export const defaultArchitectureEntry = (tree: ArchitectureTreeEntry[]) =>
  tree.find((entry) => entry.role === "system") ?? tree.find((entry) => entry.view)
