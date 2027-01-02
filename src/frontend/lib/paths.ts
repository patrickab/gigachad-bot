// Helpers on slash-separated paths, file kinds, and this app's own URLs.
import { isArchitecturePath } from "@/lib/domain/architecturePaths"

export function baseName(path: string): string {
  const i = path.lastIndexOf("/")
  return i === -1 ? path : path.slice(i + 1)
}

/** Everything before the last slash, "" when there is none. */
export function dirName(path: string): string {
  const i = path.lastIndexOf("/")
  return i === -1 ? "" : path.slice(0, i)
}

export function shortPath(path: string): string {
  return path.replace(/^\/(?:home|Users)\/[^/]+(?=\/|$)/, "~")
}

/** E.g. `~/git/.../feat`; paths with fewer than three directories stay whole. */
export function abbreviatePath(path: string): string {
  const root = path.startsWith("~/") ? "~/" : path.startsWith("/") ? "/" : ""
  const dirs = path.slice(root.length).split("/").filter(Boolean)
  return dirs.length < 3 ? path : `${root}${dirs[0]}/.../${dirs[dirs.length - 1]}`
}

/** Only a factory preview is served under a base path. */
export const isPreview = (): boolean => Boolean(process.env.NEXT_PUBLIC_BASE_PATH)

/** `path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix. */
export function appPath(path: string): string {
  return `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}${path}`
}

/** pdf.js's worker, which next.config.mjs copies into public/. */
export const PDF_WORKER_URL = appPath("/pdf.worker.min.mjs")

const IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp", "svg", "avif", "ico"])

export type FileKind = "image" | "pdf" | "markdown" | "canvas" | "plot" | "notebook" | "architecture" | "text"

/** Lowercase extension without the dot, "" for none, also for dotfiles like `.env`. */
export function extOf(path: string): string {
  const name = baseName(path)
  const i = name.lastIndexOf(".")
  return i <= 0 ? "" : name.slice(i + 1).toLowerCase()
}

/**
 * The one rule for what kind of file `path` is, by which every view that opens files chooses. What a text holds: `fileContentOf`.
 *
 * - `notebook`: on disk only, as kernels and saves need the host path; a stored `.ipynb` is text
 * - `architecture`: a stored `.c4` source of a project's diagram; on disk it is text
 * - `plot`: the plot tool's `.plot.json`; any other `.json` is text
 */
export function kindOf(path: string): FileKind {
  if (path.endsWith(".canvas")) return "canvas"
  if (path.endsWith(".plot.json")) return "plot"
  if (isDiskPath(path) && path.endsWith(".ipynb")) return "notebook"
  if (isArchitecturePath(path)) return "architecture"
  const ext = extOf(path)
  if (IMAGE_EXTENSIONS.has(ext)) return "image"
  if (ext === "pdf") return "pdf"
  if (ext === "md" || ext === "markdown") return "markdown"
  return "text"
}

/** A relative path like `project/notes.md` is a stored key, not a file on disk. */
export const isDiskPath = (path: string): boolean => path.startsWith("/")

/** Natural, case-insensitive order: "file2" before "file10". */
export const PATH_COLLATOR = new Intl.Collator("en", { numeric: true, sensitivity: "base" })

/** Drops trailing slashes, the root `/` stays. */
export function trimSlash(path: string): string {
  return path.length > 1 ? path.replace(/\/+$/, "") : path
}

/** Whether `path` is `root` or below it. */
export function isInside(path: string, root: string): boolean {
  const [inner, outer] = [trimSlash(path), trimSlash(root)]
  return inner === outer || inner.startsWith(outer === "/" ? "/" : `${outer}/`)
}

/** Unchanged when `path` is not below `base`. */
export function relativeIn(base: string, path: string): string {
  const prefix = base.endsWith("/") ? base : `${base}/`
  return path.startsWith(prefix) ? path.slice(prefix.length) : path
}

/** Unlike `relativeIn`, climbs with `..` to a path above or beside `folder`. */
export function relativeTo(folder: string, path: string): string {
  const from = folder.split("/").filter(Boolean)
  const to = path.split("/").filter(Boolean)
  let shared = 0
  // The file's own name never counts as a shared folder
  while (shared < from.length && shared < to.length - 1 && from[shared] === to[shared]) shared++
  return [...from.slice(shared).map(() => ".."), ...to.slice(shared)].join("/")
}
