// Helpers on slash-separated paths, file kinds, and this app's own URLs and storage keys.

export function baseName(path: string): string {
  const i = path.lastIndexOf("/")
  return i === -1 ? path : path.slice(i + 1)
}

/** Everything before the last slash, "" when there is none. */
export function dirName(path: string): string {
  const i = path.lastIndexOf("/")
  return i === -1 ? "" : path.slice(0, i)
}

/** `path` with a home directory shown as `~`. */
export function shortPath(path: string): string {
  return path.replace(/^\/(?:home|Users)\/[^/]+(?=\/|$)/, "~")
}

/** `path` cut to `<root><first dir>/.../<last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole. */
export function abbreviatePath(path: string): string {
  const root = path.startsWith("~/") ? "~/" : path.startsWith("/") ? "/" : ""
  const dirs = path.slice(root.length).split("/").filter(Boolean)
  return dirs.length < 3 ? path : `${root}${dirs[0]}/.../${dirs[dirs.length - 1]}`
}

/** `path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix. */
export function appPath(path: string): string {
  return `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}${path}`
}

/** The `sessionStorage` key of `name`, one per preview: previews share an origin but not their database. */
export function sessionKey(name: string): string {
  const previewId = process.env.NEXT_PUBLIC_PREVIEW_ID
  return previewId ? `${name}@${previewId}` : name
}

const IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp", "svg", "avif", "ico"])

export type FileKind = "image" | "pdf" | "markdown" | "text"

/** Lowercase extension without the dot, "" for none, also for dotfiles like `.env`. */
export function extOf(path: string): string {
  const name = baseName(path)
  const i = name.lastIndexOf(".")
  return i <= 0 ? "" : name.slice(i + 1).toLowerCase()
}

export function kindOf(path: string): FileKind {
  const ext = extOf(path)
  if (IMAGE_EXTENSIONS.has(ext)) return "image"
  if (ext === "pdf") return "pdf"
  if (ext === "md" || ext === "markdown") return "markdown"
  return "text"
}

/** Whether the notebook editor opens `path`: an absolute `.ipynb`, as kernels and saves need the host path. */
export function isNotebookPath(path: string): boolean {
  return path.startsWith("/") && path.endsWith(".ipynb")
}

/** Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed. */
export const isDiskPath = (path: string): boolean => path.startsWith("/")

/** Natural, case-insensitive order for paths and file names ("file2" before "file10"). */
export const PATH_COLLATOR = new Intl.Collator("en", { numeric: true, sensitivity: "base" })

/** `path` without trailing slashes, the root `/` stays. */
export function trimSlash(path: string): string {
  return path.length > 1 ? path.replace(/\/+$/, "") : path
}

/** Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`. */
export function isInside(path: string, root: string): boolean {
  const [inner, outer] = [trimSlash(path), trimSlash(root)]
  return inner === outer || inner.startsWith(outer === "/" ? "/" : `${outer}/`)
}

/** `path` relative to the directory `base` when below it, else unchanged. */
export function relativeIn(base: string, path: string): string {
  const prefix = base.endsWith("/") ? base : `${base}/`
  return path.startsWith(prefix) ? path.slice(prefix.length) : path
}

/** `path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the folder. */
export function relativeTo(folder: string, path: string): string {
  const from = folder.split("/").filter(Boolean)
  const to = path.split("/").filter(Boolean)
  let shared = 0
  // The file's own name never counts as a shared folder
  while (shared < from.length && shared < to.length - 1 && from[shared] === to[shared]) shared++
  return [...from.slice(shared).map(() => ".."), ...to.slice(shared)].join("/")
}
