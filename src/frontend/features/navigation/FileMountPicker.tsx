// Picker that mounts a folder or clones a git link as a file root, with path completion.
"use client"

import { useEffect, useEffectEvent, useRef, useState, type KeyboardEvent } from "react"
import { CornerLeftUp, Folder, FolderPlus } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useResetOnOpen } from "@/hooks/useResetOnChange"
import { browseDirectories } from "@/lib/client"
import { fuzzyScore, rankByScore } from "@/lib/fuzzy"
import { cn, errorMessage } from "@/lib/utils"
import type { DirectoryListing } from "@/lib/domain/files"

const HOME = "~"

/** `path` with one trailing `/`. */
const withSlash = (path: string) => path.endsWith("/") ? path : `${path}/`
const REPOSITORY_LINK = /^(https:\/\/|ssh:\/\/|[\w.~-]+@[\w.-]+:)/

/** Whether `text` looks like an https or ssh git link; the backend decides whether it is one. */
const isRepositoryLink = (text: string) => REPOSITORY_LINK.test(text.trim())

/** `~/git/gi` as the directory `~/git/` and the fragment `gi`. */
export function splitPath(text: string): { dir: string; fragment: string } {
  if (text === HOME) return { dir: HOME, fragment: "" }
  const slash = text.lastIndexOf("/")
  if (slash === -1) return { dir: HOME, fragment: text }
  return { dir: text.slice(0, slash + 1), fragment: text.slice(slash + 1) }
}

/** The directories that match `fragment`, best first. Without a fragment all of them, dot folders last. */
function matches(names: readonly string[], fragment: string): string[] {
  if (fragment) return rankByScore(names, (name) => fuzzyScore(name, fragment))
  return [...names.filter((name) => !name.startsWith(".")), ...names.filter((name) => name.startsWith("."))]
}

/** Dialog that completes a typed path from the folders on the backend's disk. A typed git link goes to `onClone`, anything else to `onConfirm`. */
export function FileMountPicker({ open, onClose, onConfirm, onClone }: {
  open: boolean
  onClose: () => void
  onConfirm: (path: string) => Promise<void>
  onClone: (url: string) => Promise<void>
}) {
  const [path, setPath] = useState(HOME)
  const [listing, setListing] = useState<DirectoryListing | null>(null)
  const [listingError, setListingError] = useState("")
  const [active, setActive] = useState(0)
  // A trailing `/` only leads the list on, the mounted path has none
  const trimmed = path.trim().replace(/(.)\/+$/, "$1")
  const { dir, fragment } = splitPath(path)
  const shown = matches(listing?.directories ?? [], fragment)
  const highlighted = shown[Math.min(active, shown.length - 1)] as string | undefined
  const listRef = useRef<HTMLDivElement>(null)
  const browsedRef = useRef(HOME)
  const { run: submit, pending: confirming, error: confirmError, setError: setConfirmError } = useAsyncAction(async () => {
    await (isRepositoryLink(trimmed) ? onClone(trimmed) : onConfirm(trimmed))
    onClose()
  }, isRepositoryLink(trimmed) ? "Could not clone this repository" : "Could not add this file mount")
  const inputRef = useRef<HTMLInputElement>(null)
  const requestRef = useRef(0)

  useResetOnOpen(open, () => {
    setPath(HOME)
    setListing(null)
    setConfirmError("")
  })

  // Opening a directory shows its resolved path, typing one keeps the user's spelling
  const load = (target: string, showResolved: boolean) => {
    const request = ++requestRef.current
    browsedRef.current = target
    return browseDirectories(target).then((result) => {
      if (request !== requestRef.current) return
      setListing(result)
      setListingError("")
      if (showResolved) setPath(withSlash(result.path))
    }, (error: unknown) => {
      if (request === requestRef.current) setListingError(errorMessage(error, "Cannot open this directory"))
    })
  }

  const loadEvent = useEffectEvent(load)
  useEffect(() => {
    if (open) void loadEvent(HOME, true)
  }, [open])

  const typeTarget = (text: string) => {
    setActive(0)
    if (isRepositoryLink(text)) {
      requestRef.current++
      return setListingError("")
    }
    // Typing within one directory only filters its list
    const { dir: target } = splitPath(text)
    if (target !== browsedRef.current) void load(target, false)
  }

  const complete = (name: string) => {
    const next = `${dir}${name}/`
    setPath(next)
    setActive(0)
    void load(next, false)
    inputRef.current?.focus()
  }

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (shown.length === 0) return
      event.preventDefault()
      setActive((current) => (Math.min(current, shown.length - 1) + (event.key === "ArrowDown" ? 1 : -1) + shown.length) % shown.length)
    } else if (event.key === "Tab" && !event.shiftKey && highlighted !== undefined && !isRepositoryLink(path)) {
      event.preventDefault()
      complete(highlighted)
    } else if (event.key === "Enter" && fragment && highlighted !== undefined && !shown.includes(fragment) && !isRepositoryLink(path)) {
      // The fragment names no folder yet: Enter picks the best match instead of adding a path that does not exist
      event.preventDefault()
      complete(highlighted)
    }
  }

  const openDirectory = (target: string) => {
    void load(target, true)
    inputRef.current?.focus()
  }

  const confirm = () => {
    if (trimmed && !confirming) void submit()
  }

  const childPath = (name: string) => listing!.path === "/" ? `/${name}` : `${listing!.path}/${name}`

  useEffect(() => {
    listRef.current?.querySelector("[data-active]")?.scrollIntoView?.({ block: "nearest" })
  }, [active, shown.length])

  return (
    <FloatingWindow open={open} variant="form" onClose={onClose} icon={FolderPlus} title="Add file mount">
      <form onSubmit={(event) => { event.preventDefault(); confirm() }} className="-mx-4 -mt-4 flex items-center gap-0.5 border-b border-divider/50 py-2 pl-2.5 pr-4">
        <IconButton icon={CornerLeftUp} label="Open parent directory" disabled={!listing?.parent} onClick={() => listing?.parent && openDirectory(listing.parent)} />
        <input
          ref={inputRef}
          autoFocus
          aria-label="File mount path"
          value={path}
          onChange={(event) => { setPath(event.target.value); typeTarget(event.target.value) }}
          onKeyDown={onKeyDown}
          autoComplete="off"
          spellCheck={false}
          className="h-8 min-w-0 flex-1 bg-transparent font-mono text-xs text-ink outline-none"
        />
        <button
          type="submit"
          disabled={confirming || !path.trim()}
          className="button-primary ml-2 shrink-0 rounded-md px-3 py-1 text-xs transition-colors disabled:opacity-40"
        >
          {isRepositoryLink(path) ? (confirming ? "Cloning…" : "Clone") : "Add"}
        </button>
      </form>
      <ErrorText className="pt-3">{confirmError || listingError}</ErrorText>
      <div ref={listRef} role="list" aria-label="Directories" className="-mx-4 -mb-4 h-72 overflow-y-auto px-2 py-2">
        {shown.map((name) => (
          <div role="listitem" key={name}>
            <button
              type="button"
              tabIndex={-1}
              data-active={name === highlighted || undefined}
              onClick={() => openDirectory(childPath(name))}
              onMouseMove={() => setActive(shown.indexOf(name))}
              className={cn(
                "flex h-8 w-full min-w-0 items-center gap-2.5 rounded-lg px-2.5 text-left text-[13px] text-ink-muted transition-colors",
                name === highlighted && "bg-surface-elevated text-ink",
              )}
            >
              <Folder className="h-3.5 w-3.5 shrink-0 text-ink-faint" />
              <span className={cn("truncate", name.startsWith(".") && "text-ink-faint")}>{name}</span>
            </button>
          </div>
        ))}
        {listing && shown.length === 0 && !isRepositoryLink(path) && <p className="px-2.5 py-1 text-xs text-ink-faint">{fragment ? "No matching folders" : "No subdirectories"}</p>}
      </div>
    </FloatingWindow>
  )
}
