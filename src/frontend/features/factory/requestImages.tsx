// Images attached to a factory request or message: picking, showing and storing them. Unsent ones outlive their view, not a reload.
"use client"

import { useRef, type ClipboardEvent } from "react"
import { ImagePlus, X } from "lucide-react"
import { useStore } from "@/hooks/useStore"
import { uploadFactoryImage } from "@/lib/client"
import { createStore } from "@/lib/store"

const NO_IMAGES: readonly File[] = []
const imagesByDraft = createStore<ReadonlyMap<string, readonly File[]>>(new Map())

function updateImages(draftKey: string, update: (current: readonly File[]) => readonly File[]): void {
  const byDraft = new Map(imagesByDraft.get())
  const images = update(byDraft.get(draftKey) ?? NO_IMAGES)
  if (images.length > 0) byDraft.set(draftKey, images)
  else byDraft.delete(draftKey)
  imagesByDraft.set(byDraft)
}

/** `text` followed by the stored images' paths: the factory takes text only, the coder opens the paths. */
export function withImages(text: string, paths: readonly string[]): string {
  return paths.length === 0 ? text : `${text}\n\nImages (open them with the read tool):\n${paths.map((path) => `- ${path}`).join("\n")}`
}

/** The images attached to the request or message of `draftKey` until it is sent. */
export function useRequestImages(draftKey: string) {
  const images = useStore(imagesByDraft, (byDraft) => byDraft.get(draftKey) ?? NO_IMAGES)
  const add = (files: Iterable<File>) => {
    const added = [...files].filter((file) => file.type.startsWith("image/"))
    if (added.length > 0) updateImages(draftKey, (current) => [...current, ...added])
  }
  return {
    images,
    /** Keeps the images among `files`. */
    add,
    remove: (index: number) => updateImages(draftKey, (current) => current.filter((_, at) => at !== index)),
    /** Drops `images`, keeping any attached since. */
    clear: () => updateImages(draftKey, (current) => current.filter((image) => !images.includes(image))),
    /** Paste handler: images on the clipboard are attached, text pastes as usual. */
    onPaste: (event: ClipboardEvent) => {
      const pasted = [...event.clipboardData.files].filter((file) => file.type.startsWith("image/"))
      if (pasted.length === 0) return
      event.preventDefault()
      add(pasted)
    },
    /** Stores the images on the host and answers `text` with their paths. */
    attach: async (text: string) => withImages(text, await Promise.all(images.map(uploadFactoryImage))),
  }
}

export function AttachImageButton({ onPick, disabled, className }: { onPick: (files: File[]) => void; disabled?: boolean; className?: string }) {
  const input = useRef<HTMLInputElement>(null)
  return (
    <>
      <input
        ref={input}
        type="file"
        accept="image/png,image/jpeg,image/gif,image/webp"
        multiple
        hidden
        aria-label="Image files"
        onChange={(event) => {
          onPick([...(event.target.files ?? [])])
          event.target.value = ""
        }}
      />
      <button type="button" aria-label="Attach image" disabled={disabled} onClick={() => input.current?.click()} className={className}>
        <ImagePlus className="h-4 w-4" aria-hidden="true" />
      </button>
    </>
  )
}

export function ImageChips({ images, onRemove }: { images: readonly File[]; onRemove: (index: number) => void }) {
  if (images.length === 0) return null
  return (
    <ul className="flex flex-wrap gap-1.5 pb-2 text-xs text-ink-muted">
      {images.map((image, index) => (
        <li key={`${image.name}-${index}`} className="flex max-w-full items-center gap-1 rounded-full bg-surface-elevated py-0.5 pl-2.5 pr-1">
          <span className="truncate">{image.name || "image"}</span>
          <button type="button" aria-label={`Remove ${image.name || "image"}`} onClick={() => onRemove(index)} className="rounded-full p-0.5 hover:text-ink">
            <X size={12} aria-hidden="true" />
          </button>
        </li>
      ))}
    </ul>
  )
}
