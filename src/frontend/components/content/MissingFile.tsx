// The notice shown for a stored file that cannot be loaded, and an image and a video that fall back to it.
// Any load failure reads as missing; a new source starts over.
"use client"

import { useState, type ComponentProps } from "react"
import { FileX } from "lucide-react"
import { cn } from "@/lib/utils"

/** Says that the file `name` is missing; `fontSize` (px) scales the whole notice. */
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string }) {
  // Markdown shows it inside a paragraph, where only `span` and other phrasing content is allowed
  return (
    <span
      className={cn("inline-flex max-w-full flex-col items-center justify-center gap-[0.3em] overflow-hidden p-[0.5em] text-center align-middle font-sans leading-tight text-ink-faint", className)}
      style={{ fontSize }}
    >
      <FileX className="h-[1.6em] w-[1.6em] shrink-0" aria-hidden="true" />
      <span>File missing</span>
      <span className="max-w-full truncate text-ink-subtle">{name}</span>
    </span>
  )
}

/** The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole. */
export function frameFontSize(width: number): number {
  return Math.max(width / 16, 12)
}

export function useLoadFailure(source: string | undefined) {
  const [failedSource, setFailedSource] = useState<string>()
  return {
    hasFailed: source !== undefined && failedSource === source,
    onError: () => setFailedSource(source),
  }
}

interface FileMediaProps {
  src: string | undefined
  name: string
  /** Styles the notice; `className` applies to the loaded media only. */
  missingClassName?: string
}

export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">) {
  const { hasFailed, onError } = useLoadFailure(src)
  if (hasFailed) return <MissingFile name={name} className={missingClassName} />
  // eslint-disable-next-line @next/next/no-img-element -- blob, data and backend URLs resolved at runtime, not optimizable by next/image
  return <img {...props} src={src} alt={alt} onError={onError} />
}

export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">) {
  const { hasFailed, onError } = useLoadFailure(src)
  if (hasFailed) return <MissingFile name={name} className={missingClassName} />
  return <video {...props} src={src} onError={onError} />
}
