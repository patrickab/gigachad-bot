// The one look for a stored file whose bytes cannot be loaded, and media elements that fall back to it.
// - The browser gives a failed image or video no status, so any load failure reads as missing
// - A new source starts over: it may load although the previous one failed
"use client"

import { useState, type ComponentProps } from "react"
import { FileX } from "lucide-react"
import { cn } from "@/lib/utils"

/**
 * Says that the file `name` is missing, in place of its content.
 *
 * - Sized in em: `fontSize` (px) scales it as a whole, e.g. in canvas units
 * - Phrasing content only, markdown shows it inside a paragraph
 */
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string }) {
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

/** `fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the frame whole. */
export function frameFontSize(width: number): number {
  return Math.max(width / 16, 12)
}

/** Whether loading `source` failed, as reported through `onError`. */
export function useLoadFailure(source: string | undefined) {
  const [failedSource, setFailedSource] = useState<string>()
  return {
    hasFailed: source !== undefined && failedSource === source,
    onError: () => setFailedSource(source),
  }
}

interface FileMediaProps {
  src: string | undefined
  /** The file's name, shown when it is missing. */
  name: string
  /** Layout of the missing state, `className` applies to the loaded media only. */
  missingClassName?: string
}

/** An `<img>` that shows `MissingFile` once its source fails to load. */
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">) {
  const { hasFailed, onError } = useLoadFailure(src)
  if (hasFailed) return <MissingFile name={name} className={missingClassName} />
  // eslint-disable-next-line @next/next/no-img-element -- blob, data and backend URLs resolved at runtime, not optimizable by next/image
  return <img {...props} src={src} alt={alt} onError={onError} />
}

/** A `<video>` that shows `MissingFile` once its source fails to load. */
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">) {
  const { hasFailed, onError } = useLoadFailure(src)
  if (hasFailed) return <MissingFile name={name} className={missingClassName} />
  return <video {...props} src={src} onError={onError} />
}
