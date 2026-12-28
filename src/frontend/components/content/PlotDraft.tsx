// A plot draft as the image the model saw, kept small; a click opens the full image in a new tab.
"use client"

import { FileImage } from "./MissingFile"

export function PlotDraft({ url, name }: { url: string; name: string }) {
  return (
    <a href={url} target="_blank" rel="noopener noreferrer" aria-label={`Open ${name}`} className="inline-block max-w-full rounded-lg focus-visible:outline focus-visible:outline-1">
      <FileImage src={url} name={name} loading="lazy" className="max-h-64 max-w-full rounded-lg border border-divider" />
    </a>
  )
}
