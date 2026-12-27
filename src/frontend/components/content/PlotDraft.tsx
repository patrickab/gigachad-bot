// The draft of a plot as the image its model got (tool `show_plot`), in the call that drew it; the whole image opens in a new tab.
// - Smaller than a shown plot, so a row of drafts does not bury the answer
"use client"

import { FileImage } from "./MissingFile"

export function PlotDraft({ url, name }: { url: string; name: string }) {
  return (
    <a href={url} target="_blank" rel="noopener noreferrer" aria-label={`Open ${name}`} className="inline-block max-w-full rounded-lg focus-visible:outline focus-visible:outline-1">
      <FileImage src={url} name={name} loading="lazy" className="max-h-64 max-w-full rounded-lg border border-divider" />
    </a>
  )
}
