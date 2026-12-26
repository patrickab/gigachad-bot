// Shared parts of a store tab's `Detail`, so all tabs look alike: the entry's header and the titled parts below it.
"use client"

import type { ReactNode } from "react"
import { Check, CircleArrowUp, ExternalLink } from "lucide-react"
import type { StoreEntry } from "./defineStoreTab"

/** A count in short form, e.g. `12K`. */
export function compactNumber(count: number): string {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(count)
}

/**
 * The right side of the store window: header with the entry's name, state, source, description and links, then the body.
 *
 * Attributes
 * ----------
 * facts : readonly string[] | undefined
 *     Short facts after the source, e.g. version and date.
 * links : readonly { label: string; href: string }[] | undefined
 *     Pages about the entry, opened in the browser.
 * actions : ReactNode | undefined
 *     Buttons at the header's right, e.g. install and remove.
 */
export function StoreDetail({ entry, facts = [], links = [], actions, children }: {
  entry: StoreEntry
  facts?: readonly string[]
  links?: readonly { label: string; href: string }[]
  actions?: ReactNode
  children?: ReactNode
}) {
  const subtitle = [entry.source, ...facts].filter(Boolean).join(" · ")
  return (
    <article aria-label={entry.name} className="flex flex-col gap-6 px-6 py-5">
      <header>
        <div className="flex items-start gap-4">
          <div className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-3">
            <h3 className="min-w-0 break-words text-base font-semibold text-ink">{entry.name}</h3>
            <StateLabel state={entry.state} />
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </div>
        {subtitle && <p className="mt-1 text-xs text-ink-muted">{subtitle}</p>}
        {entry.description && <p className="mt-3 max-w-prose text-sm leading-relaxed text-ink-muted">{entry.description}</p>}
        {links.length > 0 && <div className="mt-3 flex flex-wrap gap-4 text-xs">
          {links.map(({ label, href }) => (
            <a key={href} href={href} target="_blank" rel="noreferrer" className="flex items-center gap-1 rounded text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
              {label}<ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          ))}
        </div>}
      </header>
      {children}
    </article>
  )
}

/** A titled part of a detail's body. */
export function StoreSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section aria-label={title}>
      <h4 className="mb-2 text-xs font-medium text-ink-muted">{title}</h4>
      {children}
    </section>
  )
}

function StateLabel({ state }: { state: StoreEntry["state"] }) {
  if (state === "available") return null
  const isInstalled = state === "installed"
  const Icon = isInstalled ? Check : CircleArrowUp
  return (
    <span className="flex items-center gap-1 text-xs text-ink-muted">
      <Icon className="h-3 w-3" aria-hidden="true" />{isInstalled ? "Installed" : "Update available"}
    </span>
  )
}
