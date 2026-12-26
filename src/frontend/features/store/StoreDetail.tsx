// Shared parts of a store tab's `Detail`, so all tabs look alike: the entry's header, the titled parts below it, and what they are made of.
// Texts come from outside, long and uneven: everything here wraps, also a word without a break
"use client"

import { useEffect, useState, type ButtonHTMLAttributes, type ReactNode } from "react"
import { Check, CircleArrowUp, Copy, ExternalLink } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { copyText } from "@/lib/copyText"
import { cn } from "@/lib/utils"
import type { StoreEntry } from "./defineStoreTab"

const COPIED_MS = 1500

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
 * status : ReactNode | undefined
 *     What the actions have to say, e.g. a question or an error. Close below them, as a long description would push it out of sight.
 */
export function StoreDetail({ entry, facts = [], links = [], actions, status, children }: {
  entry: StoreEntry
  facts?: readonly string[]
  links?: readonly { label: string; href: string }[]
  actions?: ReactNode
  status?: ReactNode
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
        {subtitle && <p className="mt-1 break-words text-xs text-ink-muted">{subtitle}</p>}
        {status && <div className="mt-3 flex flex-col gap-2 empty:hidden">{status}</div>}
        {entry.description && <p className="mt-3 max-w-prose whitespace-pre-line break-words text-sm leading-relaxed text-ink-muted">{entry.description}</p>}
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

/** Short names side by side, e.g. what a package brings. */
export function StoreChips({ names }: { names: readonly string[] }) {
  return (
    <ul className="flex flex-wrap gap-1.5">
      {names.map((name) => <li key={name} className="min-w-0 break-words rounded-md bg-surface-elevated px-2 py-0.5 text-[11px] text-ink-muted">{name}</li>)}
    </ul>
  )
}

/** A button of the store; `primary` for the one that installs. */
export function StoreButton({ primary = false, type = "button", ...props }: { primary?: boolean } & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "className">) {
  return (
    <button
      {...props}
      type={type}
      className={cn(
        "shrink-0 rounded-lg border px-3 py-1.5 text-xs transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-50",
        primary ? "border-ink bg-ink font-medium text-paper hover:opacity-90" : "border-divider text-ink-muted hover:bg-hover hover:text-ink",
      )}
    />
  )
}

/** A line of code to copy, with what it is before it; `copyLabel` names the copy button. */
export function CopyRow({ label, text, copyLabel }: { label: string; text: string; copyLabel: string }) {
  const [isCopied, setIsCopied] = useState(false)
  useEffect(() => {
    if (!isCopied) return
    const timer = setTimeout(() => setIsCopied(false), COPIED_MS)
    return () => clearTimeout(timer)
  }, [isCopied])
  const copy = () => {
    copyText(text)
    setIsCopied(true)
  }

  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-14 shrink-0 text-ink-muted">{label}</span>
      <code className="min-w-0 flex-1 break-all rounded-md bg-surface-elevated px-2.5 py-1.5 font-mono text-[11px] text-ink">{text}</code>
      <IconButton icon={isCopied ? Check : Copy} label={copyLabel} onClick={copy} />
    </div>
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
