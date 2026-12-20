// Pi package gallery of npm packages, see below; registry requests go to npm directly, outside the data layer.
"use client"

// Pi package gallery: browse npm packages with the `pi-package` keyword (what pi.dev/packages lists), see which ones
// Pi's user settings install (`GET /api/pi/packages`), and copy the command to try or install one.
// Consumes the public npm registry straight from the browser (it answers CORS `*`): search and each package's `latest`.

import { useEffect, useMemo, useState } from "react"
import { Check, Copy, ExternalLink, Package, Search } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { ErrorText } from "@/components/ui/ErrorText"
import { Skeleton } from "@/components/ui/Skeleton"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { fetchPiPackages } from "@/lib/client"
import { cn } from "@/lib/utils"

const REGISTRY = "https://registry.npmjs.org"
const PAGE = 50
const SEARCH_DELAY_MS = 250

/** One search hit, the fields of npm's `/-/v1/search` the gallery shows. */
export interface GalleryPackage {
  name: string
  version: string
  description: string
  publisher: string
  date: string
  monthlyDownloads: number
  npmUrl: string
  repositoryUrl: string | null
}

/** The `pi` manifest of a package's `package.json`: the resources it brings. */
interface PiManifest {
  extensions?: string[]
  skills?: string[]
  prompts?: string[]
  themes?: string[]
}

type Sort = "relevance" | "downloads" | "updated"

const SORTS: { value: Sort; label: string }[] = [
  { value: "relevance", label: "Relevance" },
  { value: "downloads", label: "Downloads" },
  { value: "updated", label: "Recently updated" },
]

interface SearchObject {
  downloads?: { monthly?: number }
  package: {
    name: string
    version: string
    description?: string
    date: string
    publisher?: { username?: string }
    links?: { npm?: string; repository?: string }
  }
}

export async function searchPiPackages(text: string, from: number, signal?: AbortSignal): Promise<{ total: number; packages: GalleryPackage[] }> {
  const query = new URLSearchParams({ text: `keywords:pi-package ${text}`.trim(), size: String(PAGE), from: String(from) })
  const response = await fetch(`${REGISTRY}/-/v1/search?${query}`, { signal })
  if (!response.ok) throw new Error(`npm search failed (${response.status})`)
  const body = await response.json() as { total: number; objects: SearchObject[] }
  return {
    total: body.total,
    packages: body.objects.map(({ downloads, package: pkg }) => ({
      name: pkg.name,
      version: pkg.version,
      description: pkg.description ?? "",
      publisher: pkg.publisher?.username ?? "",
      date: pkg.date,
      monthlyDownloads: downloads?.monthly ?? 0,
      npmUrl: pkg.links?.npm ?? `https://www.npmjs.com/package/${pkg.name}`,
      repositoryUrl: pkg.links?.repository ? webUrl(pkg.links.repository) : null,
    })),
  }
}

async function fetchManifest(name: string, signal: AbortSignal): Promise<PiManifest> {
  const response = await fetch(`${REGISTRY}/${name}/latest`, { signal })
  if (!response.ok) throw new Error(`npm answered ${response.status} for ${name}`)
  const body = await response.json() as { pi?: PiManifest }
  return body.pi ?? {}
}

/** A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens. */
export function webUrl(repository: string): string {
  return repository
    .replace(/^git\+/, "")
    .replace(/^(?:ssh:\/\/)?git@([^:/]+)[:/]/, "https://$1/")
    .replace(/^git:\/\//, "https://")
    .replace(/\.git$/, "")
}

/** "GitHub" for a github.com URL, else `fallback`. */
function hostLabel(url: string, fallback: string): string {
  return /^https?:\/\/(www\.)?github\.com\//.test(url) ? "GitHub" : fallback
}

function compact(n: number): string {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n)
}

function sorted(packages: GalleryPackage[], sort: Sort): GalleryPackage[] {
  if (sort === "downloads") return [...packages].sort((a, b) => b.monthlyDownloads - a.monthlyDownloads)
  if (sort === "updated") return [...packages].sort((a, b) => b.date.localeCompare(a.date))
  return packages
}

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), ms)
    return () => clearTimeout(timer)
  }, [value, ms])
  return debounced
}

export function PiPackageGallery({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState("")
  const query = useDebounced(text, SEARCH_DELAY_MS)
  const [sort, setSort] = useState<Sort>("relevance")
  // The last answer, with the query it answers: a newer query shows the loading state until its own answer lands.
  const [results, setResults] = useState<{ query: string; packages: GalleryPackage[]; total: number; error: string | null } | null>(null)
  const [loadingMore, setLoadingMore] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [installed, setInstalled] = useState<Set<string>>(new Set())

  useEffect(() => {
    const controller = new AbortController()
    fetchPiPackages(controller.signal)
      .then((list) => setInstalled(new Set(list.flatMap((entry) => entry.npm ? [entry.npm] : []))))
      .catch(() => {}) // installed marks are optional: browsing works without them
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    searchPiPackages(query, 0, controller.signal)
      .then((page) => setResults({ query, ...page, error: null }))
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setResults({ query, packages: [], total: 0, error: e instanceof Error ? e.message : String(e) })
      })
    return () => controller.abort()
  }, [query])

  const current = results?.query === query ? results : null
  const packages = current && !current.error ? current.packages : null
  const total = current?.total ?? 0
  const error = current?.error ?? null

  const loadMore = () => {
    if (!current) return
    setLoadingMore(true)
    searchPiPackages(query, current.packages.length)
      .then((page) => setResults({ ...current, packages: [...current.packages, ...page.packages] }))
      .catch((e: unknown) => setResults({ ...current, error: e instanceof Error ? e.message : String(e) }))
      .finally(() => setLoadingMore(false))
  }

  const shown = useMemo(() => packages && sorted(packages, sort), [packages, sort])
  const detail = shown?.find((pkg) => pkg.name === selected) ?? shown?.[0] ?? null

  return (
    <FloatingWindow onClose={onClose} label="Pi packages">
      <div className="flex items-center gap-2 border-b border-divider/50 px-4 py-3">
        <Package className="h-4 w-4 shrink-0 text-ink" />
        <span className="text-sm font-medium text-ink">Pi packages</span>
        <div className="ml-4 flex min-w-0 flex-1 items-center gap-2 rounded-md border border-divider bg-surface px-2 focus-within:border-divider-strong">
          <Search className="h-3.5 w-3.5 shrink-0 text-ink-faint" />
          <input
            autoFocus
            value={text}
            onChange={(e) => setText(e.target.value)}
            aria-label="Search packages"
            placeholder="Search"
            spellCheck={false}
            className="min-w-0 flex-1 bg-transparent py-1.5 text-xs text-ink outline-none placeholder:text-ink-faint"
          />
          {/* npm's total for a text search counts loose matches too: only the whole catalog's is meaningful */}
          {packages && !query && <span className="shrink-0 text-[10px] text-ink-faint">{compact(total)}</span>}
        </div>
        <div className="w-40 shrink-0">
          <StyledSelect ariaLabel="Sort packages" options={SORTS} value={sort} onChange={(v) => setSort(v as Sort)} />
        </div>
      </div>
      <div className="flex min-h-0 flex-1">
        <div className="flex w-[22rem] shrink-0 flex-col overflow-y-auto border-r border-divider/50 p-1.5">
          <ErrorText>{error}</ErrorText>
          {shown === null && !error && Array.from({ length: 8 }, (_, i) => <Skeleton key={i} className="m-1 h-12" />)}
          {shown?.length === 0 && <p className="p-3 text-xs text-ink-subtle">No packages found</p>}
          {shown?.map((pkg) => (
            <button
              key={pkg.name}
              type="button"
              onClick={() => setSelected(pkg.name)}
              aria-current={pkg.name === detail?.name}
              className={cn(
                "flex flex-col gap-0.5 rounded-md px-2.5 py-2 text-left transition-colors",
                pkg.name === detail?.name ? "bg-surface-elevated" : "hover:bg-hover",
              )}
            >
              <span className="flex items-center gap-1.5">
                <span className="min-w-0 flex-1 truncate text-xs font-medium text-ink">{pkg.name}</span>
                {installed.has(pkg.name) && <Check aria-label="Installed" className="h-3 w-3 shrink-0 text-ink-muted" />}
                <span className="shrink-0 text-[10px] text-ink-faint">{compact(pkg.monthlyDownloads)}/mo</span>
              </span>
              <span className="line-clamp-2 text-[11px] text-ink-subtle">{pkg.description}</span>
            </button>
          ))}
          {shown && packages && packages.length < total && (
            <button type="button" onClick={loadMore} disabled={loadingMore} className="m-1 rounded-md py-1.5 text-xs text-ink-subtle hover:bg-hover hover:text-ink disabled:opacity-60">
              {loadingMore ? "Loading…" : "Load more"}
            </button>
          )}
        </div>
        <div className="min-w-0 flex-1 overflow-y-auto">
          {detail && <PackageDetail key={detail.name} pkg={detail} installed={installed.has(detail.name)} />}
        </div>
      </div>
    </FloatingWindow>
  )
}

function PackageDetail({ pkg, installed }: { pkg: GalleryPackage; installed: boolean }) {
  const [manifest, setManifest] = useState<PiManifest | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchManifest(pkg.name, controller.signal)
      .then(setManifest)
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e)) })
    return () => controller.abort()
  }, [pkg.name])

  const resources = manifest && (["extensions", "skills", "prompts", "themes"] as const).filter((kind) => manifest[kind]?.length)

  return (
    <div className="flex flex-col gap-4 p-5">
      <div>
        <div className="flex items-baseline gap-2">
          <h2 className="truncate text-base font-medium text-ink">{pkg.name}</h2>
          <span className="text-xs text-ink-faint">{pkg.version}</span>
          {installed && <span className="flex items-center gap-1 text-xs text-ink-muted"><Check className="h-3 w-3" />Installed</span>}
        </div>
        <div className="mt-0.5 text-[11px] text-ink-faint">
          {[pkg.publisher, `${compact(pkg.monthlyDownloads)} downloads/month`, `updated ${pkg.date.slice(0, 10)}`].filter(Boolean).join(" · ")}
        </div>
        {pkg.description && <p className="mt-2 text-xs leading-relaxed text-ink-muted">{pkg.description}</p>}
        <div className="mt-2 flex gap-3 text-xs">
          {pkg.repositoryUrl && <LinkOut href={pkg.repositoryUrl} label={hostLabel(pkg.repositoryUrl, "Repository")} />}
          <LinkOut href={pkg.npmUrl} label="npm" />
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {manifest === null && !error && <Skeleton className="h-5 w-40" />}
        {resources?.map((kind) => (
          <span key={kind} className="rounded-md bg-surface-elevated px-2 py-0.5 text-[11px] text-ink-muted">{kind}</span>
        ))}
        <ErrorText>{error}</ErrorText>
      </div>

      <div className="flex flex-col gap-1.5">
        <CommandRow label="Try" command={`pi -e npm:${pkg.name}`} />
        {!installed && <CommandRow label="Install" command={`pi install npm:${pkg.name}`} />}
      </div>
    </div>
  )
}

function CommandRow({ label, command }: { label: string; command: string }) {
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 1500)
    return () => clearTimeout(timer)
  }, [copied])
  const copy = () => { navigator.clipboard.writeText(command).then(() => setCopied(true), () => {}) }
  return (
    <div className="flex items-center gap-2">
      <span className="w-12 shrink-0 text-xs text-ink-subtle">{label}</span>
      <span className="min-w-0 flex-1 truncate rounded-md bg-surface px-2 py-1 font-mono text-[11px] text-ink">{command}</span>
      <button type="button" aria-label={`Copy ${label.toLowerCase()} command`} onClick={copy} className="rounded p-1 text-ink-faint hover:bg-hover hover:text-ink">
        {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
      </button>
    </div>
  )
}

function LinkOut({ href, label }: { href: string; label: string }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="flex items-center gap-1 text-ink-subtle hover:text-ink">
      {label}<ExternalLink className="h-3 w-3" />
    </a>
  )
}
