// The store's tab of Pi packages: npm packages with the `pi-package` keyword (what pi.dev/packages lists), with the commands to try and install one.
// - Asks the public npm registry straight from the browser, which it allows (CORS `*`): search and each package's `latest`
// - Installed marks come from Pi's user settings (`GET /api/pi/packages`) and are optional: a failed or slow read is ignored
// - Installs nothing itself, the user runs the copied command
"use client"

import { useEffect, useState } from "react"
import { Package } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { Skeleton } from "@/components/ui/Skeleton"
import { fetchPiPackages } from "@/lib/client"
import { describeError } from "@/lib/utils"
import { defineStoreTab, type StoreEntry, type StorePage, type StoreRequest } from "./defineStoreTab"
import { compactNumber, CopyRow, StoreChips, StoreDetail, StoreSection } from "./StoreDetail"

const REGISTRY = "https://registry.npmjs.org"
const PAGE_SIZE = 50
const INSTALLED_MARKS_TIMEOUT_MS = 2000
const RESOURCE_KINDS = ["extensions", "skills", "prompts", "themes"] as const

interface PiPackage extends StoreEntry {
  version: string
  date: string
  monthlyDownloads: number
  npmUrl: string
  repositoryUrl: string | null
}

/** The `pi` manifest of a package's `package.json`: the resources it brings. */
type PiManifest = Partial<Record<typeof RESOURCE_KINDS[number], string[]>>

/** One hit of npm's `/-/v1/search`, the fields used here. */
interface SearchHit {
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

function toPiPackage({ downloads, package: npmPackage }: SearchHit, installedNames: ReadonlySet<string>): PiPackage {
  const { name, version, description, date, publisher, links } = npmPackage
  const monthlyDownloads = downloads?.monthly ?? 0
  return {
    id: name,
    name,
    description: description ?? "",
    source: publisher?.username ?? null,
    meta: `${compactNumber(monthlyDownloads)}/mo`,
    state: installedNames.has(name) ? "installed" : "available",
    version,
    date,
    monthlyDownloads,
    npmUrl: links?.npm ?? `https://www.npmjs.com/package/${name}`,
    repositoryUrl: links?.repository ? webUrl(links.repository) : null,
  }
}

async function fetchInstalledNames(signal: AbortSignal): Promise<Set<string>> {
  // Installed marks are optional: browsing works without them, so a hanging backend must not hold back the list
  const marksSignal = AbortSignal.any([signal, AbortSignal.timeout(INSTALLED_MARKS_TIMEOUT_MS)])
  const installed = await fetchPiPackages(marksSignal).catch(() => [])
  return new Set(installed.flatMap(({ npm }) => npm ? [npm] : []))
}

/** The cursor is npm's offset of the next page. */
async function searchPiPackages({ query, cursor, signal }: StoreRequest): Promise<StorePage<PiPackage>> {
  const offset = Number(cursor ?? 0)
  const parameters = new URLSearchParams({ text: `keywords:pi-package ${query}`.trim(), size: String(PAGE_SIZE), from: String(offset) })
  const [response, installedNames] = await Promise.all([
    fetch(`${REGISTRY}/-/v1/search?${parameters}`, { signal }),
    fetchInstalledNames(signal),
  ])
  if (!response.ok) throw new Error(`npm search failed (${response.status})`)

  const { total, objects } = await response.json() as { total: number; objects: SearchHit[] }
  const nextOffset = offset + objects.length
  const hasMore = objects.length > 0 && nextOffset < total
  return {
    entries: objects.map((hit) => toPiPackage(hit, installedNames)),
    nextCursor: hasMore ? String(nextOffset) : null,
    // npm's total for a text search counts loose matches too: only the whole catalogue's is meaningful
    total: query ? undefined : total,
  }
}

async function fetchManifest(name: string, signal: AbortSignal): Promise<PiManifest> {
  const response = await fetch(`${REGISTRY}/${name}/latest`, { signal })
  if (!response.ok) throw new Error(`npm answered ${response.status} for ${name}`)
  const { pi } = await response.json() as { pi?: PiManifest }
  return pi ?? {}
}

/** A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens. */
export function webUrl(repository: string): string {
  return repository
    .replace(/^git\+/, "")
    .replace(/^(?:ssh:\/\/)?git@([^:/]+)[:/]/, "https://$1/")
    .replace(/^git:\/\//, "https://")
    .replace(/\.git$/, "")
}

function repositoryLabel(url: string): string {
  return /^https?:\/\/(www\.)?github\.com\//.test(url) ? "GitHub" : "Repository"
}

/** The manifest of `name`, the request cancelled once the view moves on. */
function useManifest(name: string): { manifest?: PiManifest; error: unknown } {
  const [answer, setAnswer] = useState<{ name: string; manifest?: PiManifest; error: unknown } | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    fetchManifest(name, controller.signal).then(
      (manifest) => setAnswer({ name, manifest, error: null }),
      (error: unknown) => { if (!controller.signal.aborted) setAnswer({ name, error }) },
    )
    return () => controller.abort()
  }, [name])
  return answer?.name === name ? answer : { error: null }
}

function PiPackageDetail({ entry }: { entry: PiPackage }) {
  const { manifest, error } = useManifest(entry.name)
  const kinds = manifest && RESOURCE_KINDS.filter((kind) => manifest[kind]?.length)
  const facts = [entry.version, `${compactNumber(entry.monthlyDownloads)} downloads/month`, `updated ${entry.date.slice(0, 10)}`]
  const npmLink = { label: "npm", href: entry.npmUrl }
  const links = entry.repositoryUrl ? [{ label: repositoryLabel(entry.repositoryUrl), href: entry.repositoryUrl }, npmLink] : [npmLink]

  return (
    <StoreDetail entry={entry} facts={facts} links={links}>
      {kinds?.length !== 0 && <StoreSection title="Contains">
        {error !== null && <ErrorText>{describeError(error)}</ErrorText>}
        {!kinds && error === null && <Skeleton className="h-5 w-40" />}
        {kinds && <StoreChips names={kinds} />}
      </StoreSection>}
      <StoreSection title="Commands">
        <div className="flex flex-col gap-1.5">
          <CopyRow label="Try" text={`pi -e npm:${entry.name}`} copyLabel="Copy try command" />
          {entry.state === "available" && <CopyRow label="Install" text={`pi install npm:${entry.name}`} copyLabel="Copy install command" />}
        </div>
      </StoreSection>
    </StoreDetail>
  )
}

export const PI_PACKAGES_TAB = defineStoreTab<PiPackage>({
  id: "pi-packages",
  label: "Pi packages",
  icon: Package,
  search: searchPiPackages,
  sorts: [
    { value: "relevance", label: "Relevance" },
    { value: "downloads", label: "Downloads", compare: (first, second) => second.monthlyDownloads - first.monthlyDownloads },
    { value: "updated", label: "Recently updated", compare: (first, second) => second.date.localeCompare(first.date) },
  ],
  Detail: PiPackageDetail,
})
