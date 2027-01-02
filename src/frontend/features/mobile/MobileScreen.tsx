// The frame of a phone page: header with back link, title and actions, a scrolling body, and the channel nav on a screen
// without a back link. Back returns to the phone screen before this one, else to the screen one level up.
// A login without host access is offered no Factory channel, and its Workbench channel holds the canvases only.
"use client"

import Link from "next/link"
import { usePathname, useRouter } from "next/navigation"
import { useEffect, type MouseEvent, type ReactNode } from "react"
import { ChevronDown, ChevronLeft, Factory, FlaskConical, Folder, MessageSquare, Plus, type LucideIcon } from "lucide-react"
import { useIsHostAccessDenied } from "@/contexts/SettingsContext"
import { loadBackendConfigAtStart } from "@/lib/client"
import { startInteraction } from "@/lib/perf"
import { loadUserSettingsAtStart } from "@/lib/settings/userSettings"
import { ConnectionStatus } from "@/components/ui/ConnectionStatus"
import { cn } from "@/lib/utils"
import { CANVASES_HREF, FACTORY_HREF, FILES_HREF, NEW_HREF, SESSIONS_HREF, WORKBENCH_HREF } from "./routes"
import { hasScreenBefore, noteScreen } from "./screenTrail"
import { ICON_BUTTON } from "./ui"

interface MobileScreenProps {
  title: string
  subtitle?: ReactNode
  onTitle?: () => void
  /** Href of the screen one level up; absent on a channel's root screen */
  back?: string
  actions?: ReactNode
  children: ReactNode
}

interface Channel { label: string; href: string; icon: LucideIcon; alsoAt?: string }

const CHANNELS_BEFORE_NEW: Channel[] = [
  { label: "Sessions", href: SESSIONS_HREF, icon: MessageSquare },
  { label: "Files", href: FILES_HREF, icon: Folder },
]
const CHANNELS_AFTER_NEW: Channel[] = [
  { label: "Workbench", href: WORKBENCH_HREF, icon: FlaskConical, alsoAt: CANVASES_HREF },
  { label: "Factory", href: FACTORY_HREF, icon: Factory },
]
const CHANNELS_AFTER_NEW_WITHOUT_HOST_ACCESS: Channel[] = [{ label: "Workbench", href: CANVASES_HREF, icon: FlaskConical }]

export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps) {
  const router = useRouter()
  useEffect(() => noteScreen(window.location.href), [])
  useEffect(loadUserSettingsAtStart, [])
  useEffect(loadBackendConfigAtStart, [])
  const goBack = (event: MouseEvent) => {
    if (!hasScreenBefore()) return
    event.preventDefault()
    router.back()
  }
  const heading = (
    <>
      <span className="flex min-w-0 items-center gap-1">
        <span className="truncate">{title}</span>
        {onTitle && <ChevronDown className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />}
      </span>
      {subtitle && <span className="block truncate text-xs font-normal text-ink-faint">{subtitle}</span>}
    </>
  )
  return (
    <div className="flex h-dvh flex-col bg-paper text-ink">
      <header className={cn(
        "flex min-h-14 shrink-0 items-center gap-1 pt-[env(safe-area-inset-top)] pl-[max(0.5rem,env(safe-area-inset-left))] pr-[max(0.5rem,env(safe-area-inset-right))]",
        back && "border-b border-divider",
      )}>
        {back && (
          <Link href={back} onClick={goBack} aria-label="Back" className={ICON_BUTTON}>
            <ChevronLeft className="h-5 w-5" aria-hidden="true" />
          </Link>
        )}
        <h1 className={cn("min-w-0 flex-1", back ? "text-base font-medium" : "pl-2 text-xl font-semibold tracking-tight")}>
          {onTitle
            ? <button type="button" onClick={onTitle} className="block min-h-11 w-full rounded-md text-left active:bg-hover">{heading}</button>
            : heading}
        </h1>
        <ConnectionStatus className="px-1" />
        {actions && <div className="flex shrink-0 items-center">{actions}</div>}
      </header>
      <main className={cn("min-h-0 flex-1 overflow-y-auto [&_:not(pre)>code]:whitespace-pre-wrap [&_:not(pre)>code]:[overflow-wrap:anywhere] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]", back && "pb-[env(safe-area-inset-bottom)]")}>
        {children}
      </main>
      {!back && <ChannelNav />}
    </div>
  )
}

function ChannelLink({ channel: { label, href, icon: Icon, alsoAt } }: { channel: Channel }) {
  const pathname = usePathname()
  const isCurrent = pathname === href || pathname === alsoAt
  return (
    <Link
      href={href}
      onClick={() => { if (href === FACTORY_HREF && !isCurrent) startInteraction("open_board") }}
      aria-current={isCurrent ? "page" : undefined}
      className={cn("flex min-h-14 flex-1 flex-col items-center justify-center gap-1 text-[11px]", isCurrent ? "text-ink" : "text-ink-faint active:text-ink-subtle")}
    >
      <Icon className="h-5 w-5" aria-hidden="true" />
      {label}
    </Link>
  )
}

function ChannelNav() {
  const channelsAfterNew = useIsHostAccessDenied() ? CHANNELS_AFTER_NEW_WITHOUT_HOST_ACCESS : CHANNELS_AFTER_NEW
  return (
    <nav aria-label="Channels" className="flex shrink-0 items-center border-t border-divider bg-surface pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]">
      {CHANNELS_BEFORE_NEW.map((channel) => <ChannelLink key={channel.href} channel={channel} />)}
      <Link href={NEW_HREF} aria-label="New session" className="flex min-h-14 flex-1 items-center justify-center">
        <span className="button-primary flex h-11 w-11 items-center justify-center rounded-full shadow-[var(--shadow-md)] active:opacity-80">
          <Plus className="h-5 w-5" aria-hidden="true" />
        </span>
      </Link>
      {channelsAfterNew.map((channel) => <ChannelLink key={channel.href} channel={channel} />)}
    </nav>
  )
}
