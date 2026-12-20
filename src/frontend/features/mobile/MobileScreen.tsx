// The frame of every phone page under `/m` (contract mobile-ui): header with back link, title, actions and the data layer's
// aggregate connection state, a body that scrolls itself, and the channel nav on a channel's root screen.
// - Installs the data layer's platform at module load: every `/m` page renders this screen, so its module runs before
//   any request of the page
// - Touch targets stay at least 44 px (`h-11`/`min-w-11`); safe-area insets pad the header top and the bottom edge
"use client"

import Link from "next/link"
import { usePathname } from "next/navigation"
import { useSyncExternalStore, type ReactNode } from "react"
import { ChevronLeft, FlaskConical, MessageSquare, Shapes, type LucideIcon } from "lucide-react"
import { configureClient, connectionState, subscribeConnectionState, type ConnectionState } from "@/lib/client"
import { browserClientPlatform } from "@/lib/clientSetup"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import { CANVASES_HREF, SESSIONS_HREF, WORKBENCH_HREF } from "./routes"

configureClient(browserClientPlatform)

interface MobileScreenProps {
  title: string
  /** Href of the screen one level up; absent on a channel's root screen, which shows the channel nav instead */
  back?: string
  /** Header controls at the right edge */
  actions?: ReactNode
  children: ReactNode
}

const CHANNELS: { label: string; href: string; icon: LucideIcon }[] = [
  { label: "Sessions", href: SESSIONS_HREF, icon: MessageSquare },
  { label: "Canvas", href: CANVASES_HREF, icon: Shapes },
  { label: "Workbench", href: WORKBENCH_HREF, icon: FlaskConical },
]

const CONNECTION_LABEL: Record<Exclude<ConnectionState, "open">, string> = {
  connecting: "Connecting",
  reconnecting: "Reconnecting",
  offline: "Offline",
}

/** One phone page: header, a self-scrolling body, and the channel nav when it has no back link. */
export function MobileScreen({ title, back, actions, children }: MobileScreenProps) {
  return (
    <div className="flex h-dvh flex-col bg-paper text-ink">
      <header className="flex shrink-0 items-center gap-1 border-b border-divider px-2 pt-[env(safe-area-inset-top)] pl-[max(0.5rem,env(safe-area-inset-left))] pr-[max(0.5rem,env(safe-area-inset-right))]">
        {back && (
          <Link href={back} aria-label="Back" className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-ink-subtle active:bg-hover">
            <ChevronLeft className="h-5 w-5" aria-hidden="true" />
          </Link>
        )}
        <h1 className={cn("min-w-0 flex-1 truncate py-3 text-base font-medium", !back && "pl-2")}>{title}</h1>
        <ConnectionIndicator />
        {actions && <div className="flex shrink-0 items-center gap-1">{actions}</div>}
      </header>
      <main className={cn("min-h-0 flex-1 overflow-y-auto pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]", back && "pb-[env(safe-area-inset-bottom)]")}>
        {children}
      </main>
      {!back && <ChannelNav />}
    </div>
  )
}

/** The aggregate connection state of the data layer's streams, shown only while it is not `open`. */
function ConnectionIndicator() {
  const state = useSyncExternalStore(subscribeConnectionState, connectionState, () => "open" as const)
  if (state === "open") return null
  return (
    <span role="status" className="flex shrink-0 items-center gap-1.5 px-1 text-xs text-ink-subtle">
      <StatusDot tone={state === "offline" ? "error" : "active"} />
      {CONNECTION_LABEL[state]}
    </span>
  )
}

function ChannelNav() {
  const pathname = usePathname()
  return (
    <nav className="flex shrink-0 border-t border-divider pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]">
      {CHANNELS.map(({ label, href, icon: Icon }) => {
        const isCurrent = pathname === href
        return (
          <Link
            key={href}
            href={href}
            aria-current={isCurrent ? "page" : undefined}
            className={cn("flex min-h-14 flex-1 flex-col items-center justify-center gap-0.5 text-xs", isCurrent ? "text-ink" : "text-ink-faint active:text-ink-subtle")}
          >
            <Icon className="h-5 w-5" aria-hidden="true" />
            {label}
          </Link>
        )
      })}
    </nav>
  )
}
