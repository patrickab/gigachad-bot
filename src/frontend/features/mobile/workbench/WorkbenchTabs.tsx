// The two lists of the phone's workbench channel as tabs: documents (`/m/workbench`) and canvases (`/m/canvases`), each its own address.
"use client"

import Link from "next/link"
import { useRouter } from "next/navigation"
import { cn } from "@/lib/utils"
import { CANVASES_HREF, WORKBENCH_HREF } from "../routes"
import { replaceScreen } from "../screenTrail"

const TABS = [{ label: "Documents", href: WORKBENCH_HREF }, { label: "Canvases", href: CANVASES_HREF }]

export function WorkbenchTabs({ current }: { current: string }) {
  const router = useRouter()
  return (
    <nav aria-label="Workbench" className="flex gap-1 px-3">
      {TABS.map(({ label, href }) => (
        <Link key={href} href={href} onNavigate={(event) => { event.preventDefault(); if (href !== current) replaceScreen(router, href) }} aria-current={href === current ? "page" : undefined} className="flex min-h-11 items-center">
          <span className={cn("rounded-full px-3.5 py-1.5 text-sm", href === current ? "bg-surface-elevated font-medium text-ink" : "text-ink-subtle")}>{label}</span>
        </Link>
      ))}
    </nav>
  )
}
