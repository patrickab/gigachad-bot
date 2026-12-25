// The phone's new-session screen `/m/new?kind=agent|chat|task&repo=<path>&text=<first text>` (contract mobile-ui), all optional.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { NewSession } from "@/features/mobile/new/NewSession"
import type { NewSessionKind } from "@/features/mobile/routes"

const KINDS: readonly string[] = ["agent", "chat", "task"] satisfies NewSessionKind[]

function NewPageBody() {
  const params = useSearchParams()
  const kind = params.get("kind")
  return <NewSession kind={kind && KINDS.includes(kind) ? kind as NewSessionKind : "agent"} repo={params.get("repo")} text={params.get("text") ?? ""} />
}

export default function MobileNewPage() {
  return <Suspense><NewPageBody /></Suspense>
}
