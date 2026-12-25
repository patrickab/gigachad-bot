// The phone's factory wave `/m/wave?repo=<path>&id=<wave id>` (contract mobile-ui): one wave in `WaveScreen`.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { WaveScreen } from "@/features/mobile/factory/WaveScreen"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { FACTORY_HREF } from "@/features/mobile/routes"
import { EmptyNote } from "@/features/mobile/ui"

function PageBody() {
  const params = useSearchParams()
  const repo = params.get("repo")
  const id = params.get("id")
  if (!repo || !id) return <MobileScreen title="Wave" back={FACTORY_HREF}><EmptyNote>No wave given</EmptyNote></MobileScreen>
  return <WaveScreen key={id} repo={repo} waveId={id} />
}

export default function MobileWavePage() {
  return <Suspense><PageBody /></Suspense>
}
