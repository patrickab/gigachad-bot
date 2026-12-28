// The phone UI's entry `/m`: redirects to the sessions list in the browser, as a static export has no server redirect.
"use client"

import { useRouter } from "next/navigation"
import { useEffect } from "react"
import { SESSIONS_HREF } from "@/features/mobile/routes"

export default function MobileEntryPage() {
  const router = useRouter()
  useEffect(() => {
    router.replace(SESSIONS_HREF)
  }, [router])
  return null
}
