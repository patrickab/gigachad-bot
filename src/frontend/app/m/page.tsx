// The phone UI's entry `/m`: a client redirect to the sessions channel (a static export has no server redirect).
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
