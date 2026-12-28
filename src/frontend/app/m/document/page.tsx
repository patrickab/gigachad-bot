// The phone's page of one workbench document, `/m/document?path=<listed path>`.
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { WORKBENCH_HREF } from "@/features/mobile/routes"
import { DocumentScreen } from "@/features/mobile/workbench/DocumentScreen"

function DocumentPageBody() {
  const path = useSearchParams().get("path")
  if (!path) {
    return (
      <MobileScreen title="Document" back={WORKBENCH_HREF}>
        <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">No document given: the link names none</p>
      </MobileScreen>
    )
  }
  return <DocumentScreen key={path} listedPath={path} />
}

export default function MobileDocumentPage() {
  return (
    <Suspense>
      <DocumentPageBody />
    </Suspense>
  )
}
