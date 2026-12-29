// The phone's page of one workbench document, `/m/document?path=<listed path>`.
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { WORKBENCH_HREF } from "@/features/mobile/routes"
import { AlertNote } from "@/features/mobile/ui"
import { DocumentScreen } from "@/features/mobile/workbench/DocumentScreen"

function DocumentPageBody() {
  const path = useSearchParams().get("path")
  if (!path) {
    return (
      <MobileScreen title="Document" back={WORKBENCH_HREF}>
        <AlertNote>No document given</AlertNote>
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
