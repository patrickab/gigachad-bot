// What a presentation window is opened with, carried in the `/present` address.
import { appPath } from "@/lib/paths"

export type PresentRole = "audience" | "presenter"

export interface PresentParams {
  pdfUrl: string
  role: PresentRole
  /** Name of the BroadcastChannel the talk's windows sync their slide on. */
  channel: string
}

export function presentHref({ pdfUrl, role, channel }: PresentParams): string {
  return `${appPath("/present")}?${new URLSearchParams({ pdf: pdfUrl, role, channel })}`
}

/** A popup, so it can be moved to another screen. Null when the browser blocks it. */
export function openPresentWindow(params: PresentParams): Window | null {
  return window.open(presentHref(params), "_blank", "popup")
}

/** Null when the query is incomplete. */
export function parsePresentQuery(search: string): PresentParams | null {
  const query = new URLSearchParams(search)
  const pdfUrl = query.get("pdf")
  const role = query.get("role")
  const channel = query.get("channel")
  if (!pdfUrl || !channel || (role !== "audience" && role !== "presenter")) return null
  return { pdfUrl, role, channel }
}
