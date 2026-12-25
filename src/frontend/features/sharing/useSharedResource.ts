// What a share link opens. Only the backend's 404 means an unknown, rotated or revoked link; any other failure
// leaves the link's state open. A retry is the caller's remount.
"use client"

import { useLoaded } from "@/hooks/useLoaded"
import { ApiError, readSharedResource, type SharedResource } from "@/lib/client"

/** `resource` is undefined while loading or after a failed load, null for a link that opens nothing. */
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean } {
  const { value, error } = useLoaded(secret, readSharedResource)
  if (error instanceof ApiError && error.status === 404) return { resource: null, hasFailed: false }
  return { resource: value, hasFailed: error !== null }
}
