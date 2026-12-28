// Loads what a share link opens; a retry takes a remount.
"use client"

import { useLoaded } from "@/hooks/useLoaded"
import { ApiError, readSharedResource, type SharedResource } from "@/lib/client"

/** `resource` is undefined while loading or after a failed load, null for an unknown or revoked link. */
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean } {
  const { value, error } = useLoaded(secret, readSharedResource)
  if (error instanceof ApiError && error.status === 404) return { resource: null, hasFailed: false }
  return { resource: value, hasFailed: error !== null }
}
