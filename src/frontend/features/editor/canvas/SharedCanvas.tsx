// A canvas opened through a share link: the owner's collaboration, through the link's routes.
"use client"

import { CollaborativeCanvasEditor } from "./CanvasEditor"
import { sharedCanvasEndpoint } from "@/lib/client"

/** A canvas opened through a share link: the same collaboration as the owner's, through the link's routes. */
export function SharedCanvas({ secret }: { secret: string }) {
  return <CollaborativeCanvasEditor endpoint={sharedCanvasEndpoint(secret)} isGuest />
}
