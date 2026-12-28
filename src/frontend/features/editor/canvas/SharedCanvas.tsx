// A canvas opened through a share link, synced live with the owner's through the link's routes.
"use client"

import { CollaborativeCanvasEditor } from "./CanvasEditor"
import { sharedCanvasEndpoint } from "@/lib/client"

export function SharedCanvas({ secret }: { secret: string }) {
  return <CollaborativeCanvasEditor endpoint={sharedCanvasEndpoint(secret)} isGuest />
}
