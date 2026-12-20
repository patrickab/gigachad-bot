// The phone's sessions channel `/m/sessions`: agent sessions and chats in one searchable list (`features/mobile/sessions`).
"use client"

import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SessionList } from "@/features/mobile/sessions/SessionList"

export default function MobileSessionsPage() {
  return <MobileScreen title="Sessions"><SessionList /></MobileScreen>
}
