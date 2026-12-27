// The setup form as a question before a session starts: `ask` waits until the user saved the form, put it off or closed it.
// "Not now" is remembered per repository in this browser: later sessions start without asking, their note (`WorktreeNote`) opens the form.
"use client"

import { useEffect, useRef, useState } from "react"
import { readStorage, writeStorage } from "@/lib/storage"

export type SetupAnswer = "saved" | "later" | "cancelled"

const declinedKey = (repo: string) => `factory-setup-declined:${repo}`

export function useSetupQuestion(repo: string) {
  const [isOpen, setOpen] = useState(false)
  const answerRef = useRef<((answer: SetupAnswer) => void) | null>(null)
  // A launcher that goes away leaves no send waiting
  useEffect(() => () => answerRef.current?.("cancelled"), [])

  const answer = (given: SetupAnswer) => {
    setOpen(false)
    answerRef.current?.(given)
    answerRef.current = null
  }
  const ask = (): Promise<SetupAnswer> => {
    if (readStorage(declinedKey(repo)) !== null) return Promise.resolve("later")
    answerRef.current?.("cancelled")
    setOpen(true)
    return new Promise((resolve) => { answerRef.current = resolve })
  }
  const decline = () => {
    writeStorage(declinedKey(repo), "1")
    answer("later")
  }
  return {
    ask,
    dialog: { repo, open: isOpen, onClose: () => answer("cancelled"), onSaved: () => answer("saved"), dismiss: { label: "Not now", run: decline } },
  }
}
