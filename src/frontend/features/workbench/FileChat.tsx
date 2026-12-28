// The chat of a file its owner only views, e.g. a PDF or a canvas, without an editor.
"use client"

import { ErrorText } from "@/components/ui/ErrorText"
import { FilePanel } from "@/features/editor/FilePanel"
import { useRefusedOutgoing, type OutgoingText } from "@/hooks/useOutgoing"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { useLoaded } from "@/hooks/useLoaded"
import { prepareWorkbench } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { DocumentChat } from "./DocumentChat"
import { fileLead } from "@/lib/workbenchLead"
import { useDocumentChat } from "@/hooks/useDocumentChat"

interface FileChatProps {
  width: number
  onClose: () => void
  modelProps: PiCatalogProps
  /** Names the file to a new thread in `cwd`, by default its `File:` line. */
  lead?: (cwd: string) => string
  /** Text and files to put into the composer draft, e.g. a canvas screenshot. */
  insertion?: PiInsertion | null
  onInserted?: () => void
  /** A message to send in the shown thread, e.g. the comments on a PDF. */
  outgoing?: OutgoingText | null
}

export function FileChat({ path, ...props }: FileChatProps & { path: string }) {
  const { value: prepared, error } = useLoaded(path, prepareWorkbench)
  useRefusedOutgoing(props.outgoing ?? null, !prepared && Boolean(error))

  if (!prepared) {
    return (
      <FilePanel label="Chat" bare onClose={props.onClose} width={props.width}>
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{error ? <ErrorText>{errorMessage(error, "Could not open the chat of this file")}</ErrorText> : "Loading…"}</div>
      </FilePanel>
    )
  }
  return <PreparedFileChat key={prepared.path} path={prepared.path} {...props} />
}

function PreparedFileChat({ path, lead, ...props }: FileChatProps & { path: string }) {
  const chat = useDocumentChat(path, lead ?? ((cwd) => fileLead(path, cwd)))
  useRefusedOutgoing(props.outgoing ?? null, chat.error !== null && chat.opened === null)
  return <DocumentChat chat={chat} {...props} />
}
