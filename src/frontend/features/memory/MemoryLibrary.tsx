// A memory-store plugin as a library: the overview of its topics, one per line, a topic with subtopics as a section (`MemoryLibrary`), and one topic as a page to edit (`MemoryTopic`).
// State and writes live in useMemoryLibrary. A source that takes no edits shows no controls for them.
"use client"

import { useState, type FormEvent } from "react"
import { Plus, Trash2, X } from "lucide-react"
import { EditorPage, EditorProperty, EditorSection } from "@/components/ui/EditorPage"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_CARD_CLASS, LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryNote, LibraryScroll, LibrarySearch, LibrarySection } from "@/components/ui/Library"
import { ListRow } from "@/components/ui/ListRow"
import { Spinner } from "@/components/ui/PageChrome"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import type { TopicNode } from "@/lib/domain/memory"
import { cn } from "@/lib/utils"
import { EditableText } from "./EditableText"
import { matchingTopics, topicSections, topicTitle } from "./memoryUtils"
import type { MemoryStoreSource } from "./snapMemoryView"
import { useMemoryLibrary, type MemoryPage } from "./useMemoryLibrary"

/** The topics of `source` as an overview; `shownTopic` is the one on screen beside it. */
export function MemoryLibrary({ source, isShown, shownTopic, onOpen }: { source: MemoryStoreSource; isShown: boolean; shownTopic: string | null; onOpen: (topic: string) => void }) {
  const { tree, error, dismissError, createTopic } = useMemoryLibrary(source, null, isShown)
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <TopicList tree={tree} shownTopic={shownTopic} onOpen={onOpen} onCreate={source.edit && createTopic} />
      {!tree && !error && <Spinner label="Loading memory" />}
      <MemoryError error={error} onDismiss={dismissError} />
    </div>
  )
}

/** One topic of `source` as a page to edit, the content beside the overview. */
export function MemoryTopic({ source, topic, isShown }: { source: MemoryStoreSource; topic: string; isShown: boolean }) {
  const library = useMemoryLibrary(source, topic, isShown)
  const { page, error, dismissError, describe } = library
  const canEdit = source.edit !== undefined
  return (
    <EditorPage title={topicTitle(topic)} notice={<MemoryError error={error} onDismiss={dismissError} />}
      properties={page && <EditorProperty label="About">
        {canEdit
          ? <EditableText value={page.descriptor} label="Descriptor" onCommit={describe} className="min-w-0 flex-1 text-xs leading-5 text-ink" />
          : <p className="min-w-0 flex-1 text-xs leading-5 text-ink">{page.descriptor}</p>}
      </EditorProperty>}>
      {page ? <Facts page={page} library={library} canEdit={canEdit} /> : !error && <Spinner label="Loading memory" />}
    </EditorPage>
  )
}

function MemoryError({ error, onDismiss }: { error: string | null; onDismiss: () => void }) {
  return error && (
    <div role="alert" className="mt-auto flex shrink-0 items-center justify-between gap-3 border-t border-divider/50 px-4 py-2 text-xs text-danger">
      <span className="min-w-0 break-words">{error}</span>
      <IconButton icon={X} label="Dismiss memory error" className={LIBRARY_ICON_CLASS} onClick={onDismiss} />
    </div>
  )
}

function TopicList({ tree, shownTopic, onOpen, onCreate }: {
  tree: TopicNode[] | null
  shownTopic: string | null
  onOpen: (topic: string) => void
  onCreate?: (path: string, descriptor: string) => void
}) {
  const [query, setQuery] = useState("")
  const [isCreating, setIsCreating] = useState(false)
  const sections = topicSections(matchingTopics(tree ?? [], query))
  return (
    <>
      <LibrarySearch label="Search topics" query={query} onQuery={setQuery}
        actions={onCreate && <IconButton icon={Plus} label="New topic" onClick={() => setIsCreating(true)} />} />
      {tree && (
        <LibraryScroll>
          {isCreating && onCreate && <NewTopic onCreate={onCreate} onDone={() => setIsCreating(false)} />}
          {sections.length === 0 && <LibraryNote>{query.trim() ? "No matches" : "No topics yet"}</LibraryNote>}
          {sections.map(({ name, topics }) => {
            const rows = (
              <ul className="pb-2">
                {topics.map((node) => (
                  <li key={node.path}>
                    <ListRow mark={name ? null : undefined} title={topicTitle(node.path, name)} label={`Open ${node.path}`} hint={node.descriptor} end={node.factCount}
                      isShown={node.path === shownTopic} onOpen={() => onOpen(node.path)} />
                  </li>
                ))}
              </ul>
            )
            return name ? <LibrarySection key={name} name={topicTitle(name)} count={topics.length}>{rows}</LibrarySection> : <div key="">{rows}</div>
          })}
        </LibraryScroll>
      )}
    </>
  )
}

const FIELD_CLASS = "w-full min-w-0 bg-transparent text-xs text-ink outline-none placeholder:text-ink-faint"

/** The card of a topic to come: its path and one-line description. Enter creates, Esc cancels. */
function NewTopic({ onCreate, onDone }: { onCreate: (path: string, descriptor: string) => void; onDone: () => void }) {
  const [path, setPath] = useState("")
  const [descriptor, setDescriptor] = useState("")
  useEscapeLayer(onDone, true)
  const topic = path.trim()
  const line = descriptor.trim()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!topic || !line) return
    onCreate(topic, line)
    onDone()
  }
  return (
    <form aria-label="New topic" onSubmit={submit} className={cn("mb-2 flex flex-col gap-1.5 px-3 py-2", LIBRARY_CARD_CLASS)}>
      <input autoFocus aria-label="Topic path" placeholder="topic/subtopic" value={path} onChange={(event) => setPath(event.target.value)} className={cn(FIELD_CLASS, "font-medium")} />
      <input aria-label="Descriptor" placeholder="What belongs in it" value={descriptor} onChange={(event) => setDescriptor(event.target.value)} className={FIELD_CLASS} />
      <div className="-mr-1 flex justify-end gap-1 text-xs">
        <button type="button" onClick={onDone} className="rounded-md px-2 py-1 text-ink-subtle hover:text-ink">Cancel</button>
        <button type="submit" disabled={!topic || !line} className="rounded-md px-2 py-1 text-ink hover:bg-hover disabled:opacity-40">Create</button>
      </div>
    </form>
  )
}

/** A fact per line, newest change first. */
function Facts({ page: { facts }, library, canEdit }: { page: MemoryPage; library: ReturnType<typeof useMemoryLibrary>; canEdit: boolean }) {
  const [isAdding, setIsAdding] = useState(false)
  return (
    <EditorSection name="Facts" actions={canEdit && <IconButton icon={Plus} label="New fact" className={LIBRARY_ICON_CLASS} onClick={() => setIsAdding(true)} />}>
      <ul aria-label="Facts" className="divide-y divide-divider/40 text-xs leading-5 text-ink @2xl:text-sm @2xl:leading-6">
        {isAdding && (
          <li className="py-1.5">
            <EditableText value="" label="New fact" multiline startEditing onCommit={library.add} onDone={() => setIsAdding(false)} />
          </li>
        )}
        {facts.map((fact) => (
          <li key={fact.id} className="group/fact flex items-start gap-1 py-1.5">
            {canEdit
              ? <EditableText value={fact.text} label="Fact" multiline className="min-w-0 flex-1 break-words" onCommit={(text, seen) => library.update(fact.id, text, seen)} />
              : <p className="min-w-0 flex-1 whitespace-pre-wrap break-words">{fact.text}</p>}
            {canEdit && <IconButton icon={Trash2} label="Delete fact" onClick={() => library.remove(fact.id)}
              className={cn(LIBRARY_ICON_CLASS, "opacity-0 focus-visible:opacity-100 group-hover/fact:opacity-100 [@media(hover:none)]:opacity-100")} />}
          </li>
        ))}
      </ul>
      {facts.length === 0 && !isAdding && <p className="py-1.5 text-xs text-ink-faint">No facts yet</p>}
    </EditorSection>
  )
}
