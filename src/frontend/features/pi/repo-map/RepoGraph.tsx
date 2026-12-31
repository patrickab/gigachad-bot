// The graph of a repository's map with its loading and failure states.
"use client"

import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryNote } from "@/components/ui/Library"
import { RepoCanvas } from "./RepoCanvas"
import { useRepoGraph } from "./repoGraphs"

export function RepoGraph({ repository, selectedId, isShown, onSelect }: { repository: string; selectedId: string | null; isShown: boolean; onSelect: (id: string | null) => void }) {
  const { graph, error } = useRepoGraph(repository, isShown)
  if (graph) return <RepoCanvas graph={graph} selectedId={selectedId} isShown={isShown} onSelect={onSelect} />
  if (error !== null) return <ErrorText className="p-4">The map could not be read: {error}</ErrorText>
  return <div className="p-2"><LibraryNote>Loading the map…</LibraryNote></div>
}
