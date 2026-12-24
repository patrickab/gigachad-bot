"use client"

// What each merge on a repository's default branch changed, newest first: the factory's changelog (`repos.changelog`) as one document.
import { useCallback, useState } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useLoaded } from "@/hooks/useLoaded"
import { callFactory } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** The changelog of the repository that `repo`, a directory in its checkout, belongs to; read when it opens. */
export function ChangelogView({ repo }: { repo: string }) {
  const [attempt, setAttempt] = useState(0)
  // A new attempt is a new `load`, which reads again
  const load = useCallback((directory: string) => {
    void attempt
    return callFactory<{ markdown: string }>("repos.changelog", { repo: directory })
  }, [attempt])
  const { value, error } = useLoaded(repo, load)

  return <div className="h-full overflow-y-auto px-6 py-8">
    <div className="mx-auto max-w-3xl">
      {error ? <LoadFailure message={errorMessage(error, "Could not read the changelog")} onRetry={() => setAttempt((count) => count + 1)} />
        : value === undefined ? <LoadingPlaceholder />
        : value.markdown === "" ? <p className="py-6 text-center text-xs text-ink-faint">No merges recorded yet. The next one appears here.</p>
        : <LaTeXMarkdown content={value.markdown} />}
    </div>
  </div>
}
