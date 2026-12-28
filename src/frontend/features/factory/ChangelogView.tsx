// The changelog of a repository: what each merge on its default branch changed, newest first, as one document.
// It is read when the view opens; a failed read offers a retry.
"use client"

import { useCallback, useState } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useLoaded } from "@/hooks/useLoaded"
import { callFactory } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** `repo` is any directory in the repository's checkout. */
export function ChangelogView({ repo }: { repo: string }) {
  const [attempt, setAttempt] = useState(0)
  const load = useCallback(() => callFactory<{ markdown: string }>("repos.changelog", { repo }), [repo])
  const { value, error } = useLoaded(attempt, load)

  return <div className="h-full overflow-y-auto px-6 py-8">
    <div className="mx-auto max-w-3xl">
      {error ? <LoadFailure message={errorMessage(error, "Could not read the changelog")} onRetry={() => setAttempt((count) => count + 1)} />
        : value === undefined ? <LoadingPlaceholder />
        : value.markdown === "" ? <p className="py-6 text-center text-xs text-ink-faint">No merges recorded yet. The next one appears here.</p>
        : <LaTeXMarkdown content={value.markdown} />}
    </div>
  </div>
}
