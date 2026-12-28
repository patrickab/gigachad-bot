// Finds the factory's registered repository for a directory.
import { useState } from "react"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import { callFactory } from "@/lib/client"
import type { FactoryRepoAdd } from "@/lib/domain/factory"

function trimSlash(path: string): string {
  return path.replace(/\/+$/, "")
}

async function listRepos(): Promise<string[]> {
  return (await callFactory<{ repos: string[] }>("repos.list")).repos
}

/** Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet. */
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string> {
  const [repos, setRepos] = useState<string[]>([])

  useLoadWhile(enabled, listRepos, setRepos)

  return async (directory) => {
    const known = repos.find((repo) => trimSlash(repo) === trimSlash(directory))
    if (known) return known
    const added = await callFactory<FactoryRepoAdd>("repos.add", { repo: directory })
    setRepos(added.repos)
    return added.repo
  }
}
