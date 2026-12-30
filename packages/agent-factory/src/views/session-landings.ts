/** What a session brought to its target branches: the merged waves it declared and the landed workspaces its thread worked in. */
import { entryText } from "memory-store/changelog";
import type { SessionLanding } from "../answers.ts";
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { waveLanding } from "../wave/wave-record.ts";
import { readWave, sessionWaveFolds } from "../wave/wave-store.ts";
import { listLandedBy, type WorkspaceRecord } from "../workspace/workspaces.ts";

/** Newest first; `origins`: the ids the session is known by, its thread's and its harness's own, which may be the same. */
export async function sessionLandings(origins: readonly string[]): Promise<SessionLanding[]> {
  const found = await Promise.all([...new Set(origins)].flatMap((origin) => [waveLandings(origin), workspaceLandings(origin)]));
  return found.flat().sort((first, second) => second.at.localeCompare(first.at));
}

async function waveLandings(origin: string): Promise<SessionLanding[]> {
  const { folds } = await sessionWaveFolds(origin);
  const merged = folds.filter((fold) => fold.stage === "merged");
  return Promise.all(merged.map(async ({ id, repo, tag, createdAt, merge }) => {
    const file = await readWave(id);
    const mergedAt = file.events.findLast((event) => event.kind === "stage" && event.stage === "merged")?.at;
    const { title, text } = waveLanding(file);
    return { at: mergedAt ?? createdAt, repo, title, text, commit: merge?.to ?? null, wave: { id, tag: tag ?? null } };
  }));
}

async function workspaceLandings(thread: string): Promise<SessionLanding[]> {
  return Promise.all((await listLandedBy(thread)).map(landingOf));
}

/** The commit tells title and time, which a record lacks; one that is gone leaves the workspace's own. */
async function landingOf({ repo, title, createdAt, changelog, lastLand }: WorkspaceRecord): Promise<SessionLanding> {
  const commit = lastLand?.ok === true ? lastLand.commit : null;
  const shown = commit === null ? null : await git(runCommand, repo, ["show", "--no-patch", "--format=%cI%n%s%n%b", commit]).catch(() => null);
  if (shown === null) return { at: createdAt, repo, title, text: changelog ?? "", commit, wave: null };
  const [committedAt = createdAt, subject = title, ...body] = shown.split("\n");
  return { at: new Date(committedAt).toISOString(), repo, title: subject, text: changelog ?? entryText(body.join("\n")), commit, wave: null };
}
