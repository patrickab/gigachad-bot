/** Keeps the last snapshot of each repository in memory and reads it again only when something it was read from changed. */
import { recordingFileReads, type FileReads } from "../file-reads.ts";
import type { KnownRepository } from "../store.ts";
import { readRepository } from "./snapshot.ts";
import type { RepositorySnapshot } from "./types.ts";

export interface KeptSnapshot {
  snapshot: RepositorySnapshot;
  /** Equal as long as nothing the snapshot was read from changed. */
  fingerprint: string;
}

interface KeptRead extends KeptSnapshot {
  checkoutDir: string;
  reads: FileReads;
}

export interface SnapshotKeeper {
  /** The snapshot of the repository as it is now; concurrent requests share one read. */
  read(repository: KnownRepository): Promise<KeptSnapshot>;
  /** Drop what is kept of the repository named `name`. */
  forget(name: string): void;
}

/** A keeper of the snapshots of repositories whose stores lie under `root` (default memory-store's). */
export function createSnapshotKeeper(root?: string): SnapshotKeeper {
  const keptReads = new Map<string, Promise<KeptRead>>();

  function readAndKeep(repository: KnownRepository): Promise<KeptRead> {
    const read = readRecorded(repository, root);
    keptReads.set(repository.name, read);
    read.catch(() => {
      if (keptReads.get(repository.name) === read) keptReads.delete(repository.name);
    });
    return read;
  }

  async function currentRead(repository: KnownRepository): Promise<KeptRead> {
    const kept = keptReads.get(repository.name);
    if (kept === undefined) return readAndKeep(repository);
    const keptRead = await kept.catch(() => null);
    const isReusable = keptRead !== null && keptRead.checkoutDir === repository.checkoutDir && keptRead.reads.isSettled && keptRead.reads.isUnchanged();
    if (isReusable) return keptRead;
    // Another request replaced the read meanwhile: share that one instead of reading once more
    if (keptReads.get(repository.name) !== kept) return currentRead(repository);
    return readAndKeep(repository);
  }

  return { read: currentRead, forget: (name) => void keptReads.delete(name) };
}

async function readRecorded({ name, checkoutDir }: KnownRepository, root: string | undefined): Promise<KeptRead> {
  const { result: snapshot, reads } = await recordingFileReads(() => readRepository(checkoutDir, { store: name, root }));
  // An unsettled read may hold other content than the next one with the same file stamps
  const fingerprint = reads.fingerprint + Bun.hash(JSON.stringify(snapshot));
  return { checkoutDir, snapshot, fingerprint, reads };
}
