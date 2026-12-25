// Pi's model runtime for the Pi adapter: Pi's registry, `auth.json` and token refresh.
// - Consumes the Pi agent dir (`PI_CODING_AGENT_DIR`, default `~/.pi/agent`): `auth.json`, `models.json`, `models-store.json`.
// - Provides `reloadingPiRuntime`, a pi-ai `Models` collection shared with running Pi processes that reloads when
//   `models.json` (the backend syncs Ollama's models into it) or `models-store.json` (Pi's catalog refresh adds new
//   models) changes, so no restart is needed. A `models.json` that became malformed is not loaded: Pi would drop every
//   custom provider without an error, so the models loaded before stay until the file is valid again.
// - Writes only `auth.json`, when an OAuth token is refreshed (under Pi's own file lock, so a rotated refresh token is
//   never lost to the Pi sessions sharing it). The model catalog store is read-only here and catalogs are never
//   refreshed over the network: Pi itself keeps `models-store.json` current.
import { stat } from "node:fs/promises";
import { join } from "node:path";
import type { Models, ModelsStore, ModelsStoreEntry } from "@earendil-works/pi-ai";
import { getAgentDir, ModelRuntime } from "@earendil-works/pi-coding-agent";

/** Pi's `models-store.json`, read on demand, writes dropped. */
class ReadOnlyModelsStore implements ModelsStore {
  constructor(private readonly path: string) {}

  async read(providerId: string): Promise<ModelsStoreEntry | undefined> {
    const file = Bun.file(this.path);
    if (!(await file.exists())) return undefined;
    try {
      const entries = (await file.json()) as Record<string, ModelsStoreEntry>;
      return entries[providerId];
    } catch {
      return undefined; // Mid-write by Pi or corrupt: the built-in catalog still applies.
    }
  }

  async write(): Promise<void> {}

  async delete(): Promise<void> {}
}

/** Create Pi's `ModelRuntime` over `modelsPath` with a read-only catalog store and no network catalog refresh. */
function createPiRuntime(modelsPath: string, modelsStorePath: string): Promise<ModelRuntime> {
  return ModelRuntime.create({
    modelsPath,
    modelsStore: new ReadOnlyModelsStore(modelsStorePath),
    allowModelNetwork: false,
  });
}

/** Reload `runtime` from the changed model files, or keep its models when `models.json` is malformed. */
async function reloadValidModels(runtime: ModelRuntime, modelsPath: string): Promise<void> {
  const probe = await ModelRuntime.create({ modelsPath, allowModelNetwork: false, refreshOnCreate: false });
  // The private config, since the public `getError` also reports a single unusable provider, which Pi skips by itself
  const isMalformed = probe["config"].getError() !== undefined;
  if (isMalformed) {
    // Without Pi's error text: it can quote the file, which holds API keys
    console.warn(`completion-bridge: ${modelsPath} is malformed, keeping the models loaded before`);
    return;
  }
  await runtime.refresh({ allowNetwork: false });
}

/** A file's inode, size and mtime (`missing` while absent): a sync's atomic rename changes the inode. */
async function fileStamp(path: string): Promise<string> {
  try {
    const { ino, size, mtimeMs } = await stat(path);
    return `${ino}:${size}:${mtimeMs}`;
  } catch {
    return "missing";
  }
}

/** Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last call. */
export function reloadingPiRuntime(): () => Promise<Models> {
  let runtime: Promise<ModelRuntime> | undefined;
  let loadedStamp: string | undefined;
  let reload: Promise<unknown> | undefined;
  return async () => {
    const modelsPath = join(getAgentDir(), "models.json");
    const modelsStorePath = join(getAgentDir(), "models-store.json");
    const stamp = `${await fileStamp(modelsPath)}|${await fileStamp(modelsStorePath)}`;
    if (!runtime) {
      loadedStamp = stamp; // Stamped before the load, so a change during it reloads on the next call.
      runtime = createPiRuntime(modelsPath, modelsStorePath).catch((error) => {
        runtime = undefined;
        throw error;
      });
      return runtime;
    }
    const current = await runtime;
    if (stamp !== loadedStamp) {
      loadedStamp = stamp;
      reload = reloadValidModels(current, modelsPath).catch((error) => {
        loadedStamp = undefined; // Retry on the next call.
        throw error;
      });
    }
    await reload; // Concurrent calls wait for the reload one of them started.
    return current;
  };
}

/** Renews `provider`'s OAuth login under Pi's file lock unless it stays valid for `minValidityMs`; does nothing without one. */
export async function renewLogin(provider: string, minValidityMs: number): Promise<void> {
  const runtime = await ModelRuntime.create({ allowModelNetwork: false, refreshOnCreate: false });
  await runtime.getAuth(provider, { minOAuthValidityMs: minValidityMs });
}
