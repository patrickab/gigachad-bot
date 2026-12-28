// Pi's models and logins, shared with running Pi processes through Pi's agent dir; changed model files apply without a
// restart. Writes only `auth.json`, when a token is refreshed, and fetches no model catalog.
import { stat } from "node:fs/promises";
import { join } from "node:path";
import type { Models, ModelsStore, ModelsStoreEntry } from "@earendil-works/pi-ai";
import { getAgentDir, ModelRuntime } from "@earendil-works/pi-coding-agent";

class ReadOnlyModelsStore implements ModelsStore {
  constructor(private readonly path: string) {}

  async read(providerId: string): Promise<ModelsStoreEntry | undefined> {
    const file = Bun.file(this.path);
    if (!(await file.exists())) return undefined;
    try {
      const entries = (await file.json()) as Record<string, ModelsStoreEntry>;
      return entries[providerId];
    } catch {
      return undefined; // Mid-write by Pi or corrupt: the built-in catalog still applies
    }
  }

  async write(): Promise<void> {}

  async delete(): Promise<void> {}
}

function createPiRuntime(modelsPath: string, modelsStorePath: string): Promise<ModelRuntime> {
  return ModelRuntime.create({
    modelsPath,
    modelsStore: new ReadOnlyModelsStore(modelsStorePath),
    allowModelNetwork: false,
  });
}

/** Keeps the models loaded before while `models.json` is malformed. */
async function reloadValidModels(runtime: ModelRuntime, modelsPath: string): Promise<void> {
  const probe = await ModelRuntime.create({ modelsPath, allowModelNetwork: false, refreshOnCreate: false });
  // Private: the public `getError` also reports a single unusable provider, which Pi skips by itself
  const isMalformed = probe["config"].getError() !== undefined;
  if (isMalformed) {
    // Without Pi's error text: it can quote the file, which holds API keys
    console.warn(`completion-bridge: ${modelsPath} is malformed, keeping the models loaded before`);
    return;
  }
  await runtime.refresh({ allowNetwork: false });
}

async function fileStamp(path: string): Promise<string> {
  try {
    // The inode tells a file replaced by an atomic rename from the one before
    const { ino, size, mtimeMs } = await stat(path);
    return `${ino}:${size}:${mtimeMs}`;
  } catch {
    return "missing";
  }
}

/** The runtime is created on first use; a failed start or reload is retried by the next call. */
export function reloadingPiRuntime(): () => Promise<Models> {
  let runtime: Promise<ModelRuntime> | undefined;
  let loadedStamp: string | undefined;
  let reload: Promise<unknown> | undefined;
  return async () => {
    const modelsPath = join(getAgentDir(), "models.json");
    const modelsStorePath = join(getAgentDir(), "models-store.json");
    const stamp = `${await fileStamp(modelsPath)}|${await fileStamp(modelsStorePath)}`;
    if (!runtime) {
      loadedStamp = stamp; // Stamped before the load, so a change during it reloads on the next call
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
        loadedStamp = undefined;
        throw error;
      });
    }
    await reload; // Concurrent calls wait for the reload one of them started
    return current;
  };
}

/** Renews `provider`'s OAuth login, if any, unless it stays valid for `minValidityMs`. */
export async function renewLogin(provider: string, minValidityMs: number): Promise<void> {
  const runtime = await ModelRuntime.create({ allowModelNetwork: false, refreshOnCreate: false });
  await runtime.getAuth(provider, { minOAuthValidityMs: minValidityMs });
}
