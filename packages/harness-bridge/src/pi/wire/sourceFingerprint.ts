// The fingerprint of the sources a Pi service runs: `service/main.ts` takes it at the service's start, `client.ts` compares it
// with the one of its own process, and that with the sources on disk.
// - Covers this package's whole `src` (the engine, its wire and service folders, what they import and the Pi extensions it copies) and the launch's
//   extra modules, by content: a checkout elsewhere with the same sources has the same fingerprint
// - Not covered: installed packages, and files an extra module imports
// - Imports Node modules only: `service/main.ts` loads this file before the sources it fingerprints
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE_ROOT = fileURLToPath(new URL("../../", import.meta.url));

/** Reads the sources anew at each call; throws when one cannot be read. */
export function readSourceFingerprint(extraModules: readonly string[] = []): string {
  const sourceFiles = readdirSync(SOURCE_ROOT, { recursive: true, encoding: "utf8" })
    .filter((name) => name.endsWith(".ts"))
    .sort();

  const fingerprint = createHash("sha256");
  for (const name of sourceFiles) fingerprint.update(`${name}\0`).update(contentHash(join(SOURCE_ROOT, name)));
  for (const path of extraModules) fingerprint.update(contentHash(path));
  return fingerprint.digest("hex");
}

function contentHash(path: string): Buffer {
  return createHash("sha256").update(readFileSync(path)).digest();
}
