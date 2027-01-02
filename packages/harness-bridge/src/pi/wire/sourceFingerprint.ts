// The fingerprint of the sources a Pi service runs: all of this package's `src` and the launch's extra modules, by
// content. Installed packages are not covered.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE_ROOT = fileURLToPath(new URL("../../", import.meta.url));

/** Reads the sources anew at each call; throws when one cannot be read. */
export function readSourceFingerprint(extraModules: readonly string[] = []): string {
  const sourceFiles = readdirSync(SOURCE_ROOT, { recursive: true, encoding: "utf8" })
    .filter((name) => name.endsWith(".ts") || name.endsWith(".json"))
    .sort();

  const fingerprint = createHash("sha256");
  for (const name of sourceFiles) fingerprint.update(`${name}\0`).update(contentHash(join(SOURCE_ROOT, name)));
  for (const path of extraModules) fingerprint.update(contentHash(path));
  return fingerprint.digest("hex");
}

function contentHash(path: string): Buffer {
  return createHash("sha256").update(readFileSync(path)).digest();
}
