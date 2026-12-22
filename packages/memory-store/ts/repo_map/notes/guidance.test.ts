import { afterEach, expect, test } from "bun:test";
import { mkdirSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import {
  MAX_WRITER_INSTRUCTIONS_CHARACTERS,
  NOTE_WRITER_GUIDANCE,
  WRITER_INSTRUCTIONS_FILE_NAME,
  readWriterGuidance,
  readWriterInstructions,
} from "./guidance.ts";

afterEach(cleanUpTestWorld);

/** A committed repository and an empty memory-store root; the store holds `instructions` when given. */
async function createWorld(instructions?: string): Promise<{ repository: string; root: string }> {
  const repository = createRepository();
  writeRepositoryFile(repository, "ts/a.ts", "export const a = 1;\n");
  commitAll(repository, "initial");
  const root = createTemporaryDirectory();
  if (instructions !== undefined) {
    const { directory } = await resolveStore(repository, { root });
    mkdirSync(directory, { recursive: true });
    writeFileSync(join(directory, WRITER_INSTRUCTIONS_FILE_NAME), instructions);
  }
  return { repository, root };
}

test("no instructions file and no store directory: the writer rules alone, nothing created but the checkout record", async () => {
  const { repository, root } = await createWorld();
  expect(await readWriterInstructions(repository, { root })).toBeNull();
  expect(await readWriterGuidance(repository, { root })).toBe(NOTE_WRITER_GUIDANCE);
  const storeName = basename(repository);
  expect(readdirSync(root, { recursive: true }).sort()).toEqual([storeName, join(storeName, ".repo-map-checkout.json")]);
});

test("an instructions file of whitespace only: the writer rules alone, nothing created", async () => {
  const { repository, root } = await createWorld("  \n\t\n");
  const filesBefore = readdirSync(root, { recursive: true });
  expect(await readWriterInstructions(repository, { root })).toBeNull();
  expect(await readWriterGuidance(repository, { root })).toBe(NOTE_WRITER_GUIDANCE);
  expect(readdirSync(root, { recursive: true })).toEqual(filesBefore);
});

test("an instructions file: its trimmed text, after the unchanged writer rules", async () => {
  const { repository, root } = await createWorld("\n  Stress the wire format.\nOmit test helpers.  \n\n");
  const expectedInstructions = "Stress the wire format.\nOmit test helpers.";
  expect(await readWriterInstructions(repository, { root })).toBe(expectedInstructions);
  const guidance = await readWriterGuidance(repository, { root });
  expect(guidance.startsWith(NOTE_WRITER_GUIDANCE)).toBe(true);
  expect(guidance.slice(NOTE_WRITER_GUIDANCE.length)).toContain(expectedInstructions);
});

test("instructions of exactly the limit are accepted, one character more is refused", async () => {
  const atLimit = "x".repeat(MAX_WRITER_INSTRUCTIONS_CHARACTERS);
  const accepted = await createWorld(` ${atLimit} \n`);
  expect(await readWriterInstructions(accepted.repository, { root: accepted.root })).toBe(atLimit);

  const refused = await createWorld(`${atLimit}x`);
  for (const read of [readWriterInstructions, readWriterGuidance]) {
    const error = await read(refused.repository, { root: refused.root }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(RepoMapError);
    expect((error as RepoMapError).code).toBe("invalid_instructions");
  }
});
