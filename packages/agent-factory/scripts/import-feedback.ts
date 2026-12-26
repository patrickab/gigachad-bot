/**
 * One-time import: turns the brainstorm `feedback` records under the memory-store root (`MEMORY_STORE_ROOT`) into
 * reported findings of category friction (`plan/feedback.ts`).
 * - A record goes to the log of the repository its wave was built in, else of its brainstorm
 * - Changes no record. A record is known by `<brainstorm store>/<record id>`, so running again imports only new ones
 * - Waves are read from the factory home: without the wave, plan and repository come from the plan record
 * - A refused record is named, the others are imported, and the script ends with exit code 1
 * Run: `bun scripts/import-feedback.ts [--dry-run]`; prints how many it imported and skipped per repository
 */
import { readdir } from "node:fs/promises";
import { MemoryStoreError, type Item } from "memory-store";
import { importFindings, readReportedFindings, type ImportedFinding } from "memory-store/exploration";
import { memoryStoreRoot } from "../src/base/store.ts";
import { FactoryError } from "../src/base/util.ts";
import { findBrainstorm, type Brainstorm } from "../src/plan/brainstorm.ts";
import { feedbackFinding } from "../src/plan/feedback.ts";
import { planChat } from "../src/plan/report-finding.ts";
import { readWave } from "../src/wave/wave-store.ts";

const DRY_RUN_FLAG = "--dry-run";

interface RepositoryImport {
  repository: string;
  finding: ImportedFinding;
}

interface Counts {
  imported: number;
  skipped: number;
}

/** The plan store of the wave `wave`; undefined when there is no such wave. */
async function wavePlanStore(wave: string): Promise<string | undefined> {
  try {
    return (await readWave(wave)).declaration.plan ?? undefined;
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return undefined;
    throw error;
  }
}

async function importOf(brainstorm: Brainstorm, record: Item, planRecords: readonly Item[]): Promise<RepositoryImport> {
  const { what, cost, suggestion, task, wave, from } = record as Item & Record<"what" | "cost" | "suggestion" | "task" | "wave", string> & { from: string[] };
  const repository = brainstorm.store.split("/")[0]!;
  const planStores = planRecords.filter((plan) => from.includes(plan.id)).flatMap((plan) => plan.factory_plans as string[]);
  const plan = (await wavePlanStore(wave)) ?? planStores.find((store) => store.startsWith(`${repository}/`)) ?? "";
  return {
    repository: plan.split("/")[0] || repository,
    finding: {
      ...feedbackFinding({ what, cost, suggestion }),
      imported_from: `${brainstorm.store}/${record.id}`,
      date: record.at,
      session: "",
      chat: (plan && (await planChat(plan))) || "",
      task,
      wave,
      plan,
      by: record.by,
    },
  };
}

/** The imports of every brainstorm under the memory-store root. */
async function feedbackImports(): Promise<RepositoryImport[]> {
  const entries = await readdir(memoryStoreRoot(), { withFileTypes: true });
  const imports: RepositoryImport[] = [];
  for (const entry of entries.filter((candidate) => candidate.isDirectory())) {
    const brainstorm = findBrainstorm(entry.name);
    if (brainstorm === null) continue;
    const planRecords = await brainstorm.logs.plan.state();
    for (const record of await brainstorm.logs.feedback.state()) imports.push(await importOf(brainstorm, record, planRecords));
  }
  return imports;
}

/** What an import of `findings` would do, without writing. */
async function countedImport(repository: string, findings: readonly ImportedFinding[]): Promise<Counts> {
  const held = new Set((await readReportedFindings(repository)).map((finding) => finding.imported_from));
  const imported = findings.filter((finding) => !held.has(finding.imported_from)).length;
  return { imported, skipped: findings.length - imported };
}

/** Imports one by one, so that a refused record is named and blocks no other. */
async function appliedImport(repository: string, findings: readonly ImportedFinding[]): Promise<Counts> {
  const counts = { imported: 0, skipped: 0 };
  for (const finding of findings) {
    try {
      const { imported, skipped } = await importFindings(repository, [finding]);
      counts.imported += imported;
      counts.skipped += skipped;
    } catch (error) {
      if (!(error instanceof MemoryStoreError)) throw error;
      console.error(`refused ${finding.imported_from}: ${error.message}`);
      process.exitCode = 1;
    }
  }
  return counts;
}

const unknownArguments = process.argv.slice(2).filter((argument) => argument !== DRY_RUN_FLAG);
// A mistyped flag must not turn a dry run into a real one.
if (unknownArguments.length > 0) throw new Error(`unknown arguments ${unknownArguments.join(" ")}; the only one is ${DRY_RUN_FLAG}`);
const isDryRun = process.argv.includes(DRY_RUN_FLAG);

const imports = await feedbackImports();
if (imports.length === 0) console.log(`no brainstorm feedback records under ${memoryStoreRoot()}`);
for (const [repository, importsOfRepository] of Map.groupBy(imports, (one) => one.repository)) {
  const findings = importsOfRepository.map((one) => one.finding);
  const { imported, skipped } = await (isDryRun ? countedImport : appliedImport)(repository, findings);
  console.log(isDryRun ? `${repository}: ${imported} to import, ${skipped} to skip (dry run)` : `${repository}: ${imported} imported, ${skipped} skipped`);
}
