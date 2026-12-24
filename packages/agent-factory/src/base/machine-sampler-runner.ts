/**
 * The machine sampler's process: `bun machine-sampler-runner.ts <SamplerWatch as JSON>`, started by
 * `startMachineSampler` (`machine-sampler.ts`), one per factory home.
 * - Records one `machine_sample` fact per interval (`run-facts.ts`, which never throws) and starts no process
 * - Ends once nothing of the factory ran for `idleEndMs`, or when the lock no longer names it
 */
import { readFile } from "node:fs/promises";
import { lockFile, unlockFile } from "./lock.ts";
import { readMachine, samplerLock, sampleOf, type MachineReading, type SamplerWatch } from "./machine-sampler.ts";
import { recordRunFact } from "./run-facts.ts";

const LOCK_WAIT_MS = 5_000;
const LOCK_POLL_MS = 50;

const watch = JSON.parse(process.argv[2]!) as SamplerWatch;
const lock = samplerLock();

async function isLockOwn(): Promise<boolean> {
  const holder = await readFile(lock, "utf8").catch(() => "");
  return holder.split(" ")[0] === String(process.pid);
}

/** Waits until the starter handed the lock over; a starter that ended before that leaves a stale one, taken here. */
async function ownsLock(): Promise<boolean> {
  const deadline = Date.now() + LOCK_WAIT_MS;
  while (Date.now() < deadline) {
    if (await isLockOwn()) return true;
    const isTaken = await lockFile(lock, "another process holds the sampler's lock").then(() => true, () => false);
    if (isTaken) return true;
    await Bun.sleep(LOCK_POLL_MS);
  }
  return false;
}

async function sampleUntilIdle(): Promise<void> {
  let previous: MachineReading | null = null;
  let lastWorkMs = performance.now();
  while (await isLockOwn()) {
    const reading = await readMachine(watch);
    await recordRunFact({ fact: "machine_sample", ...sampleOf(previous, reading) });
    if (reading.isFactoryWorking) lastWorkMs = reading.clockMs;
    if (reading.clockMs - lastWorkMs >= watch.idleEndMs) return;
    previous = reading;
    await Bun.sleep(watch.intervalMs);
  }
}

if (await ownsLock()) {
  await sampleUntilIdle();
  await unlockFile(lock);
}
process.exit(0);
