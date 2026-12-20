// Conformance suite: the subscription meters of a harness; runs only when the subject's harness declares `usage`.
// - `usage(subject.harness)` answers `subject.usageMeters` in order (`[]` for a harness without meters)
// - An engine may read meters in the background, so the suite asks again until they match or a deadline passes
// - A harness the engine does not list fails `not_found`
// Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import { EngineError, type HarnessId, type UsageMeter } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const METERS_DEADLINE_MS = 20_000;
const METERS_POLL_INTERVAL_MS = 250;
const TEST_TIMEOUT_MS = METERS_DEADLINE_MS + 10_000;
const UNKNOWN_HARNESS = "harness-bridge-conformance-unknown-harness" as HarnessId;

export function registerUsageSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: usage`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isUsageDeclared = () => harnessCapabilities().has("usage");

    /** The meters `usage` answers once they equal `expected`, or its last answer at the deadline. */
    const settledMeters = async (expected: UsageMeter[]): Promise<UsageMeter[]> => {
      const deadline = Date.now() + METERS_DEADLINE_MS;
      let meters = await engine().usage(subject.harness);
      while (!Bun.deepEquals(meters, expected) && Date.now() < deadline) {
        await Bun.sleep(METERS_POLL_INTERVAL_MS);
        meters = await engine().usage(subject.harness);
      }
      return meters;
    };

    test("usage answers the subject's meters for its harness", async () => {
      if (!isUsageDeclared()) return;
      const expected = expectedMeters(subject);
      expect(await settledMeters(expected)).toEqual(expected);
    }, TEST_TIMEOUT_MS);

    test("usage of a harness the engine does not list fails not_found", async () => {
      if (!isUsageDeclared()) return;
      const failure = await engine().usage(UNKNOWN_HARNESS).catch((error: unknown) => error);
      expect(failure).toBeInstanceOf(EngineError);
      expect((failure as EngineError).code).toBe("not_found");
    });
  });
}

/** The subject's meters; a harness that declares `usage` must state them. */
function expectedMeters(subject: ConformanceSubject): UsageMeter[] {
  if (subject.usageMeters === undefined) {
    throw new Error(`${subject.name}: the harness declares usage, so usageMeters is required`);
  }
  return subject.usageMeters;
}
