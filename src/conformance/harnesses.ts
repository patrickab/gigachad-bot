// Conformance suite: the engine lists the subject's harness with the subject's model.
import { describe, expect, test } from "bun:test";

import { useEngine, type ConformanceSubject } from "./subject";

export function registerHarnessSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: harnesses`, () => {
    const engine = useEngine(subject);

    test("harnesses() lists the subject's harness with its model", async () => {
      const harnesses = await engine().harnesses();
      const harness = harnesses.find((candidate) => candidate.id === subject.harness);
      expect(harness).toBeDefined();
      expect(harness?.models.map((model) => model.id)).toContain(subject.model);
      for (const capability of harness?.capabilities ?? []) expect(engine().capabilities.has(capability)).toBe(true);
    });
  });
}
