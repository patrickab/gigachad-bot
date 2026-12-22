// Conformance suite: the engine lists the subject's harness with the subject's model, and no listed harness declares
// a capability the engine lacks.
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
    });

    test("every listed harness declares a subset of the engine's capabilities", async () => {
      const harnesses = await engine().harnesses();
      for (const harness of harnesses) {
        const beyondEngine = [...harness.capabilities].filter((capability) => !engine().capabilities.has(capability));
        expect({ harness: harness.id, beyondEngine }).toEqual({ harness: harness.id, beyondEngine: [] });
      }
    });
  });
}
