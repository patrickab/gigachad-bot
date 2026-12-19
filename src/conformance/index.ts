// Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible.
// Each suite lives in a file of its own and opens its own engine through `subject.connect()`; add a suite by
// writing its file and registering it below. Suites use the `Engine` contract only.
import { registerCapabilitySuite } from "./capabilities";
import { registerCheckpointSuite } from "./checkpoints";
import { registerContextInjectionSuite } from "./contextInjection";
import { registerContextUsageSuite } from "./contextUsage";
import { registerDefinitionSuite } from "./definitions";
import { registerEventSuite } from "./events";
import { registerHarnessSuite } from "./harnesses";
import { registerSessionImportSuite } from "./sessionImport";
import { registerSessionListingSuite } from "./sessionListing";
import { registerStructuredOutputSuite } from "./structuredOutput";
import type { ConformanceSubject } from "./subject";
import { registerToolServerSuite } from "./toolServer";
import { registerTranscriptSuite } from "./transcript";
import { registerTurnControlSuite } from "./turnControl";
import { registerTurnSuite } from "./turns";

export type { ConformanceScenarios, ConformanceSubject, LoadedDefinition } from "./subject";

export function runConformance(subject: ConformanceSubject): void {
  registerHarnessSuite(subject);
  registerTurnSuite(subject);
  registerCapabilitySuite(subject);
  registerTurnControlSuite(subject);
  registerEventSuite(subject);
  registerTranscriptSuite(subject);
  registerSessionListingSuite(subject);
  registerSessionImportSuite(subject);
  registerCheckpointSuite(subject);
  registerContextUsageSuite(subject);
  registerDefinitionSuite(subject);
  registerStructuredOutputSuite(subject);
  registerContextInjectionSuite(subject);
  registerToolServerSuite(subject);
}
