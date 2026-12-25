// Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible.
// Each suite lives in a file of its own and opens its own engine through `subject.connect()`; add a suite by
// writing its file and registering it below. Suites use the `Engine` contract only.
import { registerBtwSuite } from "./btw";
import { registerCapabilitySuite } from "./capabilities";
import { registerCheckpointSuite } from "./checkpoints";
import { registerCommandSuite } from "./commands";
import { registerContextBreakdownSuite } from "./contextBreakdown";
import { registerContextEditSuite } from "./contextEdits";
import { registerContextUsageSuite } from "./contextUsage";
import { registerDefinitionSuite } from "./definitions";
import { registerDialogSuite } from "./dialogs";
import { registerEventSuite } from "./events";
import { registerHarnessSuite } from "./harnesses";
import { registerInjectedContextSuite } from "./injectedContext";
import { registerModelRequestSuite } from "./modelRequests";
import { registerModelSwitchSuite } from "./modelSwitch";
import { registerNoticeSuite } from "./notices";
import { registerPendingMessageSuite } from "./pendingMessages";
import { registerRemoveTurnSuite } from "./removeTurn";
import { registerResourceUsageSuite } from "./resourceUsage";
import { registerRunHookSuite } from "./runHooks";
import { registerSessionDeletionSuite } from "./sessionDeletion";
import { registerSessionListingSuite } from "./sessionListing";
import { registerSetAgentSuite } from "./setAgent";
import { registerStatusItemSuite } from "./statusItems";
import { registerStepHookSuite } from "./stepHooks";
import { registerStructuredOutputSuite } from "./structuredOutput";
import type { ConformanceSubject } from "./subject";
import { registerToolServerSuite } from "./toolServer";
import { registerTranscriptSuite } from "./transcript";
import { registerTurnControlSuite } from "./turnControl";
import { registerTurnSuite } from "./turns";
import { registerUsageSuite } from "./usage";

export type { ConformanceScenarios, ConformanceSubject, LoadedDefinition } from "./subject";

export function runConformance(subject: ConformanceSubject): void {
  registerHarnessSuite(subject);
  registerTurnSuite(subject);
  registerCapabilitySuite(subject);
  registerTurnControlSuite(subject);
  registerEventSuite(subject);
  registerTranscriptSuite(subject);
  registerSessionListingSuite(subject);
  registerCheckpointSuite(subject);
  registerContextUsageSuite(subject);
  registerDefinitionSuite(subject);
  registerStructuredOutputSuite(subject);
  registerBtwSuite(subject);
  registerToolServerSuite(subject);
  registerModelSwitchSuite(subject);
  registerCommandSuite(subject);
  registerDialogSuite(subject);
  registerSessionDeletionSuite(subject);
  registerUsageSuite(subject);
  registerStatusItemSuite(subject);
  registerNoticeSuite(subject);
  registerContextEditSuite(subject);
  registerPendingMessageSuite(subject);
  registerRemoveTurnSuite(subject);
  registerContextBreakdownSuite(subject);
  registerRunHookSuite(subject);
  registerSetAgentSuite(subject);
  registerInjectedContextSuite(subject);
  registerModelRequestSuite(subject);
  registerResourceUsageSuite(subject);
  registerStepHookSuite(subject);
}
