// The registry of gigachad's tool modules (contract gigachad-tool-server): every `ToolFactory` listed here serves its
// tools through genai-host's tool server (`host.ts`). A tool a role lists must come from a factory listed here.
import { browserTools } from "./browser.ts";
import type { ToolFactory } from "./deps.ts";
import { findingTools } from "./findings.ts";
import { intercomTools } from "./intercom.ts";
import { memoryTools } from "./memory.ts";
import { pluginTools } from "./plugins.ts";
import { previewTools } from "./preview.ts";
import { processTools } from "./process.ts";
import { runnerTools } from "./runners.ts";
import { secretTools } from "./secrets.ts";
import { webTools } from "./web.ts";
import { widgetTools } from "./widget.ts";
import { workspaceTools } from "./workspace.ts";

export const TOOL_FACTORIES: readonly ToolFactory[] = [processTools, webTools, intercomTools, secretTools, browserTools, memoryTools, widgetTools, previewTools, pluginTools, workspaceTools, runnerTools, findingTools];
