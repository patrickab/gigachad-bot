// The registry of gigachad's tool modules (contract gigachad-tool-server): every `ToolFactory` listed here serves its
// tools through genai-host's tool server (`host.ts`). A tool a role lists must come from a factory listed here, but for
// `intercom`: its message pool has to be opened and closed, which the host does (`intercom.ts`).
import { browserTools } from "./browser.ts";
import type { ToolFactory } from "./deps.ts";
import { findingTools } from "./findings.ts";
import { memoryTools } from "./memory.ts";
import { plotTools } from "./plot.ts";
import { pluginTools } from "./plugins.ts";
import { previewTools } from "./preview.ts";
import { processTools } from "./process.ts";
import { runnerTools } from "./runners.ts";
import { scheduleTools } from "./schedule.ts";
import { secretTools } from "./secrets.ts";
import { webTools } from "./web.ts";
import { widgetTools } from "./widget.ts";
import { workspaceTools } from "./workspace.ts";
import { zettelkastenTools } from "./zettelkasten.ts";

export const TOOL_FACTORIES: readonly ToolFactory[] = [processTools, webTools, secretTools, browserTools, memoryTools, widgetTools, previewTools, plotTools, pluginTools, workspaceTools, runnerTools, findingTools, zettelkastenTools, scheduleTools];
