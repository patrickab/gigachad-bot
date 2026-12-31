/** The tool modules genai-host's tool server serves; the host adds only the `intercom` itself. */
import { browserTools } from "./browser.ts";
import { childSessionTools } from "./childSessions.ts";
import type { ToolFactory } from "./deps.ts";
import { findingTools } from "./findings.ts";
import { memoryTools } from "./memory.ts";
import { plotTools } from "./plot.ts";
import { pluginTools } from "./plugins.ts";
import { previewTools } from "./preview.ts";
import { processTools } from "./process.ts";
import { runnerTools } from "./runners.ts";
import { scheduleTools } from "./schedule.ts";
import { passkeyTools } from "./passkeys.ts";
import { secretTools } from "./secrets.ts";
import { sessionLogTools } from "./sessionLog.ts";
import { webTools } from "./web.ts";
import { widgetTools } from "./widget.ts";
import { workspaceTools } from "./workspace.ts";
import { zettelkastenTools } from "./zettelkasten.ts";

export const TOOL_FACTORIES: readonly ToolFactory[] = [processTools, webTools, secretTools, passkeyTools, browserTools, memoryTools, widgetTools, previewTools, plotTools, sessionLogTools, pluginTools, workspaceTools, runnerTools, findingTools, zettelkastenTools, scheduleTools, childSessionTools];
