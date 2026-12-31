// Worker thread that turns the HTML page it is started with into Markdown of the page's readable content.
// Posts the Markdown back; a page without readable content ends it with an error.
import { Readability } from "@mozilla/readability";
import { parseHTML } from "linkedom";
import { parentPort, workerData } from "node:worker_threads";
import TurndownService from "turndown";

function htmlToMarkdown(html: string): string {
  const { document } = parseHTML(html);
  const article = new Readability(document as unknown as Document).parse();
  if (!article?.content) throw new Error("Could not extract readable content from HTML structure");
  const turndown = new TurndownService({ headingStyle: "atx", codeBlockStyle: "fenced" });
  return turndown.turndown(article.content);
}

parentPort!.postMessage(htmlToMarkdown(workerData));
