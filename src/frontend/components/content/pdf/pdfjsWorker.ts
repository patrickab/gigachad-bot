import { pdfjs } from "react-pdf"
import { appPath } from "@/lib/paths"

// next.config.mjs copies the worker and its WebAssembly decoders into public/. Import this module before rendering any react-pdf `Document`
pdfjs.GlobalWorkerOptions.workerSrc = appPath("/pdf.worker.min.mjs")

/** `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. */
export const PDF_OPTIONS = { wasmUrl: appPath("/pdfjs-wasm/") }
