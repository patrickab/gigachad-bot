// Wire shapes of the LaTeX routes (`/api/latex`) and the workbench image paste: the frontend's names for the generated schema
// types (`generated/openapi.ts`), owned by the backend's models; plus the PDF file name rule of a LaTeX root.
// - Consumed by lib/client/api/latex.ts, lib/client/api/workbench.ts and the LaTeX feature (features/latex)
import type { components } from "@/lib/client/generated/openapi"
import { baseName } from "@/lib/paths"

type Schemas = components["schemas"]

// Fields with a backend default are optional in the schema but always sent; `Required` restores them where views read them

/** A TeX error: `file` (absolute) and `line` are null when the log names none. */
export type LatexIssue = Required<Schemas["LatexIssue"]>

/** `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. */
export type LatexBuild = Omit<Schemas["LatexBuild"], "errors"> & { errors: LatexIssue[] }

/**
 * The LaTeX project a file belongs to.
 *
 * - `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
 * - `root` is the `.tex` that builds, null when no rule found one
 * - `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)
 */
export type TexProject = Schemas["TexProjectResponse"]

/** The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`. */
export type SynctexSource = Schemas["SynctexSource"]

/** The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character in its line (0 when unknown), what Neovim's cursor takes. */
export type SynctexClickedSource = Schemas["SynctexClickedSource"]

/** The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page. */
export type SynctexView = Schemas["SynctexSpot"]

/** A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added). */
export type StoredImage = Schemas["StoredImage"]

/** A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type choice shows. */
export type TemplateSetInfo = Schemas["TemplateSetEntry"]

/** One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one. */
export type LatexPrimitive = Required<Schemas["LatexPrimitive"]>

/** The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. */
export type LatexTemplates = Omit<Schemas["LatexTemplates"], "primitives"> & { primitives: LatexPrimitive[] }

/** The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. */
export function pdfFileNameOf(root: string): string {
  return `${baseName(root).replace(/\.tex$/i, "")}.pdf`
}
