// Types of LaTeX projects, their builds and slide templates as the backend answers them, and the file name of a project's PDF.
import type { components } from "@/lib/client/generated/openapi"
import { baseName } from "@/lib/paths"

type Schemas = components["schemas"]

/** A TeX error: `file` (absolute) and `line` are null when the log names none. */
export type LatexIssue = Schemas["LatexIssue"]

/** `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. */
export type LatexBuild = Schemas["LatexBuild"]

/**
 * The LaTeX project a file belongs to.
 *
 * - `root` is the `.tex` that builds, null when none was found; `folder` holds it
 * - `candidates` are the root `.tex` files to choose from when `root` is null (empty for non-`.tex` files)
 */
export type TexProject = Schemas["TexProjectResponse"]

/** The source of a spot in the PDF: the file's absolute `path` and the 1-based `line`. */
export type SynctexSource = Schemas["SynctexSource"]

/** The source of a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character, 0 when unknown. */
export type SynctexClickedSource = Schemas["SynctexClickedSource"]

/** The PDF spot of a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page. */
export type SynctexView = Schemas["SynctexSpot"]

/**
 * A picture stored next to a document.
 * - `path` is absolute, `placeholder_path` its image folder and file name
 * - `reference` is the line to insert into the document
 * - `changed` are the absolute paths of other files that were rewritten for it
 */
export type StoredImage = Schemas["StoredImage"]

/** A template set a new presentation can start from, shown as `label`. */
export type TemplateSetInfo = Schemas["TemplateSetEntry"]

/** One slide of a template set: `id` is `<group>/<name>`, `text` the frame to insert, `preview` the version of its preview image, null without one. */
export type LatexPrimitive = Schemas["LatexPrimitive"]

/** The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. */
export type LatexTemplates = Schemas["LatexTemplates"]

/** The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. */
export function pdfFileNameOf(root: string): string {
  return `${baseName(root).replace(/\.tex$/i, "")}.pdf`
}
