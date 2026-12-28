// Calls to the LaTeX routes: builds, projects, jumps between source and PDF, and slide templates.
import { apiClient, dataOf } from "../http/request"
import type { LatexBuild, LatexTemplates, SynctexClickedSource, SynctexSource, SynctexView, TemplateSetInfo, TexProject } from "@/lib/domain/latex"

/** Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503. */
export function buildLatex(path: string): Promise<LatexBuild> {
  return dataOf(apiClient.POST("/api/latex/build", { body: { path } }))
}

/** The LaTeX project the file at absolute *path* belongs to. */
export function loadTexProject(path: string): Promise<TexProject> {
  return dataOf(apiClient.GET("/api/latex/project", { params: { query: { path } } }))
}

/**
 * The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503 without `synctex`.
 * - *page* is 1-based, *x* and *y* are PDF points from its top-left corner
 * - *word* is the clicked word, *offset* the 0-based clicked character in it, *occurrence* its 0-based place among equal words of its line
 */
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource> {
  const body = { path: root, page, x, y, word: word || null, offset, occurrence }
  return dataOf(apiClient.POST("/api/latex/synctex", { body }))
}

/** The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots, 503 without `synctex`. */
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView> {
  return dataOf(apiClient.POST("/api/latex/synctex/view", { body: { path: root, file, line } }))
}

/** The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots. */
export function findSlideEnd(root: string, page: number): Promise<SynctexSource> {
  return dataOf(apiClient.POST("/api/latex/synctex/slide", { body: { path: root, page } }))
}

/** Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. */
export function chooseTexRoot(path: string, root: string): Promise<TexProject> {
  return dataOf(apiClient.POST("/api/latex/root", { body: { path, root } }))
}

/** Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. */
export async function createTexProjectFile(folder: string, name: string): Promise<string> {
  const { path } = await dataOf(apiClient.POST("/api/latex/file", { body: { folder, name } }))
  return path
}

/** Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. */
export async function promoteToTexProject(slug: string, path: string): Promise<string> {
  const { folder } = await dataOf(apiClient.POST("/api/workbench/promote", { body: { slug, path } }))
  return folder
}

/** The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. */
export function loadLatexTemplates(root: string): Promise<LatexTemplates> {
  return dataOf(apiClient.GET("/api/latex/templates", { params: { query: { root } } }))
}

/** The template sets a new presentation can start from. */
export function loadTemplateSets(): Promise<TemplateSetInfo[]> {
  return dataOf(apiClient.GET("/api/latex/template-sets"))
}
