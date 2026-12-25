// The app's markdown component: Streamdown with KaTeX math, code, diagrams, copy-as-markdown and optional editing. Every surface renders markdown through it.
// - First the app's wiring (theme, images, file links), then the renderer; its parts live in `markdown/`
// - Read-only by default: tables sort by header (SortableTable.tsx), a click on a display equation copies its LaTeX
// - `onContentChange` makes it editable: task checkboxes, pipe tables (TableCellEditor.tsx) and any block's source (BlockLayer.tsx)
// - Content passes `escapeCurrencyDollars` then `normalizeMathDelimiters` (math.ts) before Streamdown parses it
// - Formulas are drawn once and cached, however often the text around them is parsed again (formulas.tsx)
// - Without `imageDirectory` and `fileLinks`, links and images with an unsafe address show as blocked (addresses.ts)
// - Raw HTML tags outside the sanitize schema, or unpaired, render as text (literalTags.ts)
// - `[Title](#title)` jumps to that heading of the same text (anchors.ts), else the click is left to the element around it
// - Box characters (☐ ☑) become read-only checkboxes (boxGlyphs.ts)
// - Root-relative image paths the backend emits resolve against the backend (`apiRoot`), not the frontend's origin
// - An image that does not load shows the shared missing state (`MissingFile`), named by its alt text or file
// - Trap: Streamdown's `components` and `remarkPlugins` must stay referentially stable, or it re-parses every block
"use client"

import { Streamdown, defaultRehypePlugins, defaultRemarkPlugins, type Components } from "streamdown"
import { createMathPlugin } from "@streamdown/math"
import remarkBreaks from "remark-breaks"
import { CodeBlock, MarkmapDiagram, MermaidDiagram, type CodeBlockProps, type MarkmapViewport } from "@gigachad/chat-ui"
import { memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent as ReactClipboardEvent, type ComponentProps, type CSSProperties, type MouseEvent as ReactMouseEvent, type RefObject } from "react"
import { HostScaleContext } from "@/contexts/HostScaleContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useThemeName } from "@/hooks/useThemeName"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import { rehypeSafeAddresses } from "@/components/content/markdown/addresses"
import { followAnchorLink } from "@/components/content/markdown/anchors"
import { BlockLayer } from "@/components/content/markdown/BlockLayer"
import { remarkBoxGlyphs, TASK_CHECKBOX } from "@/components/content/markdown/boxGlyphs"
import { EDITABLE_TABLE_COMPONENTS, proseComponents } from "@/components/content/markdown/components"
import { FORMULA_COMPONENTS, rehypeFormulas } from "@/components/content/markdown/formulas"
import { remarkLiteralTags } from "@/components/content/markdown/literalTags"
import { sourceTables } from "@/components/content/markdown/markdownTables"
import { escapeCurrencyDollars, normalizeMathDelimiters, remarkHtmlMath } from "@/components/content/markdown/math"
import { Outline } from "@/components/content/markdown/Outline"
import { copyAcrossTexts, selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import { withTask } from "@/components/content/markdown/sourceBlocks"
import { useTableEditing } from "@/components/content/markdown/TableCellEditor"
import { FileImage } from "@/components/content/MissingFile"
import { apiRoot, fileViewerRawUrl } from "@/lib/client"
import { offsetToCamera } from "@/lib/domain/viewport"
import { remarkInlineCodeFileLinks, resolveLocalFileHref } from "@/lib/fileLinks"
import { baseName } from "@/lib/paths"
import "katex/dist/katex.min.css"
import "./markdown/markdown.css"
import "@gigachad/chat-ui/code.css"

function ShellCodeBlock(props: CodeBlockProps) {
  return <CodeBlock {...props} theme={useThemeName()} />
}

function ShellMermaid({ code }: { code: string }) {
  return <MermaidDiagram code={code} theme={useThemeName()} />
}

/** A markmap in the shell's theme. Inside a canvas it magnifies with the canvas's zoom, and it keeps the world point at its center centered when its frame resizes. */
function ShellMarkmap({ code }: { code: string }) {
  const viewport = useRef<MarkmapViewport>(null)
  const frame = useMemo<RefObject<HTMLElement | null>>(() => ({ get current() { return viewport.current?.element ?? null } }), [])
  useViewportReframe(frame, {
    hostScale: useContext(HostScaleContext),
    ready: true,
    skipFromEmpty: true,
    read: () => viewport.current?.camera() ?? null,
    write: (offset, scale, size) => viewport.current?.setCamera(offsetToCamera(offset, scale, size), size),
  })
  return <MarkmapDiagram code={code} theme={useThemeName()} viewportRef={viewport} />
}

const PROSE_COMPONENTS: Components = { ...proseComponents({ code: ShellCodeBlock, mermaid: ShellMermaid, markmap: ShellMarkmap }), ...FORMULA_COMPONENTS }

/** A path relative to the document (`images/a.png`, `./a.png`, `../a.png`): no scheme, not root-relative, no fragment. */
function isRelativePath(src: string): boolean {
  return src !== "" && !/^[a-z][a-z\d+.-]*:/i.test(src) && !src.startsWith("/") && !src.startsWith("#")
}

/** `src` as the browser loads it: backend-emitted root-relative paths (e.g. /mineru/images/...) against the backend, not whichever origin serves the frontend, relative ones against `imageDirectory` through the file API. */
function imageUrl(src: unknown, imageDirectory: string | undefined): unknown {
  if (typeof src !== "string") return src
  if (src.startsWith("/") && !src.startsWith("//")) return `${apiRoot()}${src}`
  if (imageDirectory !== undefined && isRelativePath(src)) return fileViewerRawUrl(`${imageDirectory}/${src}`)
  return src
}

/** What a missing image is called: its alt text, else its file name. */
function imageName(src: unknown, alt: string | undefined): string {
  if (alt) return alt
  const isFileUrl = typeof src === "string" && !src.startsWith("data:")
  return isFileUrl ? baseName(src) : "Image"
}

function imageComponent(imageDirectory: string | undefined): Components["img"] {
  return function Image({ src, alt, ...props }) {
    return <FileImage alt={alt ?? ""} src={imageUrl(src, imageDirectory) as string | undefined} name={imageName(src, alt)} {...props} />
  }
}

/** Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. */
export interface FileLinks {
  base: string
  /** Opens `path`, at 1-based `line` where the opener can (a finding's `file:line`). */
  open: (path: string, line?: number) => void
}

type StreamdownProps = ComponentProps<typeof Streamdown>
type PluginList = NonNullable<StreamdownProps["remarkPlugins"]>

const PLUGINS = { math: { ...createMathPlugin({ singleDollarTextMath: true }), rehypePlugin: rehypeFormulas } }
const LINK_SAFETY_OFF = { enabled: false }
const [, SANITIZE_SCHEMA] = defaultRehypePlugins.sanitize as [unknown, { tagNames?: string[] }]
if (!SANITIZE_SCHEMA?.tagNames) throw new Error("Streamdown's sanitize plugin no longer carries a schema with tagNames")
const DEFAULT_REMARK_PLUGINS: PluginList = [
  ...Object.values(defaultRemarkPlugins), remarkBreaks, [remarkLiteralTags, SANITIZE_SCHEMA.tagNames], remarkHtmlMath, remarkBoxGlyphs,
]
// Paths in code spans become links the shell opens
const FILE_LINK_REMARK_PLUGINS: PluginList = [...DEFAULT_REMARK_PLUGINS, remarkInlineCodeFileLinks]
/** Streamdown's default rehype chain without its URL hardening: the host resolves relative paths and `file:` links itself. */
const HOST_RESOLVED_ADDRESSES: PluginList = Object.entries(defaultRehypePlugins).flatMap(([name, plugin]) => name === "harden" ? [] : [plugin])
const SAFE_ADDRESSES: PluginList = [...HOST_RESOLVED_ADDRESSES, rehypeSafeAddresses]

const COPIED_MS = 1200

/** Copies the LaTeX of the display equation `target` lies in and marks it for a moment. */
async function copyEquation(target: Element) {
  const equation = target.closest<HTMLElement>(".katex-display")
  const latex = equation?.querySelector('annotation[encoding="application/x-tex"]')?.textContent
  if (!equation || !latex || window.getSelection()?.isCollapsed === false) return
  await navigator.clipboard.writeText(latex)
  equation.dataset.copied = ""
  window.setTimeout(() => { delete equation.dataset.copied }, COPIED_MS)
}

function LaTeXMarkdownInner({
  content,
  streaming,
  compact,
  onContentChange,
  savesWhileTyping,
  style,
  imageDirectory,
  fileLinks,
  outline,
}: {
  content: string
  /** Text still arriving: rendered block by block, not editable yet. */
  streaming?: boolean
  /** Tighter spacing for dense surfaces, without outline and block editing. */
  compact?: boolean
  /** Makes checkboxes, tables and blocks editable: receives the whole markdown with the edit applied. Unset: read-only. */
  onContentChange?: (newContent: string) => void
  /** Hands an open block to `onContentChange` while it is typed, for a file others follow (Neovim); else once it is left. */
  savesWhileTyping?: boolean
  style?: CSSProperties
  /** Host folder relative image paths resolve against, the document's own. Without it they stay blocked. */
  imageDirectory?: string
  /** Opens local file links and inline-code paths in the shell instead of navigating. */
  fileLinks?: FileLinks
  /** Shows an outline beside a text with several headings; needs a free margin at its right. */
  outline?: boolean
}) {
  const linksAndImages = useMemo<Components>(() => ({
    img: imageComponent(imageDirectory),
    a({ children, ...props }) {
      const path = fileLinks && props.href ? resolveLocalFileHref(props.href, fileLinks.base) : null
      if (path && fileLinks) {
        return <a {...props} title={path} onClick={(event) => { event.preventDefault(); fileLinks.open(path) }}>{children}</a>
      }
      return <a {...props}>{children}</a>
    },
  }), [imageDirectory, fileLinks])
  // Streamdown draws its two modes as different trees: a text that has streamed stays in the streaming one, so its end keeps the mounted nodes.
  const [hasStreamed, setHasStreamed] = useState(!!streaming)
  if (streaming && !hasStreamed) setHasStreamed(true)
  // Escape cancels an open cell or block, not the panel around it.
  const [cancelEdit, setCancelEdit] = useState<(() => void) | null>(null)
  const handleEditingChange = useCallback((cancel: (() => void) | null) => setCancelEdit(() => cancel), [])
  useEscapeLayer(() => cancelEdit?.(), cancelEdit !== null)


  const togglingEnabled = !!onContentChange
  // The latest source, read when an edit is made: a handler that changed with every streamed character would rebuild `components`, and Streamdown then re-parses every block.
  const latest = useRef(content)
  useLayoutEffect(() => { latest.current = content }, [content])
  const readSource = useCallback(() => latest.current, [])
  // What is rendered while a block is open: the text as it was, so the page around the block stays still
  const [heldText, setHeldText] = useState<string | null>(null)
  const handleBlockEditing = useCallback((cancel: (() => void) | null) => {
    handleEditingChange(cancel)
    setHeldText(cancel && latest.current)
  }, [handleEditingChange])
  const shown = heldText ?? content
  const processed = useMemo(() => normalizeMathDelimiters(escapeCurrencyDollars(shown)), [shown])
  const writeSource = useCallback((next: string) => {
    // A host that saves before it re-renders must not lose this edit to the next one.
    latest.current = next
    onContentChange?.(next)
  }, [onContentChange])
  // Rendered checkboxes follow source order, so a checkbox's index among its root's checkboxes is its task index.
  // Read from the DOM at toggle time: Streamdown re-renders blocks independently, so render order can't number them.
  const handleToggle = useCallback((checkbox: HTMLInputElement, wasChecked: boolean) => {
    const boxes = [...checkbox.closest("[data-markdown-root]")?.querySelectorAll(TASK_CHECKBOX) ?? []]
    const next = withTask(readSource(), boxes.indexOf(checkbox), boxes.length, !wasChecked)
    if (next !== null) writeSource(next)
  }, [readSource, writeSource])

  const rootRef = useRef<HTMLDivElement>(null)
  const tablesEditable = useMemo(() => togglingEnabled && !streaming && sourceTables(shown).length > 0, [shown, togglingEnabled, streaming])
  const tableEditing = useTableEditing({ root: rootRef, readSource, writeSource: tablesEditable ? writeSource : undefined, onEditingChange: handleEditingChange })

  const components = useMemo<Components>(() => {
    const base: Components = { ...PROSE_COMPONENTS, ...(tablesEditable ? EDITABLE_TABLE_COMPONENTS : {}), ...linksAndImages }
    if (onContentChange) {
      base.input = ({ checked, type, ...rest }) => {
        if (type !== "checkbox" || rest.readOnly) return <input type={type} checked={checked} {...rest} />
        return (
          <input
            type="checkbox"
            // Never undefined: an uncontrolled box would stay ticked after an edit that was refused
            checked={!!checked}
            className="cursor-pointer"
            onChange={(event) => handleToggle(event.currentTarget, !!checked)}
          />
        )
      }
    }
    return base
  }, [linksAndImages, onContentChange, handleToggle, tablesEditable])

  // Copy the underlying markdown (headings, math, code fences) instead of the rendered text, the exact source when all of it is selected.
  const handleCopy = useCallback((event: ReactClipboardEvent<HTMLDivElement>) => {
    if (event.target instanceof Element && event.target.closest("textarea, .gc-markdown-block-editor")) return
    const selection = window.getSelection()
    if (!selection || selection.rangeCount === 0) return
    // Reaching beyond this text: `copyAcrossTexts` takes it
    if (!event.currentTarget.contains(selection.getRangeAt(0).commonAncestorContainer)) return
    const rendered = event.currentTarget.querySelector<HTMLElement>(":scope > div") ?? event.currentTarget
    const renderedText = rendered.innerText ?? rendered.textContent ?? ""
    const selectsAll = selection.toString().trim() === renderedText.trim()
    const markdown = selectsAll ? content : selectionToMarkdown(selection, event.currentTarget)
    if (!markdown) return
    event.preventDefault()
    event.clipboardData.setData("text/plain", markdown)
  }, [content])

  // The same function for every text: the document keeps it once
  useEffect(() => { document.addEventListener("copy", copyAcrossTexts) }, [])

  const handleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (followAnchorLink(event)) return
    if (tablesEditable) tableEditing.onClick(event)
    if (!togglingEnabled) void copyEquation(event.target as Element)
  }

  const rootClass = compact ? "gc-markdown-compact" : "gc-markdown"

  return (
    <div
      ref={rootRef}
      data-markdown-root
      className={rootClass}
      style={style}
      onCopy={handleCopy}
      onClick={handleClick}
      onKeyDown={tablesEditable ? tableEditing.onKeyDown : undefined}
    >
      {outline && !compact && !streaming && <Outline root={rootRef} />}
      <Streamdown
        mode={hasStreamed ? "streaming" : "static"}
        parseIncompleteMarkdown={!!streaming}
        isAnimating={false}
        animated={false}
        caret={undefined}
        controls={{ code: false, table: { copy: true, download: true }, mermaid: false }}
        plugins={PLUGINS}
        remarkPlugins={fileLinks ? FILE_LINK_REMARK_PLUGINS : DEFAULT_REMARK_PLUGINS}
        rehypePlugins={imageDirectory === undefined && !fileLinks ? SAFE_ADDRESSES : HOST_RESOLVED_ADDRESSES}
        linkSafety={LINK_SAFETY_OFF}
        components={components}
      >
        {processed}
      </Streamdown>
      {tableEditing.editor}
      {!compact && !streaming && togglingEnabled && <BlockLayer root={rootRef} readSource={readSource} writeSource={writeSource} savesWhileTyping={savesWhileTyping} onEditingChange={handleBlockEditing} />}
    </div>
  )
}

/** Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. */
export const LaTeXMarkdown = memo(LaTeXMarkdownInner)
