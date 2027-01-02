// What `LaTeXMarkdown` draws with: markdown with formulas, highlighted code, diagrams and copying as markdown.
// Read-only, tables sort and a click on a display equation copies its LaTeX; with `onContentChange` checkboxes, tables and blocks are edited in place.
// Importing it makes `LaTeXMarkdown` draw at once instead of loading it on use.
"use client"

import { Streamdown, defaultRehypePlugins, defaultRemarkPlugins, type Components } from "streamdown"
import remarkBreaks from "remark-breaks"
import remarkMath from "remark-math"
import { CodeBlock, MarkmapDiagram, MermaidDiagram, type CodeBlockProps } from "@gigachad/chat-ui"
import { lazy, Suspense, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent as ReactClipboardEvent, type ComponentProps, type CSSProperties, type MouseEvent as ReactMouseEvent, type RefObject } from "react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { usePaletteKey } from "@/hooks/usePaletteKey"
import { useThemeName } from "@/hooks/useThemeName"
import { rehypeSafeAddresses, rehypeSafeAddressesAndDataImages, rehypeSafeLinks } from "@/components/content/markdown/addresses"
import { followAnchorLink } from "@/components/content/markdown/anchors"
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
import { paddedStyle, provideMarkdownRenderer, type FileLinks, type MarkdownProps } from "@/components/content/markdown/loadRenderer"
import { FileImage } from "@/components/content/MissingFile"
import { PictureFrame } from "@/components/diagram/PictureFrame"
import { apiRoot, fileViewerRawUrl } from "@/lib/client"
import { copyText } from "@/lib/copyText"
import { remarkInlineCodeFileLinks, resolveLocalFileHref } from "@/lib/fileLinks"
import { baseName } from "@/lib/paths"
import "katex/dist/katex.min.css"
import "./markdown.css"
import "@gigachad/chat-ui/code.css"

function ShellCodeBlock(props: CodeBlockProps) {
  return <CodeBlock {...props} theme={useThemeName()} />
}

function ShellMermaid({ code }: { code: string }) {
  return <MermaidDiagram code={code} theme={useThemeName()} paletteKey={usePaletteKey()} Frame={PictureFrame} />
}

function ShellMarkmap({ code }: { code: string }) {
  return <MarkmapDiagram code={code} theme={useThemeName()} paletteKey={usePaletteKey()} Frame={PictureFrame} />
}

const PROSE_COMPONENTS: Components = { ...proseComponents({ code: ShellCodeBlock, mermaid: ShellMermaid, markmap: ShellMarkmap }), ...FORMULA_COMPONENTS }

function isRelativePath(src: string): boolean {
  return src !== "" && !/^[a-z][a-z\d+.-]*:/i.test(src) && !src.startsWith("/") && !src.startsWith("#")
}

/** `src` as the browser loads it: root-relative paths lie on the backend, relative ones in `imageDirectory`. */
function imageUrl(src: unknown, imageDirectory: string | undefined): unknown {
  if (typeof src !== "string") return src
  if (src.startsWith("/") && !src.startsWith("//")) return `${apiRoot()}${src}`
  if (imageDirectory !== undefined && isRelativePath(src)) return fileViewerRawUrl(`${imageDirectory}/${src}`)
  return src
}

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

type StreamdownProps = ComponentProps<typeof Streamdown>
type PluginList = NonNullable<StreamdownProps["remarkPlugins"]>

// Loaded on use: it brings CodeMirror, which a read-only text never needs
const BlockLayer = lazy(() => import("@/components/content/markdown/BlockLayer").then((module) => ({ default: module.BlockLayer })))

// Not `@streamdown/math`, whose import brings KaTeX along
const PLUGINS = { math: { name: "katex" as const, type: "math" as const, remarkPlugin: [remarkMath, { singleDollarTextMath: true }] as PluginList[number], rehypePlugin: rehypeFormulas } }
const LINK_SAFETY_OFF = { enabled: false }
const [sanitize, SANITIZE_SCHEMA] = defaultRehypePlugins.sanitize as [unknown, { tagNames?: string[]; protocols?: Record<string, string[]> }]
if (!SANITIZE_SCHEMA?.tagNames) throw new Error("Streamdown's sanitize plugin no longer carries a schema with tagNames")
const DEFAULT_REMARK_PLUGINS: PluginList = [
  ...Object.values(defaultRemarkPlugins), remarkBreaks, [remarkLiteralTags, SANITIZE_SCHEMA.tagNames], remarkHtmlMath, remarkBoxGlyphs,
]
// Paths in code spans become links the shell opens
const FILE_LINK_REMARK_PLUGINS: PluginList = [...DEFAULT_REMARK_PLUGINS, remarkInlineCodeFileLinks]
/** Streamdown's sanitizing chain without its URL hardening, which would block the relative paths and `file:` links a host resolves. */
const HOST_RESOLVED_ADDRESSES: PluginList = Object.entries(defaultRehypePlugins).flatMap(([name, plugin]) => name === "harden" ? [] : [plugin])
const SAFE_ADDRESSES: PluginList = [...HOST_RESOLVED_ADDRESSES, rehypeSafeAddresses]
const SAFE_LINKS: PluginList = [...HOST_RESOLVED_ADDRESSES, rehypeSafeLinks]
/** `SAFE_ADDRESSES` whose sanitizer keeps a `data:` source, which the address check then narrows to raster images. */
const SAFE_ADDRESSES_AND_DATA_IMAGES: PluginList = [
  ...SAFE_ADDRESSES.map((plugin) => plugin === defaultRehypePlugins.sanitize
    ? [sanitize, { ...SANITIZE_SCHEMA, protocols: { ...SANITIZE_SCHEMA.protocols, src: [...SANITIZE_SCHEMA.protocols?.src ?? [], "data"] } }] as PluginList[number]
    : plugin === rehypeSafeAddresses ? rehypeSafeAddressesAndDataImages : plugin),
]

/** The rehype chain whose address checks leave out what the host resolves itself. */
function rehypePluginsFor(imageDirectory: string | undefined, fileLinks: FileLinks | undefined): PluginList {
  if (fileLinks) return HOST_RESOLVED_ADDRESSES
  return imageDirectory === undefined ? SAFE_ADDRESSES : SAFE_LINKS
}

const COPIED_MS = 1200
const COPY_FAILED_MS = 4000

function showCopyFailure(equation: HTMLElement) {
  // An element of its own: screen readers do not announce a mark
  const notice = document.createElement("span")
  notice.role = "alert"
  notice.className = "gc-copy-failed"
  notice.textContent = "Could not copy"
  equation.append(notice)
  window.setTimeout(() => notice.remove(), COPY_FAILED_MS)
}

/** Copies the LaTeX of the display equation `target` lies in and shows for a moment whether that worked. */
async function copyEquation(target: Element) {
  const equation = target.closest<HTMLElement>(".katex-display")
  const latex = equation?.querySelector('annotation[encoding="application/x-tex"]')?.textContent
  if (!equation || !latex || window.getSelection()?.isCollapsed === false) return
  const isCopied = await copyText(latex).then(() => true, () => false)
  equation.querySelector(".gc-copy-failed")?.remove()
  if (!isCopied) return showCopyFailure(equation)
  equation.dataset.copied = ""
  window.setTimeout(() => { delete equation.dataset.copied }, COPIED_MS)
}

function MarkdownRenderer({
  content,
  streaming,
  compact,
  onContentChange,
  savesWhileTyping,
  style,
  padding,
  imageDirectory,
  fileLinks,
  outline,
  showsDataImages,
}: MarkdownProps) {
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
  const [cancelEdit, setCancelEdit] = useState<(() => void) | null>(null)
  const handleEditingChange = useCallback((cancel: (() => void) | null) => setCancelEdit(() => cancel), [])
  useEscapeLayer(() => cancelEdit?.(), cancelEdit !== null)

  const togglingEnabled = !!onContentChange
  // Read when an edit is made: a handler that changed with the content would rebuild `components`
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
  // Prices first, else the dollars of `\(` formulas would count as some
  const processed = useMemo(() => normalizeMathDelimiters(escapeCurrencyDollars(shown)), [shown])
  const writeSource = useCallback((next: string) => {
    // A host that saves before it re-renders must not lose this edit to the next one.
    latest.current = next
    onContentChange?.(next)
  }, [onContentChange])
  // Numbered in the DOM: Streamdown re-renders blocks independently, so render order cannot tell a checkbox's place
  const handleToggle = useCallback((checkbox: HTMLInputElement, wasChecked: boolean) => {
    const boxes = [...checkbox.closest("[data-markdown-root]")?.querySelectorAll(TASK_CHECKBOX) ?? []]
    const next = withTask(readSource(), boxes.indexOf(checkbox), boxes.length, !wasChecked)
    if (next !== null) writeSource(next)
  }, [readSource, writeSource])

  const rootRef = useRef<HTMLDivElement>(null)
  const tablesEditable = useMemo(() => togglingEnabled && !streaming && sourceTables(shown).length > 0, [shown, togglingEnabled, streaming])
  const tableEditing = useTableEditing({ root: rootRef, readSource, writeSource: tablesEditable ? writeSource : undefined, onEditingChange: handleEditingChange })

  // Must stay the same object between renders, or Streamdown parses every block again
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
    // One reaching beyond this text is the document's `copyAcrossTexts` to take
    if (!event.currentTarget.contains(selection.getRangeAt(0).commonAncestorContainer)) return
    const rendered = event.currentTarget.querySelector<HTMLElement>(":scope > div") ?? event.currentTarget
    const selectsAll = selection.toString().trim() === rendered.innerText.trim()
    const markdown = selectsAll ? content : selectionToMarkdown(selection, event.currentTarget)
    if (!markdown) return
    event.preventDefault()
    event.clipboardData.setData("text/plain", markdown)
  }, [content])

  // Never removed: every text adds the same function, which the document keeps once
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
      data-markdown-padded={padding ? true : undefined}
      className={rootClass}
      style={paddedStyle(style, padding)}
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
        rehypePlugins={showsDataImages ? SAFE_ADDRESSES_AND_DATA_IMAGES : rehypePluginsFor(imageDirectory, fileLinks)}
        linkSafety={LINK_SAFETY_OFF}
        components={components}
      >
        {processed}
      </Streamdown>
      {tableEditing.editor}
      {!compact && !streaming && togglingEnabled && <Suspense fallback={null}><BlockLayer root={rootRef} readSource={readSource} writeSource={writeSource} savesWhileTyping={savesWhileTyping} onEditingChange={handleBlockEditing} /></Suspense>}
    </div>
  )
}

provideMarkdownRenderer(MarkdownRenderer)
