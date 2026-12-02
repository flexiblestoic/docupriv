export interface PillReference {
  token: string
  original: string | null
  label: string
}

const PILL_PATTERN = /\[([A-Z][A-Z0-9_:\- ]*)\]/g
const CODE_PREFIX = '@@DOCUPRIV-CODE-'
const CODE_SUFFIX = '@@'

function escapeHtml(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;')
}

function escapeAttr(text: string): string {
  return escapeHtml(text).replace(/\n/g, ' ')
}

function safeLinkUrl(url: string): string | null {
  const candidate = url.trim()
  if (/^(https?:|mailto:|#|\/)/i.test(candidate) && !/[\s<>]/.test(candidate)) return candidate
  return null
}

function renderInline(source: string): string {
  return source
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (match, text, url) => {
      const safe = safeLinkUrl(String(url))
      if (!safe) return String(text)
      return `<a href="${escapeAttr(safe)}" rel="noreferrer">${String(text)}</a>`
    })
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
}

function markdownToHtml(source: string): string {
  const codeBlocks: string[] = []
  const withoutFences = source.replace(/```[\s\S]*?(?:```|$)/g, match => {
    codeBlocks.push(match.replace(/^```[^\n]*\n?/, '').replace(/```$/, ''))
    return `${CODE_PREFIX}${codeBlocks.length - 1}${CODE_SUFFIX}`
  })
  const inlineCodes: string[] = []
  const protectedInline = withoutFences.replace(/`([^`\n]+)`/g, (match, code) => {
    inlineCodes.push(String(code))
    return `${CODE_PREFIX}inline-${inlineCodes.length - 1}${CODE_SUFFIX}`
  })
  const escaped = escapeHtml(protectedInline)
  const lines = escaped.split('\n')
  const html: string[] = []
  let paragraph: string[] = []
  let list: { ordered: boolean; indent: number } | null = null

  const flushParagraph = () => {
    if (paragraph.length > 0) {
      html.push(`<p>${renderInline(paragraph.join(' '))}</p>`)
      paragraph = []
    }
  }
  const closeList = () => {
    if (list) {
      html.push(list.ordered ? '</ol>' : '</ul>')
      list = null
    }
  }

  for (const line of lines) {
    const heading = line.match(/^(#{1,6})\s+(.*)$/)
    const unordered = line.match(/^(\s*)[-*+]\s+(.*)$/)
    const ordered = line.match(/^(\s*)\d+[.)]\s+(.*)$/)
    if (heading) {
      flushParagraph()
      closeList()
      const level = heading[1].length
      html.push(`<h${level}>${renderInline(heading[2])}</h${level}>`)
    } else if (unordered || ordered) {
      flushParagraph()
      const orderedList = Boolean(ordered)
      const content = String((unordered ?? ordered)?.[2] ?? '')
      if (!list || list.ordered !== orderedList) {
        closeList()
        html.push(orderedList ? '<ol>' : '<ul>')
        list = { ordered: orderedList, indent: 0 }
      }
      html.push(`<li>${renderInline(content)}</li>`)
    } else if (/^\s*---\s*$/.test(line)) {
      flushParagraph()
      closeList()
      html.push('<hr />')
    } else if (line.trim() === '') {
      flushParagraph()
      closeList()
    } else {
      paragraph.push(line.trim())
    }
  }
  flushParagraph()
  closeList()

  return html
    .join('\n')
    .replace(new RegExp(`${CODE_PREFIX}inline-(\\d+)${CODE_SUFFIX}`, 'g'), (match, index) => `<code>${inlineCodes[Number(index)] ?? ''}</code>`)
    .replace(new RegExp(`${CODE_PREFIX}(\\d+)${CODE_SUFFIX}`, 'g'), (match, index) => `<pre><code>${codeBlocks[Number(index)] ?? ''}</code></pre>`)
}

const ALLOWED_TAGS: Record<string, string[]> = {
  p: [],
  h1: [],
  h2: [],
  h3: [],
  h4: [],
  h5: [],
  h6: [],
  ul: [],
  ol: [],
  li: [],
  strong: [],
  em: [],
  code: [],
  pre: [],
  blockquote: [],
  hr: [],
  br: [],
  a: ['href', 'title'],
  span: ['class', 'title'],
  mark: ['class', 'title'],
  button: ['class', 'title', 'type'],
}

const ALLOWED_URL = /^(https?:|mailto:|#|\/)/i

function sanitizeNode(node: Node): Node | null {
  if (node.nodeType === Node.TEXT_NODE) return node.cloneNode(false)
  if (node.nodeType !== Node.ELEMENT_NODE) return null
  const element = node as HTMLElement
  const tag = element.tagName.toLowerCase()
  if (tag === 'script' || tag === 'style' || tag === 'iframe' || tag === 'object' || tag === 'embed') return null
  if (!(tag in ALLOWED_TAGS)) {
    const fragment = document.createDocumentFragment()
    element.childNodes.forEach(child => {
      const cleaned = sanitizeNode(child)
      if (cleaned) fragment.appendChild(cleaned)
    })
    return fragment
  }
  const cleaned = document.createElement(tag)
  for (const name of ALLOWED_TAGS[tag]) {
    if (!element.hasAttribute(name)) continue
    const value = element.getAttribute(name) ?? ''
    if ((name === 'href' && !ALLOWED_URL.test(value)) || /^\s*javascript:/i.test(value)) continue
    if ((name === 'class' || name === 'title') && /[<>]/.test(value)) continue
    cleaned.setAttribute(name, value)
  }
  element.childNodes.forEach(child => {
    const cleanedChild = sanitizeNode(child)
    if (cleanedChild) cleaned.appendChild(cleanedChild)
  })
  return cleaned
}

export function markdownToSafeHtml(source: string): string {
  if (typeof document === 'undefined') return escapeHtml(source).replace(/\n/g, '<br />')
  const parsed = new DOMParser().parseFromString(`<div>${markdownToHtml(source)}</div>`, 'text/html')
  const root = parsed.body.firstElementChild
  const fragment = document.createDocumentFragment()
  root?.childNodes.forEach(child => {
    const cleaned = sanitizeNode(child)
    if (cleaned) fragment.appendChild(cleaned)
  })
  const container = document.createElement('div')
  container.appendChild(fragment)
  return container.innerHTML
}

export function preparePillPlaceholders(source: string, replacements: Array<{ original: string; replacement: string; label: string }>): { text: string; pills: PillReference[] } {
  const queues = new Map<string, Array<{ original: string; label: string }>>()
  for (const item of replacements) {
    if (!item.replacement) continue
    const queue = queues.get(item.replacement) ?? []
    queue.push({ original: item.original, label: item.label })
    queues.set(item.replacement, queue)
  }
  const pills: PillReference[] = []
  const text = source.replace(PILL_PATTERN, (token, inner) => {
    const queue = queues.get(token) ?? []
    const known = queue.shift()
    const label = known?.label ?? String(inner).split(/[_:]/)[0] ?? 'CUSTOM'
    pills.push({ token, original: known?.original ?? null, label })
    return `${CODE_PREFIX}pill-${pills.length - 1}${CODE_SUFFIX}`
  })
  return { text, pills }
}

export function pillsToSafeHtml(html: string, pills: PillReference[]): string {
  return html.replace(new RegExp(`${CODE_PREFIX}pill-(\\d+)${CODE_SUFFIX}`, 'g'), (match, index) => {
    const pill = pills[Number(index)]
    if (!pill) return match
    const known = pill.original ? ` data-original="${escapeAttr(pill.original)}"` : ' data-unknown="true"'
    return `<button type="button" class="inline-pill" data-docu-action="pill" data-token="${escapeAttr(pill.token)}" data-label="${escapeAttr(pill.label)}"${known} title="${pill.original ? `Original : ${escapeAttr(pill.original)} — cliquer pour gérer` : 'Référence sans original disponible dans l’audit'}"><span class="pill-label">${escapeHtml(pill.token)}</span><span aria-hidden="true"> ⚙</span></button>`
  })
}

/** Passage de l'original à surligner : masqué (remplacé par un jeton) ou laissé en clair. */
export interface OriginalHighlight {
  start: number
  end: number
  kind: 'masked' | 'clear'
  title: string
}

/**
 * Original en Markdown formaté avec les entités surlignées.
 * Des marqueurs neutres sont insérés aux positions des passages avant la
 * conversion Markdown, puis remplacés par des balises `<mark>` avant le
 * nettoyage : le DOMParser referme proprement une marque qui chevaucherait un
 * bloc, et le filtre ne garde que `class` et `title`.
 */
export function markdownWithHighlightsToSafeHtml(source: string, highlights: OriginalHighlight[]): string {
  const valid = highlights
    .filter(item => Number.isInteger(item.start) && Number.isInteger(item.end) && item.start >= 0 && item.end > item.start && item.end <= source.length)
    .sort((a, b) => a.start - b.start || b.end - a.end)
  const kept: OriginalHighlight[] = []
  for (const item of valid) {
    const last = kept[kept.length - 1]
    if (!last || item.start >= last.end) kept.push(item)
  }
  if (kept.length === 0) return markdownToSafeHtml(source)
  let marked = ''
  let cursor = 0
  kept.forEach((item, index) => {
    marked += `${source.slice(cursor, item.start)}${CODE_PREFIX}mark-${index}${CODE_SUFFIX}${source.slice(item.start, item.end)}${CODE_PREFIX}endmark${CODE_SUFFIX}`
    cursor = item.end
  })
  marked += source.slice(cursor)
  if (typeof document === 'undefined') return markdownToSafeHtml(source)
  const html = markdownToHtml(marked)
    .replace(new RegExp(`${CODE_PREFIX}mark-(\\d+)${CODE_SUFFIX}`, 'g'), (match, index) => {
      const item = kept[Number(index)]
      return item ? `<mark class="hl ${item.kind === 'masked' ? 'hl-masked' : 'hl-clear'}" title="${escapeAttr(item.title)}">` : ''
    })
    .replace(new RegExp(`${CODE_PREFIX}endmark${CODE_SUFFIX}`, 'g'), '</mark>')
  const parsed = new DOMParser().parseFromString(`<div>${html}</div>`, 'text/html')
  const root = parsed.body.firstElementChild
  const container = document.createElement('div')
  root?.childNodes.forEach(child => {
    const cleaned = sanitizeNode(child)
    if (cleaned) container.appendChild(cleaned)
  })
  return container.innerHTML
}
