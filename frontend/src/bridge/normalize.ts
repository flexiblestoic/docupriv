import type {
  AuditData,
  Config,
  DocumentDetails,
  EntityCluster,
  FileItem,
  PipelineDebug,
  ProcessResult,
  Project,
  ReviewItem,
} from './contracts'
import type { SemanticSignature } from './semantic'

export type FileStatus = 'pending' | 'processed' | 'unknown'

export interface NormalizedFile {
  name: string
  path: string
  size: number | null
  status: FileStatus
  statusLabel: string
}

export interface NormalizedProject {
  id: string
  name: string
  inputDir: string
  outputDir: string
  active: boolean
}

export interface NormalizedCluster extends EntityCluster {
  canonical: string
  /** Rôle probable du groupe (tête expérimentale) ; null si la tête est désactivée. */
  role: NormalizedRole | null
}

export interface NormalizedReviewItem {
  text: string
  label: string
  probability: number | null
  start: number | null
  end: number | null
  reason: string
  masked: boolean
  /** Signature sémantique latente émise par le modèle (routage des sous-pastilles). */
  semantic?: SemanticSignature | null
}

export interface NormalizedReplacement {
  original: string
  replacement: string
  label: string
  /** Signature sémantique latente émise par le modèle (routage des sous-pastilles). */
  semantic?: SemanticSignature | null
}

/** Tête de rôle expérimentale, entraînée sur données synthétiques. */
export interface NormalizedRole {
  predicted: string
  unprotectedProbability: number | null
  unmaskSuggested: boolean
  tau: number | null
}

/** Passage remplacé, dans l'ordre du document (révélation par position). */
export interface NormalizedAppliedSpan {
  start: number
  end: number
  label: string
  token: string
  /** Texte d'origine, reconstruit en mémoire depuis la source (jamais stocké). */
  original: string
  role: NormalizedRole | null
}

export interface NormalizedAudit {
  detectedEntities: NormalizedReviewItem[]
  replacements: NormalizedReplacement[]
  appliedSpans: NormalizedAppliedSpan[]
  replacementCount: number | null
  warnings: string[]
  errors: string[]
}

export interface NormalizedDebugLayer {
  key: string
  title: string
  description: string
  ran: boolean
  count: number
  entities: Array<Record<string, unknown>>
}

export interface NormalizedDebug {
  strategy: string
  layers: NormalizedDebugLayer[]
  markdown: string
}

export type OutputMode = 'reversible' | 'irreversible' | ''

function normalizeOutputMode(explicit: unknown, auditMode: unknown, filename: string): OutputMode {
  for (const value of [explicit, auditMode]) {
    const text = toText(value)
    if (text === 'reversible' || text === 'irreversible') return text
  }
  if (filename.endsWith('.redacted.md')) return 'irreversible'
  if (filename.endsWith('.anonymized.md')) return 'reversible'
  return ''
}

export interface NormalizedDocument {
  filename: string
  originalText: string
  anonymizedText: string
  /** Nom du fichier produit affiché et exporté (vide pour un ancien pont). */
  outputFilename: string
  /** Mode du fichier produit (dernier traitement), vide s'il est inconnu. */
  outputMode: OutputMode
  hasResult: boolean
  clusters: NormalizedCluster[]
  suspicions: NormalizedReviewItem[]
  heatmap: NormalizedReviewItem[]
  wordProbabilities: NormalizedReviewItem[]
  audit: NormalizedAudit
  debug: NormalizedDebug
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : []
}

function toText(value: unknown, fallback = ''): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return fallback
}

function toFiniteNumber(value: unknown): number | null {
  const number = typeof value === 'string' && value.trim() !== '' ? Number(value) : value
  return typeof number === 'number' && Number.isFinite(number) ? number : null
}

function toProbability(value: unknown): number | null {
  const number = toFiniteNumber(value)
  if (number === null) return null
  if (number > 1 && number <= 100) return number / 100
  if (number < 0 || number > 1) return null
  return number
}

function canonicalLabel(value: unknown): string {
  const label = toText(value, 'CUSTOM').trim().toUpperCase()
  switch (label) {
    case 'ORG':
    case 'PER':
      return label === 'ORG' ? 'ORGANIZATION' : 'PERSON'
    case 'LOC':
    case 'LOCATION':
      return 'ADDRESS'
    case 'PHONE NUMBER':
    case 'PHONE_NUMBER':
      return 'PHONE'
    case 'EMAIL_ADDRESS':
      return 'EMAIL'
    case 'DATE_TIME':
      return 'DATE'
    case '':
      return 'CUSTOM'
    default:
      return label
  }
}

export function normalizeFileStatus(value: unknown): FileStatus {
  const status = toText(value).trim().toLowerCase()
  if (['anonymized', 'anonymisé', 'processed', 'processed', 'done', 'traité', 'complete', 'completed'].includes(status)) {
    return 'processed'
  }
  if (['pending', 'en attente', 'à traiter', 'a traiter', 'unprocessed', 'new'].includes(status)) {
    return 'pending'
  }
  return 'unknown'
}

export function fileStatusLabel(status: FileStatus): string {
  if (status === 'processed') return 'Traité'
  if (status === 'pending') return 'À traiter'
  return 'État inconnu'
}

export function normalizeFile(value: unknown, index = 0): NormalizedFile | null {
  if (!isRecord(value)) return null
  const name = toText(value.name, `document-${index + 1}`).trim() || `document-${index + 1}`
  const status = normalizeFileStatus(value.status)
  const size = toFiniteNumber(value.size)
  return {
    name,
    path: toText(value.path),
    size: size === null || size < 0 ? null : Math.round(size),
    status,
    statusLabel: fileStatusLabel(status),
  }
}

export function normalizeFiles(value: unknown): NormalizedFile[] {
  return asArray(isRecord(value) ? value.files : value)
    .map((item, index) => normalizeFile(item, index))
    .filter((item): item is NormalizedFile => item !== null)
}

export function normalizeProject(value: unknown, index = 0): NormalizedProject | null {
  if (!isRecord(value)) return null
  const id = toText(value.id, `project-${index + 1}`)
  return {
    id,
    name: toText(value.name, `Projet ${index + 1}`),
    inputDir: toText(value.input_dir ?? value.inputDir),
    outputDir: toText(value.output_dir ?? value.outputDir),
    active: value.active === true,
  }
}

export function normalizeProjects(value: unknown): NormalizedProject[] {
  const projects = asArray(isRecord(value) ? value.projects : value)
    .map((item, index) => normalizeProject(item, index))
    .filter((item): item is NormalizedProject => item !== null)
  if (projects.length > 0 && !projects.some(project => project.active)) {
    projects[0].active = true
  }
  return projects
}

function normalizeSemantic(value: unknown): SemanticSignature | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null
  const record = value as Record<string, unknown>
  const pick = (key: string, allowed: readonly string[]): string | null => {
    const raw = record[key]
    return typeof raw === 'string' && (allowed as readonly string[]).includes(raw) ? raw : null
  }
  const semantic: SemanticSignature = {
    financeClass: pick('financeClass', ['salaires', 'dommages', 'capital', 'devis']) as SemanticSignature['financeClass'] ?? null,
    personRole: pick('personRole', ['victim', 'lawyer', 'magistrate', 'other']) as SemanticSignature['personRole'] ?? null,
    orgTier: pick('orgTier', ['pme', 'big', 'public']) as SemanticSignature['orgTier'] ?? null,
    idKind: pick('idKind', ['pii', 'rg', 'law']) as SemanticSignature['idKind'] ?? null,
    addressKind: pick('addressKind', ['private', 'seat']) as SemanticSignature['addressKind'] ?? null,
  }
  const hasAny = semantic.financeClass ?? semantic.personRole ?? semantic.orgTier ?? semantic.idKind ?? semantic.addressKind
  return hasAny ? semantic : null
}

export function normalizeReviewItem(value: unknown): NormalizedReviewItem | null {
  if (!isRecord(value)) return null
  const text = toText(value.text ?? value.word).trim()
  if (!text) return null
  const start = toFiniteNumber(value.start)
  const end = toFiniteNumber(value.end)
  const probability =
    toProbability(value.probability) ??
    toProbability(value.pii_confidence) ??
    toProbability(value.confidence) ??
    toProbability(value.prob)
  return {
    text,
    label: canonicalLabel(value.label),
    probability,
    start: start === null ? null : Math.max(0, Math.floor(start)),
    end: end === null ? null : Math.max(0, Math.floor(end)),
    reason: toText(value.reason ?? value.source),
    masked: value.masked === true,
    semantic: normalizeSemantic(value.semantic),
  }
}

export function normalizeReviewItems(value: unknown): NormalizedReviewItem[] {
  return asArray(value)
    .map(normalizeReviewItem)
    .filter((item): item is NormalizedReviewItem => item !== null)
}

export function normalizeCluster(value: unknown, index = 0): NormalizedCluster | null {
  if (!isRecord(value)) return null
  const variants = asArray(value.variants)
    .map((variant, variantIndex) => {
      if (!isRecord(variant)) return null
      const text = toText(variant.text).trim()
      if (!text) return null
      const count = toFiniteNumber(variant.count)
      const confidence = toProbability(variant.confidence) ?? 0
      const sources = asArray(variant.sources).map(source => toText(source)).filter(Boolean)
      return {
        text,
        count: count === null ? 1 : Math.max(0, Math.round(count)),
        label: canonicalLabel(variant.label ?? value.label),
        confidence,
        ...(sources.length > 0 ? { sources } : {}),
      }
    })
    .filter((variant): variant is EntityCluster['variants'][number] => variant !== null)
  const label = canonicalLabel(value.label)
  const count = toFiniteNumber(value.count)
  const status = value.status === 'ignored' || value.status === 'partial' ? value.status : 'active'
  return {
    key: toText(value.key, `${label}:${index}`),
    label,
    canonical: toText(value.canonical, variants.sort((a, b) => b.text.length - a.text.length)[0]?.text ?? label),
    count: count === null ? variants.reduce((total, variant) => total + variant.count, 0) : Math.max(0, Math.round(count)),
    status,
    variants,
    role: normalizeRole(value.role),
  }
}

function normalizeReplacement(value: unknown): NormalizedReplacement | null {
  if (!isRecord(value)) return null
  const original = toText(value.original ?? value.text).trim()
  const replacement = toText(value.replacement ?? value.token ?? value.target).trim()
  if (!original || !replacement) return null
  const tokenLabel = replacement.replace(/[\[\]0-9_:]/g, '')
  const rawLabel = value.label || tokenLabel || 'CUSTOM'
  return { original, replacement, label: canonicalLabel(rawLabel), semantic: normalizeSemantic(value.semantic) }
}

export function normalizeRole(value: unknown): NormalizedRole | null {
  if (!isRecord(value)) return null
  const predicted = toText(value.predicted).trim()
  if (!predicted) return null
  return {
    predicted,
    unprotectedProbability: toProbability(value.unprotected_probability),
    unmaskSuggested: value.unmask_suggested === true,
    tau: toProbability(value.tau),
  }
}

function normalizeAppliedSpan(value: unknown): NormalizedAppliedSpan | null {
  if (!isRecord(value)) return null
  const start = toFiniteNumber(value.start)
  const end = toFiniteNumber(value.end)
  const token = toText(value.token).trim()
  if (start === null || end === null || !token) return null
  return {
    start: Math.max(0, Math.floor(start)),
    end: Math.max(0, Math.floor(end)),
    label: canonicalLabel(value.label),
    token,
    original: toText(value.text ?? value.original),
    role: normalizeRole(value.role),
  }
}

export function normalizeAudit(value: unknown): NormalizedAudit {
  const audit = (isRecord(value) ? value : {}) as Partial<AuditData> & Record<string, unknown>
  const rawReplacements = audit.replacements ?? (Array.isArray(audit.replacements_applied) ? audit.replacements_applied : [])
  const replacements = asArray(rawReplacements)
    .map(normalizeReplacement)
    .filter((item): item is NormalizedReplacement => item !== null)
  const replacementCount = replacements.length > 0 ? replacements.length : toFiniteNumber(audit.replacements_applied)
  return {
    detectedEntities: normalizeReviewItems(audit.detected_entities ?? audit.entities),
    replacements,
    appliedSpans: asArray(audit.applied_spans)
      .map(normalizeAppliedSpan)
      .filter((item): item is NormalizedAppliedSpan => item !== null),
    replacementCount: replacementCount === null ? null : Math.max(0, Math.round(replacementCount)),
    warnings: asArray(audit.warnings).map(item => toText(item)).filter(Boolean),
    errors: asArray((audit as Record<string, unknown>).errors).map(item => toText(item)).filter(Boolean),
  }
}

function normalizeDebugEntities(value: unknown): Array<Record<string, unknown>> {
  return asArray(value).filter(isRecord)
}

function normalizeDebugLayers(value: unknown): NormalizedDebugLayer[] {
  if (!isRecord(value)) return []
  return Object.entries(value)
    .map(([key, layer]) => {
      if (!isRecord(layer)) return null
      const count = toFiniteNumber(layer.count)
      const entities = normalizeDebugEntities(layer.entities)
      const ran = layer.ran === true || layer.enabled === true || (count !== null && count > 0) || entities.length > 0
      return {
        key,
        title: toText(layer.title, key),
        description: toText(layer.desc ?? layer.description),
        ran,
        count: count === null ? entities.length : Math.max(0, Math.round(count)),
        entities,
      }
    })
    .filter((layer): layer is NormalizedDebugLayer => layer !== null)
}

export function normalizeDebugResponse(value: unknown): NormalizedDebug {
  const response = isRecord(value) ? value : {}
  const nested = isRecord(response.pipeline_debug) ? (response.pipeline_debug as Record<string, unknown>) : null
  const layers = normalizeDebugLayers(response.layers ?? nested?.layers ?? {})
  const strategy = toText(response.strategy ?? nested?.strategy, 'Stratégie inconnue')
  const markdown = toText(response.pipeline_debug_md ?? nested?.pipeline_debug_md)
  return { strategy, layers, markdown }
}

export function normalizeDocumentDetails(value: unknown): NormalizedDocument {
  const document = (isRecord(value) ? value : {}) as Partial<DocumentDetails> & Record<string, unknown>
  const audit = normalizeAudit(document.audit ?? {})
  const clusters = asArray(document.clusters)
    .map((cluster, index) => normalizeCluster(cluster, index))
    .filter((cluster): cluster is NormalizedCluster => cluster !== null)
  const auditRecord = (isRecord(document.audit) ? document.audit : {}) as Record<string, unknown>
  const topSuspicions = normalizeReviewItems(document.suspicions)
  const auditSuspicions = normalizeReviewItems(auditRecord.suspicions)
  const topHeatmap = normalizeReviewItems(document.heatmap_suggestions)
  const auditHeatmap = normalizeReviewItems(auditRecord.heatmap_suggestions)
  const topProbabilities = normalizeReviewItems(document.word_probabilities)
  const auditProbabilities = normalizeReviewItems(auditRecord.word_probabilities)
  const anonymizedText = toText(document.anonymized_content ?? document.anonymized_text)
  return {
    filename: toText(document.filename, 'Document'),
    originalText: toText(document.original_text),
    anonymizedText,
    outputFilename: toText(document.output_filename),
    outputMode: anonymizedText.trim() ? normalizeOutputMode(document.output_mode, auditRecord.mode, toText(document.output_filename)) : '',
    hasResult: anonymizedText.trim().length > 0,
    clusters,
    suspicions: topSuspicions.length > 0 ? topSuspicions : auditSuspicions,
    heatmap: topHeatmap.length > 0 ? topHeatmap : auditHeatmap,
    wordProbabilities: topProbabilities.length > 0 ? topProbabilities : auditProbabilities,
    audit,
    debug: normalizeDebugResponse(document.pipeline_debug ?? document.audit),
  }
}

export type NormalizedConfig = Config & Record<string, unknown>

export function normalizeProcessResult(value: unknown): ProcessResult & { warnings: string[] } {
  const result = (isRecord(value) ? value : {}) as ProcessResult & Record<string, unknown>
  const entityCount = toFiniteNumber(result.entity_count)
  return {
    ok: result.ok !== false,
    error: toText(result.error),
    entity_count: entityCount === null ? undefined : Math.max(0, Math.round(entityCount)),
    output_path: toText(result.output_path) || undefined,
    warnings: asArray(result.warnings).map(item => toText(item)).filter(Boolean),
  }
}

export function normalizeConfig(value: unknown, fallback: NormalizedConfig | null): NormalizedConfig {
  const config = (isRecord(value) ? value : {}) as Partial<Config> & Record<string, unknown>
  const previous = (fallback ?? {}) as Partial<Config> & Record<string, unknown>
  const number = (item: unknown, existing: unknown, min: number, max: number, fallbackValue: number) => {
    const parsed = toFiniteNumber(item ?? existing)
    if (parsed === null) return fallbackValue
    return Math.min(max, Math.max(min, parsed))
  }
  const merged: NormalizedConfig = {
    input_dir: toText(config.input_dir ?? previous.input_dir),
    output_dir: toText(config.output_dir ?? previous.output_dir),
    mode: (toText(config.mode ?? previous.mode, 'reversible') === 'irreversible' ? 'irreversible' : 'reversible'),
    token_scope: (['document', 'batch', 'global'] as Config['token_scope'][]).includes(config.token_scope as Config['token_scope'])
      ? (config.token_scope as Config['token_scope'])
      : (previous.token_scope as Config['token_scope'] | undefined) ?? 'document',
    language: toText(config.language ?? previous.language, 'fr'),
    entity_types: asArray(config.entity_types ?? previous.entity_types).map(item => toText(item)).filter(Boolean),
    edition: toText(config.edition ?? previous.edition, 'release') === 'lab' ? 'lab' : 'release',
    detection_strategy: toText(config.detection_strategy ?? previous.detection_strategy, 'qwen3_bi_0.6b_v9_long'),
    auto_mask_threshold: number(config.auto_mask_threshold, previous.auto_mask_threshold, 0, 1, 0.5),
    heatmap_threshold: number(config.heatmap_threshold, previous.heatmap_threshold, 0, 1, 0.35),
    enable_steering_filter: Boolean(config.enable_steering_filter ?? previous.enable_steering_filter ?? false),
    steering_proc_role_alpha: number(config.steering_proc_role_alpha, previous.steering_proc_role_alpha, -8, 8, -2.5),
    steering_job_role_alpha: number(config.steering_job_role_alpha, previous.steering_job_role_alpha, -8, 8, 0),
    steering_patronymic_firm_alpha: number(config.steering_patronymic_firm_alpha, previous.steering_patronymic_firm_alpha, -8, 8, 0),
    steering_public_org_alpha: number(config.steering_public_org_alpha, previous.steering_public_org_alpha, -8, 8, 0),
    steering_firm_size_alpha: number(config.steering_firm_size_alpha, previous.steering_firm_size_alpha, -8, 8, 0),
    use_ocr_fallback: Boolean(config.use_ocr_fallback ?? previous.use_ocr_fallback ?? true),
    enable_spacy_ner: Boolean(config.enable_spacy_ner ?? previous.enable_spacy_ner ?? true),
    enable_regex_safety_net: config.enable_regex_safety_net !== undefined
      ? Boolean(config.enable_regex_safety_net)
      : Boolean(previous.enable_regex_safety_net ?? true),
  }
  for (const [key, item] of Object.entries({ ...previous, ...config })) {
    if (!(key in merged)) {
      ;(merged as Record<string, unknown>)[key] = item
    }
  }
  return merged
}

export function entityCountFor(document: NormalizedDocument): number {
  if (document.audit.detectedEntities.length > 0) return document.audit.detectedEntities.length
  if (document.audit.replacementCount !== null) return document.audit.replacementCount
  return document.clusters.reduce((total, cluster) => total + cluster.count, 0)
}
