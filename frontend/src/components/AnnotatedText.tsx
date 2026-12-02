import { useMemo } from 'react'
import type { NormalizedReviewItem } from '../bridge/normalize'

export interface HeatMark extends NormalizedReviewItem {
  kind: 'suspicion' | 'heatmap'
}

interface Props {
  text: string
  heat: HeatMark[]
  probabilities: NormalizedReviewItem[]
  showHeat: boolean
  showProbabilities: boolean
  maxTokens?: number
  onHeatAction: (item: HeatMark, x: number, y: number) => void
}

interface Range {
  start: number
  end: number
}

function validRange(text: string, item: NormalizedReviewItem): Range | null {
  if (item.start === null || item.end === null || item.end <= item.start) return null
  if (item.start < 0 || item.end > text.length) return null
  if (item.text && text.slice(item.start, item.end) !== item.text) {
    const fallback = text.indexOf(item.text, Math.max(0, item.start - 40))
    if (fallback === -1 || fallback + item.text.length > text.length) return null
    return { start: fallback, end: fallback + item.text.length }
  }
  return { start: item.start, end: item.end }
}

function probabilityClass(probability: number | null): string {
  if (probability === null) return 'prob-zero'
  const percent = Math.round(probability * 100)
  if (percent >= 80) return 'prob-high'
  if (percent >= 50) return 'prob-med'
  if (percent >= 5) return 'prob-low'
  return 'prob-zero'
}

export function AnnotatedText({ text, heat, probabilities, showHeat, showProbabilities, maxTokens = 2000, onHeatAction }: Props) {
  const segments = useMemo(() => {
    const heatRanges = heat
      .map(item => {
        const range = validRange(text, item)
        return range ? { ...range, item } : null
      })
      .filter((range): range is Range & { item: HeatMark } => range !== null)
      .sort((a, b) => a.start - b.start || b.end - a.end)
      .filter((range, index, all) => all.findIndex(other => other.start < range.end && range.start < other.end) === index)
    const probabilityTokens = probabilities
      .map(item => {
        const range = validRange(text, item)
        return range ? { ...range, item } : null
      })
      .filter((range): range is Range & { item: NormalizedReviewItem } => range !== null)
      .slice(0, maxTokens)
    const boundaries = new Set<number>([0, text.length])
    for (const range of [...heatRanges, ...probabilityTokens]) {
      boundaries.add(range.start)
      boundaries.add(range.end)
    }
    const points = [...boundaries].sort((a, b) => a - b)
    const result: Array<{ key: string; content: string; heat?: HeatMark; probability?: NormalizedReviewItem }> = []
    for (let i = 0; i < points.length - 1; i += 1) {
      const start = points[i]
      const end = points[i + 1]
      if (end <= start) continue
      const content = text.slice(start, end)
      if (!content) continue
      const activeHeat = showHeat ? heatRanges.find(range => range.start <= start && range.end >= end)?.item : undefined
      const token = showProbabilities ? probabilityTokens.find(range => range.start <= start && range.end >= end)?.item : undefined
      result.push({ key: `${start}-${end}`, content, heat: activeHeat, probability: token })
    }
    return result
  }, [text, heat, probabilities, showHeat, showProbabilities, maxTokens])

  if (!text) return <p className="panel-empty">Sélectionnez un document pour charger le texte original.</p>
  return (
    <div className="annotated-text">
      {segments.map(segment => {
        const percent = segment.probability?.probability === null || segment.probability?.probability === undefined
          ? null
          : Math.round((segment.probability.probability ?? 0) * 100)
        const body = (
          <span className={segment.probability ? `prob-wrap ${probabilityClass(segment.probability.probability)}${segment.probability.masked ? ' masked' : ''}` : undefined}>
            {segment.content}
            {segment.probability && percent !== null && (
              <span className="prob-badge" title={`Probabilité PII : ${percent}%${segment.probability.masked ? ' — masqué' : ''}`}>
                {percent}%{segment.probability.masked ? ' 🔒' : ''}
              </span>
            )}
          </span>
        )
        if (!segment.heat) return <span key={segment.key}>{body}</span>
        return (
          <button
            key={segment.key}
            type="button"
            className={`heatmap-mark ${segment.heat.kind === 'suspicion' ? 'suspicion' : segment.heat.probability !== null && (segment.heat.probability ?? 0) >= 0.7 ? 'high' : segment.heat.probability !== null && (segment.heat.probability ?? 0) >= 0.5 ? 'medium' : 'low'}`}
            title={`${segment.heat.label} (${percent ?? Math.round((segment.heat.probability ?? 0.5) * 100)} %) — cliquer pour arbitrer`}
            onClick={event => {
              const rect = event.currentTarget.getBoundingClientRect()
              onHeatAction(segment.heat as HeatMark, rect.left, rect.bottom + 6)
            }}
          >
            {body}
          </button>
        )
      })}
    </div>
  )
}
