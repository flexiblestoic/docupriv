import type { MouseEvent } from 'react'

export interface HtmlAction {
  action: string
  token: string
  original: string | null
  label: string
  text: string
  clientX: number
  clientY: number
}

interface Props {
  html: string
  className?: string
  label: string
  onAction?: (event: HtmlAction) => void
}

export function SafeHtml({ html, className, label, onAction }: Props) {
  const handleClick = (event: MouseEvent<HTMLDivElement>) => {
    const target = (event.target as HTMLElement).closest?.('[data-docu-action]') as HTMLElement | null
    if (!target || !onAction) return
    event.preventDefault()
    onAction({
      action: target.dataset.docuAction ?? '',
      token: target.dataset.token ?? '',
      original: target.dataset.original ?? null,
      label: target.dataset.label ?? 'CUSTOM',
      text: target.dataset.text ?? target.textContent ?? '',
      clientX: event.clientX,
      clientY: event.clientY,
    })
  }

  return <div className={className} role="article" aria-label={label} onClick={handleClick} dangerouslySetInnerHTML={{ __html: html }} />
}
