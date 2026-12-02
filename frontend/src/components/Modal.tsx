import { useEffect, useId, useRef, type ReactNode } from 'react'

interface Props {
  open: boolean
  label: string
  onClose: () => void
  dismissible?: boolean
  cardClassName?: string
  children: ReactNode
}

function focusableElements(root: HTMLElement): HTMLElement[] {
  return Array.from(root.querySelectorAll<HTMLElement>('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')).filter(
    element => !element.hasAttribute('disabled') && element.getAttribute('aria-hidden') !== 'true' && element.offsetParent !== null,
  )
}

export function Modal({ open, label, onClose, dismissible = true, cardClassName = '', children }: Props) {
  const titleId = useId()
  const cardRef = useRef<HTMLDivElement>(null)
  const previousFocus = useRef<Element | null>(null)

  useEffect(() => {
    if (!open) return
    previousFocus.current = document.activeElement
    const card = cardRef.current
    const focusables = card ? focusableElements(card) : []
    ;(focusables[0] ?? card)?.focus()
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && dismissible) {
        onClose()
        return
      }
      if (event.key !== 'Tab' || !card) return
      const items = focusableElements(card)
      if (items.length === 0) {
        event.preventDefault()
        return
      }
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }
    document.addEventListener('keydown', handleKey)
    return () => {
      document.removeEventListener('keydown', handleKey)
      if (previousFocus.current instanceof HTMLElement) previousFocus.current.focus()
    }
  }, [open, dismissible, onClose])

  if (!open) return null
  return (
    <div
      className="modal-backdrop"
      onMouseDown={event => {
        if (dismissible && event.target === event.currentTarget) onClose()
      }}
    >
      <div ref={cardRef} className={`modal-card${cardClassName ? ` ${cardClassName}` : ''}`} role="dialog" aria-modal="true" aria-label={label || undefined} aria-labelledby={label ? undefined : titleId} tabIndex={-1}>
        <span id={titleId} className="visually-hidden">{label}</span>
        {children}
      </div>
    </div>
  )
}
