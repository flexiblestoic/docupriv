export type CopyResult = 'copied' | 'unavailable' | 'failed'

function legacyCopy(text: string): boolean {
  if (typeof document === 'undefined') return false
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', 'true')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try {
    ok = document.execCommand('copy')
  } catch {
    ok = false
  }
  document.body.removeChild(area)
  return ok
}

export async function copyText(text: string): Promise<CopyResult> {
  if (!text) return 'unavailable'
  try {
    const clipboard = navigator?.clipboard
    if (clipboard?.writeText) {
      await clipboard.writeText(text)
      return 'copied'
    }
  } catch {
    // Fall through to the legacy clipboard path, which can work in insecure LAN contexts.
  }
  return legacyCopy(text) ? 'copied' : 'failed'
}
