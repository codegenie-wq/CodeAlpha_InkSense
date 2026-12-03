export const API = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
export const modes = { all: 'All 62 characters', digits: 'Digits only', uppercase: 'Uppercase', lowercase: 'Lowercase', letters: 'Letters only' }
export type Mode = keyof typeof modes
export type Box = [number, number, number, number]
export type Prediction = {
  prediction: string; confidence: number; alternatives: { character: string; confidence: number }[]
  margin: number; status: 'confident' | 'review' | 'uncertain'; mode: Mode; mode_probability: number
  model: string; latency_ms: number; history_id: number | null; filename?: string
  heatmap?: string; overlay?: string; preprocessing?: Record<string, string>
  normalized_input?: string; profile?: string; input_profile?: string; view_profile?: string; foreground_touches_edge?: boolean
  view_agreement?: { matching: number; total: number }
  scan_cleanup?: { option: string; trim: Box; horizontal_lines: number; vertical_lines: number }
  stroke_adjustment?: string
  bounding_box?: Box; dimensions?: [number, number]; threshold?: number; foreground_ratio?: number
}
export type DocumentPreview = { cleaned_preview?: string; cleanup?: { frame: Box; ruling_lines: number; rotation_degrees: number } }
export type Transcript = DocumentPreview & { auto_page?: boolean; text: string; model: string; latency_ms: number; boxes: Box[]; dimensions: [number, number]; lines: string[] }
export type Kind = 'character' | 'image' | 'document' | 'batch'
export type Entry = { id: number; timestamp: string; kind: Kind; output: string; confidence: number | null; model: string; latency_ms: number; thumbnail: string | null }
export type Health = { status: string; device: string; models: string[]; ocr: string; production_model?: "v4" | "v5" }
export const kinds: Record<Kind, string> = { character: 'Character Studio', image: 'Image Lab', document: 'Document Studio', batch: 'Batch Recognition' }

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init).catch(() => {
    throw new Error('The local API is unreachable. Start the backend and try again.')
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(payload?.issues?.map((issue: { message: string }) => issue.message).join(' · ') || payload?.detail || `Request failed (${response.status}).`)
  }
  return response.json()
}
export function upload<T>(path: string, file: File, options: Record<string, string | boolean> = {}) {
  const body = new FormData()
  body.append('file', file)
  Object.entries(options).forEach(([key, value]) => body.append(key, String(value)))
  return request<T>(path, { method: 'POST', body })
}
export function message(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
export const pct = (value: number) => `${(value * 100).toFixed(2)}%`
export const ms = (value: number) => `${value.toFixed(2)} ms`
export function download(filename: string, blob: Blob) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
export function jsonDownload(filename: string, value: unknown) {
  download(filename, new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }))
}
export function csvDownload(filename: string, fields: string[], records: Record<string, unknown>[]) {
  const quote = (value: unknown) => {
    let text = value == null ? '' : String(value)
    if (typeof value === 'string' && /^[\s]*[=+\-@]|^[\t\r\n]/.test(text)) text = "'" + text
    return '"' + text.replaceAll('"', '""') + '"'
  }
  const csv = [fields.map(quote).join(','), ...records.map(row => fields.map(field => quote(row[field])).join(','))].join('\r\n')
  download(filename, new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8' }))
}

