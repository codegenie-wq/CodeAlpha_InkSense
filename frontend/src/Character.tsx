import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react'
import { Download, Eraser, Pencil, Redo2, RotateCcw, ScanLine, Undo2 } from 'lucide-react'
import { download, message, upload, type Health, type Mode, type Prediction } from './api'
import { Busy, Heading, ModeSelect, Notice, PredictionCard } from './ui'
import SampleForm from './SampleForm'

type Point = { x: number; y: number }
type Stroke = { points: Point[]; width: number; erase: boolean }
const width = 800
const height = 400

function render(canvas: HTMLCanvasElement, strokes: Stroke[]) {
  const context = canvas.getContext('2d')!
  context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0)
  context.clearRect(0, 0, width, height)
  context.lineCap = 'round'
  context.lineJoin = 'round'
  context.strokeStyle = context.fillStyle = '#222329'
  for (const { points, width: size, erase } of strokes) {
    context.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
    context.lineWidth = size
    context.beginPath()
    context.moveTo(points[0].x, points[0].y)
    if (points.length === 1) {
      context.arc(points[0].x, points[0].y, size / 2, 0, 2 * Math.PI)
      context.fill()
      continue
    }
    for (let index = 1; index < points.length; index++) {
      const previous = points[index - 1]
      const next = points[index]
      context.quadraticCurveTo(previous.x, previous.y, (previous.x + next.x) / 2, (previous.y + next.y) / 2)
    }
    const end = points[points.length - 1]
    context.lineTo(end.x, end.y)
    context.stroke()
  }
}

function exportInk(canvas: HTMLCanvasElement): Promise<Blob> {
  const sheet = document.createElement('canvas')
  sheet.width = canvas.width
  sheet.height = canvas.height
  const context = sheet.getContext('2d')!
  context.fillStyle = '#fff'
  context.fillRect(0, 0, sheet.width, sheet.height)
  context.drawImage(canvas, 0, 0)
  return new Promise((resolve, reject) => sheet.toBlob(blob => {
    if (blob) resolve(blob)
    else reject(new Error('The drawing could not be exported.'))
  }, 'image/png'))
}

export default function Character({ defaultMode, defaultLive, health }: { defaultMode: Mode; defaultLive: boolean; health?: Health | null }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const strokes = useRef<Stroke[]>([])
  const undo = useRef<Stroke[][]>([])
  const redo = useRef<Stroke[][]>([])
  const activeStroke = useRef<Stroke | null>(null)
  const pointer = useRef<number | null>(null)
  const requestId = useRef(0)
  const liveTimer = useRef<number | undefined>(undefined)
  const frameId = useRef(0)
  const [canUndo, setCanUndo] = useState(false)
  const [canRedo, setCanRedo] = useState(false)
  const [revision, setRevision] = useState(0)
  const [hasInk, setHasInk] = useState(false)
  const [drawing, setDrawing] = useState(false)
  const [mode, setMode] = useState(defaultMode)
  const [profile, setProfile] = useState('production')
  const [live, setLive] = useState(defaultLive)
  const [guides, setGuides] = useState(true)
  const [placement, setPlacement] = useState(false)
  const [brush, setBrush] = useState(19)
  const [erase, setErase] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [label, setLabel] = useState('')

  useEffect(() => {
    const element = canvas.current!
    const resize = () => {
      const ratio = Math.max(1, Math.min(window.devicePixelRatio || 1, 2))
      element.width = Math.round(width * ratio)
      element.height = Math.round(height * ratio)
      render(element, activeStroke.current ? [...strokes.current, activeStroke.current] : strokes.current)
    }
    resize()
    window.addEventListener('resize', resize)
    const invalidateRequests = () => { requestId.current++ }
    return () => {
      window.removeEventListener('resize', resize)
      window.cancelAnimationFrame(frameId.current)
      invalidateRequests()
    }
  }, [])

  function invalidate() {
    requestId.current++
    window.clearTimeout(liveTimer.current)
    setBusy(false)
    setResult(null)
    setError('')
  }

  function redraw() {
    const element = canvas.current!
    window.cancelAnimationFrame(frameId.current)
    render(element, strokes.current)
    const pixels = element.getContext('2d')!.getImageData(0, 0, element.width, element.height).data
    setHasInk(pixels.some((value, index) => index % 4 === 3 && value > 0))
    setCanUndo(undo.current.length > 0)
    setCanRedo(redo.current.length > 0)
    setRevision(value => value + 1)
    invalidate()
  }

  function commit(next: Stroke[]) {
    undo.current.push(strokes.current)
    strokes.current = next
    redo.current = []
    redraw()
  }

  function point(event: Pick<PointerEvent, 'clientX' | 'clientY'>, rect: DOMRect): Point {
    return { x: Math.min(width, Math.max(0, (event.clientX - rect.left) * width / rect.width)),
      y: Math.min(height, Math.max(0, (event.clientY - rect.top) * height / rect.height)) }
  }

  function start(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== null || event.button !== 0) return
    invalidate()
    setDrawing(true)
    pointer.current = event.pointerId
    event.currentTarget.setPointerCapture(event.pointerId)
    activeStroke.current = { points: [point(event, event.currentTarget.getBoundingClientRect())],
      width: brush * (erase ? 2 : 1), erase }
    render(event.currentTarget, [...strokes.current, activeStroke.current])
  }

  function move(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId || !activeStroke.current) return
    const rect = event.currentTarget.getBoundingClientRect()
    const events = event.nativeEvent.getCoalescedEvents?.() || []
    activeStroke.current.points.push(...(events.length ? events : [event]).map(sample => point(sample, rect)))
    window.cancelAnimationFrame(frameId.current)
    const element = event.currentTarget
    frameId.current = window.requestAnimationFrame(() => {
      if (activeStroke.current) render(element, [...strokes.current, activeStroke.current])
    })
  }

  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId || !activeStroke.current) return
    if (event.type === 'pointerup') activeStroke.current.points.push(point(event, event.currentTarget.getBoundingClientRect()))
    const completed = activeStroke.current
    activeStroke.current = null
    pointer.current = null
    setDrawing(false)
    commit([...strokes.current, completed])
  }

  const run = useCallback(async (save: boolean) => {
    if (pointer.current !== null || !canvas.current) return
    window.clearTimeout(liveTimer.current)
    const id = ++requestId.current
    setBusy(true)
    setError('')
    try {
      const blob = await exportInk(canvas.current)
      if (id !== requestId.current) return
      const next = await upload<Prediction>('/api/predict', new File([blob], 'canvas.png', { type: 'image/png' }), { mode, kind: 'character', save, profile })
      if (id === requestId.current) setResult(next)
    } catch (failure) {
      if (id === requestId.current) setError(message(failure))
    } finally {
      if (id === requestId.current) setBusy(false)
    }
  }, [mode, profile])

  useEffect(() => {
    if (!live || !hasInk || drawing) return
    liveTimer.current = window.setTimeout(() => void run(false), 440)
    return () => window.clearTimeout(liveTimer.current)
  }, [live, hasInk, drawing, revision, run])

  async function drawingFile() {
    return new File([await exportInk(canvas.current!)], 'canvas.png', { type: 'image/png' })
  }

  return <>
    <Heading eyebrow="Notebook" title="Write">Draw one character. Compare the model’s candidates and inspect the exact input it received.</Heading>
    <div className="write-layout">
      <section className="write-sheet" aria-label="Writing sheet">
        <div className="sheet-header"><h2>Writing sheet</h2><div className="sheet-guides">
          <label className="check"><input type="checkbox" checked={guides} onChange={event => setGuides(event.target.checked)} /> Guides</label>
          <label className="check"><input type="checkbox" checked={placement} onChange={event => setPlacement(event.target.checked)} /> Placement box</label>
        </div></div>
        <div className="actions write-controls">
          <ModeSelect value={mode} change={next => { setMode(next); invalidate() }} />
          <label className="field">Recognition pipeline<select value={profile} onChange={event => { setProfile(event.target.value); invalidate() }}><option value="production">{health?.production_model === 'v5' ? 'Studio V5' : 'Recommended'}</option>
            <option value="v4_production">Studio V4 comparison</option><option value="baseline">Original V3</option>
            {health?.models.includes('EMNIST V5') && health.production_model !== 'v5' && <option value="v5_candidate">V5 candidate</option>}</select></label>
          <label className="check"><input type="checkbox" checked={live} onChange={event => { invalidate(); setLive(event.target.checked) }} /> Live preview</label>
          <button className="primary" disabled={!hasInk || drawing || busy} onClick={() => void run(true)}>{busy ? <Busy>Recognizing</Busy> : <><ScanLine size={18} /> Recognize & save</>}</button>
        </div>
        <div className={`draw-board ${guides ? 'with-guides' : ''}`}>
          {placement && <span className="placement-guide" aria-hidden="true" />}
          {!hasInk && !drawing && <span className="draw-hint">Draw a character</span>}
          <canvas ref={canvas} width={width} height={height} aria-label="Drawing canvas for mouse, touch or stylus"
            onPointerDown={start} onPointerMove={move} onPointerUp={finish}
            onPointerCancel={finish} onLostPointerCapture={finish} />
        </div>
        <div className="write-toolbar">
          <div className="tools" aria-label="Writing tools">
            <button title="Pen" aria-pressed={!erase} onClick={() => setErase(false)}><Pencil size={17} /> Pen</button>
            <button title="Eraser" aria-pressed={erase} onClick={() => setErase(true)}><Eraser size={17} /> Eraser</button>
            <button aria-label="Undo" title="Undo" disabled={!canUndo || drawing} onClick={() => { redo.current.push(strokes.current); strokes.current = undo.current.pop()!; redraw() }}><Undo2 size={18} /></button>
            <button aria-label="Redo" title="Redo" disabled={!canRedo || drawing} onClick={() => { undo.current.push(strokes.current); strokes.current = redo.current.pop()!; redraw() }}><Redo2 size={18} /></button>
            <button aria-label="Clear canvas" title="Clear canvas" disabled={!hasInk || drawing} onClick={() => { setLabel(''); commit([]) }}><RotateCcw size={17} /></button>
            <button aria-label="Download canvas PNG" title="Download canvas PNG" disabled={!hasInk || drawing} onClick={() => { void drawingFile().then(blob => download('inksense-canvas.png', blob)).catch(failure => setError(message(failure))) }}><Download size={17} /></button>
          </div>
          <label className="field brush">Brush <input type="range" aria-label="Brush width" value={brush} min={3} max={58} onChange={event => setBrush(Number(event.target.value))} /><output>{brush}</output></label>
        </div>
        {error && <Notice error>{error}</Notice>}
        <SampleForm key={revision} label={label} setLabel={setLabel} getFile={drawingFile} disabled={!hasInk || drawing} />
      </section>
      <PredictionCard result={result} onCandidate={setLabel} selected={label} />
    </div>
  </>
}

