import { useState } from 'react'
import { Download, Play, RotateCcw, Trash2 } from 'lucide-react'
import { csvDownload, jsonDownload, message, ms, pct, request, type Mode, type Prediction } from './api'
import { Busy, Heading, ModeSelect, Notice, UploadZone } from './ui'
import { useObjectUrl } from './hooks'

type Task = { id: string; file: File; status: 'Queued' | 'Running' | 'Complete' | 'Failed'; result?: Prediction; error?: string }
type BatchResponse = { items: { filename: string; result?: Prediction; error?: string }[] }

function Thumbnail({ file }: { file: File }) {
  const url = useObjectUrl(file)
  return <img className="thumb" src={url || undefined} alt="" />
}

export default function Batch({ defaultMode }: { defaultMode: Mode }) {
  const [tasks, setTasks] = useState<Task[]>([])
  const [mode, setMode] = useState(defaultMode)
  const [running, setRunning] = useState(false)
  const [review, setReview] = useState(false)
  const [notice, setNotice] = useState('')
  const complete = tasks.filter(task => task.status === 'Complete' || task.status === 'Failed').length
  const visible = review ? tasks.filter(task => task.result && task.result.status !== 'confident') : tasks
  const records = tasks.map(task => ({ filename: task.file.name, status: task.status, mode: task.result?.mode, prediction: task.result?.prediction, confidence: task.result?.confidence, alternatives: task.result?.alternatives, model: task.result?.model, latency_ms: task.result?.latency_ms, review: task.result?.status, error: task.error }))
  function append(files: File[]) {
    const room = 100 - tasks.length
    setNotice(files.length > room ? 'The queue holds up to 100 images.' : '')
    setTasks(value => [...value, ...files.slice(0, room).map((file): Task => ({ file, id: crypto.randomUUID(), status: 'Queued' }))])
  }
  async function run(queue: Task[]) {
    if (running || !queue.length) return
    setRunning(true)
    setNotice('')
    function update(id: string, changes: Partial<Task>) {
      setTasks(list => list.map(task => task.id === id ? { ...task, ...changes } : task))
    }
    try {
      for (const task of queue) {
        update(task.id, { status: 'Running', error: undefined, result: undefined })
        const body = new FormData()
        body.append('files', task.file)
        body.append('mode', mode)
        body.append('save', 'true')
        try {
          const batch = await request<BatchResponse>('/api/batch', { method: 'POST', body })
          const item = batch.items[0]
          if (!item?.result) throw new Error(item?.error || 'No prediction was returned.')
          update(task.id, { status: 'Complete', result: item.result })
        } catch (failure) { update(task.id, { status: 'Failed', error: message(failure) }) }
      }
    } finally { setRunning(false) }
  }
  return <>
    <Heading eyebrow="Recognition workspace" title="Batch">Queue isolated character images and review one prediction at a time.</Heading>
    <section className="panel">
      <UploadZone onFiles={append} multiple disabled={running || tasks.length >= 100} label="Choose character images" />
      <div className="actions"><ModeSelect value={mode} change={setMode} disabled={running} /><button className="primary" disabled={running || !tasks.some(task => task.status === 'Queued')} onClick={() => void run(tasks.filter(task => task.status === 'Queued'))}><Play size={17} /> Run queue</button><button disabled={running || !tasks.some(task => task.status === 'Failed')} onClick={() => void run(tasks.filter(task => task.status === 'Failed'))}><RotateCcw size={16} /> Retry failed</button></div>
      {!!tasks.length && <div className="batch-progress"><progress max={tasks.length} value={complete} aria-label="Batch progress" /> <span>{complete} of {tasks.length} processed</span>{running && <Busy>Running queue</Busy>}</div>}
      {notice && <Notice>{notice}</Notice>}
    </section>
    {!!tasks.length && <section className="panel">
      <div className="section-title"><h2>Recognition queue</h2><label className="check"><input type="checkbox" checked={review} onChange={e => setReview(e.target.checked)} /> Review only</label></div>
      {!visible.length ? <Notice>No predictions need review.</Notice> : <div className="table-scroll"><table><thead><tr><th>Image</th><th>Status</th><th>Prediction</th><th>Confidence</th><th>Candidates</th><th>Model / time</th><th>Actions</th></tr></thead><tbody>
        {visible.map(task => <tr key={task.id}><td><div className="table-image"><Thumbnail file={task.file} /><span>{task.file.name}</span></div></td><td>{task.status}{task.error && <small className="text-error">{task.error}</small>}{task.result?.status !== 'confident' && task.result && <small className="text-error">Review suggested</small>}</td><td>{task.result?.prediction ?? '—'}</td><td>{task.result ? pct(task.result.confidence) : '—'}</td><td>{task.result?.alternatives.map(item => `${item.character} ${pct(item.confidence)}`).join(' · ') || '—'}</td><td>{task.result && <>{task.result.model}<small>{ms(task.result.latency_ms)}</small></>}</td><td><div className="tools">
          {task.status === 'Failed' && <button aria-label={`Retry ${task.file.name}`} title="Retry this image" disabled={running} onClick={() => void run([task])}><RotateCcw size={15} /></button>}
          <button aria-label={`Remove ${task.file.name}`} title="Remove this image" disabled={running} onClick={() => setTasks(list => list.filter(item => item.id !== task.id))}><Trash2 size={15} /></button>
        </div></td></tr>)}
      </tbody></table></div>}
      <div className="actions">
        <button disabled={!complete} onClick={() => csvDownload('inksense-batch.csv', Object.keys(records[0]), records.map(row => ({ ...row, alternatives: row.alternatives && JSON.stringify(row.alternatives) })))}><Download size={17} /> CSV</button>
        <button disabled={!complete} onClick={() => jsonDownload('inksense-batch.json', records)}><Download size={17} /> JSON</button>
      </div>
    </section>}
  </>
}

