import { useEffect, useState } from 'react'
import { Download, History as HistoryIcon, Search, Trash2 } from 'lucide-react'
import { API, jsonDownload, kinds, message, ms, pct, request, type Entry, type Prediction, type Transcript } from './api'
import { Diagnostics } from './ImageLab'
import { Busy, Heading, Notice, PredictionCard } from './ui'

type HistoryPage = { items: Entry[]; total: number }
type Detail = Entry & { result: Prediction | Transcript }
const pageSize = 20

export function HistoryTable({ entries, onDelete }: { entries: Entry[]; onDelete?: (entry: Entry) => void }) {
  return <div className="table-scroll"><table><thead><tr><th>Result</th><th>Workspace</th><th>Confidence</th><th>Model / time</th><th>Date</th>{onDelete && <th>Manage</th>}</tr></thead><tbody>
    {entries.map(entry => <tr key={entry.id}><td><a className="table-image" href={`#/history/${entry.id}`}>{entry.thumbnail && <img className="thumb" src={entry.thumbnail} alt="" />}<span className="entry-output" title={entry.output}>{entry.output || 'Empty transcript'}</span></a></td>
      <td>{kinds[entry.kind]}</td><td>{entry.confidence == null ? '—' : pct(entry.confidence)}</td><td>{entry.model}<small>{ms(entry.latency_ms)}</small></td><td>{new Date(entry.timestamp).toLocaleString()}</td>
      {onDelete && <td><button aria-label={`Delete history entry ${entry.id}`} onClick={() => onDelete(entry)}><Trash2 size={16} /></button></td>}</tr>)}
    </tbody></table></div>
}

export function HistoryPageView({ entryId }: { entryId?: string }) {
  const [data, setData] = useState<HistoryPage | null>(null)
  const [search, setSearch] = useState('')
  const [kind, setKind] = useState('')
  const [sort, setSort] = useState('newest')
  const [offset, setOffset] = useState(0)
  const [refresh, setRefresh] = useState(0)
  const [confirm, setConfirm] = useState<Entry | 'all' | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const query = new URLSearchParams({ q: search, sort })
  if (kind) query.set('kind', kind)
  const filter = query.toString()
  useEffect(() => {
    if (entryId) return
    let current = true
    const timer = window.setTimeout(() => {
      setData(null)
      setError('')
      void request<HistoryPage>(`/api/history?${filter}&limit=${pageSize}&offset=${offset}`)
        .then(next => { if (current) setData(next) })
        .catch(failure => { if (current) setError(message(failure)) })
    }, 180)
    return () => { current = false; window.clearTimeout(timer) }
  }, [entryId, filter, offset, refresh])
  if (entryId) return <DetailView id={entryId} />
  async function remove() {
    if (!confirm) return
    setBusy(true); setError('')
    try {
      await request(confirm === 'all' ? '/api/history?confirm=true' : '/api/history/' + confirm.id, { method: 'DELETE' })
      setConfirm(null); setOffset(0); setRefresh(value => value + 1)
    } catch (failure) { setError(message(failure)) }
    finally { setBusy(false) }
  }
  return <>
    <Heading eyebrow="Workspace records" title="Library">Search local results and reopen the analysis behind each recognition.</Heading>
    <section className="panel">
      <div className="history-controls"><label className="field"><span><Search size={15} /> Search result or model</span><input type="search" maxLength={200} value={search} onChange={e => { setSearch(e.target.value); setOffset(0) }} placeholder="e.g. EMNIST" /></label>
        <label className="field">Workspace<select value={kind} onChange={e => { setKind(e.target.value); setOffset(0) }}><option value="">All workspaces</option>{Object.entries(kinds).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
        <label className="field">Sort<select value={sort} onChange={e => { setSort(e.target.value); setOffset(0) }}><option value="newest">Newest first</option><option value="oldest">Oldest first</option></select></label></div>
      <div className="actions">
        <a className="button" href={API + '/api/history/export/csv?' + filter} download><Download size={16} /> CSV</a>
        <a className="button" href={API + '/api/history/export/json?' + filter} download><Download size={16} /> JSON</a>
        <button className="danger" onClick={() => setConfirm('all')}><Trash2 size={16} /> Delete all history</button>
      </div>
      {confirm && <div className="notice confirm" role="group" aria-label="Confirm history deletion"><p>{confirm === 'all' ? 'Permanently delete every history record, including entries outside the current filter?' : 'Permanently delete this history record?'}</p><div className="actions"><button className="danger" disabled={busy} onClick={() => void remove()}>{busy ? 'Deleting…' : 'Confirm deletion'}</button><button disabled={busy} onClick={() => setConfirm(null)}>Cancel</button></div></div>}
      {error && <Notice error>{error}</Notice>}
      {!data && !error && <Busy>Reading history</Busy>}
      {data && (data.items.length ? <HistoryTable entries={data.items} onDelete={setConfirm} /> : <div className="empty-state"><HistoryIcon size={26} /><h3>No matching recognition records</h3><p>Saved runs appear here. You can adjust filters or start in Character Studio.</p><a href="#/character" className="button">Open Character Studio</a></div>)}
      {!!data?.total && <div className="actions pagination"><span>{offset + 1}–{Math.min(data.total, offset + pageSize)} of {data.total}</span><button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - pageSize))}>Previous</button><button disabled={offset + pageSize >= data.total} onClick={() => setOffset(offset + pageSize)}>Next</button></div>}
    </section>
  </>
}

function DetailView({ id }: { id: string }) {
  const [data, setData] = useState<Detail | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let current = true
    void request<Detail>('/api/history/' + encodeURIComponent(id)).then(next => { if (current) setData(next) }).catch(failure => { if (current) setError(message(failure)) })
    return () => { current = false }
  }, [id])
  return <>
    <Heading eyebrow="Recognition History" title="Saved recognition">{data ? `${kinds[data.kind]} · ${new Date(data.timestamp).toLocaleString()}` : 'Open a prior prediction or transcription.'}</Heading>
    <a className="button back-link" href="#/history">Back to history</a>
    {error && <Notice error>{error}</Notice>}
    {!data && !error && <Busy>Opening report</Busy>}
    {data && ('prediction' in data.result ? <><div className="workbench"><section className="panel"><h2>Saved input</h2>{data.thumbnail && <figure className="image-well"><img src={data.thumbnail} alt="Saved input thumbnail" /></figure>}</section><PredictionCard result={{ ...data.result, history_id: null }} /></div><Diagnostics result={data.result} /></> :
      <section className="panel"><h2>Saved transcript</h2><p className="muted">{data.model} · {ms(data.latency_ms)}</p>{data.thumbnail && <figure className="image-well"><img src={data.thumbnail} alt="Saved document thumbnail" /></figure>}<pre className="wrap-text">{data.result.text || 'Empty transcript'}</pre><button onClick={() => jsonDownload('inksense-saved-transcript.json', data.result)}><Download size={16} /> Export record</button></section>)}
  </>
}

