import { useState } from 'react'
import { BookmarkPlus } from 'lucide-react'
import { message, upload } from './api'
import { Busy, Notice } from './ui'

export default function SampleForm({ label, setLabel, getFile, disabled }: {
  label: string; setLabel: (value: string) => void; getFile: () => Promise<File>; disabled?: boolean
}) {
  const [split, setSplit] = useState('development')
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState('')
  const [error, setError] = useState('')
  async function save() {
    setError('')
    setSaved('')
    setBusy(true)
    try {
      await upload('/api/samples', await getFile(), { label, split })
      setSaved(`Saved “${label}” to the ${split === 'heldout' ? 'held-out' : 'development'} set.`)
    } catch (failure) { setError(message(failure)) }
    finally { setBusy(false) }
  }
  return <details className="sample-form" open={label ? true : undefined}>
    <summary><BookmarkPlus size={17} /> Correct or save a labeled sample</summary>
    <div className="actions">
      <label className="field">Correct character<input value={label} size={3} maxLength={1} autoCapitalize="none" spellCheck={false} onChange={event => { setLabel(event.target.value); setSaved('') }} /></label>
      <label className="field">Sample set<select value={split} onChange={event => { setSplit(event.target.value); setSaved('') }}><option value="development">Development</option><option value="heldout">Held-out evaluation</option></select></label>
      <button disabled={busy || disabled || !/^[A-Za-z0-9]$/.test(label)} onClick={() => void save()}>{busy ? <Busy>Saving sample</Busy> : 'Save labeled sample'}</button>
    </div>
    <p className="muted">Use the character you intended to write. Save held-out samples before looking at a prediction and keep them out of tuning.</p>
    {error && <Notice error>{error}</Notice>}
    {saved && <Notice>{saved}</Notice>}
  </details>
}

