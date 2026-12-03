import { useEffect, useState } from 'react'

export function useObjectUrl(file: File | null) {
  const [preview, setPreview] = useState<{ file: File; url: string }>()
  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    let active = true
    queueMicrotask(() => { if (active) setPreview({ file, url }) })
    return () => {
      active = false
      URL.revokeObjectURL(url)
    }
  }, [file])
  return preview && preview.file === file ? preview.url : ''
}

