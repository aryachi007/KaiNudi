export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
).replace(/\/+$/, '')

async function handleJson(res) {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const err = await res.json()
      detail = err.detail || detail
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail)
  }
  return res.json()
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`)
  return handleJson(res)
}

export async function fetchLabels() {
  const res = await fetch(`${API_BASE_URL}/api/v1/labels`)
  return handleJson(res)
}

export async function fetchMetrics() {
  const res = await fetch(`${API_BASE_URL}/api/v1/metrics`)
  return handleJson(res)
}

export async function fetchSampleSequences() {
  const res = await fetch(`${API_BASE_URL}/api/v1/sample-sequences`)
  return handleJson(res)
}

export async function fetchSampleSequenceDetail(filename) {
  const res = await fetch(`${API_BASE_URL}/api/v1/sample-sequences/${encodeURIComponent(filename)}`)
  return handleJson(res)
}

export async function recognizeAndChat({ conversation_id, keypoints, target_lang, mirror = false }) {
  const res = await fetch(`${API_BASE_URL}/api/v1/recognize-and-chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ conversation_id, keypoints, target_lang, mirror }),
  })
  return handleJson(res)
}

export async function calibrateSign({ keypoints, new_label, label, epochs = 15, mirror = false }) {
  const resolved = (new_label ?? label ?? '').trim()
  const res = await fetch(`${API_BASE_URL}/api/v1/calibrate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      keypoints,
      new_label: resolved,
      label: resolved,
      epochs,
      mirror,
    }),
  })
  return handleJson(res)
}

export async function resetModel() {
  const res = await fetch(`${API_BASE_URL}/api/v1/reset-model`, {
    method: 'POST',
  })
  return handleJson(res)
}

export async function chatText({ conversation_id, text, target_lang }) {
  const res = await fetch(`${API_BASE_URL}/api/v1/chat-text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ conversation_id, text, target_lang }),
  })
  return handleJson(res)
}
