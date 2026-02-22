const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL || '').trim()
const API_BASE_URL = rawBaseUrl ? rawBaseUrl.replace(/\/$/, '') : ''

export function buildApiUrl(path) {
  if (API_BASE_URL) {
    return `${API_BASE_URL}${path}`
  }
  // Default path uses Vite dev proxy (/api -> backend).
  return `/api${path}`
}

export async function getHealth() {
  const res = await fetch(buildApiUrl('/health'))
  if (!res.ok) {
    throw new Error(`Health check failed: ${res.status}`)
  }
  return res.json()
}

export async function getCases() {
  const res = await fetch(buildApiUrl('/cases'))
  if (!res.ok) {
    throw new Error(`Cases request failed: ${res.status}`)
  }
  return res.json()
}

export async function getCaseMeta(caseId) {
  const res = await fetch(buildApiUrl(`/cases/${encodeURIComponent(caseId)}/meta`))
  if (!res.ok) {
    throw new Error(`Case meta request failed: ${res.status}`)
  }
  return res.json()
}

export async function getCaseSlice({
  caseId,
  axis,
  index,
  windowCenter,
  windowWidth,
  doseThresholdGy
}) {
  const params = new URLSearchParams({
    axis: String(axis),
    index: String(index),
    window_center: String(windowCenter),
    window_width: String(windowWidth),
    dose_threshold_gy: String(doseThresholdGy)
  })
  const res = await fetch(buildApiUrl(`/cases/${encodeURIComponent(caseId)}/slice?${params.toString()}`))
  if (!res.ok) {
    throw new Error(`Case slice request failed: ${res.status}`)
  }
  return res.json()
}

export function getCaseVolumeUrl(caseId, volumeName) {
  return buildApiUrl(`/cases/${encodeURIComponent(caseId)}/volumes/${volumeName}`)
}

export async function predictFromFolder({ patientId, planVariant, files }) {
  const formData = new FormData()
  formData.append('patient_id', patientId)
  formData.append('plan_variant', planVariant)

  for (const file of files) {
    const name = (file.name || '').toLowerCase()
    if (!name.endsWith('.csv')) continue
    if (name === 'dose.csv') continue
    formData.append('files', file, file.name)
  }

  const res = await fetch(buildApiUrl('/predict-folder'), {
    method: 'POST',
    body: formData
  })

  let data = null
  try {
    data = await res.json()
  } catch {
    data = null
  }

  if (!res.ok) {
    const message = data?.detail || `Predict request failed: ${res.status}`
    throw new Error(message)
  }

  return data
}

export async function predictFromFolderPreview({ patientId, planVariant, files }) {
  const formData = new FormData()
  formData.append('patient_id', patientId)
  formData.append('plan_variant', planVariant)

  for (const file of files) {
    const name = (file.name || '').toLowerCase()
    if (!name.endsWith('.csv')) continue
    if (name === 'dose.csv') continue
    formData.append('files', file, file.name)
  }

  const res = await fetch(buildApiUrl('/predict-folder-preview'), {
    method: 'POST',
    body: formData
  })

  let data = null
  try {
    data = await res.json()
  } catch {
    data = null
  }

  if (!res.ok) {
    const message = data?.detail || `Preview request failed: ${res.status}`
    throw new Error(message)
  }

  return data
}

export async function downloadPredictedDoseCsv({ patientId, planVariant, files }) {
  const formData = new FormData()
  formData.append('patient_id', patientId)
  formData.append('plan_variant', planVariant)

  for (const file of files) {
    const name = (file.name || '').toLowerCase()
    if (!name.endsWith('.csv')) continue
    if (name === 'dose.csv') continue
    formData.append('files', file, file.name)
  }

  const res = await fetch(buildApiUrl('/predict-folder-download'), {
    method: 'POST',
    body: formData
  })

  if (!res.ok) {
    let message = `Download request failed: ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) message = data.detail
    } catch {
      // ignore
    }
    throw new Error(message)
  }

  const blob = await res.blob()
  const disposition = res.headers.get('content-disposition') || ''
  const filenameMatch = disposition.match(/filename=\"?([^\";]+)\"?/)
  const filename = filenameMatch?.[1] || `${patientId}_predicted_dose.csv`

  const rawCtNiftiUrl = res.headers.get('x-ct-nifti-url')
  const rawDoseNiftiUrl = res.headers.get('x-dose-nifti-url')

  return {
    blob,
    filename,
    stats: {
      mean: res.headers.get('x-predicted-dose-mean'),
      min: res.headers.get('x-predicted-dose-min'),
      max: res.headers.get('x-predicted-dose-max'),
      modelDevice: res.headers.get('x-model-device'),
      bundleId: res.headers.get('x-volume-bundle-id'),
      ctNiftiUrl: rawCtNiftiUrl ? buildApiUrl(rawCtNiftiUrl) : null,
      doseNiftiUrl: rawDoseNiftiUrl ? buildApiUrl(rawDoseNiftiUrl) : null,
      niftiError: res.headers.get('x-nifti-error')
    }
  }
}

export async function enhanceSlice({ slice, height, width, strength = 1.0 }) {
  const safeHeight = Number(height)
  const safeWidth = Number(width)
  const safeStrength = Number.isFinite(Number(strength)) ? Number(strength) : 1.0

  const res = await fetch(buildApiUrl('/enhance_slice'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      slice,
      height: safeHeight,
      width: safeWidth,
      strength: safeStrength
    })
  })

  let data = null
  try {
    data = await res.json()
  } catch {
    data = null
  }

  if (!res.ok) {
    throw new Error(data?.detail || `Enhance slice request failed: ${res.status}`)
  }

  return data
}
