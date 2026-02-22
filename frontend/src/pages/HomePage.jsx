import { useMemo, useRef, useState } from 'react'
import VolumeViewer, { CT_WINDOW_PRESETS, DEFAULT_CT_WINDOW_PRESET } from '../components/VolumeViewer'
import { downloadPredictedDoseCsv } from '../services/api'
import {
  DEFAULT_VOLUME_SHAPE,
  loadDenseVolumeFromText,
  loadDenseVolumeFromBlob,
  loadDenseVolumeFromFile,
  parseSparseCsvText
} from '../utils/sparseVolume'

const REQUIRED_FILES = ['ct.csv', 'possible_dose_mask.csv']
const DEFAULT_VOXEL_COUNT = DEFAULT_VOLUME_SHAPE[0] * DEFAULT_VOLUME_SHAPE[1] * DEFAULT_VOLUME_SHAPE[2]

function toBaseNameLower(name) {
  const parts = String(name || '').split(/[\\/]/)
  return (parts[parts.length - 1] || '').toLowerCase()
}

function toUploadCsvFiles(fileListLike) {
  const files = Array.from(fileListLike || [])
  return files.filter((file) => {
    const base = toBaseNameLower(file.webkitRelativePath || file.name)
    return base.endsWith('.csv') && base !== 'dose.csv'
  })
}

function inferPatientIdFromFiles(files) {
  for (const file of files || []) {
    const rel = String(file?.webkitRelativePath || '')
    if (!rel) continue
    const parts = rel.split(/[\\/]/).filter(Boolean)
    if (parts.length > 1 && parts[0]) {
      return parts[0]
    }
  }
  return ''
}

function buildPredictSignature({ patientId, planVariant, files }) {
  const safePatientId = String(patientId || '').trim()
  const fileTokens = (files || [])
    .map((file) => {
      const base = toBaseNameLower(file.webkitRelativePath || file.name)
      return `${base}:${file.size}:${file.lastModified}`
    })
    .sort((a, b) => a.localeCompare(b))
  return `${safePatientId}|${planVariant}|${fileTokens.join('|')}`
}

function validateDoseIndicesAgainstCt({ ctCsvText, doseCsvText, shape = DEFAULT_VOLUME_SHAPE }) {
  const ctSparse = parseSparseCsvText(ctCsvText, { fillValue: 0 })
  const doseSparse = parseSparseCsvText(doseCsvText, { fillValue: 0 })

  const [sx, sy, sz] = shape
  const totalVoxels = sx * sy * sz
  const doseIndices = doseSparse.indices || []
  const ctIndices = ctSparse.indices || []

  let invalidDoseCount = 0
  let firstInvalidDose = null
  for (let i = 0; i < doseIndices.length; i += 1) {
    const idx = Number(doseIndices[i])
    if (!Number.isFinite(idx) || idx < 0 || idx >= totalVoxels) {
      invalidDoseCount += 1
      if (firstInvalidDose === null) firstInvalidDose = idx
    }
  }
  if (invalidDoseCount > 0) {
    throw new Error(
      `Dose CSV index mismatch: ${invalidDoseCount} indices are outside CT shape ` +
      `${sx}x${sy}x${sz}. Example invalid index: ${String(firstInvalidDose)}.`
    )
  }

  if (doseIndices.length === 0 || ctIndices.length === 0) return

  const ctSet = new Set(ctIndices)
  let overlap = 0
  for (let i = 0; i < doseIndices.length; i += 1) {
    if (ctSet.has(doseIndices[i])) overlap += 1
  }
  const overlapRatio = overlap / doseIndices.length
  const minOverlapRatio = 0.6
  if (overlapRatio < minOverlapRatio) {
    throw new Error(
      `Dose CSV index mismatch: only ${(overlapRatio * 100).toFixed(1)}% of dose indices overlap ` +
      `with CT indices (expected at least ${(minOverlapRatio * 100).toFixed(0)}%). ` +
      'Use dose and CT CSV from the same case.'
    )
  }
}

function triggerDownload(blob, filename) {
  const href = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(href)
}

function HomePage() {
  const [patientId, setPatientId] = useState('pt_upload')
  const [ctWindowPreset, setCtWindowPreset] = useState(DEFAULT_CT_WINDOW_PRESET)
  const planVariant = 'balanced'
  const [files, setFiles] = useState([])
  const [busyAction, setBusyAction] = useState('')
  const [viewerBusy, setViewerBusy] = useState(false)
  const [error, setError] = useState('')
  const [ctVolume, setCtVolume] = useState(null)
  const [ctStats, setCtStats] = useState(null)
  const [doseVolume, setDoseVolume] = useState(null)
  const [doseStats, setDoseStats] = useState(null)
  const [doseCsvFile, setDoseCsvFile] = useState(null)
  const [uploadedDosePlanFile, setUploadedDosePlanFile] = useState(null)
  const [doseSourceLabel, setDoseSourceLabel] = useState('')
  const [doseSourceType, setDoseSourceType] = useState('none')
  const [predictionBundle, setPredictionBundle] = useState(null)
  const [predictedDoseArtifact, setPredictedDoseArtifact] = useState(null)
  const uploadRequestRef = useRef(0)
  const folderInputRef = useRef(null)
  const customDoseInputRef = useRef(null)

  const missingRequired = useMemo(() => {
    const names = files.map((f) => toBaseNameLower(f.webkitRelativePath || f.name))
    return REQUIRED_FILES.filter((r) => !names.includes(r))
  }, [files])

  const canSubmit = files.length > 0 && missingRequired.length === 0 && patientId.trim().length > 0
  const isModelRunning = busyAction === 'autoPredict' || busyAction === 'download'

  const activePredictSignature = useMemo(
    () => buildPredictSignature({ patientId: patientId.trim(), planVariant, files }),
    [files, patientId, planVariant]
  )
  const patientFolderLabel = files.length > 0
    ? `${files.length} ${files.length === 1 ? 'file' : 'files'} selected`
    : 'No folder selected'
  const customDoseLabel = uploadedDosePlanFile ? uploadedDosePlanFile.name : 'No file chosen'

  const applyPredictedDoseResponse = async (response) => {
    const parsedDose = await loadDenseVolumeFromBlob(response.blob, {
      shape: DEFAULT_VOLUME_SHAPE,
      fillValue: 0
    })
    setDoseVolume(parsedDose.volume)
    setDoseStats(parsedDose.stats)
    setDoseCsvFile(new File([response.blob], response.filename, { type: 'text/csv' }))

    const { bundleId, ctNiftiUrl, doseNiftiUrl, niftiError } = response.stats || {}
    if (bundleId && ctNiftiUrl && doseNiftiUrl && !niftiError) {
      setPredictionBundle({ bundle_id: bundleId, has_dose: true, ctNiftiUrl, doseNiftiUrl, shape: DEFAULT_VOLUME_SHAPE })
    } else {
      setPredictionBundle(null)
    }
    setDoseSourceLabel('Using predicted dose plan')
    setDoseSourceType('predicted')
  }

  const handlePickDosePlan = (event) => {
    const chosen = Array.from(event.target.files || [])
    const csvFile = chosen.find((file) => toBaseNameLower(file.name).endsWith('.csv')) || null
    setUploadedDosePlanFile(csvFile)
    if (csvFile) {
      setError('')
    }
  }

  const handlePickFiles = async (event) => {
    const chosen = toUploadCsvFiles(event.target.files)
    const uploadToken = uploadRequestRef.current + 1
    uploadRequestRef.current = uploadToken

    const inferredPatientId = inferPatientIdFromFiles(chosen)
    const effectivePatientId = inferredPatientId || patientId.trim()
    if (inferredPatientId) {
      setPatientId(inferredPatientId)
    }

    setFiles(chosen)
    setDoseVolume(null)
    setDoseStats(null)
    setDoseCsvFile(null)
    setUploadedDosePlanFile(null)
    setDoseSourceLabel('')
    setDoseSourceType('none')
    setPredictionBundle(null)
    setPredictedDoseArtifact(null)
    setError('')
    if (customDoseInputRef.current) {
      customDoseInputRef.current.value = ''
    }

    const ctFile = chosen.find((f) => toBaseNameLower(f.webkitRelativePath || f.name) === 'ct.csv')
    if (!ctFile) {
      setCtVolume(null)
      setCtStats(null)
      return
    }

    setViewerBusy(true)
    try {
      const parsed = await loadDenseVolumeFromFile(ctFile, { shape: DEFAULT_VOLUME_SHAPE, fillValue: 0 })
      if (uploadRequestRef.current !== uploadToken) return
      if (parsed?.sparseCount === 0 && parsed?.stats?.voxelCount === DEFAULT_VOXEL_COUNT) {
        setError('ct.csv parsed but appears empty (0 sparse voxels).')
      }
      setCtVolume(parsed.volume)
      setCtStats(parsed.stats)
    } catch (err) {
      if (uploadRequestRef.current !== uploadToken) return
      setCtVolume(null); setCtStats(null)
      setError(`Could not parse ct.csv: ${err?.message || 'unknown error'}`)
    } finally {
      if (uploadRequestRef.current === uploadToken) setViewerBusy(false)
    }

    const chosenNames = chosen.map((f) => toBaseNameLower(f.webkitRelativePath || f.name))
    if (REQUIRED_FILES.some((r) => !chosenNames.includes(r)) || !effectivePatientId) {
      return
    }

    setBusyAction('autoPredict')
    try {
      const response = await downloadPredictedDoseCsv({ patientId: effectivePatientId, planVariant, files: chosen })
      if (uploadRequestRef.current !== uploadToken) return
      await applyPredictedDoseResponse(response)
      setPredictedDoseArtifact({
        signature: buildPredictSignature({ patientId: effectivePatientId, planVariant, files: chosen }),
        response
      })
    } catch (err) {
      if (uploadRequestRef.current !== uploadToken) return
      setError(err?.message || 'Automatic prediction failed')
    } finally {
      if (uploadRequestRef.current === uploadToken) setBusyAction('')
    }
  }

  const applyUploadedDosePlan = async () => {
    if (!uploadedDosePlanFile) {
      setError('Select a custom dose CSV first.')
      return
    }
    if (!canSubmit) {
      setError(missingRequired.length > 0
        ? `Missing: ${missingRequired.join(', ')}`
        : 'Upload a patient folder first.')
      return
    }

    setBusyAction('applyDosePlan')
    setError('')
    try {
      const ctFile = files.find((f) => toBaseNameLower(f.webkitRelativePath || f.name) === 'ct.csv')
      if (!ctFile) {
        throw new Error('Missing ct.csv in uploaded patient folder.')
      }

      const [ctCsvText, doseCsvText] = await Promise.all([ctFile.text(), uploadedDosePlanFile.text()])
      validateDoseIndicesAgainstCt({
        ctCsvText,
        doseCsvText,
        shape: DEFAULT_VOLUME_SHAPE
      })

      const parsedDose = loadDenseVolumeFromText(doseCsvText, {
        shape: DEFAULT_VOLUME_SHAPE,
        fillValue: 0
      })
      setDoseVolume(parsedDose.volume)
      setDoseStats(parsedDose.stats)
      setDoseCsvFile(uploadedDosePlanFile)
      setPredictionBundle(null)
      setDoseSourceLabel(`Using uploaded dose plan: ${uploadedDosePlanFile.name}`)
      setDoseSourceType('custom')
    } catch (err) {
      setError(err?.message || 'Could not parse uploaded dose plan CSV.')
    } finally {
      setBusyAction('')
    }
  }

  const runDownload = async () => {
    if (!canSubmit) {
      setError(missingRequired.length > 0
        ? `Missing: ${missingRequired.join(', ')}`
        : 'Select a patient folder first.')
      return
    }
    setBusyAction('download')
    setError('')
    try {
      const response = predictedDoseArtifact?.signature === activePredictSignature
        ? predictedDoseArtifact.response
        : await downloadPredictedDoseCsv({ patientId: patientId.trim(), planVariant, files })

      await applyPredictedDoseResponse(response)

      if (predictedDoseArtifact?.signature !== activePredictSignature) {
        setPredictedDoseArtifact({ signature: activePredictSignature, response })
      }
      triggerDownload(response.blob, response.filename)
    } catch (err) {
      setError(err?.message || 'Download failed')
    } finally {
      setBusyAction('')
    }
  }

  return (
    <div className="app-shell">
      <div className="top-bar">
        <div className="top-bar-left">
          <h1 className="app-title">DoseNet++</h1>
        </div>

        <div className="top-bar-controls">
          <div className="top-bar-fields">
            <div className="ctrl-label">
              <span>Patient Folder</span>
              <div className="file-picker-row">
                <input
                  ref={folderInputRef}
                  className="file-input-hidden"
                  type="file"
                  multiple
                  webkitdirectory=""
                  directory=""
                  onChange={handlePickFiles}
                />
                <button
                  type="button"
                  className="file-picker-btn"
                  onClick={() => folderInputRef.current?.click()}
                >
                  Choose Files
                </button>
                <span className={`file-picker-value ${files.length > 0 ? 'selected' : ''}`}>
                  {patientFolderLabel}
                </span>
              </div>
            </div>
            <div className="ctrl-label">
              <span>Custom Dose Plan (CSV)</span>
              <div className="file-picker-row">
                <input
                  ref={customDoseInputRef}
                  className="file-input-hidden"
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handlePickDosePlan}
                />
                <button
                  type="button"
                  className="file-picker-btn"
                  onClick={() => customDoseInputRef.current?.click()}
                >
                  Choose File
                </button>
                <span className={`file-picker-value ${uploadedDosePlanFile ? 'selected' : ''}`}>
                  {customDoseLabel}
                </span>
              </div>
            </div>
          </div>

          <div className="top-bar-meta">
            {doseSourceLabel && <div className="top-bar-plan-status">{doseSourceLabel}</div>}
            <label className="top-bar-window-label">
              CT Window
              <select
                value={ctWindowPreset}
                onChange={(event) => setCtWindowPreset(event.target.value)}
              >
                {Object.entries(CT_WINDOW_PRESETS).map(([key, preset]) => (
                  <option key={key} value={key}>
                    {preset.label} (WL {preset.level}, WW {preset.width})
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="top-bar-actions">
            <button
              type="button"
              className="btn-secondary"
              onClick={applyUploadedDosePlan}
              disabled={busyAction !== '' || !canSubmit || !uploadedDosePlanFile}
            >
              {busyAction === 'applyDosePlan' ? 'Applying…' : 'Use Uploaded Dose Plan'}
            </button>
            <button
              type="button"
              className="btn-primary"
              onClick={runDownload}
              disabled={busyAction !== '' || !canSubmit}
            >
              {busyAction === 'download' ? 'Preparing…' : 'Download predicted_dose.csv'}
            </button>
          </div>
        </div>
      </div>

      {(viewerBusy || isModelRunning || busyAction === 'applyDosePlan' || error || (missingRequired.length > 0 && files.length > 0)) && (
        <div className="status-bar">
          {busyAction === 'autoPredict' && (
            <span className="model-running-indicator" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              Running model…
            </span>
          )}
          {busyAction === 'applyDosePlan' && <span className="muted">Applying uploaded dose plan…</span>}
          {missingRequired.length > 0 && files.length > 0 && (
            <span className="error">Missing: {missingRequired.join(', ')}</span>
          )}
          {error && <span className="error">{error}</span>}
        </div>
      )}

      <VolumeViewer
        ctVolume={ctVolume}
        ctStats={ctStats}
        doseVolume={doseVolume}
        doseStats={doseStats}
        shape={DEFAULT_VOLUME_SHAPE}
        patientId={patientId}
        files={files}
        doseCsvFile={doseCsvFile}
        predictionBundle={predictionBundle}
        ctWindowPreset={ctWindowPreset}
        doseSourceType={doseSourceType}
        doseSourceLabel={doseSourceLabel}
      />
    </div>
  )
}

export default HomePage
