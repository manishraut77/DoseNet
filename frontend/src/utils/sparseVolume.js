export const DEFAULT_VOLUME_SHAPE = [128, 128, 128]

function isHeaderRow(line) {
  return /[A-Za-z]/.test(line)
}

export function parseSparseCsvText(csvText, { fillValue = 1 } = {}) {
  const lines = String(csvText || '')
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0)

  if (lines.length === 0) {
    return { indices: [], values: [] }
  }

  const startIndex = isHeaderRow(lines[0]) ? 1 : 0
  const indices = []
  const values = []

  for (let i = startIndex; i < lines.length; i += 1) {
    const parts = lines[i].split(',')
    if (parts.length === 0) continue

    const flatIndex = Number.parseInt(parts[0], 10)
    if (!Number.isFinite(flatIndex)) continue

    let value = fillValue
    if (parts.length > 1) {
      const token = parts[1].trim()
      if (token !== '' && token.toLowerCase() !== 'nan') {
        const parsed = Number.parseFloat(token)
        if (Number.isFinite(parsed)) {
          value = parsed
        }
      }
    }

    indices.push(flatIndex)
    values.push(value)
  }

  return { indices, values }
}

export function sparseToDenseVolume({
  shape = DEFAULT_VOLUME_SHAPE,
  indices,
  values
}) {
  const [sx, sy, sz] = shape
  const totalVoxels = sx * sy * sz
  const dense = new Float32Array(totalVoxels)

  for (let i = 0; i < indices.length; i += 1) {
    const flatIndex = indices[i]
    if (flatIndex < 0 || flatIndex >= totalVoxels) continue
    dense[flatIndex] = values[i]
  }

  return dense
}

export function computeVolumeStats(volume) {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY
  let minNonZero = Number.POSITIVE_INFINITY
  let sum = 0
  let nonZero = 0

  for (let i = 0; i < volume.length; i += 1) {
    const value = volume[i]
    if (value < min) min = value
    if (value > max) max = value
    sum += value
    if (value !== 0) {
      nonZero += 1
      if (value < minNonZero) minNonZero = value
    }
  }

  if (!Number.isFinite(min)) min = 0
  if (!Number.isFinite(max)) max = 0
  if (!Number.isFinite(minNonZero)) minNonZero = min

  return {
    min,
    minNonZero,
    max,
    mean: volume.length > 0 ? sum / volume.length : 0,
    nonZero,
    voxelCount: volume.length
  }
}

export function loadDenseVolumeFromText(
  csvText,
  { shape = DEFAULT_VOLUME_SHAPE, fillValue = 1 } = {}
) {
  const sparse = parseSparseCsvText(csvText, { fillValue })
  const volume = sparseToDenseVolume({
    shape,
    indices: sparse.indices,
    values: sparse.values
  })
  return {
    volume,
    stats: computeVolumeStats(volume),
    sparseCount: sparse.indices.length
  }
}

export async function loadDenseVolumeFromFile(
  file,
  { shape = DEFAULT_VOLUME_SHAPE, fillValue = 1 } = {}
) {
  const text = await file.text()
  return loadDenseVolumeFromText(text, { shape, fillValue })
}

export async function loadDenseVolumeFromBlob(
  blob,
  { shape = DEFAULT_VOLUME_SHAPE, fillValue = 1 } = {}
) {
  const text = await blob.text()
  return loadDenseVolumeFromText(text, { shape, fillValue })
}
