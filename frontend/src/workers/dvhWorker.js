const OAR_ROI_NAMES = [
  'Brainstem',
  'SpinalCord',
  'RightParotid',
  'LeftParotid',
  'Esophagus',
  'Larynx',
  'Mandible'
]
const TARGET_ROI_NAMES = ['PTV56', 'PTV63', 'PTV70']
const ORDERED_ROIS = [...TARGET_ROI_NAMES, ...OAR_ROI_NAMES]
const DVH_BIN_COUNT = 121

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max)
}

function doseAtCoverageFromCumulative(cumulativeCounts, totalCount, coveragePercent, doseMaxGy) {
  if (!totalCount || !cumulativeCounts?.length || doseMaxGy <= 0) return 0
  const targetCount = (clamp(coveragePercent, 0, 100) / 100) * totalCount
  let lastValidBin = 0
  for (let bin = 0; bin < cumulativeCounts.length; bin += 1) {
    if (cumulativeCounts[bin] >= targetCount) {
      lastValidBin = bin
    } else {
      break
    }
  }
  return (lastValidBin / Math.max(cumulativeCounts.length - 1, 1)) * doseMaxGy
}

function coverageAtDoseFromCumulative(cumulativeCounts, totalCount, doseGy, doseMaxGy) {
  if (!totalCount || !cumulativeCounts?.length || doseMaxGy <= 0) return 0
  const normalized = clamp(doseGy / doseMaxGy, 0, 1)
  const bin = Math.min(
    cumulativeCounts.length - 1,
    Math.max(0, Math.floor(normalized * (cumulativeCounts.length - 1)))
  )
  return (cumulativeCounts[bin] / totalCount) * 100
}

function buildDvhCurves({
  doseVolume,
  doseMaxGy,
  roiVoxelIndices,
  voxelVolumeMm3
}) {
  const safeDoseMaxGy = Math.max(Number.isFinite(doseMaxGy) ? doseMaxGy : 0, 1)
  const safeVoxelVolumeMm3 = Math.max(Number(voxelVolumeMm3) || 0, 1e-6)
  const voxelsInTenthCc = Math.max(1, Math.round(100.0 / safeVoxelVolumeMm3))
  const curves = []

  for (let i = 0; i < ORDERED_ROIS.length; i += 1) {
    const roiName = ORDERED_ROIS[i]
    const voxelIndices = roiVoxelIndices?.[roiName]
    if (!voxelIndices || voxelIndices.length === 0) continue

    const bins = new Uint32Array(DVH_BIN_COUNT)
    let validVoxelCount = 0
    let doseSumGy = 0
    let maxDoseGy = 0

    for (let j = 0; j < voxelIndices.length; j += 1) {
      const voxelIndex = Number(voxelIndices[j])
      if (!Number.isFinite(voxelIndex) || voxelIndex < 0 || voxelIndex >= doseVolume.length) continue
      const doseGy = Number(doseVolume[voxelIndex])
      if (!Number.isFinite(doseGy)) continue

      const clampedDose = clamp(doseGy, 0, safeDoseMaxGy)
      const bin = Math.min(
        DVH_BIN_COUNT - 1,
        Math.max(0, Math.floor((clampedDose / safeDoseMaxGy) * (DVH_BIN_COUNT - 1)))
      )
      bins[bin] += 1
      validVoxelCount += 1
      doseSumGy += doseGy
      if (doseGy > maxDoseGy) {
        maxDoseGy = doseGy
      }
    }

    if (validVoxelCount === 0) continue

    const cumulative = new Uint32Array(DVH_BIN_COUNT)
    let runningCount = 0
    for (let bin = DVH_BIN_COUNT - 1; bin >= 0; bin -= 1) {
      runningCount += bins[bin]
      cumulative[bin] = runningCount
    }

    const points = new Array(DVH_BIN_COUNT)
    const volumePctByBin = new Float32Array(DVH_BIN_COUNT)
    for (let bin = 0; bin < DVH_BIN_COUNT; bin += 1) {
      const doseAtBinGy = (bin / Math.max(DVH_BIN_COUNT - 1, 1)) * safeDoseMaxGy
      const volumePct = (cumulative[bin] / validVoxelCount) * 100
      points[bin] = { doseGy: doseAtBinGy, volumePct }
      volumePctByBin[bin] = volumePct
    }

    const isTarget = TARGET_ROI_NAMES.includes(roiName)
    const volumeCc = (validVoxelCount * safeVoxelVolumeMm3) / 1000.0
    const coverageForTenthCc = (voxelsInTenthCc / validVoxelCount) * 100

    curves.push({
      roiName,
      isTarget,
      points,
      volumePctByBin: Array.from(volumePctByBin),
      voxelCount: validVoxelCount,
      volumeCc,
      meanGy: doseSumGy / validVoxelCount,
      d95Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 95, safeDoseMaxGy) : null,
      d99Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 99, safeDoseMaxGy) : null,
      d1Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 1, safeDoseMaxGy) : null,
      dMaxGy: maxDoseGy,
      d0_1ccGy: !isTarget
        ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, coverageForTenthCc, safeDoseMaxGy)
        : null,
      v30Gy: coverageAtDoseFromCumulative(cumulative, validVoxelCount, 30, safeDoseMaxGy)
    })
  }

  return {
    curves,
    doseMaxGy: safeDoseMaxGy
  }
}

self.onmessage = (event) => {
  const { jobId, payload } = event.data || {}
  try {
    const result = buildDvhCurves(payload || {})
    self.postMessage({ jobId, result })
  } catch (error) {
    self.postMessage({
      jobId,
      error: error?.message || 'DVH worker failed.'
    })
  }
}
