import { useEffect, useMemo, useRef, useState } from 'react'
import { enhanceSlice } from '../services/api'
import { parseSparseCsvText } from '../utils/sparseVolume'

export const CT_WINDOW_PRESETS = {
  softTissue: { label: 'Soft tissue', level: 40, width: 400 },
  bone: { label: 'Bone', level: 400, width: 2000 },
  lung: { label: 'Lung', level: -600, width: 1500 }
}
export const DEFAULT_CT_WINDOW_PRESET = 'softTissue'

const FIXED_DOSE_OPACITY = 0.75
const FIXED_DOSE_THRESHOLD = 0
const CANVAS_FLIP_VERTICAL_BY_AXIS = { x: true, y: true, z: true }
const CANVAS_FLIP_HORIZONTAL_BY_AXIS = { x: true, y: true, z: false }
const CANVAS_ROTATE_LEFT_BY_AXIS = { x: true, y: true, z: false }
const DOSE_COLOR_STOPS = [
  { t: 0.00, rgb: [45, 133, 196] },  // blue
  { t: 0.17, rgb: [33, 178, 213] },  // cyan-blue
  { t: 0.34, rgb: [92, 211, 90] },   // green
  { t: 0.51, rgb: [178, 220, 53] },  // yellow-green
  { t: 0.68, rgb: [233, 208, 58] },  // yellow
  { t: 0.84, rgb: [242, 141, 35] },  // orange
  { t: 1.00, rgb: [222, 40, 38] }    // red
]
const CONTOUR_COLOR_PALETTE = [
  [150, 78, 255],  // outermost: purple
  [108, 72, 235],  // deep violet
  [67, 110, 255],  // blue
  [38, 181, 226],  // cyan
  [255, 74, 198],  // distinct magenta (replaces green)
  [255, 110, 180], // hot pink
  [246, 165, 56],  // orange
  [223, 69, 50],   // red
  [132, 23, 24]    // inner/high: dark red
]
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
const ALL_ROI_NAMES = [...OAR_ROI_NAMES, ...TARGET_ROI_NAMES]
const PTV_PRESCRIPTION_LINES_GY = [56, 63, 70]
const PTV_RX_BY_ROI = { PTV56: 56, PTV63: 63, PTV70: 70 }
const TARGET_COVERAGE_ACCEPT_FRACTION = 0.95
const CRITICAL_OAR_NAMES = ['Brainstem', 'SpinalCord']
const CRITICAL_OAR_REVIEW_MARGIN_GY = 4.0
const PAROTID_HARM_THRESHOLD_GY = 40.0
const DVH_CONSTRAINT_LINES = [
  { doseGy: 26, label: 'Parotid Mean 26 Gy' },
  { doseGy: 50, label: 'Cord Dmax 50 Gy' },
  { doseGy: 54, label: 'Brainstem Dmax 54 Gy' }
]
const OAR_CONSTRAINTS_BY_ROI = {
  SpinalCord: { metric: 'dMaxGy', limitGy: 50, label: 'Dmax <= 50 Gy' },
  Brainstem: { metric: 'dMaxGy', limitGy: 54, label: 'Dmax <= 54 Gy' },
  RightParotid: { metric: 'meanGy', limitGy: 26, label: 'Mean <= 26 Gy' },
  LeftParotid: { metric: 'meanGy', limitGy: 26, label: 'Mean <= 26 Gy' }
}
const DVH_ROI_COLORS = {
  // High-contrast categorical colors for better visual separation.
  PTV70: '#d62728',      // red
  PTV63: '#ff7f0e',      // orange
  PTV56: '#bcbd22',      // yellow-green
  Brainstem: '#1f77b4',  // blue
  SpinalCord: '#2ca02c', // green
  RightParotid: '#9467bd', // purple
  LeftParotid: '#17becf',  // cyan
  Esophagus: '#e377c2',    // pink
  Larynx: '#8c564b',       // brown
  Mandible: '#7f7f7f'      // gray
}
const DVH_DEFAULT_COLOR = '#d3deef'
const DVH_BIN_COUNT = 121

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max)
}

function toBaseNameLower(name) {
  const parts = String(name || '').split(/[\\/]/)
  return (parts[parts.length - 1] || '').toLowerCase()
}

function parseVoxelSpacingMmFromText(spacingText) {
  const tokens = String(spacingText || '')
    .split(/[\s,]+/)
    .map((token) => Number(token))
    .filter((value) => Number.isFinite(value) && value !== 0)
  if (tokens.length < 3) return [1, 1, 1]
  return [Math.abs(tokens[0]), Math.abs(tokens[1]), Math.abs(tokens[2])]
}

function flatIndex(x, y, z, shape) {
  return (x * shape[1] + y) * shape[2] + z
}

function buildSvgPath(points, mapX, mapY) {
  if (!points?.length) return ''
  let path = `M ${mapX(points[0].doseGy).toFixed(2)} ${mapY(points[0].volumePct).toFixed(2)}`
  for (let i = 1; i < points.length; i += 1) {
    path += ` L ${mapX(points[i].doseGy).toFixed(2)} ${mapY(points[i].volumePct).toFixed(2)}`
  }
  return path
}

function volumeAtDoseFromCurveBins(volumePctByBin, doseGy, doseMaxGy) {
  if (!volumePctByBin?.length || doseMaxGy <= 0) return 0
  const normalized = clamp(doseGy / doseMaxGy, 0, 1)
  const bin = Math.min(
    volumePctByBin.length - 1,
    Math.max(0, Math.floor(normalized * (volumePctByBin.length - 1)))
  )
  return volumePctByBin[bin]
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

function ctToGray(ctValue, center, width) {
  const safeWidth = Math.max(width, 1)
  const low = center - safeWidth / 2
  const high = center + safeWidth / 2
  const clipped = clamp(ctValue, low, high)
  const normalized = (clipped - low) / safeWidth
  return Math.round(clamp(normalized, 0, 1) * 255)
}

function doseToColor(normalizedDose) {
  const t = clamp(normalizedDose, 0, 1)
  if (t <= DOSE_COLOR_STOPS[0].t) {
    return DOSE_COLOR_STOPS[0].rgb
  }

  for (let i = 0; i < DOSE_COLOR_STOPS.length - 1; i += 1) {
    const a = DOSE_COLOR_STOPS[i]
    const b = DOSE_COLOR_STOPS[i + 1]
    if (t > b.t) continue
    const localT = clamp((t - a.t) / Math.max(b.t - a.t, 1e-6), 0, 1)
    return [
      Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * localT),
      Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * localT),
      Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * localT)
    ]
  }

  return DOSE_COLOR_STOPS[DOSE_COLOR_STOPS.length - 1].rgb
}

function buildDoseContourLevels(maxGy) {
  if (!Number.isFinite(maxGy) || maxGy <= 0) return []
  const targetCount = 6
  const rawStep = maxGy / (targetCount + 1)
  let step = 1
  if (rawStep >= 10) step = 10
  else if (rawStep >= 5) step = 5
  else if (rawStep >= 2) step = 2

  const levels = []
  for (let value = step; value < maxGy; value += step) {
    levels.push(value)
  }

  // Keep contour count intentionally sparse for readability.
  if (levels.length > targetCount) {
    const stride = Math.ceil(levels.length / targetCount)
    return levels.filter((_, i) => i % stride === 0).slice(0, targetCount)
  }
  return levels
}

function isLevelCrossing(a, b, level) {
  return (a < level && b >= level) || (a >= level && b < level)
}

function edgeLerp(a, b, level) {
  if (a === b) return 0.5
  return clamp((level - a) / (b - a), 0, 1)
}

function contourColorForLevel(levelIndex, totalLevels) {
  if (!Number.isFinite(levelIndex) || totalLevels <= 1) return CONTOUR_COLOR_PALETTE[0]
  const t = clamp(levelIndex / Math.max(totalLevels - 1, 1), 0, 1)
  const idx = Math.floor(t * (CONTOUR_COLOR_PALETTE.length - 1))
  return CONTOUR_COLOR_PALETTE[idx]
}

function contourPointKey(point) {
  const KEY_SCALE = 8
  return `${Math.round(point[0] * KEY_SCALE)}:${Math.round(point[1] * KEY_SCALE)}`
}

function buildContourPolylines(segments) {
  if (!segments?.length) return []

  const linked = segments.map(([a, b]) => {
    const aPoint = [a[0], a[1]]
    const bPoint = [b[0], b[1]]
    return {
      a: aPoint,
      b: bPoint,
      aKey: contourPointKey(aPoint),
      bKey: contourPointKey(bPoint),
      used: false
    }
  })

  const endpointMap = new Map()
  const addEndpoint = (key, entry) => {
    const arr = endpointMap.get(key)
    if (arr) {
      arr.push(entry)
    } else {
      endpointMap.set(key, [entry])
    }
  }

  linked.forEach((segment, idx) => {
    addEndpoint(segment.aKey, { idx, isA: true })
    addEndpoint(segment.bKey, { idx, isA: false })
  })

  const extendFromKey = (points, key, pushToEnd) => {
    let currentKey = key
    while (true) {
      const candidates = endpointMap.get(currentKey) || []
      let found = null
      for (let i = 0; i < candidates.length; i += 1) {
        const candidate = candidates[i]
        if (linked[candidate.idx].used) continue
        found = candidate
        break
      }
      if (!found) break

      const segment = linked[found.idx]
      segment.used = true
      const nextPoint = found.isA ? segment.b : segment.a
      const nextKey = found.isA ? segment.bKey : segment.aKey

      if (pushToEnd) points.push(nextPoint)
      else points.unshift(nextPoint)

      currentKey = nextKey
    }
  }

  const polylines = []
  for (let i = 0; i < linked.length; i += 1) {
    const segment = linked[i]
    if (segment.used) continue
    segment.used = true

    const degreeA = (endpointMap.get(segment.aKey) || []).length
    const degreeB = (endpointMap.get(segment.bKey) || []).length
    const startFromA = degreeA <= degreeB
    const startPoint = startFromA ? segment.a : segment.b
    const endPoint = startFromA ? segment.b : segment.a
    const startKey = startFromA ? segment.aKey : segment.bKey
    const endKey = startFromA ? segment.bKey : segment.aKey

    const points = [startPoint, endPoint]
    extendFromKey(points, endKey, true)
    extendFromKey(points, startKey, false)
    polylines.push(points)
  }

  return polylines
}

function smoothContourPolyline(points, passes = 1) {
  if (!points || points.length < 3) return points || []

  let result = points.map(([x, y]) => [x, y])
  for (let pass = 0; pass < passes; pass += 1) {
    if (result.length < 3) break
    const next = [result[0]]
    for (let i = 0; i < result.length - 1; i += 1) {
      const p0 = result[i]
      const p1 = result[i + 1]
      next.push(
        [0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]],
        [0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]
      )
    }
    next.push(result[result.length - 1])
    result = next
  }
  return result
}

function strokeCurvedPolyline(context, points) {
  if (!context || !points?.length) return

  context.beginPath()
  context.moveTo(points[0][0], points[0][1])

  if (points.length === 1) {
    context.lineTo(points[0][0] + 0.01, points[0][1] + 0.01)
  } else if (points.length === 2) {
    context.lineTo(points[1][0], points[1][1])
  } else {
    for (let i = 1; i < points.length - 1; i += 1) {
      const cx = points[i][0]
      const cy = points[i][1]
      const nx = (points[i][0] + points[i + 1][0]) / 2
      const ny = (points[i][1] + points[i + 1][1]) / 2
      context.quadraticCurveTo(cx, cy, nx, ny)
    }
    const last = points[points.length - 1]
    context.lineTo(last[0], last[1])
  }

  context.stroke()
}

function drawSmoothDoseContours({
  context,
  sampledDose,
  width,
  height,
  contourLevelsGy,
  doseThreshold
}) {
  if (!context || !sampledDose || !contourLevelsGy?.length) return

  context.save()
  context.lineJoin = 'round'
  context.lineCap = 'round'
  context.miterLimit = 2
  context.globalAlpha = 1

  for (let levelIndex = contourLevelsGy.length - 1; levelIndex >= 0; levelIndex -= 1) {
    const level = contourLevelsGy[levelIndex]
    if (!Number.isFinite(level) || level <= doseThreshold) continue

    const segments = []

    for (let py = 0; py < height - 1; py += 1) {
      for (let px = 0; px < width - 1; px += 1) {
        const idx = py * width + px
        const v00 = sampledDose[idx]
        const v10 = sampledDose[idx + 1]
        const v01 = sampledDose[idx + width]
        const v11 = sampledDose[idx + width + 1]

        const points = []

        if (isLevelCrossing(v00, v10, level)) {
          points.push([px + edgeLerp(v00, v10, level), py]) // top
        }
        if (isLevelCrossing(v10, v11, level)) {
          points.push([px + 1, py + edgeLerp(v10, v11, level)]) // right
        }
        if (isLevelCrossing(v01, v11, level)) {
          points.push([px + edgeLerp(v01, v11, level), py + 1]) // bottom
        }
        if (isLevelCrossing(v00, v01, level)) {
          points.push([px, py + edgeLerp(v00, v01, level)]) // left
        }

        if (points.length === 2) {
          segments.push([points[0], points[1]])
        } else if (points.length === 4) {
          // Ambiguous marching-squares case: resolve using cell center.
          const center = (v00 + v10 + v01 + v11) / 4
          if (center >= level) {
            segments.push([points[0], points[1]], [points[2], points[3]])
          } else {
            segments.push([points[0], points[3]], [points[1], points[2]])
          }
        }
      }
    }

    if (!segments.length) continue

    const polylines = buildContourPolylines(segments)
    if (!polylines.length) continue

    const smoothPolylines = polylines.map((polyline) => smoothContourPolyline(polyline, 1))
    const [r, g, b] = contourColorForLevel(levelIndex, contourLevelsGy.length)
    const isGreenContour = g > r + 45 && g > b + 45
    const isRedContour = r > g + 45 && r > b + 45 && g < 110

    let underAlpha = 0.62
    let underWidth = 1.45
    let contourAlpha = 0.96
    let contourWidth = 0.92

    if (isGreenContour) {
      underAlpha = 0.74
      underWidth = 1.62
      contourAlpha = 1
      contourWidth = 1.12
    } else if (isRedContour) {
      underAlpha = 0.20
      underWidth = 0.85
      contourAlpha = 0.40
      contourWidth = 0.60
    }

    // Thin contrast pass for readability against both dark and bright CT backgrounds.
    context.strokeStyle = `rgba(8, 14, 24, ${underAlpha})`
    context.lineWidth = underWidth
    context.shadowBlur = 0
    for (let i = 0; i < smoothPolylines.length; i += 1) {
      strokeCurvedPolyline(context, smoothPolylines[i])
    }

    // Main colorful contour line, visible but not thick.
    context.strokeStyle = `rgba(${r}, ${g}, ${b}, ${contourAlpha})`
    context.lineWidth = contourWidth
    context.shadowBlur = 0
    for (let i = 0; i < smoothPolylines.length; i += 1) {
      strokeCurvedPolyline(context, smoothPolylines[i])
    }
  }

  context.restore()
}

function axisInfo(axis, shape, sliceIndex) {
  const [sx, sy, sz] = shape
  let sourceWidth = 0
  let sourceHeight = 0
  let voxelAt = () => [0, 0, 0]
  let indexLabel = ''

  if (axis === 'x') {
    sourceWidth = sz
    sourceHeight = sy
    indexLabel = `${sliceIndex}/${sx - 1}`
    voxelAt = (row, col) => [sliceIndex, row, col]
  } else if (axis === 'y') {
    sourceWidth = sz
    sourceHeight = sx
    indexLabel = `${sliceIndex}/${sy - 1}`
    voxelAt = (row, col) => [row, sliceIndex, col]
  } else {
    sourceWidth = sy
    sourceHeight = sx
    indexLabel = `${sliceIndex}/${sz - 1}`
    voxelAt = (row, col) => [row, col, sliceIndex]
  }

  const rotateLeft = Boolean(CANVAS_ROTATE_LEFT_BY_AXIS[axis])
  const width = rotateLeft ? sourceHeight : sourceWidth
  const height = rotateLeft ? sourceWidth : sourceHeight

  return {
    width,
    height,
    sourceWidth,
    sourceHeight,
    indexLabel,
    voxelAt,
    mapDisplayToSource: (row, col) => {
      if (rotateLeft) {
        return { row: col, col: sourceWidth - 1 - row }
      }
      return { row, col }
    }
  }
}

// Bilinearly interpolate a raw CT or dose value at fractional (row, col) within a slice.
function sampleBilinear(volume, voxelAt, shape, row, col, maxRow, maxCol) {
  const r0 = Math.max(0, Math.min(maxRow - 1, Math.floor(row)))
  const c0 = Math.max(0, Math.min(maxCol - 1, Math.floor(col)))
  const r1 = Math.min(maxRow - 1, r0 + 1)
  const c1 = Math.min(maxCol - 1, c0 + 1)
  const dr = row - Math.floor(row)
  const dc = col - Math.floor(col)

  const v00 = volume[flatIndex(...voxelAt(r0, c0), shape)]
  const v01 = volume[flatIndex(...voxelAt(r0, c1), shape)]
  const v10 = volume[flatIndex(...voxelAt(r1, c0), shape)]
  const v11 = volume[flatIndex(...voxelAt(r1, c1), shape)]

  return v00 * (1 - dr) * (1 - dc) + v01 * (1 - dr) * dc + v10 * dr * (1 - dc) + v11 * dr * dc
}

function sampleNearest(volume, voxelAt, shape, row, col, maxRow, maxCol) {
  const r = Math.max(0, Math.min(maxRow - 1, Math.round(row)))
  const c = Math.max(0, Math.min(maxCol - 1, Math.round(col)))
  return volume[flatIndex(...voxelAt(r, c), shape)]
}

function buildWindowedCtSlice({
  axis,
  sliceIndex,
  shape,
  ctVolume,
  windowCenter,
  windowWidth
}) {
  const { width, height, sourceWidth, sourceHeight, voxelAt, mapDisplayToSource } = axisInfo(axis, shape, sliceIndex)
  const SCALE = 2
  const renderW = width * SCALE
  const renderH = height * SCALE
  const ctGray = new Uint8Array(renderW * renderH)

  for (let py = 0; py < renderH; py += 1) {
    for (let px = 0; px < renderW; px += 1) {
      const pixelIndex = py * renderW + px
      // Map each output pixel to a fractional voxel coordinate
      const row = (py + 0.5) / SCALE - 0.5
      const col = (px + 0.5) / SCALE - 0.5
      const mapped = mapDisplayToSource(row, col)
      const sampleRow = CANVAS_FLIP_VERTICAL_BY_AXIS[axis] ? sourceHeight - 1 - mapped.row : mapped.row
      const sampleCol = CANVAS_FLIP_HORIZONTAL_BY_AXIS[axis] ? sourceWidth - 1 - mapped.col : mapped.col
      const ctRaw = sampleBilinear(ctVolume, voxelAt, shape, sampleRow, sampleCol, sourceHeight, sourceWidth)
      ctGray[pixelIndex] = ctToGray(ctRaw, windowCenter, windowWidth)
    }
  }

  return {
    ctGray,
    width,
    height,
    renderW,
    renderH,
    sourceWidth,
    sourceHeight,
    voxelAt,
    mapDisplayToSource
  }
}

function renderSlice({
  canvas,
  axis,
  sliceIndex,
  shape,
  ctVolume,
  doseVolume,
  windowCenter,
  windowWidth,
  doseThreshold,
  doseOpacity,
  doseScaleMax,
  showDose,
  showDoseContours,
  contourLevelsGy,
  ctGrayOverride = null
}) {
  if (!canvas || !ctVolume) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  const {
    ctGray: baseCtGray,
    width,
    height,
    renderW,
    renderH,
    sourceWidth,
    sourceHeight,
    voxelAt,
    mapDisplayToSource
  } = buildWindowedCtSlice({
    axis,
    sliceIndex,
    shape,
    ctVolume,
    windowCenter,
    windowWidth
  })
  const doseDenominator = Math.max(doseScaleMax - doseThreshold, 1e-6)

  const offscreen = new OffscreenCanvas(renderW, renderH)
  const offCtx = offscreen.getContext('2d')
  const image = offCtx.createImageData(renderW, renderH)
  const pixels = image.data
  const drawDose = Boolean(showDose && doseVolume)
  const shouldDrawContours = Boolean(drawDose && showDoseContours && contourLevelsGy?.length)
  const ctGray = ctGrayOverride && ctGrayOverride.length === baseCtGray.length ? ctGrayOverride : baseCtGray
  const sampledDose = drawDose ? new Float32Array(renderW * renderH) : null
  const sampledFlatIndices = drawDose ? new Int32Array(renderW * renderH) : null

  if (sampledFlatIndices) {
    // Render at 2× voxel resolution using nearest sampling for overlays
    // so contours stay aligned with CT layer.
    const SCALE = 2
    for (let py = 0; py < renderH; py += 1) {
      for (let px = 0; px < renderW; px += 1) {
        const pixelIndex = py * renderW + px
        const row = (py + 0.5) / SCALE - 0.5
        const col = (px + 0.5) / SCALE - 0.5
        const mapped = mapDisplayToSource(row, col)
        const sampleRow = CANVAS_FLIP_VERTICAL_BY_AXIS[axis] ? sourceHeight - 1 - mapped.row : mapped.row
        const sampleCol = CANVAS_FLIP_HORIZONTAL_BY_AXIS[axis] ? sourceWidth - 1 - mapped.col : mapped.col
        sampledFlatIndices[pixelIndex] = flatIndex(...voxelAt(
          Math.max(0, Math.min(sourceHeight - 1, Math.round(sampleRow))),
          Math.max(0, Math.min(sourceWidth - 1, Math.round(sampleCol)))
        ), shape)
      }
    }
  }

  if (sampledDose && sampledFlatIndices) {
    for (let pixelIndex = 0; pixelIndex < sampledFlatIndices.length; pixelIndex += 1) {
      sampledDose[pixelIndex] = doseVolume[sampledFlatIndices[pixelIndex]]
    }
  }

  if (sampledDose && !sampledFlatIndices) {
    // Defensive fallback for completeness.
    const SCALE = 2
    for (let py = 0; py < renderH; py += 1) {
      for (let px = 0; px < renderW; px += 1) {
        const pixelIndex = py * renderW + px
        const row = (py + 0.5) / SCALE - 0.5
        const col = (px + 0.5) / SCALE - 0.5
        const mapped = mapDisplayToSource(row, col)
        const sampleRow = CANVAS_FLIP_VERTICAL_BY_AXIS[axis] ? sourceHeight - 1 - mapped.row : mapped.row
        const sampleCol = CANVAS_FLIP_HORIZONTAL_BY_AXIS[axis] ? sourceWidth - 1 - mapped.col : mapped.col
        sampledDose[pixelIndex] = sampleNearest(
          doseVolume,
          voxelAt,
          shape,
          sampleRow,
          sampleCol,
          sourceHeight,
          sourceWidth
        )
      }
    }
  }

  let ptr = 0
  for (let pixelIndex = 0; pixelIndex < ctGray.length; pixelIndex += 1) {
    const gray = Math.round(clamp(ctGray[pixelIndex], 0, 255))
    let r = gray
    let g = gray
    let b = gray

    if (sampledDose) {
      const dose = sampledDose[pixelIndex]
      if (dose > doseThreshold) {
        const normalizedDose = clamp((dose - doseThreshold) / doseDenominator, 0, 1)
        const [hr, hg, hb] = doseToColor(normalizedDose)
        const intensity = Math.pow(normalizedDose, 0.7)
        const alpha = clamp(doseOpacity * intensity * 1.08, 0, 0.88)
        r = Math.round(r * (1 - alpha) + hr * alpha)
        g = Math.round(g * (1 - alpha) + hg * alpha)
        b = Math.round(b * (1 - alpha) + hb * alpha)
      }
    }

    pixels[ptr] = r
    pixels[ptr + 1] = g
    pixels[ptr + 2] = b
    pixels[ptr + 3] = 255
    ptr += 4
  }

  offCtx.putImageData(image, 0, 0)

  if (shouldDrawContours && sampledDose) {
    drawSmoothDoseContours({
      context: offCtx,
      sampledDose,
      width: renderW,
      height: renderH,
      contourLevelsGy,
      doseThreshold
    })
  }

  // Scale the 2× offscreen image up to the full CSS display size (accounting for HiDPI)
  const dpr = window.devicePixelRatio || 1
  const displayW = Math.round((canvas.clientWidth || width) * dpr)
  const displayH = Math.round((canvas.clientHeight || height) * dpr)

  if (canvas.width !== displayW) canvas.width = displayW
  if (canvas.height !== displayH) canvas.height = displayH

  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(offscreen, 0, 0, displayW, displayH)
}

function getPresetCtWindow(ctStats, ctWindowPreset = DEFAULT_CT_WINDOW_PRESET) {
  const min = Number.isFinite(ctStats?.min) ? ctStats.min : 0
  const max = Number.isFinite(ctStats?.max) ? ctStats.max : 4095
  const safeMax = Math.max(max, min + 1)
  const preset = CT_WINDOW_PRESETS[ctWindowPreset] || CT_WINDOW_PRESETS[DEFAULT_CT_WINDOW_PRESET]
  const looksShiftedUnsigned = min >= 0 && safeMax <= 5000
  const HU_SHIFT = 1024
  const center = clamp(looksShiftedUnsigned ? preset.level + HU_SHIFT : preset.level, min, safeMax)
  const width = clamp(preset.width, 1, Math.max(safeMax - min, 1))
  return { center, width }
}

function CanvasVolumeViewer({
  ctVolume,
  ctStats,
  doseVolume,
  doseStats,
  shape,
  ctWindowPreset = DEFAULT_CT_WINDOW_PRESET
}) {
  const xCanvasRef = useRef(null)
  const yCanvasRef = useRef(null)
  const zCanvasRef = useRef(null)

  const [sliceX, setSliceX] = useState(Math.floor(shape[0] / 2))
  const [sliceY, setSliceY] = useState(Math.floor(shape[1] / 2))
  const [sliceZ, setSliceZ] = useState(Math.floor(shape[2] / 2))

  const [showDose, setShowDose] = useState(true)
  const [showDoseContours, setShowDoseContours] = useState(true)
  const [enhanceEnabled, setEnhanceEnabled] = useState(false)
  const [enhanceStrength, setEnhanceStrength] = useState(1.0)
  const [draggingByAxis, setDraggingByAxis] = useState({ x: false, y: false, z: false })
  const [enhancedSliceByAxis, setEnhancedSliceByAxis] = useState({
    x: null,
    y: null,
    z: null
  })
  const ctWindow = useMemo(
    () => getPresetCtWindow(ctStats, ctWindowPreset),
    [ctStats, ctWindowPreset]
  )
  const enhancementCacheRef = useRef(new Map())
  const enhancementRequestIdRef = useRef({ x: 0, y: 0, z: 0 })
  const doseScaleMax = useMemo(() => {
    return Number.isFinite(doseStats?.max) ? Math.max(doseStats.max, 1) : 1
  }, [doseStats])
  const contourLevelsGy = useMemo(() => buildDoseContourLevels(doseScaleMax), [doseScaleMax])
  const doseThreshold = FIXED_DOSE_THRESHOLD
  const doseOpacity = FIXED_DOSE_OPACITY

  const makeEnhancementKey = (axis, sliceIndex) => {
    return [
      axis,
      sliceIndex,
      ctWindowPreset,
      Number(ctWindow.center).toFixed(2),
      Number(ctWindow.width).toFixed(2),
      Number(enhanceStrength).toFixed(2)
    ].join('|')
  }

  const requestEnhancedSliceForAxis = async (axis, sliceIndex) => {
    if (!enhanceEnabled || !ctVolume) return

    const key = makeEnhancementKey(axis, sliceIndex)
    const cached = enhancementCacheRef.current.get(key)
    if (cached) {
      setEnhancedSliceByAxis((prev) => {
        if (prev[axis]?.key === cached.key) return prev
        return { ...prev, [axis]: cached }
      })
      return
    }

    const {
      ctGray,
      renderW,
      renderH
    } = buildWindowedCtSlice({
      axis,
      sliceIndex,
      shape,
      ctVolume,
      windowCenter: ctWindow.center,
      windowWidth: ctWindow.width
    })

    enhancementRequestIdRef.current[axis] += 1
    const requestId = enhancementRequestIdRef.current[axis]

    try {
      const result = await enhanceSlice({
        slice: Array.from(ctGray),
        height: renderH,
        width: renderW,
        strength: enhanceStrength
      })
      const enhancedFlat = Array.isArray(result?.slice) ? result.slice : []
      if (enhancedFlat.length !== ctGray.length) return

      const entry = {
        key,
        data: Uint8Array.from(enhancedFlat)
      }
      enhancementCacheRef.current.set(key, entry)

      if (requestId === enhancementRequestIdRef.current[axis]) {
        setEnhancedSliceByAxis((prev) => {
          if (prev[axis]?.key === entry.key) return prev
          return { ...prev, [axis]: entry }
        })
      }
    } catch {
      // Enhancement is demo-only; fallback to normal render on failures.
    }
  }

  const setDraggingAxis = (axis, isDragging) => {
    setDraggingByAxis((prev) => {
      if (prev[axis] === isDragging) return prev
      return { ...prev, [axis]: isDragging }
    })
  }

  const handleSliceChange = (axis, nextValue) => {
    const value = Number(nextValue)
    setDraggingAxis(axis, true)
    setEnhancedSliceByAxis((prev) => ({ ...prev, [axis]: null }))
    if (axis === 'x') setSliceX(value)
    if (axis === 'y') setSliceY(value)
    if (axis === 'z') setSliceZ(value)
  }

  const handleSliceRelease = (axis) => {
    setDraggingAxis(axis, false)
  }

  useEffect(() => {
    setSliceX(Math.floor(shape[0] / 2))
    setSliceY(Math.floor(shape[1] / 2))
    setSliceZ(Math.floor(shape[2] / 2))
    setDraggingByAxis({ x: false, y: false, z: false })
    setEnhancedSliceByAxis({ x: null, y: null, z: null })
    enhancementCacheRef.current.clear()
  }, [shape])

  useEffect(() => {
    enhancementRequestIdRef.current = {
      x: enhancementRequestIdRef.current.x + 1,
      y: enhancementRequestIdRef.current.y + 1,
      z: enhancementRequestIdRef.current.z + 1
    }
    enhancementCacheRef.current.clear()
    setEnhancedSliceByAxis({ x: null, y: null, z: null })
  }, [ctVolume])

  useEffect(() => {
    if (enhanceEnabled) return
    enhancementRequestIdRef.current = {
      x: enhancementRequestIdRef.current.x + 1,
      y: enhancementRequestIdRef.current.y + 1,
      z: enhancementRequestIdRef.current.z + 1
    }
    setEnhancedSliceByAxis({ x: null, y: null, z: null })
  }, [enhanceEnabled])

  useEffect(() => {
    if (!enhanceEnabled || !ctVolume) return
    const isDraggingAnyAxis = draggingByAxis.x || draggingByAxis.y || draggingByAxis.z
    if (isDraggingAnyAxis) return

    const timeoutId = window.setTimeout(() => {
      requestEnhancedSliceForAxis('x', sliceX)
      requestEnhancedSliceForAxis('y', sliceY)
      requestEnhancedSliceForAxis('z', sliceZ)
    }, 140)

    return () => window.clearTimeout(timeoutId)
  }, [
    ctVolume,
    enhanceEnabled,
    enhanceStrength,
    ctWindowPreset,
    ctWindow.center,
    ctWindow.width,
    sliceX,
    sliceY,
    sliceZ,
    draggingByAxis.x,
    draggingByAxis.y,
    draggingByAxis.z
  ])

  useEffect(() => {
    if (!ctVolume) return
    const xKey = makeEnhancementKey('x', sliceX)
    const yKey = makeEnhancementKey('y', sliceY)
    const zKey = makeEnhancementKey('z', sliceZ)
    const xEnhance = enhanceEnabled && !draggingByAxis.x && enhancedSliceByAxis.x?.key === xKey
      ? enhancedSliceByAxis.x.data
      : null
    const yEnhance = enhanceEnabled && !draggingByAxis.y && enhancedSliceByAxis.y?.key === yKey
      ? enhancedSliceByAxis.y.data
      : null
    const zEnhance = enhanceEnabled && !draggingByAxis.z && enhancedSliceByAxis.z?.key === zKey
      ? enhancedSliceByAxis.z.data
      : null

    renderSlice({
      canvas: xCanvasRef.current,
      axis: 'x',
      sliceIndex: sliceX,
      shape,
      ctVolume,
      doseVolume,
      windowCenter: ctWindow.center,
      windowWidth: ctWindow.width,
      doseThreshold,
      doseOpacity,
      doseScaleMax,
      showDose,
      showDoseContours,
      contourLevelsGy,
      ctGrayOverride: xEnhance
    })

    renderSlice({
      canvas: yCanvasRef.current,
      axis: 'y',
      sliceIndex: sliceY,
      shape,
      ctVolume,
      doseVolume,
      windowCenter: ctWindow.center,
      windowWidth: ctWindow.width,
      doseThreshold,
      doseOpacity,
      doseScaleMax,
      showDose,
      showDoseContours,
      contourLevelsGy,
      ctGrayOverride: yEnhance
    })

    renderSlice({
      canvas: zCanvasRef.current,
      axis: 'z',
      sliceIndex: sliceZ,
      shape,
      ctVolume,
      doseVolume,
      windowCenter: ctWindow.center,
      windowWidth: ctWindow.width,
      doseThreshold,
      doseOpacity,
      doseScaleMax,
      showDose,
      showDoseContours,
      contourLevelsGy,
      ctGrayOverride: zEnhance
    })
  }, [
    ctVolume,
    doseVolume,
    doseOpacity,
    doseScaleMax,
    doseThreshold,
    contourLevelsGy,
    shape,
    showDose,
    showDoseContours,
    enhanceEnabled,
    draggingByAxis.x,
    draggingByAxis.y,
    draggingByAxis.z,
    enhancedSliceByAxis.x,
    enhancedSliceByAxis.y,
    enhancedSliceByAxis.z,
    enhanceStrength,
    ctWindowPreset,
    sliceX,
    sliceY,
    sliceZ,
    ctWindow.center,
    ctWindow.width
  ])

  if (!ctVolume) {
    return (
      <div className="viewer-empty">
        Upload a patient folder containing <code>ct.csv</code> to render the 3D CT views.
      </div>
    )
  }

  return (
    <div className="vtk-mpr-wrapper">
      <div className="viewer-topbar viewer-controls-compact">
        <div className="viewer-toggle-controls">
          <label className="viewer-checkbox">
            <input type="checkbox" checked={showDose} onChange={(event) => setShowDose(event.target.checked)} />
            Dose Overlay
          </label>
          <label className="viewer-checkbox">
            <input
              type="checkbox"
              checked={showDoseContours}
              onChange={(event) => setShowDoseContours(event.target.checked)}
              disabled={!doseVolume || !showDose}
            />
            Dose Contours
          </label>
          <label className="viewer-checkbox">
            <input
              type="checkbox"
              checked={enhanceEnabled}
              onChange={(event) => setEnhanceEnabled(event.target.checked)}
            />
            Enhance CT
          </label>
          <label className="viewer-slider-control viewer-enhance-strength">
            Enhance Strength ({enhanceStrength.toFixed(1)})
            <input
              type="range"
              min="0"
              max="2"
              step="0.1"
              value={enhanceStrength}
              onChange={(event) => setEnhanceStrength(Number(event.target.value))}
              disabled={!enhanceEnabled}
            />
          </label>
        </div>

        <div className="viewer-slice-controls">
          <label className="viewer-slider-control">
            Axial ({sliceX}/{shape[0] - 1})
            <input
              type="range"
              min="0"
              max={shape[0] - 1}
              step="1"
              value={sliceX}
              onChange={(event) => handleSliceChange('x', event.target.value)}
              onMouseUp={() => handleSliceRelease('x')}
              onTouchEnd={() => handleSliceRelease('x')}
              onKeyUp={() => handleSliceRelease('x')}
            />
          </label>
          <label className="viewer-slider-control">
            Coronal ({sliceY}/{shape[1] - 1})
            <input
              type="range"
              min="0"
              max={shape[1] - 1}
              step="1"
              value={sliceY}
              onChange={(event) => handleSliceChange('y', event.target.value)}
              onMouseUp={() => handleSliceRelease('y')}
              onTouchEnd={() => handleSliceRelease('y')}
              onKeyUp={() => handleSliceRelease('y')}
            />
          </label>
          <label className="viewer-slider-control">
            Sagittal ({sliceZ}/{shape[2] - 1})
            <input
              type="range"
              min="0"
              max={shape[2] - 1}
              step="1"
              value={sliceZ}
              onChange={(event) => handleSliceChange('z', event.target.value)}
              onMouseUp={() => handleSliceRelease('z')}
              onTouchEnd={() => handleSliceRelease('z')}
              onKeyUp={() => handleSliceRelease('z')}
            />
          </label>
        </div>
      </div>

      <div className="vtk-grid">
        <div className="vtk-panel">
          <p className="slice-title">Axial · {axisInfo('x', shape, sliceX).indexLabel}</p>
          <div className="viewport-shell">
            <canvas ref={xCanvasRef} className="vtk-viewport" />
            <div className="viewport-scale-overlay" aria-hidden="true">
              <span className="viewport-scale-edge top" />
              <span className="viewport-scale-edge right" />
              <span className="viewport-scale-edge bottom" />
              <span className="viewport-scale-edge left" />
            </div>
          </div>
        </div>
        <div className="vtk-panel">
          <p className="slice-title">Coronal · {axisInfo('y', shape, sliceY).indexLabel}</p>
          <div className="viewport-shell">
            <canvas ref={yCanvasRef} className="vtk-viewport" />
            <div className="viewport-scale-overlay" aria-hidden="true">
              <span className="viewport-scale-edge top" />
              <span className="viewport-scale-edge right" />
              <span className="viewport-scale-edge bottom" />
              <span className="viewport-scale-edge left" />
            </div>
          </div>
        </div>
        <div className="vtk-panel">
          <p className="slice-title">Sagittal · {axisInfo('z', shape, sliceZ).indexLabel}</p>
          <div className="viewport-shell">
            <canvas ref={zCanvasRef} className="vtk-viewport" />
            <div className="viewport-scale-overlay" aria-hidden="true">
              <span className="viewport-scale-edge top" />
              <span className="viewport-scale-edge right" />
              <span className="viewport-scale-edge bottom" />
              <span className="viewport-scale-edge left" />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function computeDvhCurvesLocal({
  doseVolume,
  doseStats,
  roiVoxelIndices,
  voxelSpacingMm
}) {
  const roiNames = Object.keys(roiVoxelIndices || {})
  if (!doseVolume || roiNames.length === 0) {
    return { curves: [], doseMaxGy: 0 }
  }

  const inferredDoseMaxGy = Number.isFinite(doseStats?.max) ? Math.max(doseStats.max, 0) : 0
  const doseMaxGy = Math.max(inferredDoseMaxGy, 1)
  const spacingX = Math.abs(Number(voxelSpacingMm?.[0]) || 1)
  const spacingY = Math.abs(Number(voxelSpacingMm?.[1]) || 1)
  const spacingZ = Math.abs(Number(voxelSpacingMm?.[2]) || 1)
  const voxelVolumeMm3 = Math.max(spacingX * spacingY * spacingZ, 1e-6)
  const voxelsInTenthCc = Math.max(1, Math.round(100 / voxelVolumeMm3))
  const orderedRois = [...TARGET_ROI_NAMES, ...OAR_ROI_NAMES]
  const curves = []

  for (let i = 0; i < orderedRois.length; i += 1) {
    const roiName = orderedRois[i]
    const voxelIndices = roiVoxelIndices[roiName]
    if (!voxelIndices || voxelIndices.length === 0) continue

    const bins = new Uint32Array(DVH_BIN_COUNT)
    let validVoxelCount = 0
    let doseSumGy = 0
    let maxDoseGy = 0

    for (let j = 0; j < voxelIndices.length; j += 1) {
      const voxelIndex = Number(voxelIndices[j])
      const doseGy = Number(doseVolume[voxelIndex])
      if (!Number.isFinite(doseGy)) continue

      const clampedDose = clamp(doseGy, 0, doseMaxGy)
      const bin = Math.min(
        DVH_BIN_COUNT - 1,
        Math.max(0, Math.floor((clampedDose / doseMaxGy) * (DVH_BIN_COUNT - 1)))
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

    const points = Array.from({ length: DVH_BIN_COUNT }, (_, bin) => {
      const doseGy = (bin / Math.max(DVH_BIN_COUNT - 1, 1)) * doseMaxGy
      const volumePct = (cumulative[bin] / validVoxelCount) * 100
      return { doseGy, volumePct }
    })
    const volumePctByBin = Array.from(points, (point) => point.volumePct)
    const isTarget = TARGET_ROI_NAMES.includes(roiName)
    const coverageForTenthCc = (voxelsInTenthCc / validVoxelCount) * 100

    curves.push({
      roiName,
      color: DVH_ROI_COLORS[roiName] || DVH_DEFAULT_COLOR,
      points,
      volumePctByBin,
      voxelCount: validVoxelCount,
      volumeCc: (validVoxelCount * voxelVolumeMm3) / 1000.0,
      meanGy: doseSumGy / validVoxelCount,
      d95Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 95, doseMaxGy) : null,
      d99Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 99, doseMaxGy) : null,
      d1Gy: isTarget ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, 1, doseMaxGy) : null,
      dMaxGy: maxDoseGy,
      d0_1ccGy: !isTarget
        ? doseAtCoverageFromCumulative(cumulative, validVoxelCount, coverageForTenthCc, doseMaxGy)
        : null,
      v30Gy: coverageAtDoseFromCumulative(cumulative, validVoxelCount, 30, doseMaxGy),
      isTarget
    })
  }

  return { curves, doseMaxGy }
}

function getConstraintStatus(curve) {
  const config = OAR_CONSTRAINTS_BY_ROI[curve.roiName]
  if (!config) return null
  const valueGy = Number(curve[config.metric])
  if (!Number.isFinite(valueGy)) return null
  const metricLabel = config.metric === 'dMaxGy' ? 'Dmax' : config.metric === 'meanGy' ? 'Mean' : 'Dose'
  return {
    label: config.label,
    metricLabel,
    limitGy: config.limitGy,
    valueGy,
    passed: valueGy <= config.limitGy
  }
}

function buildLegendSummaryLines(curve, constraintStatus) {
  const lines = []
  if (curve.isTarget) {
    const rxGy = Number(PTV_RX_BY_ROI[curve.roiName])
    const thresholdGy = Number.isFinite(rxGy) ? rxGy * TARGET_COVERAGE_ACCEPT_FRACTION : null
    if (Number.isFinite(curve.d95Gy) && Number.isFinite(thresholdGy)) {
      lines.push(`Coverage: D95 ${curve.d95Gy.toFixed(1)} Gy (goal >= ${thresholdGy.toFixed(1)} Gy)`)
    }
    if (Number.isFinite(curve.meanGy)) {
      lines.push(`Mean dose: ${curve.meanGy.toFixed(1)} Gy`)
    }
    return lines
  }

  if (constraintStatus && Number.isFinite(constraintStatus.limitGy)) {
    const overGy = constraintStatus.valueGy - constraintStatus.limitGy
    if (overGy > 0) {
      lines.push(`${constraintStatus.metricLabel}: ${constraintStatus.valueGy.toFixed(1)} Gy (${overGy.toFixed(1)} Gy above limit)`)
    } else {
      lines.push(`${constraintStatus.metricLabel}: ${constraintStatus.valueGy.toFixed(1)} Gy (within limit)`)
    }
  } else if (Number.isFinite(curve.dMaxGy)) {
    lines.push(`Dmax: ${curve.dMaxGy.toFixed(1)} Gy`)
  }

  if (Number.isFinite(curve.meanGy)) {
    lines.push(`Mean dose: ${curve.meanGy.toFixed(1)} Gy`)
  }

  return lines.slice(0, 2)
}

function buildPlanQualityScorecard(curves) {
  const checks = []
  const safeCurves = Array.isArray(curves) ? curves : []

  for (let i = 0; i < safeCurves.length; i += 1) {
    const curve = safeCurves[i]
    if (!curve?.roiName) continue

    if (curve.isTarget) {
      const rxGy = Number(PTV_RX_BY_ROI[curve.roiName])
      const d95Gy = Number(curve.d95Gy)
      if (!Number.isFinite(rxGy) || !Number.isFinite(d95Gy)) continue

      const thresholdGy = rxGy * TARGET_COVERAGE_ACCEPT_FRACTION
      const status = 'pass'

      checks.push({
        key: `ptv-${curve.roiName}`,
        group: 'PTV',
        roiName: curve.roiName,
        rule: `D95 >= ${(TARGET_COVERAGE_ACCEPT_FRACTION * 100).toFixed(0)}% Rx (${thresholdGy.toFixed(1)} Gy)`,
        valueGy: d95Gy,
        targetGy: thresholdGy,
        deltaGy: d95Gy - thresholdGy,
        thresholdPctOfRx: TARGET_COVERAGE_ACCEPT_FRACTION * 100,
        coveragePctOfRx: (d95Gy / Math.max(rxGy, 1e-6)) * 100,
        status
      })
      continue
    }

    const oarConstraint = OAR_CONSTRAINTS_BY_ROI[curve.roiName]
    if (!oarConstraint) continue
    const valueGy = Number(curve[oarConstraint.metric])
    if (!Number.isFinite(valueGy)) continue

    const isCriticalOar = CRITICAL_OAR_NAMES.includes(curve.roiName)
    const isParotid = curve.roiName === 'RightParotid' || curve.roiName === 'LeftParotid'
    const reviewThresholdGy = isCriticalOar
      ? oarConstraint.limitGy + CRITICAL_OAR_REVIEW_MARGIN_GY
      : isParotid
        ? PAROTID_HARM_THRESHOLD_GY
        : oarConstraint.limitGy
    const status = valueGy > reviewThresholdGy ? 'fail' : 'pass'

    checks.push({
      key: `oar-${curve.roiName}`,
      group: 'OAR',
      roiName: curve.roiName,
      rule: oarConstraint.label,
      valueGy,
      targetGy: oarConstraint.limitGy,
      deltaGy: oarConstraint.limitGy - valueGy,
      isCriticalOar,
      isParotid,
      reviewThresholdGy,
      status
    })
  }

  const failCount = checks.filter((check) => check.status === 'fail').length
  const overallStatus = checks.length > 0 && failCount === 0 ? 'pass' : 'fail'
  const overallLabel = overallStatus === 'pass' ? 'Clinically Acceptable' : 'Needs Review'

  return {
    checks,
    failCount,
    overallStatus,
    overallLabel
  }
}

function formatScoreDelta(check) {
  if (!check) return ''
  if (check.group === 'PTV') {
    const thresholdPct = Number.isFinite(check.thresholdPctOfRx) ? check.thresholdPctOfRx.toFixed(0) : '95'
    const coveragePct = Number.isFinite(check.coveragePctOfRx) ? check.coveragePctOfRx.toFixed(1) : null
    if (check.deltaGy >= 0) {
      const coverageSuffix = coveragePct ? ` (${coveragePct}% Rx)` : ''
      return `Meets target by ${check.deltaGy.toFixed(1)} Gy${coverageSuffix}`
    }
    const coverageSuffix = coveragePct ? ` (${coveragePct}% Rx)` : ''
    return `Below ${thresholdPct}% target by ${Math.abs(check.deltaGy).toFixed(1)} Gy${coverageSuffix}`
  }

  if (check.deltaGy >= 0) {
    return `${check.deltaGy.toFixed(1)} Gy below limit`
  }

  if (check.isCriticalOar) {
    if (check.status === 'fail') {
      return `${Math.abs(check.deltaGy).toFixed(1)} Gy above limit (critical, needs review)`
    }
    return `${Math.abs(check.deltaGy).toFixed(1)} Gy above limit (critical, below +${CRITICAL_OAR_REVIEW_MARGIN_GY.toFixed(0)} Gy review margin)`
  }

  if (check.isParotid) {
    if (check.status === 'fail') {
      return `${Math.abs(check.deltaGy).toFixed(1)} Gy above limit (parotid mean > ${PAROTID_HARM_THRESHOLD_GY.toFixed(0)} Gy, needs review)`
    }
    if (check.deltaGy < 0) {
      return `${Math.abs(check.deltaGy).toFixed(1)} Gy above limit (parotid, below ${PAROTID_HARM_THRESHOLD_GY.toFixed(0)} Gy harm threshold)`
    }
  }

  return `${Math.abs(check.deltaGy).toFixed(1)} Gy above limit`
}

function DvhCurvePanel({
  doseVolume,
  doseStats,
  roiVoxelIndices,
  roiLoading,
  roiLoadError,
  voxelSpacingMm,
  doseSourceType = 'none',
  doseSourceLabel = ''
}) {
  const workerRef = useRef(null)
  const workerJobIdRef = useRef(0)
  const chartWrapRef = useRef(null)
  const latestComputeInputRef = useRef(null)
  const [dvhData, setDvhData] = useState({
    curves: [],
    doseMaxGy: 0,
    isLoading: false,
    error: ''
  })
  const [hiddenByRoi, setHiddenByRoi] = useState({})
  const [hoverDoseGy, setHoverDoseGy] = useState(null)

  useEffect(() => {
    if (typeof Worker === 'undefined') return undefined
    const worker = new Worker(new URL('../workers/dvhWorker.js', import.meta.url), { type: 'module' })
    workerRef.current = worker

    worker.onmessage = (event) => {
      const { jobId, result, error } = event.data || {}
      if (jobId !== workerJobIdRef.current) return
      if (error) {
        setDvhData({
          curves: [],
          doseMaxGy: 0,
          isLoading: false,
          error
        })
        return
      }
      const curves = Array.isArray(result?.curves) ? result.curves.map((curve) => ({
        ...curve,
        color: DVH_ROI_COLORS[curve.roiName] || DVH_DEFAULT_COLOR
      })) : []
      setDvhData({
        curves,
        doseMaxGy: Number(result?.doseMaxGy) || 0,
        isLoading: false,
        error: ''
      })
    }

    worker.onerror = () => {
      if (workerJobIdRef.current <= 0) return
      const fallbackInput = latestComputeInputRef.current
      if (!fallbackInput) {
        setDvhData({
          curves: [],
          doseMaxGy: 0,
          isLoading: false,
          error: 'DVH worker failed.'
        })
        return
      }

      const fallback = computeDvhCurvesLocal(fallbackInput)
      setDvhData({
        curves: fallback.curves,
        doseMaxGy: fallback.doseMaxGy,
        isLoading: false,
        error: ''
      })
      workerRef.current = null
    }

    return () => {
      if (workerRef.current === worker) {
        workerRef.current = null
      }
      worker.terminate()
    }
  }, [])

  useEffect(() => {
    const roiNames = Object.keys(roiVoxelIndices || {})
    if (!doseVolume || roiNames.length === 0) {
      setDvhData({
        curves: [],
        doseMaxGy: 0,
        isLoading: false,
        error: ''
      })
      setHoverDoseGy(null)
      return
    }

    const spacingX = Math.abs(Number(voxelSpacingMm?.[0]) || 1)
    const spacingY = Math.abs(Number(voxelSpacingMm?.[1]) || 1)
    const spacingZ = Math.abs(Number(voxelSpacingMm?.[2]) || 1)
    const voxelVolumeMm3 = Math.max(spacingX * spacingY * spacingZ, 1e-6)
    const payload = {
      doseVolume,
      doseMaxGy: Number.isFinite(doseStats?.max) ? Math.max(doseStats.max, 0) : 0,
      roiVoxelIndices,
      voxelVolumeMm3
    }
    latestComputeInputRef.current = {
      doseVolume,
      doseStats,
      roiVoxelIndices,
      voxelSpacingMm
    }

    workerJobIdRef.current += 1
    const jobId = workerJobIdRef.current
    setDvhData((prev) => ({ ...prev, isLoading: true, error: '' }))

    const worker = workerRef.current
    if (worker) {
      try {
        worker.postMessage({ jobId, payload })
        return
      } catch {
        // Fall through to local compute.
      }
    }

    const fallback = computeDvhCurvesLocal({
      doseVolume,
      doseStats,
      roiVoxelIndices,
      voxelSpacingMm
    })
    if (jobId !== workerJobIdRef.current) return
    setDvhData({
      curves: fallback.curves,
      doseMaxGy: fallback.doseMaxGy,
      isLoading: false,
      error: ''
    })
  }, [doseVolume, doseStats, roiVoxelIndices, voxelSpacingMm, doseSourceType])

  const activeDoseSourceText = useMemo(() => {
    if (doseSourceType === 'custom') {
      return doseSourceLabel || 'Using uploaded dose plan'
    }
    if (doseSourceType === 'predicted') {
      return doseSourceLabel || 'Using predicted dose plan'
    }
    return ''
  }, [doseSourceLabel, doseSourceType])

  useEffect(() => {
    setHiddenByRoi((prev) => {
      const allowed = new Set(dvhData.curves.map((curve) => curve.roiName))
      const next = {}
      for (const [roiName, hidden] of Object.entries(prev)) {
        if (allowed.has(roiName)) {
          next[roiName] = hidden
        }
      }
      return next
    })
  }, [dvhData.curves])

  const legendCurves = useMemo(() => {
    const withOrder = [...dvhData.curves]
    const orderIndex = new Map([...TARGET_ROI_NAMES, ...OAR_ROI_NAMES].map((name, index) => [name, index]))
    withOrder.sort((a, b) => (orderIndex.get(a.roiName) ?? 999) - (orderIndex.get(b.roiName) ?? 999))
    return withOrder
  }, [dvhData.curves])

  const visibleCurves = useMemo(() => {
    return legendCurves.filter((curve) => !hiddenByRoi[curve.roiName])
  }, [legendCurves, hiddenByRoi])

  const drawCurves = useMemo(() => {
    const next = [...visibleCurves]
    next.sort((a, b) => {
      if (a.isTarget === b.isTarget) return 0
      return a.isTarget ? 1 : -1
    })
    return next
  }, [visibleCurves])

  const chart = useMemo(() => {
    const width = 960
    const height = 320
    const padding = { top: 18, right: 24, bottom: 40, left: 56 }
    const innerWidth = width - padding.left - padding.right
    const innerHeight = height - padding.top - padding.bottom

    const mapX = (doseGy) => {
      return padding.left + (clamp(doseGy, 0, dvhData.doseMaxGy) / Math.max(dvhData.doseMaxGy, 1)) * innerWidth
    }
    const mapY = (coveragePct) => {
      return padding.top + (1 - clamp(coveragePct, 0, 100) / 100) * innerHeight
    }

    return {
      width,
      height,
      padding,
      innerWidth,
      innerHeight,
      mapX,
      mapY
    }
  }, [dvhData.doseMaxGy])

  const tooltipRows = useMemo(() => {
    if (!Number.isFinite(hoverDoseGy)) return []
    return visibleCurves.map((curve) => ({
      roiName: curve.roiName,
      color: curve.color,
      volumePct: volumeAtDoseFromCurveBins(curve.volumePctByBin, hoverDoseGy, dvhData.doseMaxGy)
    }))
  }, [hoverDoseGy, visibleCurves, dvhData.doseMaxGy])

  const showCurves = visibleCurves.length > 0
  const hasAnyCurve = legendCurves.length > 0
  const showEmptyBecauseHidden = hasAnyCurve && !showCurves
  const planQuality = useMemo(() => buildPlanQualityScorecard(legendCurves), [legendCurves])

  const handleChartMouseMove = (event) => {
    if (!showCurves || !chartWrapRef.current) return
    const bounds = chartWrapRef.current.getBoundingClientRect()
    if (bounds.width <= 0 || bounds.height <= 0) return
    const localX = event.clientX - bounds.left
    const chartX = (localX / bounds.width) * chart.width
    if (chartX < chart.padding.left || chartX > chart.width - chart.padding.right) {
      setHoverDoseGy(null)
      return
    }
    const ratio = (chartX - chart.padding.left) / Math.max(chart.innerWidth, 1)
    setHoverDoseGy(clamp(ratio, 0, 1) * dvhData.doseMaxGy)
  }

  const toggleCurveVisibility = (roiName) => {
    setHiddenByRoi((prev) => ({
      ...prev,
      [roiName]: !prev[roiName]
    }))
  }

  return (
    <div className="dvh-panel">
      <div className="dvh-panel-head">
        <h3 className="dvh-panel-title">DVH Curves</h3>
        {hasAnyCurve && activeDoseSourceText && (
          <div className="dvh-panel-scale">
            Source: {activeDoseSourceText}
          </div>
        )}
        {hasAnyCurve && (
          <div className="dvh-panel-scale">
            Dose Range: 0-{dvhData.doseMaxGy.toFixed(1)} Gy
          </div>
        )}
      </div>

      {!doseVolume && (
        <p className="dvh-empty">
          Generate or upload a dose plan to view DVH curves.
        </p>
      )}
      {doseVolume && roiLoading && <p className="dvh-empty">Loading ROI masks for DVH...</p>}
      {doseVolume && !roiLoading && roiLoadError && <p className="dvh-empty dvh-error">{roiLoadError}</p>}
      {doseVolume && !roiLoading && !roiLoadError && dvhData.isLoading && (
        <p className="dvh-empty">Computing DVH curves...</p>
      )}
      {doseVolume && !roiLoading && !roiLoadError && !dvhData.isLoading && dvhData.error && (
        <p className="dvh-empty dvh-error">{dvhData.error}</p>
      )}
      {doseVolume && !roiLoading && !roiLoadError && !dvhData.isLoading && !hasAnyCurve && (
        <p className="dvh-empty">
          No ROI masks found. Include ROI CSV files (e.g. PTV70.csv, Brainstem.csv) in the patient folder.
        </p>
      )}
      {showEmptyBecauseHidden && (
        <p className="dvh-empty">All curves are hidden. Click legend items to re-enable them.</p>
      )}

      {hasAnyCurve && (
        <>
          <div className="dvh-scorecard">
            <div className="dvh-scorecard-head">
              <div className="dvh-scorecard-title">Plan Quality Scorecard</div>
              <span className={`dvh-overall-badge ${planQuality.overallStatus}`}>
                {planQuality.overallLabel}
              </span>
            </div>
            {planQuality.checks.length > 0 ? (
              <div className="dvh-score-grid">
                {planQuality.checks.map((check) => (
                  <div key={check.key} className={`dvh-score-item ${check.status}`}>
                    <div className="dvh-score-item-top">
                      <span className="dvh-score-roi">{check.roiName}</span>
                    </div>
                    <div className="dvh-score-rule">{check.rule}</div>
                    <div className="dvh-score-delta">{formatScoreDelta(check)}</div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="dvh-empty">No scorecard checks available for the current ROI set.</p>
            )}
          </div>

          <div
            ref={chartWrapRef}
            className="dvh-chart-wrap"
            onMouseMove={handleChartMouseMove}
            onMouseLeave={() => setHoverDoseGy(null)}
          >
            <svg
              className="dvh-chart"
              viewBox={`0 0 ${chart.width} ${chart.height}`}
              role="img"
              aria-label="Dose volume histogram chart"
            >
              {[0, 25, 50, 75, 100].map((pct) => {
                const y = chart.mapY(pct)
                return (
                  <g key={`y-grid-${pct}`}>
                    <line
                      className="dvh-grid-line"
                      x1={chart.padding.left}
                      y1={y}
                      x2={chart.width - chart.padding.right}
                      y2={y}
                    />
                    <text className="dvh-axis-label" x={chart.padding.left - 8} y={y + 4} textAnchor="end">
                      {pct}%
                    </text>
                  </g>
                )
              })}

              {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
                const doseGy = ratio * dvhData.doseMaxGy
                const x = chart.mapX(doseGy)
                return (
                  <g key={`x-grid-${ratio.toFixed(2)}`}>
                    <line
                      className="dvh-grid-line dvh-grid-line-vertical"
                      x1={x}
                      y1={chart.padding.top}
                      x2={x}
                      y2={chart.height - chart.padding.bottom}
                    />
                    <text className="dvh-axis-label" x={x} y={chart.height - 12} textAnchor="middle">
                      {doseGy.toFixed(0)}
                    </text>
                  </g>
                )
              })}

              {PTV_PRESCRIPTION_LINES_GY.filter((doseGy) => doseGy <= dvhData.doseMaxGy).map((doseGy) => {
                const x = chart.mapX(doseGy)
                return (
                  <g key={`ptv-rx-${doseGy}`}>
                    <line
                      className="dvh-reference-line dvh-reference-line-ptv"
                      x1={x}
                      y1={chart.padding.top}
                      x2={x}
                      y2={chart.height - chart.padding.bottom}
                    />
                    <text className="dvh-reference-label dvh-reference-label-ptv" x={x + 3} y={chart.padding.top + 11}>
                      {doseGy} Gy Rx
                    </text>
                  </g>
                )
              })}

              {DVH_CONSTRAINT_LINES.filter((item) => item.doseGy <= dvhData.doseMaxGy).map((item) => {
                const x = chart.mapX(item.doseGy)
                return (
                  <g key={`constraint-${item.doseGy}-${item.label}`}>
                    <line
                      className="dvh-reference-line dvh-reference-line-oar"
                      x1={x}
                      y1={chart.padding.top}
                      x2={x}
                      y2={chart.height - chart.padding.bottom}
                    />
                    <text className="dvh-reference-label dvh-reference-label-oar" x={x + 3} y={chart.padding.top + 24}>
                      {item.label}
                    </text>
                  </g>
                )
              })}

              <line
                className="dvh-axis-line"
                x1={chart.padding.left}
                y1={chart.height - chart.padding.bottom}
                x2={chart.width - chart.padding.right}
                y2={chart.height - chart.padding.bottom}
              />
              <line
                className="dvh-axis-line"
                x1={chart.padding.left}
                y1={chart.padding.top}
                x2={chart.padding.left}
                y2={chart.height - chart.padding.bottom}
              />

              <text className="dvh-axis-title" x={chart.width / 2} y={chart.height - 2} textAnchor="middle">
                Dose (Gy)
              </text>
              <text
                className="dvh-axis-title"
                x={12}
                y={chart.height / 2}
                transform={`rotate(-90 12 ${chart.height / 2})`}
                textAnchor="middle"
              >
                Volume (%)
              </text>

              {drawCurves.map((curve) => {
                const isDashed = !curve.isTarget
                const dash = isDashed ? '8 5' : undefined
                return (
                  <g key={`dvh-path-${curve.roiName}`}>
                    <path
                      className="dvh-curve-underlay"
                      d={buildSvgPath(curve.points, chart.mapX, chart.mapY)}
                      strokeDasharray={dash}
                    />
                    <path
                      className={`dvh-curve ${curve.isTarget ? 'dvh-curve-target' : 'dvh-curve-oar'}`}
                      d={buildSvgPath(curve.points, chart.mapX, chart.mapY)}
                      stroke={curve.color}
                      strokeDasharray={dash}
                    />
                  </g>
                )
              })}

              {Number.isFinite(hoverDoseGy) && showCurves && (
                <line
                  className="dvh-crosshair"
                  x1={chart.mapX(hoverDoseGy)}
                  y1={chart.padding.top}
                  x2={chart.mapX(hoverDoseGy)}
                  y2={chart.height - chart.padding.bottom}
                />
              )}
              {Number.isFinite(hoverDoseGy) && showCurves && visibleCurves.map((curve) => {
                const volumePct = volumeAtDoseFromCurveBins(curve.volumePctByBin, hoverDoseGy, dvhData.doseMaxGy)
                return (
                  <circle
                    key={`dvh-hover-${curve.roiName}`}
                    className="dvh-crosshair-point"
                    cx={chart.mapX(hoverDoseGy)}
                    cy={chart.mapY(volumePct)}
                    r={2.8}
                    fill={curve.color}
                  />
                )
              })}
            </svg>

            {Number.isFinite(hoverDoseGy) && showCurves && (
              <div
                className="dvh-tooltip"
                style={{
                  left: `${clamp(
                    ((chart.mapX(hoverDoseGy) - chart.padding.left) / Math.max(chart.innerWidth, 1)) * 100,
                    2,
                    98
                  )}%`
                }}
              >
                <div className="dvh-tooltip-head">Dose {hoverDoseGy.toFixed(1)} Gy</div>
                {tooltipRows.map((row) => (
                  <div key={`dvh-tooltip-${row.roiName}`} className="dvh-tooltip-row">
                    <span className="dvh-swatch" style={{ backgroundColor: row.color }} aria-hidden="true" />
                    <span className="dvh-tooltip-name">{row.roiName}</span>
                    <span className="dvh-tooltip-value">{row.volumePct.toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="dvh-legend">
            {legendCurves.map((curve) => {
              const hidden = Boolean(hiddenByRoi[curve.roiName])
              const constraintStatus = getConstraintStatus(curve)
              const summaryLines = buildLegendSummaryLines(curve, constraintStatus)
              return (
                <button
                  key={`dvh-legend-${curve.roiName}`}
                  type="button"
                  className={`dvh-legend-item ${hidden ? 'is-hidden' : ''}`}
                  onClick={() => toggleCurveVisibility(curve.roiName)}
                  aria-pressed={!hidden}
                >
                  <div className="dvh-legend-top">
                    <span className="dvh-swatch" style={{ backgroundColor: curve.color }} aria-hidden="true" />
                    <span className="dvh-legend-name">{curve.roiName}</span>
                    <span className={`dvh-curve-kind ${curve.isTarget ? 'target' : 'oar'}`}>
                      {curve.isTarget ? 'Target' : 'OAR'}
                    </span>
                  </div>
                  <div className="dvh-legend-simple">
                    {summaryLines.map((line, idx) => (
                      <div key={`${curve.roiName}-summary-${idx}`} className="dvh-legend-line">
                        {line}
                      </div>
                    ))}
                  </div>
                </button>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}

function VolumeViewer({
  ctVolume,
  ctStats,
  doseVolume,
  doseStats,
  shape,
  files = [],
  ctWindowPreset = DEFAULT_CT_WINDOW_PRESET,
  doseSourceType = 'none',
  doseSourceLabel = '',
}) {
  const [roiVoxelIndices, setRoiVoxelIndices] = useState({})
  const [roiLoading, setRoiLoading] = useState(false)
  const [roiLoadError, setRoiLoadError] = useState('')
  const [voxelSpacingMm, setVoxelSpacingMm] = useState([1, 1, 1])
  const doseScaleMaxGy = useMemo(
    () => (Number.isFinite(doseStats?.max) ? Math.max(doseStats.max, 0) : 0),
    [doseStats]
  )
  const totalVoxels = useMemo(() => shape[0] * shape[1] * shape[2], [shape])
  const doseScaleMarkings = useMemo(() => {
    const stopCount = 7
    return Array.from({ length: stopCount }, (_, idx) => {
      const ratio = idx / (stopCount - 1)
      return {
        ratio,
        valueGy: doseScaleMaxGy * ratio
      }
    })
  }, [doseScaleMaxGy])

  useEffect(() => {
    let cancelled = false

    async function loadRoiMasksForDvh() {
      if (!Array.isArray(files) || files.length === 0) {
        setRoiVoxelIndices({})
        setRoiLoadError('')
        setRoiLoading(false)
        setVoxelSpacingMm([1, 1, 1])
        return
      }

      const csvFilesByBaseName = new Map()
      for (let i = 0; i < files.length; i += 1) {
        const file = files[i]
        const base = toBaseNameLower(file?.webkitRelativePath || file?.name)
        if (!base.endsWith('.csv')) continue
        csvFilesByBaseName.set(base, file)
      }

      const spacingFile = csvFilesByBaseName.get('voxel_dimensions.csv')
      if (spacingFile) {
        try {
          const spacingText = await spacingFile.text()
          if (cancelled) return
          setVoxelSpacingMm(parseVoxelSpacingMmFromText(spacingText))
        } catch {
          if (cancelled) return
          setVoxelSpacingMm([1, 1, 1])
        }
      } else {
        setVoxelSpacingMm([1, 1, 1])
      }

      const roiNamesPresent = ALL_ROI_NAMES.filter((roiName) => {
        return csvFilesByBaseName.has(`${roiName.toLowerCase()}.csv`)
      })
      if (roiNamesPresent.length === 0) {
        setRoiVoxelIndices({})
        setRoiLoadError('')
        setRoiLoading(false)
        return
      }

      setRoiLoading(true)
      setRoiLoadError('')
      try {
        const parsed = await Promise.all(roiNamesPresent.map(async (roiName) => {
          const roiFile = csvFilesByBaseName.get(`${roiName.toLowerCase()}.csv`)
          const text = await roiFile.text()
          const sparse = parseSparseCsvText(text, { fillValue: 1 })
          const rawIndices = sparse.indices || []
          const compact = new Int32Array(rawIndices.length)
          let writeCount = 0
          for (let idx = 0; idx < rawIndices.length; idx += 1) {
            const voxelIndex = Number(rawIndices[idx])
            if (!Number.isFinite(voxelIndex) || voxelIndex < 0 || voxelIndex >= totalVoxels) continue
            compact[writeCount] = voxelIndex
            writeCount += 1
          }
          const roiIndices = writeCount === compact.length ? compact : compact.slice(0, writeCount)
          return [roiName, roiIndices]
        }))

        if (cancelled) return
        const nextRoiVoxelIndices = {}
        for (let i = 0; i < parsed.length; i += 1) {
          const [roiName, roiIndices] = parsed[i]
          if (roiIndices.length > 0) {
            nextRoiVoxelIndices[roiName] = roiIndices
          }
        }
        setRoiVoxelIndices(nextRoiVoxelIndices)
        setRoiLoadError('')
      } catch (error) {
        if (cancelled) return
        setRoiVoxelIndices({})
        setRoiLoadError(error?.message || 'Could not load ROI masks for DVH.')
      } finally {
        if (!cancelled) {
          setRoiLoading(false)
        }
      }
    }

    loadRoiMasksForDvh()
    return () => {
      cancelled = true
    }
  }, [files, totalVoxels])

  return (
    <div className="viewer-mode-shell">
      <div className="viewer-topbar viewer-topbar-with-scale viewer-scale-row">
        {doseScaleMaxGy > 0 && (
          <div className="dose-scale-wrap dose-scale-inline">
            <div className="dose-scale-title">Dose Color Scale (Gy)</div>
            <div className="dose-scale-bar" />
            <div className="dose-scale-ticks" aria-hidden="true">
              {doseScaleMarkings.map((mark) => (
                <span
                  key={`dose-tick-${mark.ratio.toFixed(3)}`}
                  className="dose-scale-tick"
                  style={{ left: `${mark.ratio * 100}%` }}
                />
              ))}
            </div>
            <div className="dose-scale-labels">
              {doseScaleMarkings.map((mark) => (
                <span
                  key={`dose-label-${mark.ratio.toFixed(3)}`}
                  style={{ left: `${mark.ratio * 100}%` }}
                >
                  {mark.valueGy.toFixed(1)} Gy
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      <CanvasVolumeViewer
        ctVolume={ctVolume}
        ctStats={ctStats}
        doseVolume={doseVolume}
        doseStats={doseStats}
        shape={shape}
        ctWindowPreset={ctWindowPreset}
      />

      {ctVolume && (
        <DvhCurvePanel
          doseVolume={doseVolume}
          doseStats={doseStats}
          roiVoxelIndices={roiVoxelIndices}
          roiLoading={roiLoading}
          roiLoadError={roiLoadError}
          voxelSpacingMm={voxelSpacingMm}
          doseSourceType={doseSourceType}
          doseSourceLabel={doseSourceLabel}
        />
      )}
    </div>
  )
}

export default VolumeViewer
