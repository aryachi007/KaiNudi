// Exact 1-to-1 landmark extraction matching ml/feature_spec.json (T=60, F=258):
// - pose:       33 * 4 [x, y, z, visibility] -> [0..131]
// - left_hand:  21 * 3 [x, y, z]             -> [132..194]
// - right_hand: 21 * 3 [x, y, z]             -> [195..257]

export const SEQUENCE_LENGTH = 60
export const FEATURE_DIM = 258
export const POSE_COUNT = 33
export const HAND_COUNT = 21

export function unwrapLandmarks(raw) {
  if (!raw || raw.length === 0) return null
  return Array.isArray(raw[0]) ? raw[0] : raw
}

export function extractFrame258WithStats(result) {
  const vec = new Array(FEATURE_DIM).fill(0)

  const pose = result?.poseLandmarks?.[0] ?? unwrapLandmarks(result?.poseLandmarks)
  const hasPose = Boolean(pose && pose.length >= POSE_COUNT)
  if (hasPose) {
    for (let i = 0; i < POSE_COUNT; i++) {
      const lm = pose[i]
      const base = i * 4
      vec[base] = lm.x ?? 0
      vec[base + 1] = lm.y ?? 0
      vec[base + 2] = lm.z ?? 0
      vec[base + 3] = lm.visibility ?? 0
    }
  }

  const leftHand = result?.leftHandLandmarks?.[0] ?? unwrapLandmarks(result?.leftHandLandmarks)
  const hasLeftHand = Boolean(leftHand && leftHand.length >= HAND_COUNT)
  if (hasLeftHand) {
    for (let i = 0; i < HAND_COUNT; i++) {
      const lm = leftHand[i]
      const base = 132 + i * 3
      vec[base] = lm.x ?? 0
      vec[base + 1] = lm.y ?? 0
      vec[base + 2] = lm.z ?? 0
    }
  }

  const rightHand = result?.rightHandLandmarks?.[0] ?? unwrapLandmarks(result?.rightHandLandmarks)
  const hasRightHand = Boolean(rightHand && rightHand.length >= HAND_COUNT)
  if (hasRightHand) {
    for (let i = 0; i < HAND_COUNT; i++) {
      const lm = rightHand[i]
      const base = 195 + i * 3
      vec[base] = lm.x ?? 0
      vec[base + 1] = lm.y ?? 0
      vec[base + 2] = lm.z ?? 0
    }
  }

  let nonZeroCount = 0
  for (let i = 0; i < FEATURE_DIM; i++) {
    if (Math.abs(vec[i]) > 1e-8) nonZeroCount++
  }

  return { vec, hasPose, hasLeftHand, hasRightHand, nonZeroCount }
}

export function extractFrame258(result) {
  return extractFrame258WithStats(result).vec
}

export function summarizeSequenceStats(sequence) {
  let totalNonZero = 0
  let poseFrames = 0
  let leftHandFrames = 0
  let rightHandFrames = 0

  for (const frame of sequence) {
    let framePose = false
    let frameLh = false
    let frameRh = false
    for (let i = 0; i < FEATURE_DIM; i++) {
      if (Math.abs(frame[i]) > 1e-8) {
        totalNonZero++
        if (i < 132) framePose = true
        else if (i < 195) frameLh = true
        else frameRh = true
      }
    }
    if (framePose) poseFrames++
    if (frameLh) leftHandFrames++
    if (frameRh) rightHandFrames++
  }

  return {
    frames: sequence.length,
    totalFloats: sequence.length * FEATURE_DIM,
    totalNonZero,
    poseFrames,
    leftHandFrames,
    rightHandFrames,
  }
}

const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
]

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]

function drawSkeleton(ctx, lms, connections, width, height, lineColor, dotColor, radius = 3) {
  if (!lms || lms.length === 0) return

  ctx.strokeStyle = lineColor
  ctx.lineWidth = 2
  for (const [a, b] of connections) {
    if (a < lms.length && b < lms.length) {
      ctx.beginPath()
      ctx.moveTo(lms[a].x * width, lms[a].y * height)
      ctx.lineTo(lms[b].x * width, lms[b].y * height)
      ctx.stroke()
    }
  }

  ctx.fillStyle = dotColor
  for (let i = 0; i < lms.length; i++) {
    ctx.beginPath()
    ctx.arc(lms[i].x * width, lms[i].y * height, radius, 0, Math.PI * 2)
    ctx.fill()
  }
}

export function drawHolisticOverlay(canvas, result) {
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  const { width, height } = canvas
  ctx.clearRect(0, 0, width, height)
  if (!result) return

  const face = result?.faceLandmarks?.[0] ?? unwrapLandmarks(result.faceLandmarks)
  if (face && face.length > 0) {
    ctx.fillStyle = '#FFFFFF'
    for (let i = 0; i < face.length; i += 4) {
      ctx.beginPath()
      ctx.arc(face[i].x * width, face[i].y * height, 1.4, 0, Math.PI * 2)
      ctx.fill()
    }
  }

  const pose = result?.poseLandmarks?.[0] ?? unwrapLandmarks(result.poseLandmarks)
  drawSkeleton(ctx, pose, POSE_CONNECTIONS, width, height, '#2563EB', '#FFFFFF', 4)

  const leftHand = result?.leftHandLandmarks?.[0] ?? unwrapLandmarks(result.leftHandLandmarks)
  drawSkeleton(ctx, leftHand, HAND_CONNECTIONS, width, height, '#FFE800', '#FFE800', 4)

  const rightHand = result?.rightHandLandmarks?.[0] ?? unwrapLandmarks(result.rightHandLandmarks)
  drawSkeleton(ctx, rightHand, HAND_CONNECTIONS, width, height, '#FF5C00', '#FF5C00', 4)
}
