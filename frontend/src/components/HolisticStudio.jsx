import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { FilesetResolver, HolisticLandmarker } from '@mediapipe/tasks-vision'
import {
  Camera,
  CameraOff,
  FlaskConical,
  Hand,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  Sliders,
} from 'lucide-react'
import {
  calibrateSign,
  fetchLabels,
  fetchSampleSequenceDetail,
  fetchSampleSequences,
  resetModel,
} from '../lib/api'
import { cn } from '../utils/cn'
import {
  drawHolisticOverlay,
  extractFrame258WithStats,
  SEQUENCE_LENGTH,
  summarizeSequenceStats,
} from '../utils/keypoints'

const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm'
const HOLISTIC_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task'

const BASE_SIGN_HINTS = {
  'Hi, thank you!': {
    chain: 'HI → THANKS',
    hint: 'Right-hand wave at head height → both hands chest-outward',
  },
  'Hi, I am cycling.': {
    chain: 'HI → CYCLING',
    hint: 'Right-hand wave → both hands pedaling circles at chest',
  },
  'Thank you for the fish.': {
    chain: 'THANKS → FISH',
    hint: 'Both hands chest-outward → both hands close together swimming',
  },
  'Hi, look at the plane.': {
    chain: 'HI → PLANE',
    hint: 'Right-hand wave → right hand sweeping across chest',
  },
  'I saw a cow while cycling.': {
    chain: 'CYCLING → COW',
    hint: 'Both hands pedaling → both hands high near temples (horns)',
  },
  'Hi, look at the fish.': {
    chain: 'HI → FISH',
    hint: 'Right-hand wave → both hands close together swimming',
  },
  'Thank you, have a safe flight.': {
    chain: 'THANKS → PLANE',
    hint: 'Both hands chest-outward → right hand sweeping across chest',
  },
  'There is a cow and a fish.': {
    chain: 'COW → FISH',
    hint: 'Both hands near temples (horns) → both hands together swimming',
  },
}

export default function HolisticStudio({ onSequenceReady, busy }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const landmarkerRef = useRef(null)
  const rafRef = useRef(null)
  const streamRef = useRef(null)
  const marqueeTrackRef = useRef(null)

  const captureModeRef = useRef(null) // null | 'sign' | 'calibrate'
  const bufferRef = useRef([])
  const lastVideoTimeRef = useRef(-1)
  const lastTsMsRef = useRef(0)
  const onSequenceReadyRef = useRef(onSequenceReady)
  onSequenceReadyRef.current = onSequenceReady

  const [cameraOn, setCameraOn] = useState(false)
  const [modelReady, setModelReady] = useState(false)
  const [modelLoading, setModelLoading] = useState(false)
  const [captureMode, setCaptureMode] = useState(null)
  const [capturedCount, setCapturedCount] = useState(0)
  const [webcamError, setWebcamError] = useState('')
  const [mirrorAlign, setMirrorAlign] = useState(false)
  const mirrorAlignRef = useRef(false)
  mirrorAlignRef.current = mirrorAlign

  const [trackingFlags, setTrackingFlags] = useState({
    hasPose: false,
    hasLeftHand: false,
    hasRightHand: false,
  })

  const [samples, setSamples] = useState([])
  const [selectedSample, setSelectedSample] = useState('')
  const [loadingSample, setLoadingSample] = useState(false)

  const [labels, setLabels] = useState(Object.keys(BASE_SIGN_HINTS))
  const [customLabels, setCustomLabels] = useState([])
  const [newLabelInput, setNewLabelInput] = useState('')
  const [calibrating, setCalibrating] = useState(false)
  const [calibrationStatus, setCalibrationStatus] = useState('')

  const newLabelInputRef = useRef(newLabelInput)
  newLabelInputRef.current = newLabelInput

  // Isolated GSAP marquee ticker (never interferes with MediaPipe rAF or React renders)
  useEffect(() => {
    const track = marqueeTrackRef.current
    if (!track) return
    const ctx = gsap.context(() => {
      gsap.set(track, { xPercent: 0 })
      gsap.to(track, {
        xPercent: -50,
        duration: 14,
        repeat: -1,
        ease: 'none',
      })
    }, marqueeTrackRef)
    return () => ctx.revert()
  }, [])

  const loadMetadata = async () => {
    try {
      const [sampleData, labelsData] = await Promise.all([
        fetchSampleSequences(),
        fetchLabels().catch(() => null),
      ])
      const list = sampleData.samples || []
      setSamples(list)
      if (list.length > 0 && !selectedSample) {
        setSelectedSample(list[0].filename)
      }
      const loadedLabels = labelsData?.labels || sampleData?.labels
      if (Array.isArray(loadedLabels) && loadedLabels.length > 0) {
        setLabels(loadedLabels)
      }
      if (Array.isArray(labelsData?.custom_labels)) {
        setCustomLabels(labelsData.custom_labels)
      }
    } catch {
      // backend might still be starting
    }
  }

  useEffect(() => {
    loadMetadata()
    return () => {
      stopCamera()
      if (landmarkerRef.current) {
        landmarkerRef.current.close?.()
        landmarkerRef.current = null
      }
    }
  }, [])

  const initHolistic = async () => {
    if (landmarkerRef.current) return landmarkerRef.current
    setModelLoading(true)
    try {
      const vision = await FilesetResolver.forVisionTasks(WASM_URL)
      let landmarker
      try {
        landmarker = await HolisticLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HOLISTIC_MODEL_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
        })
      } catch (gpuErr) {
        console.warn('HolisticLandmarker GPU delegate unavailable, falling back to CPU:', gpuErr)
        landmarker = await HolisticLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HOLISTIC_MODEL_URL,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
        })
      }
      landmarkerRef.current = landmarker
      setModelReady(true)
      return landmarker
    } catch (err) {
      console.error('Failed to initialize HolisticLandmarker:', err)
      setWebcamError(err.message || 'Failed to load MediaPipe HolisticLandmarker.')
      throw err
    } finally {
      setModelLoading(false)
    }
  }

  const handleFinishCalibration = async (finalSeq, targetLabel) => {
    setCalibrating(true)
    setCalibrationStatus(`TEACHING "${targetLabel}" (PYTORCH HEAD SURGERY + 15 EPOCHS)...`)
    try {
      const res = await calibrateSign({
        keypoints: finalSeq,
        new_label: targetLabel,
        epochs: 15,
        mirror: mirrorAlignRef.current,
      })
      if (Array.isArray(res.labels)) {
        setLabels(res.labels)
      }
      await loadMetadata()
      setNewLabelInput('')
      const post = res.post_calibration_prediction
      const tag = res.is_new_class ? 'ADDED NEW CLASS' : 'CALIBRATED CLASS'
      setCalibrationStatus(
        `${tag} "${res.label}" (${res.num_classes} TOTAL) IN ${res.elapsed_ms} MS // REPLAY ACC: ${(res.replay_accuracy * 100).toFixed(1)}% // POST: ${post?.recognized_text} (${(post?.confidence * 100).toFixed(1)}%)`
      )
    } catch (err) {
      setCalibrationStatus(`CALIBRATION ERR: ${err.message}`)
    } finally {
      setCalibrating(false)
    }
  }

  const handleResetModel = async () => {
    setCalibrating(true)
    setCalibrationStatus('RESTORING BASE 8-CLASS WEIGHTS & CLEARING CUSTOM LABELS...')
    try {
      const res = await resetModel()
      if (Array.isArray(res.labels)) {
        setLabels(res.labels)
      }
      setCustomLabels([])
      await loadMetadata()
      setCalibrationStatus(res.message || 'MODEL RESET TO BASE 8 CLASSES.')
    } catch (err) {
      setCalibrationStatus(`RESET ERR: ${err.message}`)
    } finally {
      setCalibrating(false)
    }
  }

  const processHolisticResult = (result) => {
    const canvas = canvasRef.current
    const video = videoRef.current
    if (canvas && video && video.videoWidth > 0) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }
      drawHolisticOverlay(canvas, result)
    }

    const { vec, hasPose, hasLeftHand, hasRightHand } = extractFrame258WithStats(result)
    setTrackingFlags({ hasPose, hasLeftHand, hasRightHand })

    if (captureModeRef.current) {
      bufferRef.current.push(vec)
      const count = bufferRef.current.length
      setCapturedCount(count)

      if (count >= SEQUENCE_LENGTH) {
        const finalSeq = bufferRef.current.slice(0, SEQUENCE_LENGTH)
        const modeDone = captureModeRef.current
        captureModeRef.current = null
        setCaptureMode(null)
        bufferRef.current = []

        const stats = summarizeSequenceStats(finalSeq)
        console.info('[HolisticStudio] Captured 60x258 webcam sequence:', {
          mode: modeDone,
          mirrorAlign: mirrorAlignRef.current,
          ...stats,
          pose11_LShoulder: finalSeq[0].slice(44, 48),
          pose12_RShoulder: finalSeq[0].slice(48, 52),
          leftHand0: finalSeq[0].slice(132, 135),
          rightHand0: finalSeq[0].slice(195, 198),
        })

        if (modeDone === 'calibrate') {
          handleFinishCalibration(finalSeq, newLabelInputRef.current)
        } else {
          onSequenceReadyRef.current?.(finalSeq, {
            source: 'webcam',
            stats,
            mirror: mirrorAlignRef.current,
          })
        }
      }
    }
  }

  const startLoop = () => {
    const step = () => {
      const video = videoRef.current
      const landmarker = landmarkerRef.current
      if (video && landmarker && video.readyState >= 2) {
        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime
          const nowMs = Math.round(performance.now())
          const ts = nowMs > lastTsMsRef.current ? nowMs : lastTsMsRef.current + 1
          lastTsMsRef.current = ts
          try {
            landmarker.detectForVideo(video, ts, processHolisticResult)
          } catch (err) {
            console.warn('[HolisticStudio] detectForVideo error:', err)
          }
        }
      }
      rafRef.current = requestAnimationFrame(step)
    }
    rafRef.current = requestAnimationFrame(step)
  }

  const startCamera = async () => {
    setWebcamError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 960, height: 540, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraOn(true)
      await initHolistic()
      startLoop()
    } catch (err) {
      setWebcamError(err.message || 'Unable to access webcam.')
      stopCamera()
    }
  }

  const stopCamera = () => {
    captureModeRef.current = null
    setCaptureMode(null)
    setCapturedCount(0)
    setTrackingFlags({ hasPose: false, hasLeftHand: false, hasRightHand: false })
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    const canvas = canvasRef.current
    if (canvas) {
      const ctx = canvas.getContext('2d')
      ctx?.clearRect(0, 0, canvas.width, canvas.height)
    }
    setCameraOn(false)
  }

  const startCapture = (mode) => {
    if (!cameraOn || !modelReady || busy || calibrating || captureModeRef.current) return
    if (mode === 'calibrate' && !newLabelInput.trim()) {
      setCalibrationStatus('TYPE A NEW OR EXISTING SIGN MEANING BEFORE RECORDING.')
      return
    }
    bufferRef.current = []
    setCapturedCount(0)
    captureModeRef.current = mode
    setCaptureMode(mode)
  }

  const handleRunSample = async () => {
    if (!selectedSample || busy) return
    setLoadingSample(true)
    try {
      const detail = await fetchSampleSequenceDetail(selectedSample)
      const meta = samples.find((s) => s.filename === selectedSample)
      await onSequenceReadyRef.current?.(detail.keypoints, {
        source: 'sample',
        filename: selectedSample,
        true_label: meta?.true_label,
      })
    } finally {
      setLoadingSample(false)
    }
  }

  const tickerSegment = cameraOn
    ? ` [ TRACKING ACTIVE // FPS: 60 // MODEL: TRANSFORMER (${labels.length} CLASSES) // T=60 F=258 ] `
    : ` [ CAMERA STANDBY // MODEL: TRANSFORMER (${labels.length} CLASSES) // READY FOR CAPTURE ] `

  return (
    <section className="nb-panel flex flex-col gap-4 border-[3px] border-black bg-[#F4F4F0] p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
      {/* Studio Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-black bg-white p-3 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
        <div>
          <div className="font-mono text-[10px] font-bold uppercase tracking-widest text-neutral-600">
            [02 // VISION STAGE]
          </div>
          <h2 className="flex items-center gap-2 font-display text-base font-bold uppercase text-black">
            <Radio
              className={cn(
                'h-4 w-4 stroke-[2.5]',
                cameraOn ? 'text-[#FF5C00] animate-pulse' : 'text-black'
              )}
            />
            Holistic Landmark Studio
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="nb-btn-sm inline-flex cursor-pointer items-center gap-1.5 bg-white px-2.5 py-1.5 font-mono text-[11px] font-bold uppercase text-black hover:bg-[#FFE800]">
            <input
              type="checkbox"
              checked={mirrorAlign}
              onChange={(e) => setMirrorAlign(e.target.checked)}
              className="h-3.5 w-3.5 accent-black"
            />
            Swap L/R Hands
          </label>

          <button
            type="button"
            onClick={cameraOn ? stopCamera : startCamera}
            className={cn(
              'nb-btn-sm inline-flex items-center gap-2 px-3.5 py-1.5 text-xs uppercase tracking-wider',
              cameraOn ? 'bg-[#FF5C00] text-white' : 'bg-[#FFE800] text-black'
            )}
          >
            {cameraOn ? (
              <CameraOff className="h-4 w-4 stroke-[2.5]" />
            ) : (
              <Camera className="h-4 w-4 stroke-[2.5]" />
            )}
            {cameraOn ? 'Stop Camera' : 'Enable Webcam'}
          </button>
        </div>
      </div>

      {/* Heavy Yellow-Framed Vision Stage + Marquee Ticker */}
      <div
        data-cursor="stage"
        className="border-[3px] border-black bg-[#FFE800] p-2.5 shadow-[6px_6px_0px_0px_rgba(0,0,0,1)]"
      >
        {/* Top Brutalist GSAP Marquee Ticker */}
        <div className="overflow-hidden border-[3px] border-b-0 border-black bg-black py-1.5 text-[#FFE800]">
          <div
            ref={marqueeTrackRef}
            className="flex w-max whitespace-nowrap font-mono text-[11px] font-bold uppercase tracking-widest"
          >
            <span>{tickerSegment.repeat(4)}</span>
            <span>{tickerSegment.repeat(4)}</span>
          </div>
        </div>

        <div className="relative aspect-video w-full overflow-hidden border-[3px] border-black bg-black">
          <video
            ref={videoRef}
            playsInline
            muted
            className="h-full w-full object-cover -scale-x-100"
          />
          <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full object-cover -scale-x-100"
          />

          {cameraOn && modelReady && (
            <div className="absolute top-3 right-3 flex gap-1.5 font-mono text-[11px] font-bold">
              <span
                className={cn(
                  'border-2 border-black px-2 py-0.5',
                  trackingFlags.hasPose ? 'bg-[#2563EB] text-white' : 'bg-white text-neutral-500'
                )}
              >
                POSE {trackingFlags.hasPose ? 'OK' : '--'}
              </span>
              <span
                className={cn(
                  'border-2 border-black px-2 py-0.5',
                  trackingFlags.hasLeftHand
                    ? 'bg-[#FFE800] text-black'
                    : 'bg-white text-neutral-500'
                )}
              >
                L-HAND {trackingFlags.hasLeftHand ? 'OK' : '--'}
              </span>
              <span
                className={cn(
                  'border-2 border-black px-2 py-0.5',
                  trackingFlags.hasRightHand
                    ? 'bg-[#FF5C00] text-white'
                    : 'bg-white text-neutral-500'
                )}
              >
                R-HAND {trackingFlags.hasRightHand ? 'OK' : '--'}
              </span>
            </div>
          )}

          {!cameraOn && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#141414] p-6 text-center">
              <div className="border-[3px] border-black bg-[#FFE800] p-3 text-black shadow-[4px_4px_0px_0px_rgba(255,255,255,0.2)]">
                <Camera className="h-8 w-8 stroke-[2.5]" />
              </div>
              <p className="mt-1 font-display text-sm font-bold uppercase text-white">
                Webcam Feed Offline
              </p>
              <p className="max-w-sm font-mono text-xs text-neutral-300">
                ENABLE WEBCAM FOR LIVE SIGNING OR RUN A HELD-OUT .NPY TEST SEQUENCE BELOW
              </p>
              {webcamError && (
                <p className="border-2 border-black bg-[#FF5C00] px-2 py-1 font-mono text-xs font-bold text-white">
                  {webcamError}
                </p>
              )}
            </div>
          )}

          {modelLoading && (
            <div className="absolute top-3 left-3 border-2 border-black bg-[#FFE800] px-3 py-1.5 font-mono text-xs font-bold uppercase text-black">
              LOADING HOLISTIC WASM...
            </div>
          )}

          {captureMode && (
            <div className="absolute inset-x-3 bottom-3 border-[3px] border-black bg-white p-3 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
              <div className="mb-1.5 flex items-center justify-between font-mono text-xs font-bold uppercase text-black">
                <span>
                  {captureMode === 'calibrate'
                    ? `TEACHING SIGN: "${newLabelInput.trim()}"`
                    : 'CAPTURING 60-FRAME SEQUENCE'}
                </span>
                <span className="border border-black bg-[#FFE800] px-1.5 py-0.5">
                  {capturedCount} / {SEQUENCE_LENGTH}
                </span>
              </div>
              <div className="h-3.5 w-full border-2 border-black bg-[#F4F4F0]">
                <div
                  className={cn(
                    'h-full transition-all duration-75',
                    captureMode === 'calibrate' ? 'bg-[#FF5C00]' : 'bg-[#2563EB]'
                  )}
                  style={{ width: `${Math.min(100, (capturedCount / SEQUENCE_LENGTH) * 100)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Primary Action Button */}
      <button
        type="button"
        disabled={!cameraOn || !modelReady || Boolean(captureMode) || busy || calibrating}
        onClick={() => startCapture('sign')}
        className="nb-btn flex w-full items-center justify-center gap-2 bg-[#2563EB] px-4 py-3.5 text-sm uppercase tracking-wider text-white hover:bg-[#1d4ed8]"
      >
        <Play className="h-4 w-4 fill-current" />
        {captureMode === 'sign'
          ? `SIGNING (${capturedCount}/${SEQUENCE_LENGTH})...`
          : busy
            ? 'TRANSLATING SIGN...'
            : 'START SIGNING (60 FRAMES)'}
      </button>

      {/* Dynamic Custom Calibration + Reset Model Block */}
      <div className="nb-card p-3.5">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 font-display text-xs font-bold uppercase text-black">
            <Sliders className="h-4 w-4 stroke-[2.5] text-[#FF5C00]" />
            Teach New or Existing Sign (Dynamic Expansion)
          </span>
          <button
            type="button"
            disabled={calibrating || busy || Boolean(captureMode)}
            onClick={handleResetModel}
            className="nb-btn-sm inline-flex items-center gap-1 bg-white px-2.5 py-1 text-[11px] uppercase text-black hover:bg-[#FFE800]"
          >
            <RotateCcw className="h-3 w-3 stroke-[2.5]" />
            Reset Model
          </button>
        </div>

        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={newLabelInput}
            onChange={(e) => setNewLabelInput(e.target.value)}
            placeholder="Type new sign meaning..."
            className="nb-input min-w-0 flex-1 px-3 py-2 font-mono text-xs font-bold"
          />
          <button
            type="button"
            disabled={
              !cameraOn ||
              !modelReady ||
              !newLabelInput.trim() ||
              Boolean(captureMode) ||
              busy ||
              calibrating
            }
            onClick={() => startCapture('calibrate')}
            className="nb-btn-sm shrink-0 bg-[#FF5C00] px-4 py-2 text-xs uppercase text-white hover:bg-[#e55200]"
          >
            {captureMode === 'calibrate'
              ? `REC ${capturedCount}/${SEQUENCE_LENGTH}`
              : calibrating
                ? 'TRAINING...'
                : 'Record & Calibrate'}
          </button>
        </div>

        <p className="mt-1.5 font-mono text-[10px] text-neutral-700">
          TYPE ANY NEW SENTENCE (E.G. &quot;NICE TO MEET YOU!&quot;) OR CLICK AN EXISTING SIGN BELOW TO PREFILL &amp; REFINE.
        </p>

        {calibrationStatus && (
          <p className="mt-2.5 border-2 border-black bg-[#FFE800] px-2.5 py-1.5 font-mono text-[11px] font-bold text-black">
            {calibrationStatus}
          </p>
        )}
      </div>

      {/* Chunky 1-Click Sample Sequence Block */}
      <div className="nb-card p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-display text-xs font-bold uppercase text-black">
            <FlaskConical className="h-4 w-4 stroke-[2.5] text-[#2563EB]" />
            Load Sample Test Sequence (1-Click Demo)
          </span>
          <button
            type="button"
            onClick={loadMetadata}
            title="Refresh samples & labels"
            className="nb-btn-sm bg-white p-1 text-black hover:bg-[#FFE800]"
          >
            <RefreshCw className="h-3.5 w-3.5 stroke-[2.5]" />
          </button>
        </div>
        <div className="flex flex-col gap-2 sm:flex-row">
          <select
            value={selectedSample}
            onChange={(e) => setSelectedSample(e.target.value)}
            className="nb-input min-w-0 flex-1 px-3 py-2 font-mono text-xs font-medium"
          >
            {samples.length === 0 ? (
              <option value="">No samples loaded (start backend)</option>
            ) : (
              samples.map((s) => (
                <option key={s.filename} value={s.filename}>
                  {s.true_label ? `${s.true_label} (${s.filename})` : s.filename}
                </option>
              ))
            )}
          </select>
          <button
            type="button"
            disabled={!selectedSample || busy || loadingSample}
            onClick={handleRunSample}
            className="nb-btn-sm shrink-0 bg-[#FFE800] px-4 py-2 text-xs uppercase text-black hover:bg-[#f5de00]"
          >
            {loadingSample ? 'LOADING...' : 'Test Sample'}
          </button>
        </div>
      </div>

      {/* Dynamic Supported ISL Signs Reference Card */}
      <div className="nb-card p-3.5">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 font-display text-xs font-bold uppercase text-black">
            <Hand className="h-4 w-4 stroke-[2.5] text-[#2563EB]" />
            Supported ISL Signs ({labels.length} Learned Sentences)
          </span>
          {customLabels.length > 0 && (
            <span className="border-2 border-black bg-[#FF5C00] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
              +{customLabels.length} CUSTOM
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {labels.map((sentence, idx) => {
            const baseInfo = BASE_SIGN_HINTS[sentence]
            const isCustom = !baseInfo
            return (
              <button
                key={`${sentence}-${idx}`}
                type="button"
                onClick={() => setNewLabelInput(sentence)}
                title="Click to prefill calibration input"
                className={cn(
                  'border-2 border-black px-2.5 py-2 text-left text-[11px] transition hover:bg-[#FFE800]/30',
                  isCustom ? 'bg-[#FFE800]/45' : 'bg-[#F4F4F0]'
                )}
              >
                <div className="flex items-center justify-between gap-1 font-display font-bold text-black">
                  <span className="truncate">
                    {idx + 1}. {sentence}
                  </span>
                  <span
                    className={cn(
                      'shrink-0 border border-black px-1.5 py-0.5 font-mono text-[9px] font-bold',
                      isCustom ? 'bg-[#2563EB] text-white' : 'bg-[#FFE800] text-black'
                    )}
                  >
                    {baseInfo ? baseInfo.chain : 'CUSTOM // LIVE'}
                  </span>
                </div>
                <p className="mt-1 text-[10px] leading-snug text-neutral-800">
                  {baseInfo
                    ? baseInfo.hint
                    : 'Custom gesture taught via live webcam calibration'}
                </p>
              </button>
            )
          })}
        </div>
      </div>
    </section>
  )
}
