import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { Activity, BarChart3, Clock, Target, X } from 'lucide-react'
import { fetchMetrics } from '../lib/api'

export default function MetricsModal({ open, onClose }) {
  const [metrics, setMetrics] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const dialogRef = useRef(null)

  useEffect(() => {
    if (!open) return
    setLoading(true)
    setError('')
    fetchMetrics()
      .then(setMetrics)
      .catch((err) => setError(err.message || 'Failed to load metrics.'))
      .finally(() => setLoading(false))
  }, [open])

  useEffect(() => {
    if (!open || !dialogRef.current) return
    const ctx = gsap.context(() => {
      gsap.fromTo(
        dialogRef.current,
        { y: 24, scale: 0.97, opacity: 0 },
        { y: 0, scale: 1, opacity: 1, duration: 0.22, ease: 'power3.out' }
      )
    }, dialogRef)
    return () => ctx.revert()
  }, [open])

  if (!open) return null

  const labels = metrics?.labels || []
  const cm = metrics?.confusion_matrix || []
  const maxCell = cm.reduce((acc, row) => Math.max(acc, ...row), 1)

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div
        ref={dialogRef}
        className="max-h-[90vh] w-full max-w-4xl overflow-y-auto border-[4px] border-black bg-[#F4F4F0] shadow-[8px_8px_0px_0px_rgba(0,0,0,1)]"
      >
        {/* Retro Warning Header Strip */}
        <div className="sticky top-0 z-10 flex items-center justify-between border-b-[4px] border-black bg-[#FFE800] px-5 py-3.5 text-black">
          <div className="flex items-center gap-3">
            <div className="border-2 border-black bg-black p-1.5 text-[#FFE800]">
              <BarChart3 className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-display text-lg font-bold uppercase tracking-tight">
                MODEL EVALUATION // TELEMETRY REPORT
              </h2>
              <p className="font-mono text-[11px] font-bold text-black">
                HELD-OUT CONTINUOUS TEST SET ({metrics?.num_test_sequences ?? '—'} SEQUENCES // T=60 F=258)
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="nb-btn-sm bg-white p-1.5 text-black hover:bg-[#FF5C00] hover:text-white"
          >
            <X className="h-4 w-4 stroke-[3]" />
          </button>
        </div>

        <div className="p-6">
          {loading && (
            <div className="border-[3px] border-black bg-white py-12 text-center font-mono text-sm font-bold uppercase">
              LOADING METRICS FROM /API/V1/METRICS...
            </div>
          )}

          {error && (
            <div className="border-[3px] border-black bg-[#FF5C00] p-4 font-mono text-sm font-bold text-white">
              ERR: {error}
            </div>
          )}

          {metrics && !loading && (
            <div className="space-y-6">
              {/* KPI Blocks */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="border-[3px] border-black bg-[#FFE800] p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                  <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase text-black">
                    <Target className="h-4 w-4 stroke-[2.5]" />
                    Top-1 Accuracy
                  </div>
                  <div className="mt-2 font-display text-4xl font-bold text-black">
                    {(metrics.top1_accuracy * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="border-[3px] border-black bg-[#2563EB] p-4 text-white shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                  <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase">
                    <Activity className="h-4 w-4 stroke-[2.5]" />
                    Top-3 Accuracy
                  </div>
                  <div className="mt-2 font-display text-4xl font-bold">
                    {(metrics.top3_accuracy * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="border-[3px] border-black bg-[#FF5C00] p-4 text-white shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                  <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase">
                    <Clock className="h-4 w-4 stroke-[2.5]" />
                    Inference Latency
                  </div>
                  <div className="mt-2 font-display text-4xl font-bold">
                    {metrics.inference_latency_ms} ms
                  </div>
                </div>
              </div>

              {/* Per-Sentence Accuracy */}
              <div className="nb-card p-4">
                <h3 className="mb-3 font-display text-sm font-bold uppercase tracking-wider text-black">
                  Per-Sentence Test Accuracy
                </h3>
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  {Object.entries(metrics.per_sentence_accuracy || metrics.per_class_accuracy || {}).map(
                    ([sentence, acc]) => (
                      <div
                        key={sentence}
                        className="border-2 border-black bg-[#F4F4F0] px-3 py-2"
                      >
                        <div className="mb-1.5 flex items-center justify-between gap-2">
                          <span className="truncate font-display text-xs font-bold text-black">
                            {sentence}
                          </span>
                          <span className="border border-black bg-[#FFE800] px-1.5 py-0.5 font-mono text-[11px] font-bold text-black">
                            {(acc * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2.5 w-full border-2 border-black bg-white">
                          <div
                            className="h-full bg-[#2563EB]"
                            style={{ width: `${acc * 100}%` }}
                          />
                        </div>
                      </div>
                    )
                  )}
                </div>
              </div>

              {/* Confusion Matrix */}
              {cm.length > 0 && (
                <div className="nb-card p-4">
                  <h3 className="mb-3 font-display text-sm font-bold uppercase tracking-wider text-black">
                    Confusion Matrix (Rows = True // Cols = Predicted)
                  </h3>
                  <div className="overflow-x-auto border-[3px] border-black bg-white">
                    <table className="w-full border-collapse font-mono text-xs">
                      <thead>
                        <tr className="bg-black text-[#FFE800]">
                          <th className="border-r-2 border-black p-2 text-left font-bold uppercase">
                            True \ Pred
                          </th>
                          {labels.map((lbl, i) => (
                            <th
                              key={lbl}
                              className="border-l-2 border-neutral-700 p-2 text-center font-bold"
                              title={lbl}
                            >
                              S{i + 1}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cm.map((row, rIdx) => (
                          <tr key={labels[rIdx] || rIdx} className="border-t-2 border-black">
                            <td className="border-r-2 border-black bg-[#F4F4F0] p-2 font-bold text-black whitespace-nowrap">
                              <span className="mr-1.5 inline-block border border-black bg-[#FFE800] px-1 text-[10px]">
                                S{rIdx + 1}
                              </span>
                              {labels[rIdx]}
                            </td>
                            {row.map((val, cIdx) => {
                              const isDiag = rIdx === cIdx
                              const ratio = val > 0 ? val / maxCell : 0
                              return (
                                <td
                                  key={cIdx}
                                  className="border-l-2 border-black p-2 text-center font-bold"
                                  style={{
                                    backgroundColor:
                                      val === 0
                                        ? '#FFFFFF'
                                        : isDiag
                                          ? ratio > 0.6
                                            ? '#FFE800'
                                            : '#FEF08A'
                                          : '#FF5C00',
                                    color: val === 0 ? '#9CA3AF' : isDiag ? '#000000' : '#FFFFFF',
                                  }}
                                >
                                  {val}
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
