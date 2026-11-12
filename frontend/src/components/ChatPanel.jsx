import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { Languages, Send, Square, Volume2 } from 'lucide-react'
import { cn } from '../utils/cn'

const LANGUAGES = [
  { code: 'en', short: 'EN', label: 'English' },
  { code: 'hi', short: 'हिं', label: 'Hindi' },
  { code: 'kn', short: 'ಕನ್', label: 'Kannada' },
  { code: 'ta', short: 'ತಮಿ', label: 'Tamil' },
]

const EQUALIZER_BARS = [0, 1, 2, 3, 4, 5, 6, 7]

function BrutalistEqualizer({ isPlaying }) {
  const barsRef = useRef([])

  useEffect(() => {
    const els = barsRef.current.filter(Boolean)
    if (els.length === 0) return

    const ctx = gsap.context(() => {
      if (!isPlaying) {
        gsap.killTweensOf(els)
        gsap.set(els, { scaleY: 0.25 })
        return
      }

      els.forEach((bar, i) => {
        gsap.to(bar, {
          scaleY: () => gsap.utils.random(0.35, 1),
          duration: 0.14 + (i % 3) * 0.04,
          repeat: -1,
          yoyo: true,
          ease: 'steps(2)',
          delay: i * 0.03,
        })
      })
    })

    return () => ctx.revert()
  }, [isPlaying])

  return (
    <div className="flex h-6 items-end gap-1 border-2 border-black bg-black px-1.5 py-1" aria-hidden="true">
      {EQUALIZER_BARS.map((idx) => (
        <span
          key={idx}
          ref={(el) => {
            barsRef.current[idx] = el
          }}
          className={cn(
            'block h-full w-1.5 origin-bottom',
            idx % 2 === 0 ? 'bg-[#FFE800]' : 'bg-[#2563EB]'
          )}
          style={{ transform: 'scaleY(0.25)' }}
        />
      ))}
    </div>
  )
}

export default function ChatPanel({
  messages,
  targetLang,
  onChangeLanguage,
  onSendText,
  busy,
}) {
  const [input, setInput] = useState('')
  const [playingId, setPlayingId] = useState(null)
  const bottomRef = useRef(null)
  const audioRef = useRef(null)
  const lastAutoPlayedIdRef = useRef(null)

  const stopAudio = () => {
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current = null
    }
    setPlayingId(null)
  }

  const playAudioB64 = (audioB64, msgKey) => {
    if (!audioB64) return
    try {
      stopAudio()
      const audio = new Audio(`data:audio/mpeg;base64,${audioB64}`)
      audioRef.current = audio
      setPlayingId(msgKey)
      audio.onended = () => setPlayingId((prev) => (prev === msgKey ? null : prev))
      audio.onerror = () => setPlayingId((prev) => (prev === msgKey ? null : prev))
      audio.play().catch(() => {
        setPlayingId(null)
      })
    } catch {
      setPlayingId(null)
    }
  }

  useEffect(() => {
    return () => stopAudio()
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
    const lastMsg = messages[messages.length - 1]
    if (
      lastMsg &&
      lastMsg.role === 'assistant' &&
      lastMsg.audio_b64 &&
      lastMsg.shouldAutoPlay &&
      lastAutoPlayedIdRef.current !== lastMsg.localId
    ) {
      lastAutoPlayedIdRef.current = lastMsg.localId
      playAudioB64(lastMsg.audio_b64, lastMsg.localId || lastMsg.id || 'latest')
    }
  }, [messages])

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmed = input.trim()
    if (!trimmed || busy) return
    setInput('')
    await onSendText(trimmed)
  }

  // Latest detected sign for oversized Electric Blue display block
  const latestRecognized = [...messages]
    .reverse()
    .find((m) => m.role === 'user' && (m.recognized_text || m.confidence != null))

  return (
    <section className="nb-panel flex h-full flex-col border-[3px] border-black bg-[#F4F4F0] shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
      {/* Header + Segmented Brutalist Language Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b-[3px] border-black bg-white px-4 py-3">
        <div>
          <div className="font-mono text-[10px] font-bold uppercase tracking-widest text-neutral-600">
            [03 // DIRECT TRANSLATOR]
          </div>
          <h2 className="font-display text-base font-bold uppercase tracking-tight text-black">
            Live Translation &amp; Audio
          </h2>
        </div>

        {/* Segmented Brutalist Radio Switcher: EN | हिं | ಕನ್ | ತಮಿ */}
        <div
          role="radiogroup"
          aria-label="Target language"
          className="inline-flex border-[3px] border-black bg-white shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]"
        >
          {LANGUAGES.map((lang, idx) => {
            const active = targetLang === lang.code
            return (
              <button
                key={lang.code}
                type="button"
                role="radio"
                aria-checked={active}
                title={lang.label}
                onClick={() => onChangeLanguage(lang.code)}
                className={cn(
                  'px-3 py-1.5 font-display text-xs font-bold transition-colors',
                  idx > 0 && 'border-l-[3px] border-black',
                  active ? 'bg-[#FFE800] text-black' : 'bg-white text-black hover:bg-[#F4F4F0]'
                )}
              >
                {lang.short}
              </button>
            )
          })}
        </div>
      </div>

      {/* Massive Oversized Space Grotesk Electric Blue Detected Sign Block */}
      <div className="border-b-[3px] border-black bg-[#2563EB] p-4 text-white">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-[10px] font-bold uppercase tracking-widest text-[#FFE800]">
            DETECTED SIGN
          </span>
          {latestRecognized?.confidence != null && (
            <span className="border-2 border-black bg-[#FFE800] px-2 py-0.5 font-mono text-[11px] font-bold text-black">
              CONF: {(latestRecognized.confidence * 100).toFixed(1)}%
            </span>
          )}
        </div>

        <div className="font-display text-2xl font-bold uppercase leading-tight tracking-tight sm:text-3xl">
          {latestRecognized ? latestRecognized.content : 'AWAITING DETECTED SIGN...'}
        </div>

        {latestRecognized?.top3 && latestRecognized.top3.length > 0 && (
          <div className="mt-2.5 flex flex-wrap gap-1.5">
            {latestRecognized.top3.map((pred, idx) => (
              <span
                key={idx}
                className="border-2 border-black bg-white px-2 py-0.5 font-mono text-[10px] font-bold text-black"
              >
                #{idx + 1} {pred.label} ({(pred.confidence * 100).toFixed(1)}%)
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Translation Stream */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center border-[3px] border-dashed border-black bg-white p-6 text-center">
            <Languages className="mb-2 h-10 w-10 text-black stroke-[2]" />
            <p className="font-display text-sm font-bold uppercase text-black">
              Direct Sign Translator Ready
            </p>
            <p className="mt-1 max-w-sm font-mono text-xs text-neutral-700">
              Sign a sentence on webcam, run a held-out .npy sample, or enter English text below for direct translation + gTTS speech.
            </p>
          </div>
        ) : (
          messages.map((msg, idx) => {
            const isSource = msg.role === 'user'
            const msgKey = msg.localId || msg.id || `msg-${idx}`
            const isThisPlaying = playingId === msgKey

            if (isSource) {
              return (
                <div
                  key={msgKey}
                  className="border-[3px] border-black bg-[#FFE800] px-3.5 py-2.5 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] font-bold uppercase text-black">
                    <span>{msg.confidence != null ? 'DETECTED SIGN' : 'SOURCE TEXT'}</span>
                    <div className="flex items-center gap-1.5">
                      {msg.confidence != null && (
                        <span className="border border-black bg-white px-1.5 py-0.5">
                          CONF: {(msg.confidence * 100).toFixed(1)}%
                        </span>
                      )}
                      {msg.true_label && (
                        <span className="border border-black bg-white px-1.5 py-0.5">
                          TRUTH: {msg.true_label}
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="mt-1 font-display text-sm font-bold text-black">{msg.content}</p>
                </div>
              )
            }

            const sourceSentence = msg.reply_en || msg.content
            const targetLangCode = (msg.language || 'en').toUpperCase()
            const isEnglishBypass = msg.language === 'en' || msg.model_used === 'english-bypass'

            return (
              <div
                key={msgKey}
                className="border-[3px] border-black bg-white shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]"
              >
                {/* Translation Card Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-black bg-[#2563EB] px-3.5 py-1.5 text-white">
                  <span className="font-mono text-[10px] font-bold uppercase tracking-widest text-[#FFE800]">
                    LIVE TRANSLATION
                  </span>
                  <div className="flex items-center gap-1.5 font-mono text-[10px] font-bold">
                    <span className="border border-black bg-[#FFE800] px-1.5 py-0.5 text-black">
                      {targetLangCode}
                    </span>
                    <span className="border border-black bg-black px-1.5 py-0.5 text-white">
                      {isEnglishBypass ? 'EN BYPASS' : 'GROQ TRANSLATE'}
                    </span>
                  </div>
                </div>

                {/* Source + Target + Audio */}
                <div className="p-3.5 space-y-2.5">
                  <div className="border-2 border-black bg-[#F4F4F0] px-3 py-2">
                    <div className="font-mono text-[10px] font-bold uppercase text-neutral-600">
                      Source (EN)
                    </div>
                    <p className="font-display text-sm font-bold text-black">{sourceSentence}</p>
                  </div>

                  <div className="border-2 border-black bg-white px-3 py-2">
                    <div className="font-mono text-[10px] font-bold uppercase text-[#2563EB]">
                      Target ({targetLangCode})
                    </div>
                    <p className="font-display text-lg font-bold leading-snug text-black">
                      {msg.content}
                    </p>
                  </div>

                  {msg.audio_b64 && (
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t-2 border-black pt-2.5">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[10px] font-bold uppercase text-black">
                          Audio
                        </span>
                        <BrutalistEqualizer isPlaying={isThisPlaying} />
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          isThisPlaying ? stopAudio() : playAudioB64(msg.audio_b64, msgKey)
                        }
                        className={cn(
                          'nb-btn-sm inline-flex items-center gap-1.5 px-3 py-1 text-[11px] uppercase',
                          isThisPlaying
                            ? 'bg-[#FF5C00] text-white'
                            : 'bg-[#FFE800] text-black hover:bg-[#f5de00]'
                        )}
                      >
                        {isThisPlaying ? (
                          <>
                            <Square className="h-3 w-3 fill-current" />
                            Stop
                          </>
                        ) : (
                          <>
                            <Volume2 className="h-3.5 w-3.5 stroke-[2.5]" />
                            Replay Audio
                          </>
                        )}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )
          })
        )}
        <div ref={bottomRef} />
      </div>

      {/* Typed Source Input */}
      <form onSubmit={handleSubmit} className="border-t-[3px] border-black bg-white p-3">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Type English sentence to translate..."
            className="nb-input flex-1 px-3.5 py-2.5 text-sm font-medium"
          />
          <button
            type="submit"
            disabled={!input.trim() || busy}
            className="nb-btn inline-flex items-center gap-1.5 bg-[#FF5C00] px-4 py-2.5 text-xs uppercase tracking-wider text-white hover:bg-[#e55200]"
          >
            <Send className="h-4 w-4 stroke-[2.5]" />
            Translate
          </button>
        </div>
      </form>
    </section>
  )
}
