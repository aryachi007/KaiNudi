import { useEffect, useRef } from 'react'
import gsap from 'gsap'

const INTERACTIVE_SELECTOR =
  'button, a, select, input, label, [role="button"], [data-cursor="interactive"], [data-cursor="stage"]'

export default function CustomCursor() {
  const cursorRef = useRef(null)
  const labelRef = useRef(null)

  useEffect(() => {
    const el = cursorRef.current
    const labelEl = labelRef.current
    if (!el || !labelEl) return

    // Disable on touch-only devices
    if (window.matchMedia && !window.matchMedia('(pointer: fine)').matches) {
      el.style.display = 'none'
      return
    }

    const ctx = gsap.context(() => {
      gsap.set(el, { xPercent: -50, yPercent: -50, x: -100, y: -100, scale: 1 })
      const xTo = gsap.quickTo(el, 'x', { duration: 0.14, ease: 'power3.out' })
      const yTo = gsap.quickTo(el, 'y', { duration: 0.14, ease: 'power3.out' })

      let currentHover = null

      const onMove = (e) => {
        xTo(e.clientX)
        yTo(e.clientY)
      }

      const onOver = (e) => {
        const target = e.target?.closest?.(INTERACTIVE_SELECTOR)
        if (!target || target === currentHover) return
        currentHover = target

        const isStage = target.getAttribute('data-cursor') === 'stage'
        labelEl.textContent = isStage ? 'STAGE' : 'CLICK'
        el.style.mixBlendMode = 'difference'
        el.style.backgroundColor = '#FFFFFF'
        el.style.color = '#000000'
        gsap.to(el, { scale: 2.5, duration: 0.18, ease: 'power2.out' })
        gsap.to(labelEl, { opacity: 1, duration: 0.12 })
      }

      const onOut = (e) => {
        if (!currentHover) return
        const nextTarget = e.relatedTarget?.closest?.(INTERACTIVE_SELECTOR)
        if (nextTarget === currentHover) return
        if (nextTarget) {
          currentHover = nextTarget
          const isStage = nextTarget.getAttribute('data-cursor') === 'stage'
          labelEl.textContent = isStage ? 'STAGE' : 'CLICK'
          return
        }
        currentHover = null
        el.style.mixBlendMode = 'normal'
        el.style.backgroundColor = '#000000'
        el.style.color = '#FFE800'
        gsap.to(el, { scale: 1, duration: 0.18, ease: 'power2.out' })
        gsap.to(labelEl, { opacity: 0, duration: 0.1 })
      }

      const onDown = () => {
        gsap.to(el, { scale: currentHover ? 1.9 : 0.75, duration: 0.08, ease: 'power2.out' })
      }

      const onUp = () => {
        gsap.to(el, { scale: currentHover ? 2.5 : 1, duration: 0.14, ease: 'back.out(2)' })
      }

      window.addEventListener('pointermove', onMove, { passive: true })
      document.addEventListener('pointerover', onOver, true)
      document.addEventListener('pointerout', onOut, true)
      window.addEventListener('pointerdown', onDown, { passive: true })
      window.addEventListener('pointerup', onUp, { passive: true })

      return () => {
        window.removeEventListener('pointermove', onMove)
        document.removeEventListener('pointerover', onOver, true)
        document.removeEventListener('pointerout', onOut, true)
        window.removeEventListener('pointerdown', onDown)
        window.removeEventListener('pointerup', onUp)
      }
    }, cursorRef)

    return () => ctx.revert()
  }, [])

  return (
    <div
      ref={cursorRef}
      aria-hidden="true"
      className="pointer-events-none fixed top-0 left-0 z-[9999] flex h-5 w-5 items-center justify-center rounded-full border-2 border-black bg-black text-[#FFE800]"
    >
      <span
        ref={labelRef}
        className="font-mono text-[6px] font-bold tracking-tighter opacity-0 select-none"
      >
        CLICK
      </span>
    </div>
  )
}

