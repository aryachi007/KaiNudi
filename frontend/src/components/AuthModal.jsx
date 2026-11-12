import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { AlertTriangle, Lock, Mail, X } from 'lucide-react'
import { isSupabaseConfigured, supabase } from '../lib/supabase'
import { cn } from '../utils/cn'

export default function AuthModal({ onClose, onAuthSuccess, allowDismiss = true }) {
  const [mode, setMode] = useState('login') // 'login' | 'signup'
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const dialogRef = useRef(null)

  useEffect(() => {
    const el = dialogRef.current
    if (!el) return
    const ctx = gsap.context(() => {
      gsap.fromTo(
        el,
        { y: 24, scale: 0.96, opacity: 0 },
        { y: 0, scale: 1, opacity: 1, duration: 0.24, ease: 'power3.out' }
      )
    }, dialogRef)
    return () => ctx.revert()
  }, [])

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setMessage('')

    if (!isSupabaseConfigured || !supabase) {
      setError('Supabase environment variables are placeholders. Update frontend/.env or continue in Local Demo Mode.')
      return
    }

    setLoading(true)
    try {
      if (mode === 'login') {
        const { data, error: err } = await supabase.auth.signInWithPassword({ email, password })
        if (err) throw err
        onAuthSuccess?.(data.user)
        onClose?.()
      } else {
        const { data, error: err } = await supabase.auth.signUp({ email, password })
        if (err) throw err
        if (data.session) {
          onAuthSuccess?.(data.user)
          onClose?.()
        } else {
          setMessage('Account created! Check your email for the confirmation link, then log in.')
        }
      }
    } catch (err) {
      setError(err.message || 'Authentication failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div
        ref={dialogRef}
        className="w-full max-w-md border-[4px] border-black bg-[#F4F4F0] shadow-[8px_8px_0px_0px_rgba(0,0,0,1)]"
      >
        {/* Retro Warning Header Strip */}
        <div className="flex items-center justify-between border-b-[4px] border-black bg-[#FF5C00] px-4 py-3 text-white">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-5 w-5 stroke-[2.5]" />
            <span className="font-mono text-xs font-bold uppercase tracking-widest">
              AUTH // SUPABASE SESSION
            </span>
          </div>
          {allowDismiss && (
            <button
              type="button"
              onClick={onClose}
              className="nb-btn-sm bg-white p-1 text-black"
            >
              <X className="h-4 w-4 stroke-[3]" />
            </button>
          )}
        </div>

        <div className="p-6">
          <h2 className="font-display text-2xl font-bold uppercase tracking-tight text-black">
            {mode === 'login' ? 'Operator Sign In' : 'Register Account'}
          </h2>
          <p className="mt-1 font-mono text-xs text-neutral-700">
            SYNC CONVERSATIONS & MESSAGE HISTORY VIA SUPABASE
          </p>

          <div className="my-4 grid grid-cols-2 border-[3px] border-black bg-white">
            <button
              type="button"
              onClick={() => {
                setMode('login')
                setError('')
                setMessage('')
              }}
              className={cn(
                'border-r-[3px] border-black py-2 font-display text-xs font-bold uppercase tracking-wider transition',
                mode === 'login' ? 'bg-[#FFE800] text-black' : 'bg-white text-neutral-700 hover:bg-[#F4F4F0]'
              )}
            >
              Login
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('signup')
                setError('')
                setMessage('')
              }}
              className={cn(
                'py-2 font-display text-xs font-bold uppercase tracking-wider transition',
                mode === 'signup' ? 'bg-[#FFE800] text-black' : 'bg-white text-neutral-700 hover:bg-[#F4F4F0]'
              )}
            >
              Sign Up
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-3">
            <div>
              <label className="mb-1 block font-mono text-[11px] font-bold uppercase text-black">
                Email Address
              </label>
              <div className="relative">
                <Mail className="absolute left-3 top-3 h-4 w-4 text-black stroke-[2.5]" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@example.com"
                  className="nb-input w-full py-2.5 pl-9 pr-3 text-sm font-medium"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block font-mono text-[11px] font-bold uppercase text-black">
                Password
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-3 h-4 w-4 text-black stroke-[2.5]" />
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="nb-input w-full py-2.5 pl-9 pr-3 text-sm font-medium"
                />
              </div>
            </div>

            {error && (
              <div className="border-[3px] border-black bg-[#FF5C00] px-3 py-2 font-mono text-xs font-bold text-white">
                ERR: {error}
              </div>
            )}

            {message && (
              <div className="border-[3px] border-black bg-[#FFE800] px-3 py-2 font-mono text-xs font-bold text-black">
                {message}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="nb-btn w-full bg-[#2563EB] py-3 text-sm uppercase tracking-wider text-white hover:bg-[#1d4ed8]"
            >
              {loading ? 'AUTHENTICATING...' : mode === 'login' ? 'SIGN IN NOW' : 'CREATE ACCOUNT'}
            </button>
          </form>

          {allowDismiss && (
            <button
              type="button"
              onClick={onClose}
              className="nb-btn mt-3 w-full bg-white py-2.5 text-xs uppercase tracking-wider text-black hover:bg-[#FFE800]"
            >
              Continue in Local Demo Mode
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
