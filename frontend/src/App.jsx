import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { BarChart3, Languages } from 'lucide-react'
import AuthModal from './components/AuthModal'
import ChatPanel from './components/ChatPanel'
import CustomCursor from './components/CustomCursor'
import HolisticStudio from './components/HolisticStudio'
import MetricsModal from './components/MetricsModal'
import Sidebar from './components/Sidebar'
import { chatText, recognizeAndChat } from './lib/api'
import { isSupabaseConfigured, supabase } from './lib/supabase'

const LOCAL_STORAGE_KEY = 'isl_demo_conversations_v1'

function createUuid() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) return crypto.randomUUID()
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0
    return (c === 'x' ? r : (r & 0x3) | 0x8).toString(16)
  })
}

function loadLocalStore() {
  try {
    return JSON.parse(localStorage.getItem(LOCAL_STORAGE_KEY) || '{}')
  } catch {
    return {}
  }
}

function saveLocalStore(data) {
  localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(data))
}

export default function App() {
  const [user, setUser] = useState(null)
  const [authModalOpen, setAuthModalOpen] = useState(false)
  const [metricsModalOpen, setMetricsModalOpen] = useState(false)

  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)
  const [messages, setMessages] = useState([])

  const [targetLang, setTargetLang] = useState('en')
  const [busy, setBusy] = useState(false)
  const [errorBanner, setErrorBanner] = useState('')
  const shellRef = useRef(null)

  // Isolated entrance animation for Neo-Brutalist panels
  useEffect(() => {
    const el = shellRef.current
    if (!el) return
    const ctx = gsap.context(() => {
      gsap.from('.nb-panel', {
        y: 12,
        opacity: 0,
        duration: 0.35,
        stagger: 0.06,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
      })
    }, shellRef)
    return () => ctx.revert()
  }, [])

  // Watch Supabase Auth session
  useEffect(() => {
    if (!isSupabaseConfigured || !supabase) return
    supabase.auth.getSession().then(({ data }) => {
      setUser(data.session?.user ?? null)
    })
    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => {
      setUser(session?.user ?? null)
    })
    return () => listener.subscription.unsubscribe()
  }, [])

  // Load conversations whenever user changes
  useEffect(() => {
    const loadConversations = async () => {
      if (user && isSupabaseConfigured && supabase) {
        const { data, error } = await supabase
          .from('conversations')
          .select('*')
          .order('updated_at', { ascending: false })
        if (!error && data) {
          setConversations(data)
          if (data.length > 0) {
            setActiveConversationId(data[0].id)
          } else {
            await handleNewConversation(user)
          }
          return
        }
      }

      // Local Demo Mode fallback
      const store = loadLocalStore()
      const list = store.conversations || []
      if (list.length > 0) {
        setConversations(list)
        setActiveConversationId(list[0].id)
      } else {
        const initial = {
          id: createUuid(),
          title: 'New Conversation',
          updated_at: new Date().toISOString(),
        }
        saveLocalStore({ conversations: [initial], messagesByConv: { [initial.id]: [] } })
        setConversations([initial])
        setActiveConversationId(initial.id)
      }
    }
    loadConversations()
  }, [user])

  // Load messages for active conversation
  useEffect(() => {
    if (!activeConversationId) {
      setMessages([])
      return
    }
    const loadMessages = async () => {
      if (user && isSupabaseConfigured && supabase) {
        const { data, error } = await supabase
          .from('messages')
          .select('*')
          .eq('conversation_id', activeConversationId)
          .order('created_at', { ascending: true })
        if (!error && data) {
          setMessages(data)
          return
        }
      }
      const store = loadLocalStore()
      setMessages(store.messagesByConv?.[activeConversationId] || [])
    }
    loadMessages()
  }, [activeConversationId, user])

  const handleNewConversation = async (overrideUser = user) => {
    const now = new Date().toISOString()
    if (overrideUser && isSupabaseConfigured && supabase) {
      const { data, error } = await supabase
        .from('conversations')
        .insert({ user_id: overrideUser.id, title: 'New Conversation', updated_at: now })
        .select()
        .single()
      if (!error && data) {
        setConversations((prev) => [data, ...prev])
        setActiveConversationId(data.id)
        setMessages([])
        return data.id
      }
    }

    const newConv = { id: createUuid(), title: 'New Conversation', updated_at: now }
    const store = loadLocalStore()
    const nextConvs = [newConv, ...(store.conversations || [])]
    const nextMsgs = { ...(store.messagesByConv || {}), [newConv.id]: [] }
    saveLocalStore({ conversations: nextConvs, messagesByConv: nextMsgs })
    setConversations(nextConvs)
    setActiveConversationId(newConv.id)
    setMessages([])
    return newConv.id
  }

  const handleDeleteConversation = async (convId) => {
    if (user && isSupabaseConfigured && supabase) {
      await supabase.from('conversations').delete().eq('id', convId)
    } else {
      const store = loadLocalStore()
      const nextConvs = (store.conversations || []).filter((c) => c.id !== convId)
      const nextMsgs = { ...(store.messagesByConv || {}) }
      delete nextMsgs[convId]
      saveLocalStore({ conversations: nextConvs, messagesByConv: nextMsgs })
    }

    setConversations((prev) => {
      const remaining = prev.filter((c) => c.id !== convId)
      if (activeConversationId === convId) {
        setActiveConversationId(remaining[0]?.id || null)
      }
      return remaining
    })
  }

  const appendMessagesAndTitle = async (convId, userMsg, assistantMsg, alreadySavedInSupabase) => {
    const newTitle = userMsg.content.slice(0, 38)
    const now = new Date().toISOString()

    setMessages((prev) => [...prev, userMsg, assistantMsg])
    setConversations((prev) =>
      prev.map((c) => (c.id === convId ? { ...c, title: newTitle, updated_at: now } : c))
    )

    if (user && isSupabaseConfigured && supabase) {
      await supabase
        .from('conversations')
        .update({ title: newTitle, updated_at: now })
        .eq('id', convId)

      if (!alreadySavedInSupabase) {
        await supabase.from('messages').insert([
          {
            conversation_id: convId,
            role: 'user',
            content: userMsg.content,
            recognized_text: userMsg.recognized_text ?? null,
            confidence: userMsg.confidence ?? null,
            top3: userMsg.top3 ?? [],
            language: targetLang,
          },
          {
            conversation_id: convId,
            role: 'assistant',
            content: assistantMsg.content,
            reply_en: assistantMsg.reply_en,
            language: assistantMsg.language,
            audio_b64: assistantMsg.audio_b64,
          },
        ])
      }
    } else {
      const store = loadLocalStore()
      const nextConvs = (store.conversations || []).map((c) =>
        c.id === convId ? { ...c, title: newTitle, updated_at: now } : c
      )
      const existing = store.messagesByConv?.[convId] || []
      const nextMsgs = {
        ...(store.messagesByConv || {}),
        [convId]: [...existing, userMsg, assistantMsg],
      }
      saveLocalStore({ conversations: nextConvs, messagesByConv: nextMsgs })
    }
  }

  const ensureActiveConvId = async () => {
    if (activeConversationId) return activeConversationId
    return handleNewConversation()
  }

  const handleSequenceReady = async (keypoints, meta = {}) => {
    setErrorBanner('')
    setBusy(true)
    try {
      const convId = await ensureActiveConvId()
      const res = await recognizeAndChat({
        conversation_id: convId,
        keypoints,
        target_lang: targetLang,
        mirror: Boolean(meta.mirror),
      })

      const userMsg = {
        localId: createUuid(),
        role: 'user',
        content: res.recognized_text,
        recognized_text: res.recognized_text,
        confidence: res.confidence,
        top3: res.top3,
        true_label: meta.true_label,
      }
      const assistantMsg = {
        localId: createUuid(),
        role: 'assistant',
        content: res.localized_reply,
        reply_en: res.reply_en,
        language: res.language || targetLang,
        model_used: res.model_used,
        audio_b64: res.audio_b64,
        shouldAutoPlay: true,
      }

      await appendMessagesAndTitle(convId, userMsg, assistantMsg, res.persisted_to_supabase)
    } catch (err) {
      setErrorBanner(err.message || 'Recognition request failed. Is FastAPI running on port 8000?')
    } finally {
      setBusy(false)
    }
  }

  const handleSendText = async (text) => {
    setErrorBanner('')
    setBusy(true)
    try {
      const convId = await ensureActiveConvId()
      const res = await chatText({
        conversation_id: convId,
        text,
        target_lang: targetLang,
      })

      const userMsg = {
        localId: createUuid(),
        role: 'user',
        content: text,
      }
      const assistantMsg = {
        localId: createUuid(),
        role: 'assistant',
        content: res.localized_reply,
        reply_en: res.reply_en,
        language: res.language || targetLang,
        model_used: res.model_used,
        audio_b64: res.audio_b64,
        shouldAutoPlay: true,
      }

      await appendMessagesAndTitle(convId, userMsg, assistantMsg, res.persisted_to_supabase)
    } catch (err) {
      setErrorBanner(err.message || 'Chat request failed. Is FastAPI running on port 8000?')
    } finally {
      setBusy(false)
    }
  }

  const handleSignOut = async () => {
    if (supabase) await supabase.auth.signOut()
    setUser(null)
  }

  return (
    <div ref={shellRef} className="flex h-screen w-screen overflow-hidden bg-[#F4F4F0] text-black">
      <CustomCursor />

      <Sidebar
        user={user}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={setActiveConversationId}
        onNewConversation={() => handleNewConversation()}
        onDeleteConversation={handleDeleteConversation}
        onOpenAuth={() => setAuthModalOpen(true)}
        onSignOut={handleSignOut}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Mechanical Header Bar */}
        <header className="flex items-center justify-between border-b-[3px] border-black bg-white px-6 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center border-[3px] border-black bg-[#2563EB] text-white shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
              <Languages className="h-5 w-5 stroke-[2.5]" />
            </div>
            <div>
              <h1 className="font-display text-lg font-bold uppercase tracking-tight text-black">
                ISL // Direct Sign Translator
              </h1>
              <p className="font-mono text-[11px] font-bold uppercase text-neutral-700">
                PYTORCH TRANSFORMER · LANGGRAPH TRANSLATION ENGINE · EN / HI / KN / TA
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setMetricsModalOpen(true)}
            className="nb-btn inline-flex items-center gap-2 bg-[#FFE800] px-4 py-2 text-xs uppercase tracking-wider text-black hover:bg-[#f5de00]"
          >
            <BarChart3 className="h-4 w-4 stroke-[2.5]" />
            Model Evaluation Metrics
          </button>
        </header>

        {errorBanner && (
          <div className="mx-4 mt-3 border-[3px] border-black bg-[#FF5C00] px-4 py-2 font-mono text-xs font-bold text-white shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            ERR: {errorBanner}
          </div>
        )}

        {/* Main 2-Column Workspace */}
        <main className="grid flex-1 grid-cols-1 gap-4 overflow-hidden p-4 lg:grid-cols-2">
          <div className="overflow-y-auto pr-1">
            <HolisticStudio onSequenceReady={handleSequenceReady} busy={busy} />
          </div>
          <div className="h-full min-h-0">
            <ChatPanel
              messages={messages}
              targetLang={targetLang}
              onChangeLanguage={setTargetLang}
              onSendText={handleSendText}
              busy={busy}
            />
          </div>
        </main>
      </div>

      {authModalOpen && (
        <AuthModal
          onClose={() => setAuthModalOpen(false)}
          onAuthSuccess={(u) => setUser(u)}
        />
      )}

      <MetricsModal
        open={metricsModalOpen}
        onClose={() => setMetricsModalOpen(false)}
      />
    </div>
  )
}
