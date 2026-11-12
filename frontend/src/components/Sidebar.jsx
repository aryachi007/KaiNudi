import { LogIn, LogOut, MessageSquare, Plus, Trash2, User } from 'lucide-react'
import { isSupabaseConfigured } from '../lib/supabase'
import { cn } from '../utils/cn'

export default function Sidebar({
  user,
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onOpenAuth,
  onSignOut,
}) {
  return (
    <aside className="nb-panel flex h-full w-72 shrink-0 flex-col border-r-[3px] border-black bg-[#F4F4F0]">
      <div className="border-b-[3px] border-black bg-white p-4">
        <div className="mb-2 flex items-center justify-between font-mono text-[10px] font-bold uppercase tracking-widest text-neutral-600">
          <span>[01 // SESSIONS]</span>
          <span>{conversations.length} SAVED</span>
        </div>
        <button
          type="button"
          onClick={onNewConversation}
          className="nb-btn flex w-full items-center justify-center gap-2 bg-[#2563EB] px-3 py-2.5 text-xs uppercase tracking-wider text-white hover:bg-[#1d4ed8]"
        >
          <Plus className="h-4 w-4 stroke-[3]" />
          New Conversation
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
        <div className="px-1 font-mono text-[11px] font-bold uppercase tracking-wider text-black">
          History Log
        </div>

        {conversations.length === 0 ? (
          <div className="border-[3px] border-dashed border-black bg-white p-4 text-center font-mono text-xs text-neutral-600">
            NO SESSIONS RECORDED. CLICK NEW CONVERSATION.
          </div>
        ) : (
          conversations.map((conv) => {
            const isActive = conv.id === activeConversationId
            return (
              <div
                key={conv.id}
                role="button"
                tabIndex={0}
                onClick={() => onSelectConversation(conv.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') onSelectConversation(conv.id)
                }}
                className={cn(
                  'group flex cursor-pointer items-center justify-between border-[3px] border-black px-3 py-2.5 text-sm transition-transform duration-75 active:translate-x-[3px] active:translate-y-[3px] active:shadow-none',
                  isActive
                    ? 'bg-[#FFE800] text-black shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]'
                    : 'bg-white text-black shadow-[2px_2px_0px_0px_rgba(0,0,0,1)] hover:bg-[#FFE800]/35'
                )}
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <MessageSquare className="h-4 w-4 shrink-0 stroke-[2.5]" />
                  <div className="min-w-0">
                    <p className="truncate font-display text-xs font-bold uppercase">
                      {conv.title || 'New Conversation'}
                    </p>
                    <p className="font-mono text-[10px] text-neutral-700">
                      {conv.updated_at ? new Date(conv.updated_at).toLocaleDateString() : 'ACTIVE'}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  title="Delete conversation"
                  onClick={(e) => {
                    e.stopPropagation()
                    onDeleteConversation(conv.id)
                  }}
                  className="border-2 border-black bg-[#FF5C00] p-1 text-white opacity-90 transition hover:opacity-100 active:translate-x-[1px] active:translate-y-[1px]"
                >
                  <Trash2 className="h-3.5 w-3.5 stroke-[2.5]" />
                </button>
              </div>
            )
          })
        )}
      </div>

      <div className="border-t-[3px] border-black bg-white p-3">
        {user ? (
          <div className="flex items-center justify-between border-[3px] border-black bg-[#F4F4F0] px-2.5 py-2 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            <div className="flex min-w-0 items-center gap-2">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center border-2 border-black bg-[#FFE800] text-black">
                <User className="h-4 w-4 stroke-[2.5]" />
              </div>
              <span className="truncate font-mono text-[11px] font-bold text-black">
                {user.email}
              </span>
            </div>
            <button
              type="button"
              onClick={onSignOut}
              title="Sign Out"
              className="nb-btn-sm bg-[#FF5C00] p-1.5 text-white"
            >
              <LogOut className="h-3.5 w-3.5 stroke-[2.5]" />
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={onOpenAuth}
            className="nb-btn flex w-full items-center justify-center gap-2 bg-[#FFE800] px-3 py-2 text-xs uppercase tracking-wider text-black hover:bg-[#f5de00]"
          >
            <LogIn className="h-3.5 w-3.5 stroke-[2.5]" />
            {isSupabaseConfigured ? 'Login / Sign Up' : 'Supabase Auth (Demo)'}
          </button>
        )}
      </div>
    </aside>
  )
}
