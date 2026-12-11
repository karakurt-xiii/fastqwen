import React, { useState } from 'react';
import type { ChatSummaryItem } from '../types';
import { CloseIcon, PlusIcon, TrashIcon } from './Icons';

interface ChatSidebarProps {
  chats: ChatSummaryItem[];
  activeChatId: string | null;
  onSelectChat: (id: string) => void;
  onCreateChat: () => void;
  onDeleteChat: (id: string) => void;
  onClose: () => void;
  disabled?: boolean;
}

export const ChatSidebar: React.FC<ChatSidebarProps> = ({
  chats,
  activeChatId,
  onSelectChat,
  onCreateChat,
  onDeleteChat,
  onClose,
  disabled = false,
}) => {
  const [query, setQuery] = useState('');

  const filtered = chats.filter(
    (c) =>
      (c.message_count > 0 || c.card_count > 0) &&
      c.title.toLowerCase().includes(query.trim().toLowerCase()),
  );

  return (
    <aside className="w-[290px] max-w-[85vw] h-full bg-[#141412] border-r border-white/[0.09] flex flex-col overflow-hidden select-none shadow-[16px_0_40px_rgba(0,0,0,0.45)]">
      {/* Header */}
      <div className="h-[48px] px-4 border-b border-white/[0.07] flex items-center justify-between shrink-0">
        <span className="text-[13px] font-semibold text-[#EAE7E1]">Чаты</span>
        <button
          type="button"
          onClick={onClose}
          className="w-7 h-7 flex items-center justify-center text-[#7E7A72] hover:text-[#EAE7E1] hover:bg-white/[0.05] transition-colors cursor-pointer"
        >
          <CloseIcon size={14} />
        </button>
      </div>

      {/* New chat + search */}
      <div className="p-3 space-y-2 border-b border-white/[0.06] shrink-0">
        <button
          type="button"
          disabled={disabled}
          onClick={() => {
            onCreateChat();
            onClose();
          }}
          className="fg-sq-btn fg-sq-primary w-full py-2"
        >
          <PlusIcon size={13} />
          <span>Новый чат</span>
        </button>

        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Поиск…"
          className="w-full bg-[#111110] border border-white/[0.09] px-2.5 py-1.5 text-[12.5px] text-[#EAE7E1] placeholder-[#68655E] outline-none focus:border-white/25"
        />
      </div>

      {/* Chat list */}
      <div className="flex-1 overflow-y-auto p-2 space-y-1">
        {filtered.length === 0 ? (
          <div className="p-5 text-center text-[12px] text-[#6B6861]">Ничего не найдено</div>
        ) : (
          filtered.map((chat) => {
            const isActive = chat.id === activeChatId;
            const displayTitle = chat.title === 'NEW SESSION' ? 'Новый чат' : chat.title;
            return (
              <div
                key={chat.id}
                onClick={() => {
                  if (!disabled) {
                    onSelectChat(chat.id);
                    onClose();
                  }
                }}
                className={`group px-3 py-2.5 border transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-[#1F1F1C] border-white/[0.16] text-[#F5F2EC]'
                    : 'bg-transparent border-transparent text-[#B4B0A8] hover:bg-[#191916] hover:text-[#EAE7E1]'
                } ${disabled ? 'opacity-50 pointer-events-none' : ''}`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="text-[13px] font-medium leading-snug line-clamp-2">
                    {displayTitle}
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteChat(chat.id);
                    }}
                    title="Удалить чат"
                    className="opacity-90 md:opacity-0 md:group-hover:opacity-100 p-2 -mr-1 text-[#78746C] hover:text-[#E04F26] active:text-[#E04F26] transition-opacity cursor-pointer shrink-0"
                  >
                    <TrashIcon size={12} />
                  </button>
                </div>

                <div className="mt-1.5 flex items-center gap-2 font-mono text-[10px] text-[#6E6B64]">
                  <span>{chat.message_count} сообщ.</span>
                  {chat.card_count > 0 && <span>· {chat.card_count} карт.</span>}
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
