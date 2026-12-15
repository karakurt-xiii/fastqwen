import React, { useState } from 'react';
import { ChatsIcon, FgMarkIcon, MemoryIcon, PlusIcon } from './Icons';

interface TelemetryBarProps {
  workspaceTab: 'chat' | 'code' | 'pc';
  onChangeWorkspaceTab: (tab: 'chat' | 'code' | 'pc') => void;
  title: string;
  onRenameTitle: (newTitle: string) => void;
  activeTokens: number;
  maxCtx: number;
  recapThresholdPct: number;
  autoRecap: boolean;
  liveTokS: number;
  isStreaming: boolean;
  isRecapping: boolean;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onNewChat: () => void;
  rackOpen: boolean;
  onToggleRack: () => void;
  cardCount: number;
  activatedCardCount: number;
}

export const TelemetryBar: React.FC<TelemetryBarProps> = ({
  workspaceTab,
  onChangeWorkspaceTab,
  title,
  onRenameTitle,
  activeTokens,
  maxCtx,
  recapThresholdPct,
  autoRecap,
  liveTokS,
  isStreaming,
  isRecapping,
  sidebarOpen,
  onToggleSidebar,
  onNewChat,
  rackOpen,
  onToggleRack,
  cardCount,
  activatedCardCount,
}) => {
  const [editing, setEditing] = useState(false);
  const [draftTitle, setDraftTitle] = useState(title);

  const safeMax = Math.max(maxCtx, 1);
  const fillPct = Math.min(100, (activeTokens / safeMax) * 100);

  const commitTitle = () => {
    setEditing(false);
    const trimmed = draftTitle.trim();
    if (trimmed && trimmed !== title) {
      onRenameTitle(trimmed);
    }
  };

  return (
    <header className="relative h-[48px] shrink-0 bg-[#111110]/95 backdrop-blur-sm border-b border-white/[0.07] px-3 sm:px-4 flex items-center justify-between gap-3 select-none z-20">
      {/* Left: minimal navigation + workspace switcher + title */}
      <div className="flex items-center gap-2 min-w-0">
        {workspaceTab === 'chat' && (
          <>
            <button
              type="button"
              onClick={onToggleSidebar}
              title="Список чатов"
              className={`w-8 h-8 flex items-center justify-center border transition-colors cursor-pointer ${
                sidebarOpen
                  ? 'border-white/25 bg-[#1D1D1A] text-[#EAE7E1]'
                  : 'border-transparent text-[#8B877F] hover:text-[#EAE7E1] hover:bg-[#191916]'
              }`}
            >
              <ChatsIcon size={15} />
            </button>

            <button
              type="button"
              onClick={onNewChat}
              disabled={isStreaming || isRecapping}
              title="Новый чат"
              className="w-8 h-8 flex items-center justify-center border border-transparent text-[#8B877F] hover:text-[#EAE7E1] hover:bg-[#191916] transition-colors cursor-pointer disabled:opacity-35"
            >
              <PlusIcon size={14} />
            </button>
          </>
        )}

        <div className="flex items-center border border-white/[0.1] bg-[#161614] shrink-0">
          <button
            type="button"
            onClick={() => onChangeWorkspaceTab('chat')}
            className={`h-7 px-2.5 text-[12px] font-medium transition-colors cursor-pointer ${
              workspaceTab === 'chat'
                ? 'bg-[#EAE7E1] text-[#111110]'
                : 'text-[#8B877F] hover:text-[#EAE7E1]'
            }`}
          >
            Чат
          </button>
          <button
            type="button"
            onClick={() => onChangeWorkspaceTab('code')}
            className={`h-7 px-2.5 text-[12px] font-medium transition-colors cursor-pointer ${
              workspaceTab === 'code'
                ? 'bg-[#E04F26] text-[#111110]'
                : 'text-[#8B877F] hover:text-[#EAE7E1]'
            }`}
          >
            Код
          </button>
          <button
            type="button"
            onClick={() => onChangeWorkspaceTab('pc')}
            className={`h-7 px-2.5 text-[12px] font-medium transition-colors cursor-pointer ${
              workspaceTab === 'pc'
                ? 'bg-[#E04F26] text-[#111110]'
                : 'text-[#8B877F] hover:text-[#EAE7E1]'
            }`}
          >
            ПК
          </button>
        </div>

        <div className="w-[1px] h-4 bg-white/[0.08] mx-0.5 hidden sm:block" />

        <div className="hidden sm:flex items-center gap-2 text-[#EAE7E1] shrink-0">
          <FgMarkIcon size={16} />
        </div>

        {workspaceTab === 'chat' ? (
          <div className="min-w-0 max-w-[160px] sm:max-w-[300px] md:max-w-[400px]">
            {editing ? (
              <input
                autoFocus
                value={draftTitle}
                onChange={(e) => setDraftTitle(e.target.value)}
                onBlur={commitTitle}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') commitTitle();
                  if (e.key === 'Escape') setEditing(false);
                }}
                className="w-full bg-[#191917] border border-white/30 px-2 py-1 text-[13px] text-[#EAE7E1] outline-none"
              />
            ) : (
              <button
                type="button"
                onClick={() => {
                  setDraftTitle(title);
                  setEditing(true);
                }}
                title="Нажми чтобы переименовать"
                className="text-left truncate max-w-full text-[13px] font-medium text-[#CFCBC3] hover:text-white transition-colors cursor-pointer px-1.5 py-1"
              >
                {title === 'NEW SESSION' ? 'Новый чат' : title}
              </button>
            )}
          </div>
        ) : (
          <span className="text-[12.5px] font-mono text-[#A8A49C] truncate hidden sm:inline">
            {workspaceTab === 'pc' ? 'FastQwen PC Use' : 'FastQwen Code'}
          </span>
        )}
      </div>

      {/* Right: quiet live speed + Memory drawer button */}
      <div className="flex items-center gap-2.5 shrink-0">
        {isRecapping ? (
          <span className="font-mono text-[11px] text-[#E04F26]">Сжимаю память…</span>
        ) : liveTokS > 0 ? (
          <span className="hidden sm:inline font-mono text-[11px] text-[#7D7A73] tabular-nums">
            {liveTokS.toFixed(1)} t/s
          </span>
        ) : null}

        {workspaceTab === 'chat' && (
          <button
            type="button"
            onClick={onToggleRack}
            title="Память чата, рекап и RAG-карточки"
            className={`h-8 px-2.5 inline-flex items-center gap-2 border text-[12px] font-medium transition-colors cursor-pointer ${
              rackOpen
                ? 'border-white/25 bg-[#1D1D1A] text-[#EAE7E1]'
                : activatedCardCount > 0
                  ? 'border-[#E04F26]/50 bg-[#1B1512] text-[#EAE7E1]'
                  : 'border-white/[0.09] bg-[#161614] text-[#A8A49C] hover:text-[#EAE7E1] hover:border-white/20'
            }`}
          >
            <MemoryIcon size={14} />
            <span>Память</span>
            {cardCount > 0 && (
              <span
                className={`font-mono text-[10.5px] px-1.5 py-0.5 leading-none ${
                  activatedCardCount > 0
                    ? 'bg-[#E04F26] text-[#111110] font-semibold'
                    : 'bg-white/[0.08] text-[#CFCBC3]'
                }`}
              >
                {cardCount}
              </span>
            )}
          </button>
        )}
      </div>

      {/* Ultra-thin 2px context fullness hairline at bottom of header */}
      <div
        className="absolute left-0 right-0 bottom-0 h-[2px] bg-transparent pointer-events-none"
        aria-hidden="true"
      >
        <div
          className="h-full transition-all duration-300"
          style={{
            width: `${fillPct}%`,
            backgroundColor:
              fillPct >= recapThresholdPct ? '#E04F26' : 'rgba(234, 231, 225, 0.28)',
          }}
        />
        {autoRecap && fillPct > 2 && (
          <div
            className="absolute top-0 bottom-0 w-[1px] bg-[#E04F26]/65"
            style={{ left: `${recapThresholdPct}%` }}
          />
        )}
      </div>
    </header>
  );
};
