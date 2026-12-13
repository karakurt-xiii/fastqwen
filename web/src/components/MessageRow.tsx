import React, { useState } from 'react';
import type { ActivatedCard, ChatMsg, ToolActivity } from '../types';
import { ChromaticMarkdown } from './ChromaticMarkdown';
import { CheckIcon, CloseIcon, CopyIcon, MemoryIcon, RegenerateIcon, TrashIcon } from './Icons';
import { NeuralTrace } from './NeuralTrace';

interface MessageRowProps {
  msg: ChatMsg;
  index: number;
  disabled?: boolean;
  isLastAssistant?: boolean;
  isOrphanLastUser?: boolean;
  onClickRagBadge?: () => void;
  onDeleteMessage?: (msgId: string) => void;
  onDeleteThought?: (msgId: string) => void;
  onRegenerate?: (msgId: string) => void;
}

export const MessageRow: React.FC<MessageRowProps> = React.memo(
  ({
    msg,
    disabled = false,
    isLastAssistant = false,
    isOrphanLastUser = false,
    onClickRagBadge,
    onDeleteMessage,
    onDeleteThought,
    onRegenerate,
  }) => {
    const [copied, setCopied] = useState(false);
    const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
    const isUser = msg.role === 'user';
    const displayContent = msg.content;

    const copyContent = () => {
      const fallbackCopy = () => {
        const ta = document.createElement('textarea');
        ta.value = msg.content;
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1400);
      };

      if (navigator.clipboard?.writeText) {
        navigator.clipboard.writeText(msg.content).then(
          () => {
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1400);
          },
          () => fallbackCopy(),
        );
      } else {
        fallbackCopy();
      }
    };

    if (isUser) {
      const imgs = msg.images ?? [];
      return (
        <div
          className={`group flex flex-col items-end ${
            msg.archived ? 'opacity-45 hover:opacity-85 transition-opacity' : ''
          }`}
        >
          {imgs.length > 0 && (
            <div className="mb-1.5 flex flex-wrap justify-end gap-1.5 max-w-[82%] sm:max-w-[74%]">
              {imgs.map((imgId) => {
                const url = `/api/uploads/${encodeURIComponent(imgId)}`;
                return (
                  <button
                    key={imgId}
                    type="button"
                    onClick={() => setLightboxUrl(url)}
                    className="block border border-white/[0.14] bg-[#161614] overflow-hidden cursor-pointer hover:border-white/35 transition-colors"
                  >
                    <img
                      src={url}
                      alt="Вложение"
                      loading="lazy"
                      className="max-h-[160px] max-w-[200px] object-cover block"
                    />
                  </button>
                );
              })}
            </div>
          )}

          {msg.content && (
            <div className="max-w-[82%] sm:max-w-[74%] bg-[#1B1B18] border border-white/[0.09] px-4 py-3 text-[15px] leading-[1.65] text-[#F1EEE8] whitespace-pre-wrap break-words">
              {msg.content}
            </div>
          )}

          <div className="mt-1 flex items-center gap-2 select-none">
            {isOrphanLastUser && onRegenerate && !disabled && (
              <button
                type="button"
                onClick={() => onRegenerate(msg.id)}
                title="Повторить генерацию ответа на это сообщение"
                className="inline-flex items-center gap-1 py-1 px-1.5 text-[11px] text-[#BDB8AE] hover:text-[#EAE7E1] active:text-white transition-colors cursor-pointer"
              >
                <RegenerateIcon size={11.5} />
                <span>Регенерировать</span>
              </button>
            )}

            {onDeleteMessage && !disabled && (
              <button
                type="button"
                onClick={() => onDeleteMessage(msg.id)}
                title="Удалить сообщение из контекста"
                className="opacity-85 md:opacity-0 md:group-hover:opacity-100 inline-flex items-center gap-1 py-1 px-1.5 text-[11px] text-[#66635C] hover:text-[#E04F26] active:text-[#E04F26] transition-all cursor-pointer"
              >
                <TrashIcon size={11} />
                <span>Удалить</span>
              </button>
            )}
          </div>

          {lightboxUrl && (
            <div
              onClick={() => setLightboxUrl(null)}
              className="fixed inset-0 z-50 bg-black/85 flex items-center justify-center p-4"
            >
              <button
                type="button"
                onClick={() => setLightboxUrl(null)}
                className="absolute top-4 right-4 p-2 bg-[#1B1B18] border border-white/20 text-[#EAE7E1] cursor-pointer"
              >
                <CloseIcon size={16} />
              </button>
              <img
                src={lightboxUrl}
                alt="Просмотр"
                onClick={(e) => e.stopPropagation()}
                className="max-w-[95vw] max-h-[90vh] object-contain border border-white/15"
              />
            </div>
          )}
        </div>
      );
    }

    return (
      <article
        className={`group py-1 ${
          msg.archived ? 'opacity-50 hover:opacity-95 transition-opacity' : ''
        }`}
      >
        {msg.reasoning && (
          <NeuralTrace
            reasoning={msg.reasoning}
            isThinkingNow={false}
            thinkMs={msg.think_ms}
            onRemoveThought={
              onDeleteThought && !disabled ? () => onDeleteThought(msg.id) : undefined
            }
          />
        )}

        <ChromaticMarkdown content={displayContent} />

        {/* Quiet footer metadata — subtle until hovered */}
        <div className="mt-3 flex flex-wrap items-center gap-3.5 text-[11.5px] text-[#66635C] opacity-70 group-hover:opacity-100 transition-opacity select-none">
          <button
            type="button"
            onClick={copyContent}
            className="inline-flex items-center gap-1.5 hover:text-[#EAE7E1] transition-colors cursor-pointer"
          >
            {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
            <span>{copied ? 'Скопировано' : 'Копировать'}</span>
          </button>

          {onRegenerate && !disabled && (
            <button
              type="button"
              onClick={() => onRegenerate(msg.id)}
              title={
                isLastAssistant
                  ? 'Сгенерировать ответ ИИ заново'
                  : 'Перегенерировать этот ответ (сообщения ниже будут удалены)'
              }
              className={`inline-flex items-center gap-1.5 py-1 px-1.5 transition-colors cursor-pointer ${
                isLastAssistant
                  ? 'text-[#BDB8AE] hover:text-white active:text-white'
                  : 'hover:text-[#EAE7E1] active:text-white'
              }`}
            >
              <RegenerateIcon size={12} />
              <span>Регенерировать</span>
            </button>
          )}

          {onDeleteMessage && !disabled && (
            <button
              type="button"
              onClick={() => onDeleteMessage(msg.id)}
              title="Удалить ответ ИИ из контекста"
              className="inline-flex items-center gap-1 py-1 px-1.5 hover:text-[#E04F26] active:text-[#E04F26] transition-colors cursor-pointer"
            >
              <TrashIcon size={11.5} />
              <span>Удалить</span>
            </button>
          )}

          {msg.tok_s > 0 && (
            <span className="font-mono text-[10.5px] tabular-nums">
              {msg.tok_s.toFixed(1)} t/s
            </span>
          )}

          {msg.rag_cards && msg.rag_cards.length > 0 && (
            <button
              type="button"
              onClick={onClickRagBadge}
              className="inline-flex items-center gap-1 text-[#A8A49C] hover:text-[#E04F26] transition-colors cursor-pointer"
            >
              <MemoryIcon size={11} />
              <span>Память: {msg.rag_cards.length}</span>
            </button>
          )}

          {msg.archived && <span className="text-[#78746C]">в архиве</span>}
        </div>
      </article>
    );
  },
);

MessageRow.displayName = 'MessageRow';

interface StreamingRowProps {
  reasoning: string;
  content: string;
  isThinkingNow: boolean;
  thinkMs: number;
  liveTokS: number;
  activatedCards: ActivatedCard[];
  liveTools?: ToolActivity[];
  onClickRagBadge?: () => void;
}

export const StreamingMessageRow: React.FC<StreamingRowProps> = ({
  reasoning,
  content,
  isThinkingNow,
  thinkMs,
  liveTokS,
  activatedCards,
  liveTools = [],
  onClickRagBadge,
}) => {
  return (
    <article className="py-1">
      {liveTools.length > 0 && (
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          {liveTools.map((t) => (
            <div
              key={t.id}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-mono border border-white/[0.12] bg-[#181816] text-[#CFCBC3] max-w-full"
            >
              <span
                className={`w-1.5 h-1.5 shrink-0 ${
                  t.status === 'running'
                    ? 'bg-[#E04F26] animate-pulse'
                    : 'bg-emerald-400'
                }`}
              />
              <span className="text-[#8E8A82] shrink-0">[{t.mode.toUpperCase()}]</span>
              <span className="truncate max-w-[220px] sm:max-w-[360px]">
                {t.name === 'web_search' ? `Поиск: ${t.target}` : t.target}
              </span>
              {t.summary && <span className="text-[#78746C] shrink-0">· {t.summary}</span>}
            </div>
          ))}
        </div>
      )}

      {(reasoning || isThinkingNow) && (
        <NeuralTrace reasoning={reasoning} isThinkingNow={isThinkingNow} thinkMs={thinkMs} />
      )}

      {content ? (
        <ChromaticMarkdown content={content} isStreaming />
      ) : !isThinkingNow ? (
        <div className="flex items-center gap-2 text-[13px] text-[#78746C] py-1">
          <span className="fg-cursor-sq" />
          <span>Читает контекст…</span>
        </div>
      ) : null}

      {(liveTokS > 0 || activatedCards.length > 0) && (
        <div className="mt-3 flex items-center gap-3 text-[11px] text-[#6E6B64] select-none">
          {liveTokS > 0 && (
            <span className="font-mono tabular-nums">{liveTokS.toFixed(1)} t/s</span>
          )}
          {activatedCards.length > 0 && (
            <button
              type="button"
              onClick={onClickRagBadge}
              className="inline-flex items-center gap-1 text-[#E04F26] hover:underline cursor-pointer"
            >
              <MemoryIcon size={11} />
              <span>Подтянуто из памяти: {activatedCards.length}</span>
            </button>
          )}
        </div>
      )}
    </article>
  );
};
