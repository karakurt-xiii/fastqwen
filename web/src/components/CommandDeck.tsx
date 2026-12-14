import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { CloseIcon, DownArrowIcon, ImageIcon, SendArrowIcon, StopIcon, ThoughtIcon } from './Icons';
import type { ReasoningEffort, WebMode } from '../types';

export interface AttachedImage {
  id: string;
  url: string;
}

interface CommandDeckProps {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onAbort: () => void;
  isStreaming: boolean;
  isRecapping: boolean;
  isDreaming?: boolean;
  reasoningEffort: ReasoningEffort;
  onChangeReasoningEffort: (e: ReasoningEffort) => void;
  webMode: WebMode;
  onChangeWebMode: (m: WebMode) => void;
  attachedImages: AttachedImage[];
  isUploadingImage?: boolean;
  onAttachFiles: (files: FileList | File[], hidden?: boolean) => void;
  onRemoveImage: (id: string) => void;
  directorNote: string;
  onChangeDirectorNote: (v: string) => void;
  torAvailable: boolean;
  temperature: number;
  onChangeTemperature: (t: number) => void;
  topK: number;
  onChangeTopK: (k: number) => void;
  minP: number;
  onChangeMinP: (p: number) => void;
  hasSystemPrompt: boolean;
  onOpenSystemPrompt: () => void;
  activeTokens: number;
  maxCtx: number;
  onOpenMemory: () => void;
  showJumpBottom: boolean;
  onJumpBottom: () => void;
}

const EFFORT_OPTIONS: { val: ReasoningEffort; label: string; tag: string; hint: string }[] = [
  { val: 'off', label: 'Выкл', tag: 'OFF', hint: 'Прямой ответ без рассуждений' },
  { val: 'low', label: 'Low', tag: 'LOW', hint: 'Краткая прикидка' },
  { val: 'high', label: 'High', tag: 'HIGH', hint: 'Глубокий разбор (по умолчанию)' },
  { val: 'xhigh', label: 'XHigh', tag: 'XHIGH', hint: 'Максимальная глубина анализа' },
  { val: 'rp', label: 'RP', tag: 'RP', hint: 'Сцена, канон, Fog of War, подтекст + живой мир' },
  { val: 'sherlock', label: 'Sherlock', tag: 'SHERLOCK', hint: 'ACH анализ + обратное планирование' },
];

const TEMP_PRESETS = [
  { val: 0.0, label: '0.0', hint: 'Жадный (argmax)' },
  { val: 0.5, label: '0.5', hint: 'Строгий' },
  { val: 0.85, label: '0.85', hint: 'Рекомендовано для Qwen 4' },
  { val: 0.95, label: '0.95', hint: 'Живой диалог' },
  { val: 1.1, label: '1.1', hint: 'Креатив' },
];

const TOPK_PRESETS = [0, 5, 10, 20];
const MINP_PRESETS = [0.05, 0.2, 0.35, 0.5];

const WEB_OPTIONS: { val: WebMode; label: string; tag: string; hint: string }[] = [
  { val: 'off', label: 'Выкл', tag: 'OFF', hint: 'Только локальные знания модели' },
  { val: 'fast', label: 'Быстро', tag: 'FAST', hint: 'Безлимитный поиск (Brave/DDG/Bing) + чтение страниц' },
  { val: 'tor', label: 'Tor', tag: 'TOR', hint: 'Анонимный поиск (DDG Onion / SOCKS5 9050/9150)' },
];

export const CommandDeck: React.FC<CommandDeckProps> = ({
  value,
  onChange,
  onSend,
  onAbort,
  isStreaming,
  isRecapping,
  isDreaming = false,
  reasoningEffort,
  onChangeReasoningEffort,
  webMode,
  onChangeWebMode,
  attachedImages,
  isUploadingImage = false,
  onAttachFiles,
  onRemoveImage,
  directorNote,
  onChangeDirectorNote,
  torAvailable,
  temperature,
  onChangeTemperature,
  topK,
  onChangeTopK,
  minP,
  onChangeMinP,
  hasSystemPrompt,
  onOpenSystemPrompt,
  activeTokens,
  maxCtx,
  onOpenMemory,
  showJumpBottom,
  onJumpBottom,
}) => {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const photoWrapRef = useRef<HTMLDivElement>(null);
  const [photoOpen, setPhotoOpen] = useState(false);
  const effortWrapRef = useRef<HTMLDivElement>(null);
  const webWrapRef = useRef<HTMLDivElement>(null);
  const tempWrapRef = useRef<HTMLDivElement>(null);
  const [effortOpen, setEffortOpen] = useState(false);
  const [webOpen, setWebOpen] = useState(false);
  const [tempOpen, setTempOpen] = useState(false);
  const [directorOpen, setDirectorOpen] = useState(false);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(200, Math.max(44, el.scrollHeight))}px`;
  }, [value]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (effortOpen) setEffortOpen(false);
        else if (webOpen) setWebOpen(false);
        else if (tempOpen) setTempOpen(false);
        else if (isStreaming) onAbort();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isStreaming, onAbort, effortOpen, webOpen, tempOpen]);

  useEffect(() => {
    if (!webOpen) return;
    const onDown = (e: MouseEvent) => {
      if (webWrapRef.current && !webWrapRef.current.contains(e.target as Node)) {
        setWebOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [webOpen]);

  useEffect(() => {
    if (!effortOpen) return;
    const onDown = (e: MouseEvent) => {
      if (effortWrapRef.current && !effortWrapRef.current.contains(e.target as Node)) {
        setEffortOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [effortOpen]);

  // Close sampler popover on outside click
  useEffect(() => {
    if (!tempOpen) return;
    const onDown = (e: MouseEvent) => {
      if (tempWrapRef.current && !tempWrapRef.current.contains(e.target as Node)) {
        setTempOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [tempOpen]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && !isRecapping && !isDreaming && (value.trim() || attachedImages.length > 0)) {
        onSend();
      }
    }
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files: File[] = [];
    for (let i = 0; i < items.length; i++) {
      if (items[i].type.startsWith('image/')) {
        const f = items[i].getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length > 0) {
      e.preventDefault();
      onAttachFiles(files);
    }
  };

  const ctxPct = Math.min(100, (activeTokens / Math.max(1, maxCtx)) * 100);

  return (
    <div className="shrink-0 bg-[#111110] px-2.5 sm:px-6 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-2 z-10">
      <div className="relative max-w-[740px] mx-auto">
        {/* Centered floating scroll-to-bottom button anchored directly above the composer */}
        <AnimatePresence>
          {showJumpBottom && (
            <motion.button
              type="button"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 6 }}
              transition={{ duration: 0.15 }}
              onClick={onJumpBottom}
              className="fg-sq-btn absolute -top-11 left-1/2 -translate-x-1/2 z-10 px-3 py-1.5 shadow-[0_6px_20px_rgba(0,0,0,0.55)]"
            >
              <DownArrowIcon size={13} />
              <span>{isStreaming ? 'К ответу' : 'Вниз'}</span>
            </motion.button>
          )}
        </AnimatePresence>

        {/* Optional one-shot Director OOC bar for RP mode */}
        {reasoningEffort === 'rp' && (directorOpen || directorNote.trim().length > 0) && (
          <div className="mb-1.5 bg-[#1B1714] border border-[#E04F26]/35 px-2.5 py-1.5 flex items-center gap-2">
            <span className="font-mono text-[10px] tracking-wider text-[#E04F26] shrink-0">
              OOC
            </span>
            <input
              type="text"
              value={directorNote}
              onChange={(e) => onChangeDirectorNote(e.target.value)}
              placeholder="Заметка режиссёру на 1 ход (невидима персонажам)..."
              className="flex-1 bg-transparent text-[13px] text-[#EAE7E1] placeholder-[#78746C] outline-none min-w-0"
            />
            {directorNote && (
              <button
                type="button"
                onClick={() => onChangeDirectorNote('')}
                className="text-[11px] text-[#78746C] hover:text-[#EAE7E1] cursor-pointer px-1"
              >
                ×
              </button>
            )}
          </div>
        )}

        {/* Main square composer box */}
        <div className="bg-[#171715] border border-white/[0.12] focus-within:border-white/30 transition-colors">
          {attachedImages.length > 0 && (
            <div className="px-3 pt-2.5 flex flex-wrap gap-2">
              {attachedImages.map((img) => (
                <div
                  key={img.id}
                  className="relative group border border-white/[0.14] bg-[#111110] w-14 h-14 overflow-hidden"
                >
                  <img src={img.url} alt="" className="w-full h-full object-cover block" />
                  <button
                    type="button"
                    onClick={() => onRemoveImage(img.id)}
                    title="Убрать фото"
                    className="absolute top-0.5 right-0.5 w-5 h-5 bg-black/75 text-[#EAE7E1] hover:text-[#E04F26] flex items-center justify-center cursor-pointer"
                  >
                    <CloseIcon size={10} />
                  </button>
                </div>
              ))}
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onAttachFiles(e.target.files, false);
              }
              e.target.value = '';
            }}
          />
          <input
            ref={cameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onAttachFiles(e.target.files, true);
              }
              e.target.value = '';
            }}
          />

          <div className="flex items-end gap-2 p-2">
            <textarea
              ref={textareaRef}
              rows={1}
              value={value}
              onChange={(e) => onChange(e.target.value)}
              onKeyDown={handleKeyDown}
              onPaste={handlePaste}
              disabled={isRecapping || isDreaming}
              placeholder={
                isDreaming
                  ? 'Сон: обновляю память…'
                  : isRecapping
                    ? 'Сжимаю старые сообщения в карточки памяти…'
                    : 'Написать сообщение…'
              }
              className="flex-1 bg-transparent px-2.5 py-2 text-[16px] sm:text-[15px] leading-[1.55] text-[#F1EEE8] placeholder-[#68655E] outline-none resize-none max-h-[200px]"
            />

            {isStreaming ? (
              <button
                type="button"
                onClick={onAbort}
                title="Остановить (Esc)"
                className="w-10 h-10 shrink-0 flex items-center justify-center bg-[#E04F26] text-[#111110] hover:bg-[#ED5D34] transition-colors cursor-pointer"
              >
                <StopIcon size={13} />
              </button>
            ) : (
              <button
                type="button"
                disabled={(!value.trim() && attachedImages.length === 0) || isRecapping || isDreaming || isUploadingImage}
                onClick={onSend}
                title="Отправить (Enter)"
                className="w-10 h-10 shrink-0 flex items-center justify-center bg-[#EAE7E1] text-[#111110] hover:bg-white disabled:bg-[#232320] disabled:text-[#5C5953] transition-colors cursor-pointer disabled:cursor-not-allowed"
              >
                <SendArrowIcon size={16} />
              </button>
            )}
          </div>

          {/* Quiet minimal bottom controls inside composer */}
          <div className="px-2 sm:px-3 py-1.5 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-x-1.5 gap-y-1.5 select-none">
            <div className="flex flex-wrap items-center gap-x-1 gap-y-1 sm:gap-x-1.5 min-w-0">
              {/* 4-level Thinking Effort selector */}
              <div ref={effortWrapRef} className="relative">
                <button
                  type="button"
                  onClick={() => {
                    setTempOpen(false);
                    setEffortOpen((v) => !v);
                  }}
                  title="Уровень мышления Qwen 4 (Выкл / Low / High / XHigh)"
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[11.5px] border transition-colors cursor-pointer ${
                    reasoningEffort === 'xhigh' || reasoningEffort === 'sherlock'
                      ? 'border-[#E04F26]/55 bg-[#241712] text-[#EAE7E1]'
                      : reasoningEffort !== 'off'
                        ? 'border-white/25 bg-[#22221E] text-[#EAE7E1]'
                        : 'border-transparent text-[#78746C] hover:text-[#BDB8AE]'
                  }`}
                >
                  <ThoughtIcon size={12} />
                  <span>Мысли</span>
                  <span
                    className={`font-mono text-[10px] tracking-wider ${
                      reasoningEffort === 'xhigh' || reasoningEffort === 'sherlock'
                        ? 'text-[#E04F26]'
                        : reasoningEffort !== 'off'
                          ? 'text-[#BDB8AE]'
                          : 'text-[#66635C]'
                    }`}
                  >
                    {reasoningEffort.toUpperCase()}
                  </span>
                </button>

                <AnimatePresence>
                  {effortOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 6 }}
                      transition={{ duration: 0.14 }}
                      className="fixed left-3 right-3 bottom-24 sm:absolute sm:left-0 sm:right-auto sm:bottom-8 w-auto sm:w-[248px] max-w-[360px] mx-auto sm:mx-0 bg-[#181816] border border-white/20 p-2.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] z-40 space-y-1.5"
                    >
                      <div className="flex items-center justify-between px-1 pb-1 border-b border-white/[0.07]">
                        <span className="text-[11px] text-[#A8A49C]">Уровень мышления</span>
                        <span className="font-mono text-[10px] text-[#78746C]">Qwen 4</span>
                      </div>
                      <div className="grid grid-cols-1 gap-1">
                        {EFFORT_OPTIONS.map((opt) => {
                          const active = reasoningEffort === opt.val;
                          return (
                            <button
                              key={opt.val}
                              type="button"
                              onClick={() => {
                                onChangeReasoningEffort(opt.val);
                                setEffortOpen(false);
                              }}
                              className={`flex items-center justify-between px-2.5 py-1.5 text-left border transition-colors cursor-pointer ${
                                active
                                  ? opt.val === 'xhigh' || opt.val === 'sherlock'
                                    ? 'border-[#E04F26]/70 bg-[#261813] text-[#F5F2EC]'
                                    : 'border-white/35 bg-[#EAE7E1] text-[#111110]'
                                  : 'border-white/[0.06] bg-[#121210] text-[#BDB8AE] hover:text-white hover:border-white/15'
                              }`}
                            >
                              <div>
                                <div className="text-[11.5px] font-medium leading-tight">
                                  {opt.label}
                                </div>
                                <div
                                  className={`text-[10px] leading-tight mt-0.5 ${
                                    active && opt.val !== 'xhigh' && opt.val !== 'sherlock'
                                      ? 'text-[#3A3936]'
                                      : 'text-[#78746C]'
                                  }`}
                                >
                                  {opt.hint}
                                </div>
                              </div>
                              <span
                                className={`font-mono text-[10px] tracking-wider ${
                                  active
                                    ? opt.val === 'xhigh' || opt.val === 'sherlock'
                                      ? 'text-[#E04F26] font-semibold'
                                      : 'text-[#111110] font-semibold'
                                    : 'text-[#6E6B64]'
                                }`}
                              >
                                {opt.tag}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              {/* Web Search Mode selector (Off / Fast / Tor) */}
              <div ref={webWrapRef} className="relative">
                <button
                  type="button"
                  onClick={() => {
                    setEffortOpen(false);
                    setTempOpen(false);
                    setWebOpen((v) => !v);
                  }}
                  title="Веб-поиск и чтение страниц: Выкл / Быстрый (безлимит) / Приватный Tor"
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[11.5px] border transition-colors cursor-pointer ${
                    webMode === 'tor'
                      ? 'border-[#E04F26]/55 bg-[#241712] text-[#EAE7E1]'
                      : webMode === 'fast'
                        ? 'border-white/25 bg-[#22221E] text-[#EAE7E1]'
                        : 'border-transparent text-[#78746C] hover:text-[#BDB8AE]'
                  }`}
                >
                  <span>Web</span>
                  <span
                    className={`font-mono text-[10px] tracking-wider ${
                      webMode === 'tor'
                        ? 'text-[#E04F26]'
                        : webMode === 'fast'
                          ? 'text-[#BDB8AE]'
                          : 'text-[#66635C]'
                    }`}
                  >
                    {webMode.toUpperCase()}
                  </span>
                </button>

                <AnimatePresence>
                  {webOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 6 }}
                      transition={{ duration: 0.14 }}
                      className="fixed left-3 right-3 bottom-24 sm:absolute sm:left-0 sm:right-auto sm:bottom-8 w-auto sm:w-[276px] max-w-[360px] mx-auto sm:mx-0 bg-[#181816] border border-white/20 p-2.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] z-40 space-y-1.5"
                    >
                      <div className="flex items-center justify-between px-1 pb-1 border-b border-white/[0.07]">
                        <span className="text-[11px] text-[#A8A49C]">Доступ в сеть</span>
                        <span className={`font-mono text-[10px] ${torAvailable ? 'text-emerald-400' : 'text-[#78746C]'}`}>
                          Tor: {torAvailable ? 'активен' : 'не запущен'}
                        </span>
                      </div>
                      <div className="grid grid-cols-1 gap-1">
                        {WEB_OPTIONS.map((opt) => {
                          const active = webMode === opt.val;
                          return (
                            <button
                              key={opt.val}
                              type="button"
                              onClick={() => {
                                onChangeWebMode(opt.val);
                                setWebOpen(false);
                              }}
                              className={`flex items-center justify-between px-2.5 py-1.5 text-left border transition-colors cursor-pointer ${
                                active
                                  ? opt.val === 'tor'
                                    ? 'border-[#E04F26]/70 bg-[#261813] text-[#F5F2EC]'
                                    : 'border-white/35 bg-[#EAE7E1] text-[#111110]'
                                  : 'border-white/[0.06] bg-[#121210] text-[#BDB8AE] hover:text-white hover:border-white/15'
                              }`}
                            >
                              <div className="pr-2">
                                <div className="text-[11.5px] font-medium leading-tight">
                                  {opt.label}
                                </div>
                                <div
                                  className={`text-[10px] leading-tight mt-0.5 ${
                                    active && opt.val !== 'tor'
                                      ? 'text-[#3A3936]'
                                      : 'text-[#78746C]'
                                  }`}
                                >
                                  {opt.hint}
                                </div>
                              </div>
                              <span
                                className={`font-mono text-[10px] tracking-wider shrink-0 ${
                                  active
                                    ? opt.val === 'tor'
                                      ? 'text-[#E04F26] font-semibold'
                                      : 'text-[#111110] font-semibold'
                                    : 'text-[#6E6B64]'
                                }`}
                              >
                                {opt.tag}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              {/* Mobile-safe photo upload button */}
              <div ref={photoWrapRef} className="relative">
                <button
                  type="button"
                  disabled={isStreaming || isRecapping || isDreaming || isUploadingImage || attachedImages.length >= 4}
                  onClick={() => {
                    setPhotoOpen((v) => !v);
                    setEffortOpen(false);
                    setWebOpen(false);
                    setTempOpen(false);
                  }}
                  title="Прикрепить фото или сделать скрытое фото с камеры"
                  className={`inline-flex items-center gap-1 h-7 px-2 text-[11.5px] border transition-colors cursor-pointer select-none disabled:opacity-45 ${
                    attachedImages.length > 0
                      ? 'border-[#3FB950]/50 bg-[#152418] text-[#8CE99A]'
                      : 'border-transparent text-[#78746C] hover:text-[#BDB8AE]'
                  }`}
                >
                  <ImageIcon size={12.5} />
                  <span>{isUploadingImage ? 'Сжатие…' : attachedImages.length > 0 ? `Фото (${attachedImages.length})` : 'Фото'}</span>
                </button>
                <AnimatePresence>
                  {photoOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 6 }}
                      transition={{ duration: 0.14 }}
                      className="fixed left-3 right-3 bottom-24 sm:absolute sm:left-0 sm:right-auto sm:bottom-8 w-auto sm:w-[230px] max-w-[360px] mx-auto sm:mx-0 bg-[#181816] border border-white/20 p-2 shadow-[0_12px_32px_rgba(0,0,0,0.65)] z-40 space-y-1"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setPhotoOpen(false);
                          cameraInputRef.current?.click();
                        }}
                        className="w-full text-left px-2.5 py-2 text-[12px] text-[#EAE7E1] hover:bg-white/[0.08] cursor-pointer"
                      >
                        📷 Камера (скрыто)
                        <div className="text-[10.5px] text-[#8B877F]">Не сохраняется в галерею, шифруется на ПК</div>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setPhotoOpen(false);
                          fileInputRef.current?.click();
                        }}
                        className="w-full text-left px-2.5 py-2 text-[12px] text-[#CFCBC3] hover:bg-white/[0.08] cursor-pointer"
                      >
                        🖼️ Галерея / Файл
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              {reasoningEffort === 'rp' && (
                <button
                  type="button"
                  onClick={() => setDirectorOpen((v) => !v)}
                  title="Пульт режиссёра (OOC-директива на 1 ход, невидима персонажам)"
                  className={`inline-flex items-center gap-1 h-7 px-2 text-[11.5px] border transition-colors cursor-pointer select-none ${
                    directorOpen || directorNote.trim()
                      ? 'border-[#E04F26]/55 bg-[#261813] text-[#F1EEE8]'
                      : 'border-transparent text-[#78746C] hover:text-[#BDB8AE]'
                  }`}
                >
                  <span>Режиссёр</span>
                </button>
              )}

              {/* System prompt shortcut */}
              <button
                type="button"
                onClick={onOpenSystemPrompt}
                title="Системная инструкция для этого чата"
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[11.5px] border transition-colors cursor-pointer ${
                  hasSystemPrompt
                    ? 'border-[#E04F26]/50 bg-[#221814] text-[#EAE7E1]'
                    : 'border-transparent text-[#78746C] hover:text-[#BDB8AE]'
                }`}
              >
                {hasSystemPrompt && <span className="w-1.5 h-1.5 bg-[#E04F26]" />}
                <span>Инструкция</span>
              </button>

              {/* Sampler popover: Temperature + Top-K + Min-P */}
              <div ref={tempWrapRef} className="relative">
                <button
                  type="button"
                  onClick={() => {
                    setEffortOpen(false);
                    setTempOpen((v) => !v);
                  }}
                  title="Параметры сэмплера: Температура, Top-K, Min-P"
                  className={`px-2 py-0.5 font-mono text-[11px] border transition-colors cursor-pointer tabular-nums ${
                    tempOpen
                      ? 'border-white/25 bg-[#22221E] text-[#EAE7E1]'
                      : 'border-transparent text-[#78746C] hover:text-[#EAE7E1] hover:bg-white/[0.04]'
                  }`}
                >
                  t {temperature.toFixed(2)} · k{topK === 0 ? '∞' : topK}
                </button>

                <AnimatePresence>
                  {tempOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 6 }}
                      transition={{ duration: 0.14 }}
                      className="fixed left-3 right-3 bottom-24 sm:absolute sm:left-0 sm:right-auto sm:bottom-8 w-auto sm:w-[276px] max-w-[360px] mx-auto sm:mx-0 bg-[#181816] border border-white/20 p-3 shadow-[0_12px_32px_rgba(0,0,0,0.65)] z-40 space-y-3"
                    >
                      {/* Temperature */}
                      <div className="space-y-2">
                        <div className="flex items-center justify-between text-[11.5px]">
                          <span className="text-[#A8A49C]">Температура</span>
                          <span className="font-mono text-[#EAE7E1] tabular-nums">
                            {temperature.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1.5}
                          step={0.05}
                          value={temperature}
                          onChange={(e) => onChangeTemperature(Number(e.target.value))}
                          className="fg-slider"
                        />
                        <div className="grid grid-cols-5 gap-1">
                          {TEMP_PRESETS.map((p) => {
                            const active = Math.abs(temperature - p.val) < 0.025;
                            return (
                              <button
                                key={p.label}
                                type="button"
                                title={p.hint}
                                onClick={() => onChangeTemperature(p.val)}
                                className={`py-1 font-mono text-[10.5px] border transition-colors cursor-pointer ${
                                  active
                                    ? 'border-white/40 bg-[#EAE7E1] text-[#111110] font-semibold'
                                    : 'border-white/[0.08] bg-[#121210] text-[#9E9A92] hover:text-white'
                                }`}
                              >
                                {p.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      {/* Top-K */}
                      <div className="space-y-1.5 pt-2.5 border-t border-white/[0.08]">
                        <div className="flex items-center justify-between text-[11.5px]">
                          <span className="text-[#A8A49C]">Top-K</span>
                          <span className="font-mono text-[#EAE7E1] tabular-nums">
                            {topK === 0 ? 'Выкл' : topK}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={32}
                          step={1}
                          value={topK}
                          onChange={(e) => onChangeTopK(Number(e.target.value))}
                          className="fg-slider"
                        />
                        <div className="grid grid-cols-4 gap-1">
                          {TOPK_PRESETS.map((k) => {
                            const active = topK === k;
                            return (
                              <button
                                key={k}
                                type="button"
                                onClick={() => onChangeTopK(k)}
                                className={`py-1 font-mono text-[10.5px] border transition-colors cursor-pointer ${
                                  active
                                    ? 'border-white/40 bg-[#EAE7E1] text-[#111110] font-semibold'
                                    : 'border-white/[0.08] bg-[#121210] text-[#9E9A92] hover:text-white'
                                }`}
                              >
                                {k === 0 ? 'Выкл' : k}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      {/* Min-P */}
                      <div className="space-y-1.5 pt-2.5 border-t border-white/[0.08]">
                        <div className="flex items-center justify-between text-[11.5px]">
                          <span className="text-[#A8A49C]">Min-P</span>
                          <span className="font-mono text-[#EAE7E1] tabular-nums">
                            {minP.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={0.9}
                          step={0.05}
                          value={minP}
                          onChange={(e) => onChangeMinP(Number(e.target.value))}
                          className="fg-slider"
                        />
                        <div className="grid grid-cols-4 gap-1">
                          {MINP_PRESETS.map((p) => {
                            const active = Math.abs(minP - p) < 0.025;
                            return (
                              <button
                                key={p}
                                type="button"
                                onClick={() => onChangeMinP(p)}
                                className={`py-1 font-mono text-[10.5px] border transition-colors cursor-pointer ${
                                  active
                                    ? 'border-white/40 bg-[#EAE7E1] text-[#111110] font-semibold'
                                    : 'border-white/[0.08] bg-[#121210] text-[#9E9A92] hover:text-white'
                                }`}
                              >
                                {p.toFixed(2)}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="flex items-center justify-between pt-2 border-t border-white/[0.06] text-[10px] text-[#78746C]">
                        <span>Антикаша RU: 0.85 / k5 / 0.35</span>
                        <button
                          type="button"
                          onClick={() => {
                            onChangeTemperature(0.85);
                            onChangeTopK(5);
                            onChangeMinP(0.35);
                          }}
                          className="font-mono text-[#BDB8AE] hover:text-white underline cursor-pointer"
                        >
                          Сброс
                        </button>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>

            <button
              type="button"
              onClick={onOpenMemory}
              title="Открыть память чата и настройки рекапа"
              className="font-mono text-[10.5px] text-[#6E6B64] hover:text-[#CFCBC3] transition-colors cursor-pointer tabular-nums"
            >
              {activeTokens > 0
                ? `${ctxPct.toFixed(1)}% · ${activeTokens.toLocaleString()} / ${(maxCtx / 1024).toFixed(0)}k`
                : `окно ${(maxCtx / 1024).toFixed(0)}k`}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
