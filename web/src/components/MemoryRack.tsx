import React, { useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import type {
  ActivatedCard,
  ChatSession,
  LoreEntry,
  MemoryCard,
  SceneHud,
  WorldState,
  WorldSummary,
} from '../types';
import {
  CheckIcon,
  CloseIcon,
  EditIcon,
  PinIcon,
  PlusIcon,
  RecapIcon,
  TrashIcon,
} from './Icons';
import { WikiPanel } from './WikiPanel';
import { WorldPanel } from './WorldPanel';

interface MemoryRackProps {
  session: ChatSession;
  activeTokens: number;
  maxCtx: number;
  activatedCards: ActivatedCard[];
  isRecapping: boolean;
  isStreaming: boolean;
  onTriggerRecap: () => void;
  onUpdateSettings: (patch: {
    system_prompt?: string;
    auto_recap?: boolean;
    recap_threshold_pct?: number;
    recap_summary?: string;
  }) => void;
  focusSystemPrompt?: boolean;
  isDraft?: boolean;
  onCreateCard: (card: {
    category: string;
    title: string;
    content: string;
    keywords: string[];
    pinned: boolean;
  }) => void;
  onPatchCard: (
    cardId: string,
    patch: Partial<Pick<MemoryCard, 'category' | 'title' | 'content' | 'keywords' | 'pinned'>>,
  ) => void;
  onDeleteCard: (cardId: string) => void;
  onClearAllThoughts: () => void;
  isRpMode?: boolean;
  world?: WorldState | null;
  worlds?: WorldSummary[];
  isDreaming?: boolean;
  autoDream?: boolean;
  onToggleAutoDream?: (v: boolean) => void;
  onSelectWorld?: (worldId: string) => void;
  onCreateWorld?: (name: string) => void;
  onDeleteWorld?: (worldId: string) => void;
  onSaveScene?: (scene: SceneHud) => void;
  onCreateWorldEntry?: (entry: { kind: string; name: string; triggers: string[]; pinned: boolean; compiled_truth: string }) => void;
  onPatchWorldEntry?: (entryId: string, patch: Partial<Pick<LoreEntry, 'kind' | 'name' | 'triggers' | 'pinned' | 'compiled_truth'>>) => void;
  onDeleteWorldEntry?: (entryId: string) => void;
  onTriggerDream?: () => void;
  onTriggerChatDream?: () => void;
  autoChatDream?: boolean;
  onToggleAutoChatDream?: (v: boolean) => void;
  onClose: () => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  ALL: 'Все',
  FACT: 'Факт',
  DECISION: 'Решение',
  CODE: 'Код',
  PREF: 'Стиль',
  ENTITY: 'Объект',
};

const CATEGORIES = ['ALL', 'FACT', 'DECISION', 'CODE', 'PREF', 'ENTITY'] as const;

export const MemoryRack: React.FC<MemoryRackProps> = ({
  session,
  activeTokens,
  maxCtx,
  activatedCards,
  isRecapping,
  isStreaming,
  onTriggerRecap,
  onUpdateSettings,
  focusSystemPrompt = false,
  isDraft = false,
  onCreateCard,
  onPatchCard,
  onDeleteCard,
  onClearAllThoughts,
  isRpMode = false,
  world = null,
  worlds = [],
  isDreaming = false,
  autoDream = true,
  onToggleAutoDream,
  onSelectWorld,
  onCreateWorld,
  onDeleteWorld,
  onSaveScene,
  onCreateWorldEntry,
  onPatchWorldEntry,
  onDeleteWorldEntry,
  onTriggerDream,
  onTriggerChatDream,
  autoChatDream = false,
  onToggleAutoChatDream,
  onClose,
}) => {
  const [tab, setTab] = useState<'memory' | 'world' | 'wiki'>(isRpMode ? 'world' : 'memory');
  const [catFilter, setCatFilter] = useState<string>('ALL');
  const [systemDraft, setSystemDraft] = useState<string>(session.system_prompt ?? '');
  const [thresholdDraft, setThresholdDraft] = useState<number>(session.recap_threshold_pct);
  const [editingRecap, setEditingRecap] = useState(false);
  const [recapDraft, setRecapDraft] = useState(session.recap_summary);
  const sysPromptRef = React.useRef<HTMLTextAreaElement>(null);

  const [addingCard, setAddingCard] = useState(false);
  const [newCat, setNewCat] = useState('FACT');
  const [newTitle, setNewTitle] = useState('');
  const [newContent, setNewContent] = useState('');
  const [newKeywords, setNewKeywords] = useState('');

  const [editingCardId, setEditingCardId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editContent, setEditContent] = useState('');
  const [editKeywords, setEditKeywords] = useState('');

  React.useEffect(() => {
    setSystemDraft(session.system_prompt ?? '');
    setThresholdDraft(session.recap_threshold_pct);
    setRecapDraft(session.recap_summary);
    setEditingRecap(false);
    setEditingCardId(null);
  }, [session.id, session.system_prompt, session.recap_threshold_pct, session.recap_summary]);

  React.useEffect(() => {
    if (focusSystemPrompt && sysPromptRef.current) {
      sysPromptRef.current.focus();
    }
  }, [focusSystemPrompt]);

  const activeMap = useMemo(() => {
    const m = new Map<string, number>();
    for (const a of activatedCards) m.set(a.id, a.match_pct);
    return m;
  }, [activatedCards]);

  const sortedCards = useMemo(() => {
    const list = session.cards.filter((c) =>
      catFilter === 'ALL' ? true : c.category.toUpperCase() === catFilter,
    );
    return [...list].sort((a, b) => {
      const ma = activeMap.get(a.id) ?? 0;
      const mb = activeMap.get(b.id) ?? 0;
      if (ma !== mb) return mb - ma;
      if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
      return b.created_at - a.created_at;
    });
  }, [session.cards, catFilter, activeMap]);

  const archivedCount = session.messages.filter((m) => m.archived).length;
  const unarchivedCount = session.messages.length - archivedCount;
  const thoughtsCount = session.messages.filter((m) => m.reasoning.trim().length > 0).length;
  const fillPct = Math.min(100, (activeTokens / Math.max(1, maxCtx)) * 100);
  const canRecap = unarchivedCount >= 3 && !isRecapping && !isStreaming && !isDreaming;
  const canChatDream = !isDraft && session.messages.length >= 2 && !isRecapping && !isStreaming && !isDreaming;

  const submitNewCard = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newContent.trim()) return;
    const kws = newKeywords
      .split(/[,;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    onCreateCard({
      category: newCat,
      title: newTitle.trim(),
      content: newContent.trim(),
      keywords: kws,
      pinned: false,
    });
    setNewTitle('');
    setNewContent('');
    setNewKeywords('');
    setAddingCard(false);
  };

  const startEditCard = (card: MemoryCard) => {
    setEditingCardId(card.id);
    setEditTitle(card.title);
    setEditContent(card.content);
    setEditKeywords(card.keywords.join(', '));
  };

  const saveEditCard = (cardId: string) => {
    onPatchCard(cardId, {
      title: editTitle.trim(),
      content: editContent.trim(),
      keywords: editKeywords
        .split(/[,;]+/)
        .map((s) => s.trim())
        .filter(Boolean),
    });
    setEditingCardId(null);
  };

  return (
    <aside className="w-[360px] max-w-[90vw] h-full bg-[#141412] border-l border-white/[0.09] flex flex-col overflow-hidden shadow-[-16px_0_40px_rgba(0,0,0,0.45)]">
      {/* Header */}
      <div className="h-[48px] px-4 border-b border-white/[0.07] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setTab('memory')}
            className={`px-2 py-1 text-[12.5px] font-medium transition-colors cursor-pointer ${
              tab === 'memory'
                ? 'text-[#EAE7E1] border-b border-[#E04F26]'
                : 'text-[#78746C] hover:text-[#CFCBC3]'
            }`}
          >
            Память <span className="font-mono text-[10.5px] opacity-70">{session.cards.length}</span>
          </button>
          <button
            type="button"
            onClick={() => setTab('world')}
            className={`px-2 py-1 text-[12.5px] font-medium transition-colors cursor-pointer ${
              tab === 'world'
                ? 'text-[#EAE7E1] border-b border-[#E04F26]'
                : 'text-[#78746C] hover:text-[#CFCBC3]'
            }`}
          >
            Мир {world ? <span className="font-mono text-[10.5px] opacity-70">{world.entries.length}</span> : null}
          </button>
          <button
            type="button"
            onClick={() => setTab('wiki')}
            className={`px-2 py-1 text-[12.5px] font-medium transition-colors cursor-pointer ${
              tab === 'wiki'
                ? 'text-[#EAE7E1] border-b border-[#E04F26]'
                : 'text-[#78746C] hover:text-[#CFCBC3]'
            }`}
          >
            Wiki
          </button>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="w-7 h-7 flex items-center justify-center text-[#7E7A72] hover:text-[#EAE7E1] hover:bg-white/[0.05] transition-colors cursor-pointer"
        >
          <CloseIcon size={14} />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        {tab === 'wiki' ? (
          <WikiPanel chatId={isDraft ? undefined : session.id} disabled={isStreaming || isRecapping} />
        ) : tab === 'world' ? (
          <WorldPanel
            world={world}
            worlds={worlds}
            isDreaming={isDreaming}
            isStreaming={isStreaming || isRecapping}
            autoDream={autoDream}
            onToggleAutoDream={onToggleAutoDream}
            onSelectWorld={(id) => onSelectWorld?.(id)}
            onCreateWorld={(name) => onCreateWorld?.(name)}
            onDeleteWorld={onDeleteWorld}
            onSaveScene={(scene) => onSaveScene?.(scene)}
            onCreateEntry={(entry) => onCreateWorldEntry?.(entry)}
            onPatchEntry={(eid, patch) => onPatchWorldEntry?.(eid, patch)}
            onDeleteEntry={(eid) => onDeleteWorldEntry?.(eid)}
            onTriggerDream={() => onTriggerDream?.()}
          />
        ) : (
        <>
        {/* Section 0: Per-Chat System Prompt */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A8A49C]">Системная инструкция</span>
            <div className="flex items-center gap-2">
              {systemDraft.trim() !== (session.system_prompt ?? '').trim() && (
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ system_prompt: systemDraft.trim() })}
                  className="px-2 py-0.5 text-[11px] bg-[#EAE7E1] text-[#111110] font-medium cursor-pointer"
                >
                  Сохранить
                </button>
              )}
              {systemDraft.trim().length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setSystemDraft('');
                    onUpdateSettings({ system_prompt: '' });
                  }}
                  className="text-[11px] text-[#78746C] hover:text-[#E04F26] cursor-pointer"
                >
                  Очистить
                </button>
              )}
            </div>
          </div>

          <textarea
            ref={sysPromptRef}
            rows={3}
            value={systemDraft}
            onChange={(e) => setSystemDraft(e.target.value)}
            onBlur={() => {
              if (systemDraft.trim() !== (session.system_prompt ?? '').trim()) {
                onUpdateSettings({ system_prompt: systemDraft.trim() });
              }
            }}
            placeholder="Например: отвечай кратко, без воды, всегда давай примеры на Rust…"
            className="w-full bg-[#111110] border border-white/[0.1] focus:border-white/30 p-2.5 text-[12.5px] leading-[1.55] text-[#EAE7E1] placeholder-[#615E57] outline-none resize-y"
          />
          <p className="text-[11px] text-[#6B6861]">
            {isDraft
              ? 'Сохранится автоматически при первом сообщении в этом чате.'
              : 'Сохраняется внутри этого чата и действует на каждый ответ.'}
          </p>
        </section>

        <hr className="border-white/[0.07]" />

        {/* Section 1: Context & Auto-Recap */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A8A49C]">Контекст и рекап</span>
            <button
              type="button"
              onClick={() => onUpdateSettings({ auto_recap: !session.auto_recap })}
              className={`px-2 py-0.5 text-[11px] border transition-colors cursor-pointer ${
                session.auto_recap
                  ? 'border-white/25 bg-[#22221E] text-[#EAE7E1]'
                  : 'border-white/[0.08] text-[#6E6B64]'
              }`}
            >
              Авто: {session.auto_recap ? 'вкл' : 'выкл'}
            </button>
          </div>

          {/* Clean horizontal progress bar */}
          <div>
            <div className="flex items-baseline justify-between mb-1.5 font-mono text-[11px]">
              <span className="text-[#EAE7E1] tabular-nums">
                {activeTokens.toLocaleString()}{' '}
                <span className="text-[#6E6B64]">/ {maxCtx.toLocaleString()}</span>
              </span>
              <span className="text-[#9E9A92] tabular-nums">{fillPct.toFixed(1)}%</span>
            </div>
            <div className="relative h-[5px] bg-white/[0.07] w-full">
              <div
                className="h-full bg-[#EAE7E1]/75 transition-all duration-300"
                style={{ width: `${fillPct}%` }}
              />
              {session.auto_recap && (
                <div
                  className="absolute top-[-2px] bottom-[-2px] w-[2px] bg-[#E04F26]"
                  style={{ left: `${thresholdDraft}%` }}
                />
              )}
            </div>
            <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#78746C]">
              <span>В архиве: {archivedCount} сообщ.</span>
              <span>Сжатий: {session.recap_count}</span>
            </div>
          </div>

          {/* Auto-recap threshold slider */}
          <div className="pt-1">
            <div className="flex items-center justify-between text-[11.5px] mb-1.5">
              <span className="text-[#8E8A82]">Порог авто-рекапа</span>
              <span className="font-mono text-[11px] text-[#CFCBC3] tabular-nums">
                {thresholdDraft}%
              </span>
            </div>
            <input
              type="range"
              min={30}
              max={90}
              step={5}
              value={thresholdDraft}
              onChange={(e) => setThresholdDraft(Number(e.target.value))}
              onMouseUp={() => {
                if (thresholdDraft !== session.recap_threshold_pct) {
                  onUpdateSettings({ recap_threshold_pct: thresholdDraft });
                }
              }}
              onTouchEnd={() => {
                if (thresholdDraft !== session.recap_threshold_pct) {
                  onUpdateSettings({ recap_threshold_pct: thresholdDraft });
                }
              }}
              className="fg-slider"
            />
          </div>

          <div className="space-y-2">
            {onTriggerChatDream && (
              <>
                <button
                  type="button"
                  disabled={!canChatDream}
                  onClick={onTriggerChatDream}
                  title={
                    session.messages.length < 2
                      ? 'Нужно минимум 2 сообщения в чате для Сна'
                      : 'Переварить диалог в пересказ и карточки памяти без архивации сообщений'
                  }
                  className="fg-sq-btn w-full py-2 border-[#E04F26]/40 bg-[#E04F26]/10 text-[#EAE7E1] hover:bg-[#E04F26]/20"
                >
                  <RecapIcon size={14} />
                  <span>{isDreaming ? 'Сон: обновляю память…' : 'Сон: обновить память чата'}</span>
                </button>
                {onToggleAutoChatDream && (
                  <label className="inline-flex items-center gap-1.5 text-[11px] text-[#9A968E] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={autoChatDream}
                      onChange={(e) => onToggleAutoChatDream(e.target.checked)}
                      className="accent-[#E04F26]"
                    />
                    <span>Авто-сон после каждого ответа (обычный чат)</span>
                  </label>
                )}
              </>
            )}

            <button
              type="button"
              disabled={!canRecap}
              onClick={onTriggerRecap}
              title={
                unarchivedCount < 3
                  ? 'Нужно минимум 3 активных сообщения для сжатия в архив'
                  : 'Сжать дальние сообщения в архив, рекап и карточки памяти'
              }
              className="fg-sq-btn fg-sq-primary w-full py-2"
            >
              <RecapIcon size={14} />
              <span>{isRecapping ? 'Сжимаю сообщения…' : 'Сжать в карточки сейчас'}</span>
            </button>
          </div>

          {thoughtsCount > 0 && (
            <button
              type="button"
              disabled={isStreaming || isRecapping}
              onClick={onClearAllThoughts}
              className="fg-sq-btn w-full py-1.5 text-[12px] text-[#A8A49C]"
            >
              <TrashIcon size={12} />
              <span>Очистить все мысли ({thoughtsCount})</span>
            </button>
          )}

          <p className="text-[11px] leading-relaxed text-[#6E6B64]">
            Мысли прошлых ответов автоматически исключаются из {(maxCtx / 1024).toFixed(0)}k контекста, а любой блок можно
            удалить вручную.
          </p>
        </section>

        <hr className="border-white/[0.07]" />

        {/* Section 2: Rolling Recap */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A8A49C]">Краткий пересказ</span>
            {!editingRecap ? (
              <button
                type="button"
                onClick={() => {
                  setRecapDraft(session.recap_summary);
                  setEditingRecap(true);
                }}
                className="inline-flex items-center gap-1 text-[11.5px] text-[#78746C] hover:text-[#EAE7E1] cursor-pointer"
              >
                <EditIcon size={11} />
                <span>Править</span>
              </button>
            ) : (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    onUpdateSettings({ recap_summary: recapDraft });
                    setEditingRecap(false);
                  }}
                  className="px-2 py-0.5 text-[11px] bg-[#EAE7E1] text-[#111110] font-medium cursor-pointer"
                >
                  Сохранить
                </button>
                <button
                  type="button"
                  onClick={() => setEditingRecap(false)}
                  className="px-2 py-0.5 text-[11px] text-[#8E8A82] hover:text-white cursor-pointer"
                >
                  Отмена
                </button>
              </div>
            )}
          </div>

          {editingRecap ? (
            <textarea
              rows={5}
              value={recapDraft}
              onChange={(e) => setRecapDraft(e.target.value)}
              className="w-full bg-[#111110] border border-white/25 p-2.5 text-[12.5px] leading-relaxed text-[#EAE7E1] outline-none resize-y"
            />
          ) : session.recap_summary ? (
            <div
              data-lenis-prevent
              className="bg-[#181816] border border-white/[0.07] p-3 text-[12.5px] leading-[1.6] text-[#CFCBC3] whitespace-pre-wrap max-h-[200px] overflow-y-auto"
            >
              {session.recap_summary}
            </div>
          ) : (
            <div className="text-[12px] leading-relaxed text-[#6B6861]">
              Пока пусто. При достижении порога (или по кнопке выше) модель сама сожмёт дальние
              сообщения сюда и вытащит ключевые факты в карточки ниже.
            </div>
          )}
        </section>

        <hr className="border-white/[0.07]" />

        {/* Section 3: Per-Chat RAG Cards */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-medium text-[#A8A49C]">
              Карточки памяти ({session.cards.length})
            </span>
            <button
              type="button"
              onClick={() => setAddingCard((v) => !v)}
              className="inline-flex items-center gap-1 px-2 py-1 text-[11.5px] border border-white/[0.14] text-[#EAE7E1] hover:bg-[#1E1E1B] transition-colors cursor-pointer"
            >
              <PlusIcon size={11} />
              <span>Добавить</span>
            </button>
          </div>

          {/* Minimal filter tabs */}
          <div className="flex flex-wrap gap-1">
            {CATEGORIES.map((c) => {
              const active = catFilter === c;
              return (
                <button
                  key={c}
                  type="button"
                  onClick={() => setCatFilter(c)}
                  className={`px-2 py-0.5 text-[11px] border transition-colors cursor-pointer ${
                    active
                      ? 'border-white/30 bg-[#EAE7E1] text-[#111110] font-medium'
                      : 'border-white/[0.07] bg-transparent text-[#858179] hover:text-[#EAE7E1]'
                  }`}
                >
                  {CATEGORY_LABELS[c]}
                </button>
              );
            })}
          </div>

          {/* Add Card Form */}
          <AnimatePresence>
            {addingCard && (
              <motion.form
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                onSubmit={submitNewCard}
                className="border border-white/20 bg-[#181816] p-3 space-y-2 overflow-hidden"
              >
                <div className="flex gap-2">
                  <select
                    value={newCat}
                    onChange={(e) => setNewCat(e.target.value)}
                    className="bg-[#111110] border border-white/[0.12] px-2 py-1 text-[12px] text-[#EAE7E1] outline-none"
                  >
                    <option value="FACT">Факт</option>
                    <option value="DECISION">Решение</option>
                    <option value="CODE">Код</option>
                    <option value="PREF">Стиль</option>
                    <option value="ENTITY">Объект</option>
                  </select>
                  <input
                    required
                    value={newTitle}
                    onChange={(e) => setNewTitle(e.target.value)}
                    placeholder="Заголовок"
                    className="flex-1 min-w-0 bg-[#111110] border border-white/[0.12] px-2.5 py-1 text-[12px] text-[#EAE7E1] outline-none focus:border-white/30"
                  />
                </div>
                <textarea
                  required
                  rows={2}
                  value={newContent}
                  onChange={(e) => setNewContent(e.target.value)}
                  placeholder="Суть факта или правила…"
                  className="w-full bg-[#111110] border border-white/[0.12] p-2 text-[12px] text-[#EAE7E1] outline-none focus:border-white/30"
                />
                <input
                  value={newKeywords}
                  onChange={(e) => setNewKeywords(e.target.value)}
                  placeholder="Ключевые слова через запятую"
                  className="w-full bg-[#111110] border border-white/[0.12] px-2.5 py-1 text-[11.5px] text-[#A8A49C] outline-none"
                />
                <div className="flex justify-end gap-1.5 pt-1">
                  <button
                    type="button"
                    onClick={() => setAddingCard(false)}
                    className="fg-sq-btn py-1 px-2.5 text-[11.5px]"
                  >
                    Отмена
                  </button>
                  <button
                    type="submit"
                    className="fg-sq-btn fg-sq-primary py-1 px-2.5 text-[11.5px]"
                  >
                    <CheckIcon size={11} />
                    <span>Сохранить</span>
                  </button>
                </div>
              </motion.form>
            )}
          </AnimatePresence>

          {/* Cards list */}
          <div className="space-y-2.5">
            {sortedCards.length === 0 ? (
              <div className="py-5 text-center text-[12px] text-[#66635C] border border-dashed border-white/[0.08]">
                Карточек пока нет
              </div>
            ) : (
              sortedCards.map((card) => {
                const matchPct = activeMap.get(card.id) ?? 0;
                const isHit = matchPct > 0;
                const isEditing = editingCardId === card.id;
                const label = CATEGORY_LABELS[card.category.toUpperCase()] ?? card.category;

                return (
                  <motion.div
                    layout
                    key={card.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.18 }}
                    className={`border p-3 bg-[#181816] transition-colors ${
                      isHit ? 'border-[#E04F26]/70 bg-[#1B1614]' : 'border-white/[0.08]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1.5">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-[10px] text-[#8E8A82]">{label}</span>
                        {isHit && (
                          <span className="px-1.5 py-0.5 bg-[#E04F26] text-[#111110] font-mono text-[9.5px] font-semibold leading-none">
                            {matchPct}%
                          </span>
                        )}
                        {card.pinned && (
                          <span className="font-mono text-[10px] text-[#EAE7E1]">закреплено</span>
                        )}
                      </div>

                      <div className="flex items-center gap-0.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => onPatchCard(card.id, { pinned: !card.pinned })}
                          title={card.pinned ? 'Открепить' : 'Закрепить в контексте'}
                          className={`p-1 cursor-pointer transition-colors ${
                            card.pinned ? 'text-[#E04F26]' : 'text-[#6E6B64] hover:text-[#EAE7E1]'
                          }`}
                        >
                          <PinIcon size={12} filled={card.pinned} />
                        </button>
                        <button
                          type="button"
                          onClick={() => startEditCard(card)}
                          title="Редактировать"
                          className="p-1 text-[#6E6B64] hover:text-[#EAE7E1] cursor-pointer"
                        >
                          <EditIcon size={12} />
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteCard(card.id)}
                          title="Удалить"
                          className="p-1 text-[#6E6B64] hover:text-[#E04F26] cursor-pointer"
                        >
                          <TrashIcon size={12} />
                        </button>
                      </div>
                    </div>

                    {isEditing ? (
                      <div className="space-y-1.5">
                        <input
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          className="w-full bg-[#111110] border border-white/25 px-2 py-1 text-[12.5px] text-white outline-none"
                        />
                        <textarea
                          rows={3}
                          value={editContent}
                          onChange={(e) => setEditContent(e.target.value)}
                          className="w-full bg-[#111110] border border-white/[0.12] p-2 text-[12px] text-[#EAE7E1] outline-none"
                        />
                        <input
                          value={editKeywords}
                          onChange={(e) => setEditKeywords(e.target.value)}
                          className="w-full bg-[#111110] border border-white/[0.12] px-2 py-1 text-[11px] text-[#9E9A92] outline-none"
                        />
                        <div className="flex justify-end gap-1.5 pt-1">
                          <button
                            type="button"
                            onClick={() => setEditingCardId(null)}
                            className="px-2 py-0.5 text-[11px] text-[#8E8A82] cursor-pointer"
                          >
                            Отмена
                          </button>
                          <button
                            type="button"
                            onClick={() => saveEditCard(card.id)}
                            className="px-2 py-0.5 text-[11px] bg-[#EAE7E1] text-[#111110] font-medium cursor-pointer"
                          >
                            Сохранить
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="text-[13px] font-medium text-[#F1EEE8] mb-1 leading-snug">
                          {card.title}
                        </div>
                        <div className="text-[12.5px] leading-[1.58] text-[#B4B0A8]">
                          {card.content}
                        </div>
                        {card.keywords.length > 0 && (
                          <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[10px] text-[#75726A]">
                            {card.keywords.slice(0, 5).map((kw, i) => (
                              <span key={i}>#{kw}</span>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </motion.div>
                );
              })
            )}
          </div>
        </section>
      </>
        )}
      </div>
    </aside>
  );
};
