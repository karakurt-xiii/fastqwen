import React, { useEffect, useState } from 'react';
import type { LoreEntry, SceneHud, WorldState, WorldSummary } from '../types';
import { CheckIcon, EditIcon, PinIcon, PlusIcon, RecapIcon, TrashIcon } from './Icons';

const KINDS = ['ALL', 'CHARACTER', 'LOCATION', 'LORE', 'ITEM', 'FACTION'] as const;
type KindFilter = (typeof KINDS)[number];

const KIND_LABELS: Record<KindFilter, string> = {
  ALL: 'Все',
  CHARACTER: 'Персонажи',
  LOCATION: 'Места',
  LORE: 'Лор',
  ITEM: 'Предметы',
  FACTION: 'Фракции',
};

const KIND_BADGE: Record<string, string> = {
  CHARACTER: 'text-[#E04F26] border-[#E04F26]/30 bg-[#E04F26]/10',
  LOCATION: 'text-[#3FB950] border-[#3FB950]/30 bg-[#3FB950]/10',
  LORE: 'text-[#BDB8AE] border-white/[0.08] bg-white/[0.04]',
  ITEM: 'text-[#BDB8AE] border-white/[0.08] bg-white/[0.04]',
  FACTION: 'text-[#BDB8AE] border-white/[0.08] bg-white/[0.04]',
};

const EMPTY_SCENE: SceneHud = {
  location: '',
  time: '',
  present_characters: [],
  absent_characters: [],
  active_hooks: [],
  notes: '',
};

function splitList(value: string): string[] {
  return value
    .split(/[,;\n]/)
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
}

function joinList(value: string[] | undefined): string {
  return Array.isArray(value) ? value.join(', ') : '';
}

function extractWikilinks(text: string): string[] {
  const found: string[] = [];
  const re = /\[\[([^\]]+)\]\]/g;
  let match: RegExpExecArray | null = re.exec(text);
  while (match !== null) {
    const link = match[1].trim();
    if (link.length > 0 && found.indexOf(link) === -1) found.push(link);
    match = re.exec(text);
  }
  return found;
}

export interface WorldPanelProps {
  world: WorldState | null;
  worlds: WorldSummary[];
  isDreaming: boolean;
  isStreaming: boolean;
  autoDream?: boolean;
  onToggleAutoDream?: (v: boolean) => void;
  onSelectWorld: (worldId: string) => void;
  onCreateWorld: (name: string) => void;
  onDeleteWorld?: (worldId: string) => void;
  onSaveScene: (scene: SceneHud) => void;
  onCreateEntry: (entry: {
    kind: string;
    name: string;
    triggers: string[];
    pinned: boolean;
    compiled_truth: string;
  }) => void;
  onPatchEntry: (
    entryId: string,
    patch: Partial<Pick<LoreEntry, 'kind' | 'name' | 'triggers' | 'pinned' | 'compiled_truth'>>,
  ) => void;
  onDeleteEntry: (entryId: string) => void;
  onTriggerDream: () => void;
}

type SceneDraft = SceneHud & {
  present_characters_text?: string;
  absent_characters_text?: string;
  active_hooks_text?: string;
};

const ENTRY_KINDS: Exclude<KindFilter, 'ALL'>[] = [
  'CHARACTER',
  'LOCATION',
  'LORE',
  'ITEM',
  'FACTION',
];

export const WorldPanel: React.FC<WorldPanelProps> = ({
  world,
  worlds,
  isDreaming,
  isStreaming: _isStreaming,
  autoDream = true,
  onToggleAutoDream,
  onSelectWorld,
  onCreateWorld,
  onDeleteWorld,
  onSaveScene,
  onCreateEntry,
  onPatchEntry,
  onDeleteEntry,
  onTriggerDream,
}) => {
  const [showNewWorld, setShowNewWorld] = useState(false);
  const [newWorldName, setNewWorldName] = useState('');
  const [confirmDeleteWorld, setConfirmDeleteWorld] = useState(false);
  const [kindFilter, setKindFilter] = useState<KindFilter>('ALL');
  const [showEntryForm, setShowEntryForm] = useState(false);
  const [entryKind, setEntryKind] = useState<string>('CHARACTER');
  const [entryName, setEntryName] = useState('');
  const [entryTriggers, setEntryTriggers] = useState('');
  const [entryTruth, setEntryTruth] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editKind, setEditKind] = useState<string>('CHARACTER');
  const [editName, setEditName] = useState('');
  const [editTriggers, setEditTriggers] = useState('');
  const [editTruth, setEditTruth] = useState('');
  const [sceneEditing, setSceneEditing] = useState(false);
  const [sceneDraft, setSceneDraft] = useState<SceneDraft>(EMPTY_SCENE);
  const [openTimelines, setOpenTimelines] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setShowNewWorld(false);
    setNewWorldName('');
    setConfirmDeleteWorld(false);
    setKindFilter('ALL');
    setShowEntryForm(false);
    setEditingId(null);
    setSceneEditing(false);
    setOpenTimelines({});
  }, [world?.id]);

  useEffect(() => {
    setSceneDraft(world?.scene ? { ...EMPTY_SCENE, ...world.scene } : EMPTY_SCENE);
  }, [world?.id, world?.scene]);

  const entries: LoreEntry[] = world?.entries ?? [];
  const scene: SceneHud = world?.scene ?? EMPTY_SCENE;
  const dreamCount: number = world?.dream_count ?? 0;

  const visibleEntries = entries.filter((entry) =>
    kindFilter === 'ALL' ? true : entry.kind === kindFilter,
  );
  const sortedEntries = [...visibleEntries].sort((a, b) => {
    const ap = a.pinned ? 0 : 1;
    const bp = b.pinned ? 0 : 1;
    if (ap !== bp) return ap - bp;
    return a.name.localeCompare(b.name, 'ru');
  });

  const handleSelectWorld = (event: React.ChangeEvent<HTMLSelectElement>) => {
    const next = event.target.value;
    if (next) onSelectWorld(next);
  };

  const submitNewWorld = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = newWorldName.trim();
    if (!name) return;
    onCreateWorld(name);
    setNewWorldName('');
    setShowNewWorld(false);
  };

  const submitEntry = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = entryName.trim();
    if (!name) return;
    onCreateEntry({
      kind: entryKind,
      name,
      triggers: splitList(entryTriggers),
      pinned: false,
      compiled_truth: entryTruth.trim(),
    });
    setEntryName('');
    setEntryTriggers('');
    setEntryTruth('');
    setShowEntryForm(false);
  };

  const startEdit = (entry: LoreEntry) => {
    setEditingId(entry.id);
    setEditKind(entry.kind);
    setEditName(entry.name);
    setEditTriggers(joinList(entry.triggers));
    setEditTruth(entry.compiled_truth ?? '');
  };

  const submitEdit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!editingId) return;
    const name = editName.trim();
    if (!name) return;
    onPatchEntry(editingId, {
      kind: editKind,
      name,
      triggers: splitList(editTriggers),
      compiled_truth: editTruth.trim(),
    });
    setEditingId(null);
  };

  const saveScene = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onSaveScene({
      location: sceneDraft.location.trim(),
      time: sceneDraft.time.trim(),
      present_characters: splitList(sceneDraft.present_characters_text ?? ''),
      absent_characters: splitList(sceneDraft.absent_characters_text ?? ''),
      active_hooks: splitList(sceneDraft.active_hooks_text ?? ''),
      notes: sceneDraft.notes.trim(),
    });
    setSceneEditing(false);
  };

  const toggleTimeline = (entryId: string) => {
    setOpenTimelines((prev) => ({ ...prev, [entryId]: !prev[entryId] }));
  };

  const sceneRows: Array<{ label: string; value: string }> = [
    { label: 'Локация', value: scene.location ?? '' },
    { label: 'Время', value: scene.time ?? '' },
    { label: 'Присутствуют', value: joinList(scene.present_characters) },
    { label: 'Отсутствуют', value: joinList(scene.absent_characters) },
    { label: 'Активные зацепки', value: joinList(scene.active_hooks) },
    { label: 'Заметки', value: scene.notes ?? '' },
  ];

  return (
    <aside className="flex h-full w-full flex-col overflow-y-auto bg-[#111110] text-[#EAE7E1]">
      <header className="sticky top-0 z-10 border-b border-white/[0.08] bg-[#151513]/95 px-4 py-3 backdrop-blur sm:px-5">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="truncate text-[13px] font-semibold tracking-wide text-[#EAE7E1]">
              Мир / Лорбук
            </h2>
            <p className="truncate text-[11px] text-[#78746C]">
              {world ? world.name : 'Мир не выбран'}
            </p>
            {onToggleAutoDream ? (
              <label className="mt-1 inline-flex items-center gap-1.5 text-[11px] text-[#9A968E] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={autoDream}
                  onChange={(e) => onToggleAutoDream(e.target.checked)}
                  className="accent-[#E04F26]"
                />
                <span>Авто-сон после каждого хода</span>
              </label>
            ) : null}
          </div>
          <button
            type="button"
            onClick={onTriggerDream}
            disabled={isDreaming || !world}
            className="flex shrink-0 items-center gap-1.5 rounded-md border border-[#E04F26]/30 bg-[#E04F26]/10 px-2.5 py-1.5 text-[11px] font-medium text-[#E04F26] transition-colors hover:bg-[#E04F26]/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RecapIcon className="h-3.5 w-3.5" />
            {isDreaming ? 'Сон...' : 'Сон'}
            <span className="rounded bg-black/30 px-1 text-[10px] text-[#BDB8AE]">
              {dreamCount}
            </span>
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <select
            value={world?.id ?? ''}
            onChange={handleSelectWorld}
            className="min-w-0 flex-1 rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none focus:border-[#E04F26]/40"
          >
            {worlds.length === 0 ? <option value="">Миров нет</option> : null}
            {worlds.map((summary: WorldSummary) => (
              <option key={summary.id} value={summary.id}>
                {summary.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => {
              setConfirmDeleteWorld(false);
              setShowNewWorld((prev) => !prev);
            }}
            className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[11px] text-[#BDB8AE] transition-colors hover:border-[#3FB950]/40 hover:text-[#3FB950] cursor-pointer"
          >
            <PlusIcon className="h-3.5 w-3.5" />
            Мир
          </button>
          {world && onDeleteWorld && !confirmDeleteWorld ? (
            <button
              type="button"
              onClick={() => {
                setShowNewWorld(false);
                setConfirmDeleteWorld(true);
              }}
              title="Удалить текущий мир"
              aria-label="Удалить мир"
              className="flex items-center justify-center rounded-md border border-white/[0.08] bg-[#181816] p-2 text-[#78746C] transition-colors hover:border-[#E04F26]/40 hover:text-[#E04F26] active:text-[#E04F26] cursor-pointer"
            >
              <TrashIcon className="h-3.5 w-3.5" />
            </button>
          ) : null}
        </div>

        {world && onDeleteWorld && confirmDeleteWorld ? (
          <div className="mt-2 flex items-center justify-between gap-2 rounded-md border border-[#E04F26]/40 bg-[#241410] px-2.5 py-1.5 text-[11.5px]">
            <span className="truncate text-[#EAE7E1]">Удалить «{world.name}»?</span>
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  onDeleteWorld(world.id);
                  setConfirmDeleteWorld(false);
                }}
                className="rounded border border-[#E04F26]/60 bg-[#E04F26] px-2 py-0.5 text-[11px] font-medium text-[#111110] hover:bg-[#ED5D34] cursor-pointer"
              >
                Да
              </button>
              <button
                type="button"
                onClick={() => setConfirmDeleteWorld(false)}
                className="rounded border border-white/[0.12] px-2 py-0.5 text-[11px] text-[#BDB8AE] hover:text-white cursor-pointer"
              >
                Отмена
              </button>
            </div>
          </div>
        ) : null}

        {showNewWorld ? (
          <form onSubmit={submitNewWorld} className="mt-2 flex items-center gap-2">
            <input
              value={newWorldName}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setNewWorldName(event.target.value)
              }
              placeholder="Название нового мира"
              className="min-w-0 flex-1 rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#3FB950]/40"
            />
            <button
              type="submit"
              className="rounded-md border border-[#3FB950]/30 bg-[#3FB950]/10 px-2.5 py-1.5 text-[11px] text-[#3FB950] hover:bg-[#3FB950]/20"
            >
              Создать
            </button>
          </form>
        ) : null}
      </header>

      <section className="border-b border-white/[0.08] px-4 py-4 sm:px-5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#78746C]">
            Трекер Сцены (HUD)
          </h3>
          {world && !sceneEditing ? (
            <button
              type="button"
              onClick={() => {
                setSceneDraft({
                  ...EMPTY_SCENE,
                  ...scene,
                  present_characters_text: joinList(scene.present_characters),
                  absent_characters_text: joinList(scene.absent_characters),
                  active_hooks_text: joinList(scene.active_hooks),
                });
                setSceneEditing(true);
              }}
              className="flex items-center gap-1 rounded-md border border-white/[0.08] px-2 py-1 text-[11px] text-[#BDB8AE] hover:border-[#E04F26]/40 hover:text-[#E04F26]"
            >
              <EditIcon className="h-3.5 w-3.5" />
              Править
            </button>
          ) : null}
        </div>

        {sceneEditing ? (
          <form onSubmit={saveScene} className="mt-3 space-y-2">
            <input
              value={sceneDraft.location}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setSceneDraft((prev) => ({ ...prev, location: event.target.value }))
              }
              placeholder="Локация"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <input
              value={sceneDraft.time}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setSceneDraft((prev) => ({ ...prev, time: event.target.value }))
              }
              placeholder="Время"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <input
              value={sceneDraft.present_characters_text ?? ''}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setSceneDraft((prev) => ({
                  ...prev,
                  present_characters_text: event.target.value,
                }))
              }
              placeholder="Присутствуют (через запятую)"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <input
              value={sceneDraft.absent_characters_text ?? ''}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setSceneDraft((prev) => ({
                  ...prev,
                  absent_characters_text: event.target.value,
                }))
              }
              placeholder="Отсутствуют (через запятую)"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <input
              value={sceneDraft.active_hooks_text ?? ''}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setSceneDraft((prev) => ({
                  ...prev,
                  active_hooks_text: event.target.value,
                }))
              }
              placeholder="Активные зацепки (через запятую)"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <textarea
              value={sceneDraft.notes}
              onChange={(event: React.ChangeEvent<HTMLTextAreaElement>) =>
                setSceneDraft((prev) => ({ ...prev, notes: event.target.value }))
              }
              placeholder="Заметки сцены"
              rows={3}
              className="w-full resize-y rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <div className="flex items-center gap-2">
              <button
                type="submit"
                className="flex items-center gap-1 rounded-md border border-[#3FB950]/30 bg-[#3FB950]/10 px-2.5 py-1.5 text-[11px] text-[#3FB950] hover:bg-[#3FB950]/20"
              >
                <CheckIcon className="h-3.5 w-3.5" />
                Сохранить
              </button>
              <button
                type="button"
                onClick={() => setSceneEditing(false)}
                className="rounded-md border border-white/[0.08] px-2.5 py-1.5 text-[11px] text-[#78746C] hover:text-[#BDB8AE]"
              >
                Отмена
              </button>
            </div>
          </form>
        ) : (
          <dl className="mt-3 space-y-2">
            {sceneRows.map((row) => (
              <div key={row.label} className="rounded-md border border-white/[0.08] bg-[#151513] px-2.5 py-2">
                <dt className="text-[10px] uppercase tracking-[0.12em] text-[#78746C]">
                  {row.label}
                </dt>
                <dd className="mt-0.5 whitespace-pre-wrap break-words text-[12px] leading-relaxed text-[#BDB8AE]">
                  {row.value || <span className="text-[#78746C]">—</span>}
                </dd>
              </div>
            ))}
          </dl>
        )}
      </section>

      <section className="flex-1 px-4 py-4 sm:px-5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#78746C]">
            Живой Лорбук
          </h3>
          <span className="text-[11px] text-[#78746C]">{entries.length} записей</span>
        </div>

        <div className="mt-3 flex flex-wrap gap-1.5">
          {KINDS.map((kind) => {
            const active = kindFilter === kind;
            return (
              <button
                key={kind}
                type="button"
                onClick={() => setKindFilter(kind)}
                className={
                  active
                    ? 'rounded-full border border-[#E04F26]/40 bg-[#E04F26]/15 px-2.5 py-1 text-[11px] text-[#E04F26]'
                    : 'rounded-full border border-white/[0.08] bg-[#151513] px-2.5 py-1 text-[11px] text-[#78746C] hover:text-[#BDB8AE]'
                }
              >
                {KIND_LABELS[kind]}
              </button>
            );
          })}
        </div>

        {world && !showEntryForm ? (
          <button
            type="button"
            onClick={() => setShowEntryForm(true)}
            className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-md border border-dashed border-white/[0.08] bg-[#151513] px-3 py-2 text-[12px] text-[#BDB8AE] transition-colors hover:border-[#3FB950]/40 hover:text-[#3FB950]"
          >
            <PlusIcon className="h-3.5 w-3.5" />
            Запись
          </button>
        ) : null}

        {showEntryForm ? (
          <form
            onSubmit={submitEntry}
            className="mt-3 space-y-2 rounded-md border border-white/[0.08] bg-[#151513] p-3"
          >
            <select
              value={entryKind}
              onChange={(event: React.ChangeEvent<HTMLSelectElement>) =>
                setEntryKind(event.target.value)
              }
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none focus:border-[#E04F26]/40"
            >
              {KINDS.filter((kind) => kind !== 'ALL').map((kind) => (
                <option key={kind} value={kind}>
                  {KIND_LABELS[kind]}
                </option>
              ))}
            </select>
            <input
              value={entryName}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setEntryName(event.target.value)
              }
              placeholder="Название записи"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <input
              value={entryTriggers}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) =>
                setEntryTriggers(event.target.value)
              }
              placeholder="Триггеры (через запятую)"
              className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <textarea
              value={entryTruth}
              onChange={(event: React.ChangeEvent<HTMLTextAreaElement>) =>
                setEntryTruth(event.target.value)
              }
              placeholder="Скомпилированная истина"
              rows={3}
              className="w-full resize-y rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] placeholder:text-[#78746C] outline-none focus:border-[#E04F26]/40"
            />
            <div className="flex items-center gap-2">
              <button
                type="submit"
                className="flex items-center gap-1 rounded-md border border-[#3FB950]/30 bg-[#3FB950]/10 px-2.5 py-1.5 text-[11px] text-[#3FB950] hover:bg-[#3FB950]/20"
              >
                <CheckIcon className="h-3.5 w-3.5" />
                Добавить
              </button>
              <button
                type="button"
                onClick={() => setShowEntryForm(false)}
                className="rounded-md border border-white/[0.08] px-2.5 py-1.5 text-[11px] text-[#78746C] hover:text-[#BDB8AE]"
              >
                Отмена
              </button>
            </div>
          </form>
        ) : null}

        <div className="mt-3 space-y-2.5">
          {sortedEntries.length === 0 ? (
            <p className="rounded-md border border-dashed border-white/[0.08] bg-[#151513] px-3 py-6 text-center text-[12px] text-[#78746C]">
              {world ? 'Записей нет' : 'Выберите или создайте мир'}
            </p>
          ) : null}

          {sortedEntries.map((entry) => {
            const links = extractWikilinks(entry.compiled_truth ?? '');
            const timeline = entry.timeline ?? [];
            const timelineOpen = openTimelines[entry.id] === true;
            const isEditing = editingId === entry.id;

            return (
              <article
                key={entry.id}
                className={
                  entry.pinned
                    ? 'rounded-md border border-[#E04F26]/25 bg-[#151513] p-3'
                    : 'rounded-md border border-white/[0.08] bg-[#151513] p-3'
                }
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={
                          'rounded border px-1.5 py-0.5 text-[10px] uppercase tracking-wide ' +
                          (KIND_BADGE[entry.kind] ?? KIND_BADGE.LORE)
                        }
                      >
                        {KIND_LABELS[(entry.kind as KindFilter) in KIND_LABELS ? (entry.kind as KindFilter) : 'LORE']}
                      </span>
                      {entry.pinned ? (
                        <span className="rounded border border-[#E04F26]/30 bg-[#E04F26]/10 px-1.5 py-0.5 text-[10px] text-[#E04F26]">
                          закреплено
                        </span>
                      ) : null}
                    </div>
                    <h4 className="mt-1 break-words text-[13px] font-semibold text-[#EAE7E1]">
                      {entry.name}
                    </h4>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onPatchEntry(entry.id, { pinned: !entry.pinned })}
                      aria-label="Закрепить"
                      className={
                        entry.pinned
                          ? 'rounded border border-[#E04F26]/30 bg-[#E04F26]/10 p-1.5 text-[#E04F26]'
                          : 'rounded border border-white/[0.08] p-1.5 text-[#78746C] hover:text-[#E04F26]'
                      }
                    >
                      <PinIcon className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => (isEditing ? setEditingId(null) : startEdit(entry))}
                      aria-label="Править"
                      className="rounded border border-white/[0.08] p-1.5 text-[#78746C] hover:text-[#BDB8AE]"
                    >
                      <EditIcon className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteEntry(entry.id)}
                      aria-label="Удалить"
                      className="rounded border border-white/[0.08] p-2 text-[#78746C] hover:text-[#E04F26] active:text-[#E04F26] cursor-pointer"
                    >
                      <TrashIcon className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {isEditing ? (
                  <form onSubmit={submitEdit} className="mt-2.5 space-y-2">
                    <select
                      value={editKind}
                      onChange={(event: React.ChangeEvent<HTMLSelectElement>) =>
                        setEditKind(event.target.value)
                      }
                      className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none"
                    >
                      {ENTRY_KINDS.map((k) => (
                        <option key={k} value={k}>
                          {KIND_LABELS[k]}
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      value={editName}
                      onChange={(e) => setEditName(e.target.value)}
                      placeholder="Название"
                      className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none"
                    />
                    <input
                      type="text"
                      value={editTriggers}
                      onChange={(e) => setEditTriggers(e.target.value)}
                      placeholder="Триггеры через запятую"
                      className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none"
                    />
                    <textarea
                      rows={3}
                      value={editTruth}
                      onChange={(e) => setEditTruth(e.target.value)}
                      placeholder="Актуальное состояние (Compiled Truth, можно [[Ссылки]])"
                      className="w-full rounded-md border border-white/[0.08] bg-[#181816] px-2.5 py-1.5 text-[12px] text-[#EAE7E1] outline-none resize-y"
                    />
                    <div className="flex justify-end gap-1.5">
                      <button
                        type="button"
                        onClick={() => setEditingId(null)}
                        className="rounded border border-white/[0.08] px-2.5 py-1 text-[11px] text-[#78746C] hover:text-[#EAE7E1] cursor-pointer"
                      >
                        Отмена
                      </button>
                      <button
                        type="submit"
                        className="inline-flex items-center gap-1 rounded bg-[#EAE7E1] px-2.5 py-1 text-[11px] font-medium text-[#111110] cursor-pointer"
                      >
                        <CheckIcon className="h-3 w-3" />
                        <span>Сохранить</span>
                      </button>
                    </div>
                  </form>
                ) : (
                  <div className="mt-2 space-y-2">
                    {entry.compiled_truth ? (
                      <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-[#BDB8AE]">
                        {entry.compiled_truth}
                      </p>
                    ) : null}

                    {entry.voice_profile ? (
                      <p className="text-[11px] italic text-[#9A968E] border-l-2 border-[#E04F26]/40 pl-2">
                        Голос: {entry.voice_profile}
                      </p>
                    ) : null}

                    {entry.triggers && entry.triggers.length > 0 ? (
                      <div className="flex flex-wrap gap-1">
                        {entry.triggers.map((tr) => (
                          <span
                            key={tr}
                            className="rounded border border-white/[0.07] bg-[#111110] px-1.5 py-0.5 font-mono text-[10px] text-[#78746C]"
                          >
                            {tr}
                          </span>
                        ))}
                      </div>
                    ) : null}

                    {(links.length > 0 || (entry.links && entry.links.length > 0)) ? (
                      <div className="flex flex-wrap gap-1">
                        {Array.from(new Set([...(entry.links ?? []), ...links])).map((lk) => (
                          <span
                            key={lk}
                            className="rounded border border-[#3FB950]/25 bg-[#3FB950]/10 px-1.5 py-0.5 text-[10px] text-[#3FB950]"
                          >
                            [[{lk}]]
                          </span>
                        ))}
                      </div>
                    ) : null}

                    {timeline.length > 0 ? (
                      <div className="pt-1 border-t border-white/[0.06]">
                        <button
                          type="button"
                          onClick={() => toggleTimeline(entry.id)}
                          className="text-[11px] text-[#78746C] hover:text-[#EAE7E1] cursor-pointer"
                        >
                          {timelineOpen ? '▾' : '▸'} Хронология ({timeline.length})
                        </button>
                        {timelineOpen ? (
                          <ul className="mt-1.5 space-y-1.5">
                            {timeline.map((ev) => (
                              <li
                                key={ev.id}
                                className="rounded border border-white/[0.06] bg-[#111110] p-2 text-[11px] text-[#BDB8AE]"
                              >
                                <div>{ev.event}</div>
                                {ev.witnesses && ev.witnesses.length > 0 ? (
                                  <div className="mt-1 text-[10px] text-[#78746C]">
                                    Свидетели: {ev.witnesses.join(', ')}
                                  </div>
                                ) : null}
                              </li>
                            ))}
                          </ul>
                        ) : null}
                      </div>
                    ) : null}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </section>
    </aside>
  );
};

