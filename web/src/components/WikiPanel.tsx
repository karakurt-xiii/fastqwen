import React, { useCallback, useEffect, useState } from 'react';
import { api } from '../api';
import type { WikiPage, WikiPageSummary } from '../types';
import { CheckIcon, PlusIcon, RecapIcon, TrashIcon } from './Icons';

function slugifyFolder(name: string): string {
  return name.trim().toLowerCase().replace(/\s+/g, '-');
}

interface WikiPanelProps {
  chatId?: string;
  disabled?: boolean;
}

export const WikiPanel: React.FC<WikiPanelProps> = ({ chatId, disabled = false }) => {
  const [pages, setPages] = useState<WikiPageSummary[]>([]);
  const [folderFilter, setFolderFilter] = useState<string>('ALL');
  const [noteFolder, setNoteFolder] = useState<string>('');
  const [selected, setSelected] = useState<WikiPage | null>(null);
  const [editContent, setEditContent] = useState('');
  const [noteText, setNoteText] = useState('');
  const [addingNote, setAddingNote] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [customFolders, setCustomFolders] = useState<string[]>([]);
  const [addingFolder, setAddingFolder] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const [editFolder, setEditFolder] = useState('');

  const loadList = useCallback(async () => {
    try {
      const res = await api.listWiki();
      setPages(res.pages);
    } catch {
      // ignore if offline
    }
  }, []);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  const handleOpenPage = async (slug: string) => {
    try {
      const p = await api.getWikiPage(slug);
      setSelected(p);
      setEditContent(p.content);
      setEditFolder(p.folder || '');
    } catch {
      setStatusMsg('Не удалось открыть страницу');
    }
  };

  const handleSavePage = async () => {
    if (!selected) return;
    setBusy(true);
    try {
      const baseSlug = selected.slug.includes('/')
        ? selected.slug.split('/').pop()!
        : selected.slug;
      const targetSlug = editFolder ? `${editFolder}/${baseSlug}` : baseSlug;
      const p = await api.saveWikiPage(targetSlug, editContent);
      if (targetSlug !== selected.slug) {
        await api.deleteWikiPage(selected.slug);
      }
      setSelected(p);
      await loadList();
      setStatusMsg(`Сохранено: ${p.slug}.md`);
    } finally {
      setBusy(false);
    }
  };

  const handleDeletePage = async (slug: string) => {
    setBusy(true);
    try {
      await api.deleteWikiPage(slug);
      if (selected?.slug === slug) setSelected(null);
      await loadList();
      setStatusMsg(`Удалено: ${slug}.md`);
    } finally {
      setBusy(false);
    }
  };

  const handleIngest = async (opts: { chat_id?: string; text?: string }) => {
    setBusy(true);
    setStatusMsg('Qwen 4 компилирует знания в fq_wiki/...');
    try {
      const res = await api.ingestWiki(opts);
      setPages(res.pages);
      if (res.updated_pages.length > 0) {
        setNoteText('');
        setAddingNote(false);
      }
      setStatusMsg(
        res.updated_pages.length > 0
          ? `Обновлено (${res.elapsed_sec}с): ${res.updated_pages.join(', ')}`
          : `Готово (${res.elapsed_sec}с), без изменений`,
      );
    } catch (e) {
      setStatusMsg(`Ошибка: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="text-[11px] text-[#8E8A82] leading-relaxed">
        Глобальная база знаний <span className="font-mono text-[#CFCBC3]">fq_wiki/*.md</span> (LLM Wiki).
        Релевантные страницы автоматически подтягиваются во все чаты.
      </div>

      <div className="flex flex-wrap gap-2">
        {chatId && (
          <button
            type="button"
            disabled={disabled || busy}
            onClick={() => handleIngest({ chat_id: chatId })}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[11.5px] bg-[#E04F26]/15 border border-[#E04F26]/40 text-[#F5F2EC] hover:bg-[#E04F26]/25 disabled:opacity-40 cursor-pointer"
          >
            <RecapIcon size={12} />
            <span>Компилировать чат в Wiki</span>
          </button>
        )}
        <button
          type="button"
          disabled={disabled || busy}
          onClick={() => setAddingNote((v) => !v)}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[11.5px] bg-[#1B1B18] border border-white/[0.12] text-[#CFCBC3] hover:text-[#F5F2EC] disabled:opacity-40 cursor-pointer"
        >
          <PlusIcon size={12} />
          <span>Заметка в Wiki</span>
        </button>
      </div>

      {statusMsg && (
        <div className="px-2.5 py-1.5 text-[11px] font-mono bg-[#181816] border border-white/[0.1] text-[#D8D4CC]">
          {statusMsg}
        </div>
      )}

      {addingNote && (
        <div className="space-y-2 p-2.5 bg-[#151513] border border-white/[0.1]">
          <input
            type="text"
            value={noteFolder}
            onChange={(e) => setNoteFolder(e.target.value)}
            placeholder="Папка (необязательно, напр. personal или projects)"
            className="w-full bg-[#10100E] border border-white/[0.1] px-2 py-1.5 text-[11.5px] font-mono text-[#F1EEE8] outline-none"
          />
          <textarea
            rows={4}
            value={noteText}
            onChange={(e) => setNoteText(e.target.value)}
            placeholder="Вставь заметку, факты о проекте или статью — Qwen 4 сама разложит по .md-страницам..."
            className="w-full bg-[#10100E] border border-white/[0.1] p-2 text-[12px] text-[#F1EEE8] outline-none resize-y"
          />
          <button
            type="button"
            disabled={disabled || busy || !noteText.trim()}
            onClick={() =>
              handleIngest({
                text: noteFolder.trim()
                  ? `[Target folder: ${noteFolder.trim()}]\n${noteText}`
                  : noteText,
              })
            }
            className="px-3 py-1 text-[11.5px] bg-[#F5F2EC] text-[#10100E] font-medium disabled:opacity-40 cursor-pointer"
          >
            Скомпилировать в Wiki
          </button>
        </div>
      )}

      {!selected && (() => {
        const pageFolders = Array.from(new Set(pages.map((p) => p.folder || '').filter(Boolean)));
        const allFolders = Array.from(new Set([...pageFolders, ...customFolders])).sort();
        return (
          <div className="space-y-1.5">
            <div className="flex flex-wrap gap-1.5 items-center">
              {['ALL', ...allFolders, '__ROOT__'].map((f) => {
                const label = f === 'ALL' ? 'Все' : f === '__ROOT__' ? 'Корень' : `/${f}`;
                const active = folderFilter === f;
                return (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setFolderFilter(f)}
                    className={`px-2 py-0.5 text-[11px] font-mono border cursor-pointer transition-colors ${
                      active
                        ? 'bg-[#E04F26]/20 border-[#E04F26]/50 text-[#F5F2EC]'
                        : 'bg-[#161614] border-white/[0.08] text-[#8E8A82] hover:text-[#EAE7E1]'
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => setAddingFolder((v) => !v)}
                className="inline-flex items-center gap-0.5 px-2 py-0.5 text-[11px] font-mono border border-dashed border-white/[0.15] text-[#8E8A82] hover:text-[#EAE7E1] cursor-pointer"
              >
                <PlusIcon size={10} />
                <span>Папка</span>
              </button>
            </div>
            {addingFolder && (
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={newFolderName}
                  onChange={(e) => setNewFolderName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && newFolderName.trim()) {
                      const slug = slugifyFolder(newFolderName);
                      if (slug && !allFolders.includes(slug)) {
                        setCustomFolders((prev) => [...prev, slug]);
                        setFolderFilter(slug);
                      }
                      setNewFolderName('');
                      setAddingFolder(false);
                    }
                  }}
                  placeholder="имя-папки"
                  className="bg-[#10100E] border border-white/[0.1] px-2 py-0.5 text-[11px] font-mono text-[#F1EEE8] outline-none w-32"
                  autoFocus
                />
                <button
                  type="button"
                  disabled={!newFolderName.trim()}
                  onClick={() => {
                    const slug = slugifyFolder(newFolderName);
                    if (slug && !allFolders.includes(slug)) {
                      setCustomFolders((prev) => [...prev, slug]);
                      setFolderFilter(slug);
                    }
                    setNewFolderName('');
                    setAddingFolder(false);
                  }}
                  className="px-2 py-0.5 text-[11px] bg-[#F5F2EC] text-[#10100E] font-medium disabled:opacity-40 cursor-pointer"
                >
                  OK
                </button>
              </div>
            )}
          </div>
        );
      })()}

      {selected ? (
        <div className="space-y-2 p-2.5 bg-[#151513] border border-white/[0.12]">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-[11.5px] text-[#E04F26]">{selected.slug}.md</span>
            <button
              type="button"
              onClick={() => setSelected(null)}
              className="text-[11px] text-[#8E8A82] hover:text-[#F5F2EC] cursor-pointer"
            >
              ← К списку
            </button>
          </div>
          <input
            type="text"
            value={editFolder}
            onChange={(e) => setEditFolder(e.target.value)}
            placeholder="Папка (напр. projects или personal)"
            className="w-full bg-[#10100E] border border-white/[0.1] px-2 py-1.5 text-[11.5px] font-mono text-[#F1EEE8] outline-none"
          />
          <textarea
            rows={12}
            value={editContent}
            onChange={(e) => setEditContent(e.target.value)}
            className="w-full bg-[#10100E] border border-white/[0.1] p-2 font-mono text-[11.5px] leading-relaxed text-[#ECE9E2] outline-none resize-y"
          />
          <div className="flex items-center justify-between">
            <button
              type="button"
              disabled={busy}
              onClick={handleSavePage}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-[11.5px] bg-[#F5F2EC] text-[#10100E] font-medium disabled:opacity-40 cursor-pointer"
            >
              <CheckIcon size={12} />
              <span>Сохранить</span>
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleDeletePage(selected.slug)}
              className="inline-flex items-center gap-1 text-[11.5px] text-[#8E8A82] hover:text-[#E04F26] cursor-pointer"
            >
              <TrashIcon size={12} />
              <span>Удалить</span>
            </button>
          </div>
        </div>
      ) : pages.length === 0 ? (
        <div className="p-4 text-center text-[12px] text-[#6B6861] border border-dashed border-white/[0.08]">
          Пока нет страниц. Нажми «Компилировать чат в Wiki» или добавь заметку.
        </div>
      ) : (
        <div className="space-y-1.5">
          {pages
            .filter((p) =>
              folderFilter === 'ALL'
                ? true
                : folderFilter === '__ROOT__'
                  ? !p.folder
                  : p.folder === folderFilter,
            )
            .map((p) => (
            <div
              key={p.slug}
              onClick={() => handleOpenPage(p.slug)}
              className="p-2.5 bg-[#161614] border border-white/[0.08] hover:border-white/[0.2] cursor-pointer transition-colors"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12.5px] font-medium text-[#F1EEE8] truncate">{p.title}</span>
                <span className="font-mono text-[10px] text-[#78746C] shrink-0">{p.slug}.md</span>
              </div>
              {p.summary && (
                <div className="mt-1 text-[11px] text-[#8E8A82] line-clamp-2">{p.summary}</div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
