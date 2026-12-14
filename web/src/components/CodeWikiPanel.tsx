import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type { CodeProject, CodeWikiListResponse, CodeWikiPageMeta } from '../types';

export interface CodeWikiPanelProps {
  open: boolean;
  onClose: () => void;
  project: CodeProject | null;
  onToast: (msg: string) => void;
}

type WikiTab = 'project' | 'global' | 'skill';

export const CodeWikiPanel: React.FC<CodeWikiPanelProps> = ({ open, onClose, project, onToast }) => {
  const [tab, setTab] = useState<WikiTab>('project');
  const [pages, setPages] = useState<CodeWikiPageMeta[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [content, setContent] = useState('');
  const [isCreating, setIsCreating] = useState(false);
  const [newSlug, setNewSlug] = useState('');

  const loadList = () => {
    api.code.listWiki(project?.id).then((res: CodeWikiListResponse) => {
      const merged: CodeWikiPageMeta[] = [
        ...(res.project || []),
        ...(res.global || []),
        ...(res.skills || []),
      ];
      setPages(merged);
    }).catch(() => onToast('Ошибка загрузки Код-Вики'));
  };

  useEffect(() => {
    if (open) {
      loadList();
      setSelectedSlug(null);
      setIsCreating(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, project?.id]);

  if (!open) return null;

  const handleReindex = () => {
    if (!project) return;
    api.code.reindexProject(project.id).then((r) => {
      loadList();
      onToast(`code_map обновлён (${r.chars} симв.)`);
    }).catch(() => onToast('Ошибка индексации'));
  };

  const handleScan = () => {
    api.code.scanEnv().then(() => {
      loadList();
      onToast('Окружение ПК просканировано (env_map.md)');
    }).catch(() => onToast('Ошибка сканирования ПК'));
  };

  const handleSelectPage = (slug: string) => {
    setSelectedSlug(slug);
    api.code.readWiki(tab, slug, project?.id).then((res) => {
      setContent(res.content || '');
    });
  };

  const handleSave = () => {
    if (!selectedSlug) return;
    api.code.writeWiki(tab, selectedSlug, content, project?.id).then(() => {
      onToast('Сохранено');
    });
  };

  const handleDelete = () => {
    if (!selectedSlug) return;
    if (window.confirm('Удалить страницу?')) {
      api.code.deleteWiki(tab, selectedSlug, project?.id).then(() => {
        setSelectedSlug(null);
        loadList();
        onToast('Удалено');
      });
    }
  };

  const handleCreate = () => {
    if (!newSlug) return;
    api.code.writeWiki(tab, newSlug, '', project?.id).then(() => {
      setSelectedSlug(newSlug);
      setContent('');
      setIsCreating(false);
      setNewSlug('');
      loadList();
    });
  };

  return (
    <div className="fixed inset-y-0 right-0 w-full sm:w-[460px] bg-[#141412] border-l border-white/[0.09] z-40 flex flex-col shadow-2xl">
      {/* Header */}
      <div className="flex items-center justify-between p-4 border-b border-white/[0.09]">
        <h2 className="text-sm font-semibold text-white/80">Wiki</h2>
        <button onClick={onClose} className="text-white/40 hover:text-white">✕</button>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-white/[0.09]">
        {(['project', 'global', 'skill'] as WikiTab[]).map((t) => (
          <button
            key={t}
            onClick={() => { setTab(t); setSelectedSlug(null); }}
            className={`flex-1 py-2 text-[11px] uppercase tracking-wider transition-colors ${
              tab === t ? 'text-white border-b-2 border-white/50' : 'text-white/30 hover:text-white/60'
            }`}
          >
            {t === 'project' ? 'Проект' : t === 'global' ? 'Глобал / ПК' : 'Скиллы'}
          </button>
        ))}
      </div>

      {/* Action Bar */}
      <div className="p-3 flex gap-2 bg-black/20">
        {tab === 'project' && (
          <button onClick={handleReindex} className="px-2 py-1 text-[11px] bg-white/5 hover:bg-white/10 rounded text-white/70">
            Переиндексировать
          </button>
        )}
        {tab === 'global' && (
          <button onClick={handleScan} className="px-2 py-1 text-[11px] bg-white/5 hover:bg-white/10 rounded text-white/70">
            Сканировать ПК
          </button>
        )}
        <button 
          onClick={() => setIsCreating(true)} 
          className="px-2 py-1 text-[11px] bg-white/5 hover:bg-white/10 rounded text-white/70"
        >
          {tab === 'skill' ? '+ Скилл' : '+ Страница'}
        </button>
      </div>

      {/* Create Input */}
      {isCreating && (
        <div className="p-3 border-b border-white/[0.09] flex gap-2">
          <input
            autoFocus
            value={newSlug}
            onChange={(e) => setNewSlug(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleCreate()}
            placeholder="slug..."
            className="flex-1 bg-black/40 border border-white/10 rounded px-2 py-1 text-xs text-white outline-none"
          />
          <button onClick={handleCreate} className="text-[11px] text-blue-400">ОК</button>
          <button onClick={() => setIsCreating(false)} className="text-[11px] text-white/30">Отмена</button>
        </div>
      )}

      <div className="flex-1 overflow-y-auto">
        {selectedSlug ? (
          /* Editor View */
          <div className="flex flex-col h-full p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-[10px] font-mono text-white/40">{selectedSlug}</span>
              <button onClick={() => setSelectedSlug(null)} className="text-[10px] text-white/40 hover:text-white">← Назад</button>
            </div>
            <textarea
              value={content}
              onChange={(e) => setContent(e.target.value)}
              className="flex-1 w-full bg-transparent font-mono text-xs text-white/80 outline-none resize-none leading-relaxed"
              placeholder="Markdown..."
            />
            <div className="flex gap-2 mt-4">
              <button onClick={handleSave} className="flex-1 py-2 bg-white/10 hover:bg-white/20 rounded text-xs text-white transition-colors">
                Сохранить
              </button>
              <button onClick={handleDelete} className="px-4 py-2 bg-red-500/10 hover:bg-red-500/20 rounded text-xs text-red-400 transition-colors">
                Удалить
              </button>
            </div>
          </div>
        ) : (
          /* List View */
          <div className="p-2">
            {pages.filter((p) => p.scope === tab).map((p) => (
              <button
                key={`${p.scope}:${p.slug}`}
                onClick={() => handleSelectPage(p.slug)}
                className="w-full text-left px-3 py-2 rounded hover:bg-white/5 group flex items-center justify-between cursor-pointer"
              >
                <span className="text-xs text-white/75 group-hover:text-white">{p.slug}</span>
                <span className="text-[10px] text-white/30">→</span>
              </button>
            ))}
            {pages.filter((p) => p.scope === tab).length === 0 && (
              <div className="p-8 text-center text-[11px] text-white/30 italic">Список пуст</div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
