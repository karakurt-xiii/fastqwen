import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { compressImageFile } from '../utils/image'
import { ChromaticMarkdown } from './ChromaticMarkdown'
import { CodePlanBar } from './CodePlanBar'
import { CodeWikiPanel } from './CodeWikiPanel'
import type {
  CodeAgentMode,
  CodeChatSession,
  CodeChatSummary,
  CodePlanStep,
  CodeProject,
  CodeToolTrace,
  FileDiffEntry,
  WebMode,
} from '../types'

/* ------------------------------------------------------------------ */
/*  Props                                                              */
/* ------------------------------------------------------------------ */

export interface CodeWorkspaceProps {
  onToast: (msg: string) => void
  onLiveTokS?: (tokS: number) => void
}

/* ------------------------------------------------------------------ */
/*  Internal helpers                                                   */
/* ------------------------------------------------------------------ */

const WEB_CYCLE: WebMode[] = ['off', 'fast', 'tor']
const WEB_LABEL: Record<WebMode, string> = { off: 'OFF', fast: 'FAST', tor: 'TOR' }
const MODE_LABEL: Record<CodeAgentMode, string> = { plan: 'Plan', code: 'Code', sherlock: 'Sherlock' }
const MODES: CodeAgentMode[] = ['plan', 'code', 'sherlock']

function nextWebMode(cur: WebMode): WebMode {
  const i = WEB_CYCLE.indexOf(cur)
  return WEB_CYCLE[(i + 1) % WEB_CYCLE.length]
}

/* ------------------------------------------------------------------ */
/*  Sub-components                                                     */
/* ------------------------------------------------------------------ */

const ToolTraceCard: React.FC<{ trace: CodeToolTrace }> = ({ trace }) => {
  const [open, setOpen] = useState(false)
  return (
    <div className="rounded-lg border border-white/[0.08] bg-[#161614] text-sm">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left"
      >
        <span className="text-[#CFCBC3]">{trace.name}</span>
        <span
          className={`rounded px-1.5 py-0.5 text-xs font-medium ${
            trace.ok ? 'bg-emerald-900/40 text-emerald-400' : 'bg-rose-900/40 text-rose-400'
          }`}
        >
          {trace.ok ? 'OK' : 'ERR'}
        </span>
        <span className="ml-auto text-xs text-[#8B877F]">{trace.duration_ms}ms</span>
        <svg
          className={`h-3 w-3 text-[#8B877F] transition-transform ${open ? 'rotate-90' : ''}`}
          viewBox="0 0 12 12"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
        >
          <path d="M4 2l4 4-4 4" />
        </svg>
      </button>
      {open && (
        <div className="space-y-2 border-t border-white/[0.08] px-3 py-2 text-xs">
          {trace.args_preview && (
            <div>
              <div className="mb-1 font-medium text-[#8B877F]">Аргументы:</div>
              <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-[#111110] p-2 text-[#CFCBC3]">
                {trace.args_preview}
              </pre>
            </div>
          )}
          {trace.output_preview && (
            <div>
              <div className="mb-1 font-medium text-[#8B877F]">Вывод:</div>
              <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-[#111110] p-2 text-[#CFCBC3]">
                {trace.output_preview}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

const DiffViewer: React.FC<{ entry: FileDiffEntry }> = ({ entry }) => {
  const [open, setOpen] = useState(false)
  return (
    <div className="rounded-lg border border-white/[0.08] bg-[#161614] text-sm">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left cursor-pointer"
      >
        <svg className="h-3.5 w-3.5 text-[#8B877F]" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.5}>
          <path d="M2 4h12M2 8h12M2 12h8" />
        </svg>
        <span className="font-mono text-xs text-[#CFCBC3]">{entry.path}</span>
        <span className="font-mono text-[11px] text-emerald-400">+{entry.added}</span>
        <span className="font-mono text-[11px] text-rose-400">-{entry.removed}</span>
        <svg
          className={`ml-auto h-3 w-3 text-[#8B877F] transition-transform ${open ? 'rotate-90' : ''}`}
          viewBox="0 0 12 12"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
        >
          <path d="M4 2l4 4-4 4" />
        </svg>
      </button>
      {open && (
        <pre className="max-h-64 overflow-auto border-t border-white/[0.08] p-3 text-xs leading-relaxed">
          {(entry.diff || '').split('\n').map((line: string, i: number) => (
            <div
              key={i}
              className={
                line.startsWith('+')
                  ? 'text-emerald-400'
                  : line.startsWith('-')
                    ? 'text-rose-400'
                    : 'text-[#8B877F]'
              }
            >
              {line}
            </div>
          ))}
        </pre>
      )}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  Main component                                                     */
/* ------------------------------------------------------------------ */

export const CodeWorkspace: React.FC<CodeWorkspaceProps> = ({ onToast, onLiveTokS }) => {
  /* ---- projects ---- */
  const [projects, setProjects] = useState<CodeProject[]>([])
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null)
  const [showNewProject, setShowNewProject] = useState(false)
  const [newProjName, setNewProjName] = useState('')
  const [newProjRoot, setNewProjRoot] = useState('')
  const [newProjVerify, setNewProjVerify] = useState('')
  const [newProjFullAccess, setNewProjFullAccess] = useState(false)

  /* ---- chats ---- */
  const [chats, setChats] = useState<CodeChatSummary[]>([])
  const [session, setSession] = useState<CodeChatSession | null>(null)

  /* ---- sidebar mobile ---- */
  const [sidebarOpen, setSidebarOpen] = useState(false)

  /* ---- verify ---- */
  const [verifyResult, setVerifyResult] = useState<string | null>(null)
  const [verifyOpen, setVerifyOpen] = useState(false)

  /* ---- wiki ---- */
  const [wikiOpen, setWikiOpen] = useState(false)

  /* ---- composer ---- */
  const [mode, setMode] = useState<CodeAgentMode>('code')
  const [webMode, setWebMode] = useState<WebMode>('off')
  const [thinking, setThinking] = useState(true)
  const [inputText, setInputText] = useState('')
  const [attachedImages, setAttachedImages] = useState<{ id: string; url: string }[]>([])
  const fileInputRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  /* ---- streaming ---- */
  const [isStreaming, setIsStreaming] = useState(false)
  const [liveThinking, setLiveThinking] = useState('')
  const [liveToolTraces, setLiveToolTraces] = useState<CodeToolTrace[]>([])
  const [liveDiffs, setLiveDiffs] = useState<FileDiffEntry[]>([])
  const [liveContent, setLiveContent] = useState('')
  const [livePlan, setLivePlan] = useState<CodePlanStep[] | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const partialRef = useRef({
    thinking: '',
    content: '',
    traces: [] as CodeToolTrace[],
    diffs: [] as FileDiffEntry[],
  })

  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 52), 220)}px`
  }, [inputText])

  /* ---- scroll ---- */
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [])

  /* ---- load projects ---- */
  useEffect(() => {
    api.code.listProjects().then(({ projects: p }) => {
      setProjects(p)
      if (p.length > 0 && !selectedProjectId) setSelectedProjectId(p[0].id)
    }).catch(() => onToast('Ошибка загрузки проектов'))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /* ---- load chats when project changes ---- */
  useEffect(() => {
    if (!selectedProjectId) { setChats([]); return }
    api.code.listChats(selectedProjectId).then(({ chats: c }) => setChats(c)).catch(() => onToast('Ошибка загрузки чатов'))
    setSession(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedProjectId])

  /* ---- auto-scroll ---- */
  useEffect(() => { scrollToBottom() }, [session?.messages, liveContent, liveToolTraces.length, scrollToBottom])

  /* ---- derived ---- */
  const selectedProject = projects.find((p) => p.id === selectedProjectId) ?? null

  /* ---- project CRUD ---- */
  const createProject = useCallback(async () => {
    if (!newProjName.trim() || !newProjRoot.trim()) {
      onToast('Укажите имя и путь к папке проекта')
      return
    }
    try {
      const { project: p } = await api.code.createProject({
        name: newProjName.trim(),
        root_path: newProjRoot.trim(),
        verify_cmd: newProjVerify.trim(),
        full_access: newProjFullAccess,
      })
      setProjects((prev) => [p, ...prev])
      setSelectedProjectId(p.id)
      setShowNewProject(false)
      setNewProjName(''); setNewProjRoot(''); setNewProjVerify(''); setNewProjFullAccess(false)
      onToast('Проект создан и проиндексирован')
    } catch { onToast('Ошибка создания проекта') }
  }, [newProjName, newProjRoot, newProjVerify, newProjFullAccess, onToast])

  const deleteProject = useCallback(async (pid: string) => {
    try {
      await api.code.deleteProject(pid)
      const remaining = projects.filter((p) => p.id !== pid)
      setProjects(remaining)
      if (selectedProjectId === pid) {
        setSelectedProjectId(remaining.length > 0 ? remaining[0].id : null)
      }
      onToast('Проект удалён')
    } catch { onToast('Ошибка удаления проекта') }
  }, [projects, selectedProjectId, onToast])

  /* ---- chat CRUD ---- */
  const createChat = useCallback(async () => {
    if (!selectedProjectId) return
    try {
      const { session: s } = await api.code.createChat(selectedProjectId)
      setChats((prev) => [{ id: s.id, title: s.title, updated_at: s.updated_at, msg_count: 0, plan_count: 0 }, ...prev])
      setSession(s)
      setSidebarOpen(false)
    } catch { onToast('Ошибка создания чата') }
  }, [selectedProjectId, onToast])

  const loadChat = useCallback(async (chatId: string) => {
    if (!selectedProjectId) return
    try {
      const { session: s } = await api.code.getChat(selectedProjectId, chatId)
      setSession(s)
      setSidebarOpen(false)
    } catch { onToast('Ошибка загрузки чата') }
  }, [selectedProjectId, onToast])

  const deleteChat = useCallback(async (chatId: string) => {
    if (!selectedProjectId) return
    try {
      await api.code.deleteChat(selectedProjectId, chatId)
      setChats((prev) => prev.filter((c) => c.id !== chatId))
      if (session?.id === chatId) setSession(null)
    } catch { onToast('Ошибка удаления чата') }
  }, [selectedProjectId, session, onToast])

  /* ---- project actions ---- */
  const toggleFullAccess = useCallback(async () => {
    if (!selectedProject) return
    try {
      const { project: updated } = await api.code.updateProject(selectedProject.id, { full_access: !selectedProject.full_access })
      setProjects((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
      onToast(updated.full_access ? 'Полный доступ включён' : 'Полный доступ выключен')
    } catch { onToast('Ошибка обновления проекта') }
  }, [selectedProject, onToast])

  const verifyProject = useCallback(async () => {
    if (!selectedProject) return
    setVerifyOpen(true)
    setVerifyResult('Выполняю проверку…')
    try {
      const res = await api.code.verifyProject(selectedProject.id)
      setVerifyResult(`[exit=${res.exit_code}] ${res.ok ? 'OK' : 'FAIL'}\n${res.output || '(пустой вывод)'}`)
    } catch (e) {
      setVerifyResult(`Ошибка: ${e instanceof Error ? e.message : String(e)}`)
    }
  }, [selectedProject])

  /* ---- rollback ---- */
  const rollback = useCallback(async (checkpointId: string) => {
    if (!selectedProject || !session) return
    try {
      const res = await api.code.rollbackCheckpoint(selectedProject.id, session.id, checkpointId)
      setSession(res.session)
      onToast(`Откат выполнен (${res.restored.length} файл.)`)
    } catch { onToast('Ошибка отката') }
  }, [selectedProject, session, onToast])

  /* ---- image handling ---- */
  const handleImageFile = useCallback(async (file: File) => {
    try {
      const compressed = await compressImageFile(file)
      const res = await api.uploadImage(compressed)
      setAttachedImages((prev) => [...prev, { id: res.id, url: `/api/uploads/${res.id}` }])
    } catch { onToast('Ошибка загрузки изображения') }
  }, [onToast])

  const handlePaste = useCallback((e: React.ClipboardEvent) => {
    const items = e.clipboardData?.items
    if (!items) return
    for (let i = 0; i < items.length; i++) {
      if (items[i].type.startsWith('image/')) {
        const file = items[i].getAsFile()
        if (file) { e.preventDefault(); handleImageFile(file); return }
      }
    }
  }, [handleImageFile])

  const removeImage = useCallback((id: string) => {
    setAttachedImages((prev) => prev.filter((img) => img.id !== id))
  }, [])

  /* ---- send message ---- */
  const sendMessage = useCallback(async (content: string, opts?: { approvePlan?: boolean; forceMode?: CodeAgentMode }) => {
    if (!selectedProjectId || !selectedProject) { onToast('Выберите проект'); return }

    let currentSession = session
    if (!currentSession) {
      try {
        const { session: created } = await api.code.createChat(selectedProjectId)
        currentSession = created
        setChats((prev) => [{ id: created.id, title: content.slice(0, 40) || created.title, updated_at: created.updated_at, msg_count: 0, plan_count: 0 }, ...prev])
        setSession(created)
      } catch { onToast('Ошибка создания чата'); return }
    }

    const activeMode = opts?.forceMode ?? mode
    const imageIds = attachedImages.map((img) => img.id)
    setAttachedImages([])
    setInputText('')

    const userMsg = {
      role: 'user',
      content,
      images: imageIds,
      thinking: '',
      mode: activeMode,
      tool_traces: [] as CodeToolTrace[],
      diffs: [] as FileDiffEntry[],
      checkpoint_id: null as string | null,
      tok_s: 0,
      ts: Date.now(),
    }
    setSession((prev) => prev ? { ...prev, messages: [...prev.messages, userMsg] } : prev)

    setIsStreaming(true)
    setLiveThinking('')
    setLiveToolTraces([])
    setLiveDiffs([])
    setLiveContent('')
    setLivePlan(null)
    partialRef.current = { thinking: '', content: '', traces: [], diffs: [] }

    const controller = new AbortController()
    abortRef.current = controller

    try {
      await api.code.sendStream(
        selectedProjectId,
        currentSession.id,
        {
          content,
          mode: activeMode,
          web_mode: webMode,
          full_access: selectedProject.full_access,
          approve_plan: opts?.approvePlan ?? false,
          images: imageIds,
          thinking,
        },
        {
          onPlanUpdate: ({ plan }) => {
            setLivePlan(plan)
            setSession((prev) => prev ? { ...prev, plan } : prev)
          },
          onToolCall: (d) => {
            const item: CodeToolTrace = {
              id: d.id,
              name: d.name,
              args_preview: d.args_preview,
              output_preview: 'Выполняется…',
              ok: true,
              duration_ms: 0,
            }
            partialRef.current.traces = [...partialRef.current.traces, item]
            setLiveToolTraces(partialRef.current.traces)
          },
          onToolDone: (d) => {
            partialRef.current.traces = partialRef.current.traces.map((t) =>
              t.id === d.id
                ? { ...t, output_preview: d.output_preview || d.summary, ok: d.ok, duration_ms: d.duration_ms }
                : t,
            )
            setLiveToolTraces(partialRef.current.traces)
          },
          onFileDiff: (diff) => {
            partialRef.current.diffs = [...partialRef.current.diffs, diff]
            setLiveDiffs(partialRef.current.diffs)
          },
          onDelta: (d) => {
            if (d.reasoning) {
              partialRef.current.thinking += d.reasoning
              setLiveThinking(partialRef.current.thinking)
            }
            if (d.content) {
              partialRef.current.content += d.content
              setLiveContent(partialRef.current.content)
            }
            if (d.tok_s && onLiveTokS) onLiveTokS(d.tok_s)
          },
          onDone: ({ session: finalSession, tok_s }) => {
            setSession(finalSession)
            if (tok_s && onLiveTokS) onLiveTokS(tok_s)
            api.code.listChats(selectedProjectId).then(({ chats: c }) => setChats(c)).catch(() => {})
          },
          onError: (err) => {
            onToast(`Ошибка: ${err.message}`)
          },
        },
        controller.signal,
      )
    } catch (e) {
      if (e instanceof Error && e.name === 'AbortError') {
        const p = partialRef.current
        if (p.content || p.thinking || p.traces.length > 0 || p.diffs.length > 0) {
          setSession((prev) =>
            prev
              ? {
                  ...prev,
                  messages: [
                    ...prev.messages,
                    {
                      role: 'assistant',
                      content: p.content ? `${p.content}\n\n[Остановлено пользователем]` : '[Остановлено пользователем]',
                      thinking: p.thinking,
                      mode: activeMode,
                      images: [],
                      tool_traces: p.traces,
                      checkpoint_id: null,
                      diffs: p.diffs,
                      tok_s: 0,
                      ts: Date.now(),
                    },
                  ],
                }
              : prev,
          )
        }
        onToast('Выполнение остановлено')
      } else {
        onToast(`Ошибка: ${e instanceof Error ? e.message : String(e)}`)
      }
    } finally {
      setIsStreaming(false)
      setLivePlan(null)
      abortRef.current = null
    }
  }, [selectedProjectId, selectedProject, session, attachedImages, mode, webMode, thinking, onToast, onLiveTokS])

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  /* ---- approve plan ---- */
  const approveAndRun = useCallback(() => {
    setMode('code')
    void sendMessage('План одобрен. Выполняй шаги по порядку и проверь результат.', { approvePlan: true, forceMode: 'code' })
  }, [sendMessage])

  /* ---- keyboard ---- */
  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      if (inputText.trim()) sendMessage(inputText.trim())
    }
  }, [inputText, sendMessage])

  /* ---- render ---- */
  return (
    <div className="flex h-full w-full overflow-hidden bg-[#111110]">
      {/* ============ SIDEBAR ============ */}
      <aside
        className={`flex flex-col border-r border-white/[0.08] bg-[#161614] transition-all duration-200
          ${sidebarOpen ? 'absolute inset-y-0 left-0 z-30 w-[260px] shadow-2xl' : 'hidden'}
          md:relative md:flex md:w-[260px] md:shadow-none`}
      >
        {/* Project selector */}
        <div className="border-b border-white/[0.08] p-3">
          <div className="flex items-center gap-2">
            <select
              value={selectedProjectId ?? ''}
              onChange={(e) => setSelectedProjectId(e.target.value || null)}
              className="flex-1 rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1.5 text-sm text-[#EAE7E1] outline-none focus:border-[#E04F26]"
            >
              <option value="">— Проект —</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => setShowNewProject((v) => !v)}
              className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1.5 text-sm text-[#E04F26] hover:bg-[#1D1D1A]"
              title="+ Проект"
            >
              +
            </button>
            {selectedProject && (
              <button
                type="button"
                onClick={() => deleteProject(selectedProject.id)}
                className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1.5 text-sm text-[#8B877F] hover:text-rose-400"
                title="Удалить проект"
              >
                ✕
              </button>
            )}
          </div>

          {/* New project form */}
          {showNewProject && (
            <div className="mt-2 space-y-2 rounded-lg border border-white/[0.08] bg-[#191916] p-2">
              <input
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                placeholder="Название"
                className="w-full rounded border border-white/[0.08] bg-[#111110] px-2 py-1 text-sm text-[#EAE7E1] outline-none focus:border-[#E04F26]"
              />
              <input
                value={newProjRoot}
                onChange={(e) => setNewProjRoot(e.target.value)}
                placeholder="Корневой путь"
                className="w-full rounded border border-white/[0.08] bg-[#111110] px-2 py-1 text-sm text-[#EAE7E1] outline-none focus:border-[#E04F26]"
              />
              <input
                value={newProjVerify}
                onChange={(e) => setNewProjVerify(e.target.value)}
                placeholder="Команда проверки"
                className="w-full rounded border border-white/[0.08] bg-[#111110] px-2 py-1 text-sm text-[#EAE7E1] outline-none focus:border-[#E04F26]"
              />
              <label className="flex items-center gap-2 text-sm text-[#CFCBC3]">
                <input
                  type="checkbox"
                  checked={newProjFullAccess}
                  onChange={(e) => setNewProjFullAccess(e.target.checked)}
                  className="accent-[#E04F26]"
                />
                Полный доступ
              </label>
              <button
                type="button"
                onClick={createProject}
                className="w-full rounded-lg bg-[#E04F26] px-2 py-1.5 text-sm font-medium text-white hover:bg-[#c9441f]"
              >
                Создать
              </button>
            </div>
          )}
        </div>

        {/* Chat list */}
        <div className="flex items-center justify-between border-b border-white/[0.08] px-3 py-2">
          <span className="text-xs font-medium text-[#8B877F]">Чаты</span>
          <button
            type="button"
            onClick={createChat}
            disabled={!selectedProjectId}
            className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1 text-xs text-[#E04F26] hover:bg-[#1D1D1A] disabled:opacity-40"
          >
            + Чат
          </button>
        </div>
        <div className="flex-1 overflow-y-auto">
          {chats.length === 0 && (
            <div className="px-3 py-4 text-center text-xs text-[#8B877F]">Нет чатов</div>
          )}
          {chats.map((c) => (
            <div
              key={c.id}
              className={`group flex cursor-pointer items-center gap-2 border-b border-white/[0.04] px-3 py-2 text-sm hover:bg-[#1D1D1A] ${
                session?.id === c.id ? 'bg-[#1D1D1A] text-[#E04F26]' : 'text-[#CFCBC3]'
              }`}
              onClick={() => loadChat(c.id)}
            >
              <span className="flex-1 truncate">{c.title}</span>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); deleteChat(c.id) }}
                className="hidden text-xs text-[#8B877F] hover:text-rose-400 group-hover:block md:hidden"
              >
                ✕
              </button>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); deleteChat(c.id) }}
                className="text-xs text-[#8B877F] hover:text-rose-400 md:block"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="absolute inset-0 z-20 bg-black/50 md:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* ============ MAIN AREA ============ */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Sub-header */}
        <header className="flex items-center gap-2 border-b border-white/[0.08] bg-[#161614] px-3 py-2">
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            className="rounded-lg border border-white/[0.08] bg-[#191916] p-1.5 text-[#CFCBC3] hover:bg-[#1D1D1A] md:hidden"
          >
            <svg className="h-4 w-4" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.5}>
              <path d="M2 4h12M2 8h12M2 12h12" />
            </svg>
          </button>

          {selectedProject && (
            <span className="hidden truncate text-xs text-[#8B877F] sm:block" title={selectedProject.root_path}>
              {selectedProject.root_path}
            </span>
          )}

          <div className="ml-auto flex items-center gap-1.5">
            {selectedProject && (
              <>
                <button
                  type="button"
                  onClick={toggleFullAccess}
                  className={`rounded-lg border px-2 py-1 text-xs font-medium transition-colors ${
                    selectedProject.full_access
                      ? 'border-[#E04F26] text-[#E04F26]'
                      : 'border-white/[0.08] text-[#8B877F] hover:text-[#CFCBC3]'
                  }`}
                >
                  Полный доступ
                </button>
                <button
                  type="button"
                  onClick={verifyProject}
                  className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1 text-xs text-[#CFCBC3] hover:bg-[#1D1D1A]"
                >
                  Проверить
                </button>
              </>
            )}
            <button
              type="button"
              onClick={() => setWikiOpen(true)}
              className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1 text-xs text-[#CFCBC3] hover:bg-[#1D1D1A]"
            >
              Код-Вики
            </button>
          </div>
        </header>

        {/* Verify result panel */}
        {verifyOpen && verifyResult !== null && (
          <div className="border-b border-white/[0.08] bg-[#191916] px-4 py-2">
            <div className="flex items-start gap-2">
              <pre className="flex-1 whitespace-pre-wrap text-xs text-[#CFCBC3]">{verifyResult}</pre>
              <button
                type="button"
                onClick={() => setVerifyOpen(false)}
                className="text-xs text-[#8B877F] hover:text-[#CFCBC3] px-1.5 py-0.5 cursor-pointer"
              >
                ✕
              </button>
            </div>
          </div>
        )}

        {/* Live Plan Bar */}
        <CodePlanBar
          steps={livePlan ?? session?.plan ?? []}
          approved={Boolean(session?.plan_approved)}
          isRunning={isStreaming}
          onApproveAndRun={approveAndRun}
        />

        {/* Messages Canvas */}
        <div className="flex-1 overflow-y-auto px-3 py-4 sm:px-6 space-y-4">
          {!selectedProject ? (
            <div className="max-w-lg mx-auto mt-12 border border-white/[0.08] bg-[#161614] p-5 text-center space-y-3">
              <div className="text-sm font-medium text-[#EAE7E1]">FastQwen Code готов к работе</div>
              <p className="text-xs text-[#8B877F] leading-relaxed">
                Создай проект в левой панели (укажи путь к папке и команду проверки вроде{' '}
                <code className="text-[#CFCBC3]">cargo test</code> или{' '}
                <code className="text-[#CFCBC3]">python -m unittest</code>), и нажми «Код-Вики → Сканировать ПК», чтобы агент знал все пути твоих инструментов.
              </p>
              <button
                type="button"
                onClick={() => { setSidebarOpen(true); setShowNewProject(true) }}
                className="rounded bg-[#E04F26] px-3.5 py-1.5 text-xs font-medium text-[#111110] cursor-pointer"
              >
                + Создать проект
              </button>
            </div>
          ) : (
            <div className="max-w-4xl mx-auto space-y-4">
              {(session?.messages ?? []).map((msg, idx) => (
                <div
                  key={idx}
                  className={
                    msg.role === 'user'
                      ? 'ml-auto max-w-[88%] rounded-lg border border-white/[0.1] bg-[#191916] px-3.5 py-2.5'
                      : 'space-y-2'
                  }
                >
                  {msg.role === 'user' ? (
                    <>
                      {msg.images && msg.images.length > 0 && (
                        <div className="mb-2 flex flex-wrap gap-2">
                          {msg.images.map((id) => (
                            <img
                              key={id}
                              src={`/api/uploads/${id}`}
                              alt="attachment"
                              className="h-24 w-auto rounded border border-white/[0.1] object-cover"
                            />
                          ))}
                        </div>
                      )}
                      <div className="whitespace-pre-wrap text-sm text-[#EAE7E1]">{msg.content}</div>
                    </>
                  ) : (
                    <>
                      {msg.thinking && (
                        <details className="rounded-lg border border-white/[0.07] bg-[#141412] px-3 py-2 text-xs text-[#8B877F]">
                          <summary className="cursor-pointer select-none text-[#A8A49C]">Размышления</summary>
                          <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-[#8B877F]">
                            {msg.thinking}
                          </pre>
                        </details>
                      )}
                      {msg.tool_traces && msg.tool_traces.length > 0 && (
                        <div className="space-y-1.5">
                          {msg.tool_traces.map((tr) => (
                            <ToolTraceCard key={tr.id} trace={tr} />
                          ))}
                        </div>
                      )}
                      {msg.diffs && msg.diffs.length > 0 && (
                        <div className="space-y-2">
                          {msg.diffs.map((d, di) => (
                            <DiffViewer key={`${d.path}-${di}`} entry={d} />
                          ))}
                        </div>
                      )}
                      {msg.content && (
                        <div className="text-sm leading-relaxed text-[#EAE7E1]">
                          <ChromaticMarkdown content={msg.content} />
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px] text-[#8B877F]">
                        {msg.tok_s > 0 && <span className="font-mono">{msg.tok_s.toFixed(1)} t/s</span>}
                        {msg.checkpoint_id && (
                          <button
                            type="button"
                            onClick={() => void rollback(msg.checkpoint_id!)}
                            className="rounded border border-white/[0.12] bg-[#191916] px-2 py-0.5 text-xs text-[#CFCBC3] hover:border-[#E04F26] hover:text-[#EAE7E1] cursor-pointer"
                          >
                            ↶ Откатить
                          </button>
                        )}
                      </div>
                    </>
                  )}
                </div>
              ))}

              {isStreaming && (
                <div className="space-y-2 border-l-2 border-[#E04F26] pl-3">
                  {liveThinking && (
                    <details open className="rounded-lg border border-white/[0.07] bg-[#141412] px-3 py-2 text-xs text-[#8B877F]">
                      <summary className="cursor-pointer select-none text-[#E04F26]">Думает…</summary>
                      <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-[#8B877F]">
                        {liveThinking}
                      </pre>
                    </details>
                  )}
                  {liveToolTraces.map((tr) => (
                    <ToolTraceCard key={tr.id} trace={tr} />
                  ))}
                  {liveDiffs.map((d, di) => (
                    <DiffViewer key={`live-${d.path}-${di}`} entry={d} />
                  ))}
                  {liveContent && (
                    <div className="text-sm leading-relaxed text-[#EAE7E1]">
                      <ChromaticMarkdown content={liveContent} />
                    </div>
                  )}
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Composer */}
        <div className="border-t border-white/[0.08] bg-[#161614] px-3 py-2.5 sm:px-4">
          <div className="max-w-4xl mx-auto space-y-2">
            {attachedImages.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {attachedImages.map((img) => (
                  <div key={img.id} className="relative">
                    <img src={img.url} alt="preview" className="h-14 w-14 rounded border border-white/[0.12] object-cover" />
                    <button
                      type="button"
                      onClick={() => removeImage(img.id)}
                      className="absolute -right-1.5 -top-1.5 flex h-4 w-4 items-center justify-center rounded-full bg-[#E04F26] text-[10px] text-[#111110] cursor-pointer"
                    >
                      ✕
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-1.5">
              <div className="flex items-center border border-white/[0.09] bg-[#111110]">
                {MODES.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setMode(m)}
                    className={`px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                      mode === m ? 'bg-[#E04F26] text-[#111110]' : 'text-[#8B877F] hover:text-[#EAE7E1]'
                    }`}
                  >
                    {MODE_LABEL[m]}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => setWebMode((w) => nextWebMode(w))}
                className={`rounded border px-2 py-1 text-xs cursor-pointer ${
                  webMode !== 'off'
                    ? 'border-[#E04F26]/60 bg-[#1B1512] text-[#EAE7E1]'
                    : 'border-white/[0.08] text-[#8B877F] hover:text-[#CFCBC3]'
                }`}
              >
                Web: {WEB_LABEL[webMode]}
              </button>

              <button
                type="button"
                onClick={() => setThinking((v) => !v)}
                className={`rounded border px-2 py-1 text-xs cursor-pointer ${
                  thinking
                    ? 'border-white/25 bg-[#1D1D1A] text-[#EAE7E1]'
                    : 'border-white/[0.08] text-[#8B877F]'
                }`}
              >
                Мысли: {thinking ? 'ON' : 'OFF'}
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) void handleImageFile(f)
                  e.target.value = ''
                }}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded border border-white/[0.08] px-2 py-1 text-xs text-[#CFCBC3] hover:bg-[#1D1D1A] cursor-pointer"
              >
                Фото
              </button>
            </div>

            <div className="flex items-end gap-2">
              <textarea
                ref={textareaRef}
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                rows={2}
                placeholder={
                  mode === 'plan'
                    ? 'Опиши задачу — агент изучит код и составит план (без правок файлов)…'
                    : mode === 'sherlock'
                      ? 'Опиши баг — режим Шерлока проверит факты, гипотезы и починит…'
                      : 'Напиши задачу (Enter — отправить, Ctrl+V — вставить скрин)…'
                }
                className="flex-1 min-h-[52px] max-h-[220px] resize-y overflow-y-auto rounded border border-white/[0.1] bg-[#111110] px-3 py-2 text-sm text-[#EAE7E1] placeholder-[#8B877F] outline-none focus:border-white/25"
              />
              {isStreaming ? (
                <button
                  type="button"
                  onClick={stopStreaming}
                  className="mb-1 h-10 shrink-0 rounded bg-rose-600 px-4 text-xs font-medium text-white hover:bg-rose-500 cursor-pointer"
                >
                  Стоп
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!selectedProject || !inputText.trim()}
                  onClick={() => void sendMessage(inputText.trim())}
                  className="mb-1 h-10 shrink-0 rounded bg-[#E04F26] px-4 text-xs font-medium text-[#111110] hover:bg-[#F0603A] disabled:opacity-40 cursor-pointer"
                >
                  Отправить
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Code Wiki Slide-over Drawer */}
      <CodeWikiPanel
        open={wikiOpen}
        onClose={() => setWikiOpen(false)}
        project={selectedProject}
        onToast={onToast}
      />
    </div>
  )
}
