import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { PcStepItem } from '../types'

/* ------------------------------------------------------------------ */
/*  Loud Web Audio chime — слышно в другой комнате                     */
/* ------------------------------------------------------------------ */

let audioCtx: AudioContext | null = null

const playAttentionChime = (): void => {
  try {
    if (!audioCtx) {
      const Ctor =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      if (!Ctor) return
      audioCtx = new Ctor()
    }
    const ctx = audioCtx
    if (!ctx) return
    if (ctx.state === 'suspended') void ctx.resume()

    const now = ctx.currentTime
    const notes: Array<{ freq: number; at: number }> = [
      { freq: 880, at: 0 },
      { freq: 1175, at: 0.25 },
      { freq: 1568, at: 0.5 },
    ]

    for (const note of notes) {
      const start = now + note.at
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = 'triangle'
      osc.frequency.setValueAtTime(note.freq, start)
      gain.gain.setValueAtTime(0.0001, start)
      gain.gain.exponentialRampToValueAtTime(0.45, start + 0.02)
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.28)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start(start)
      osc.stop(start + 0.3)
    }
  } catch {
    /* аудио недоступно — молчим */
  }
}

/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
/* ------------------------------------------------------------------ */

type PauseState = { step: number; reason: string; screen_url: string }

type MonitorOption = {
  id: number
  label: string
  is_primary: boolean
}

const MAX_STEPS_OPTIONS = [10, 15, 25] as const

const cacheBust = (url: string): string =>
  `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`

const formatAction = (action: unknown): string => {
  if (typeof action === 'string') return action
  if (action && typeof action === 'object') {
    const rec = action as Record<string, unknown>
    const name =
      typeof rec.action === 'string'
        ? rec.action
        : typeof rec.type === 'string'
          ? rec.type
          : 'действие'
    const rest = Object.entries(rec)
      .filter(([key]) => key !== 'action' && key !== 'type')
      .map(([key, value]) => `${key}=${String(value)}`)
      .join(' ')
    return rest ? `${name}(${rest})` : name
  }
  return String(action)
}

const formatElapsed = (ms: number | undefined): string => {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} с` : `${Math.round(ms)} мс`
}

/* ------------------------------------------------------------------ */
/*  Component                                                          */
/* ------------------------------------------------------------------ */

export const PcWorkspace: React.FC<{ onToast: (msg: string) => void }> = ({
  onToast,
}) => {
  const [task, setTask] = useState(
    'Открой Chrome, зайди на 2gis.ru, найди кофейню и запиши адрес в notes.md на рабочем столе…',
  )
  const [think, setThink] = useState(false)
  const [maxSteps, setMaxSteps] = useState<number>(0)

  const [running, setRunning] = useState(false)
  const [steps, setSteps] = useState<PcStepItem[]>([])
  const [summary, setSummary] = useState<string | null>(null)
  const [currentScreenUrl, setCurrentScreenUrl] = useState<string | null>(null)
  const [windowTitle, setWindowTitle] = useState<string | null>(null)
  const [captureMode, setCaptureMode] = useState<string | null>(null)
  const [cdpOpen, setCdpOpen] = useState(false)
  const [monitors, setMonitors] = useState<MonitorOption[]>([
    { id: 0, label: 'Авто (активное окно)', is_primary: false },
  ])
  const [selectedMonitor, setSelectedMonitor] = useState<number>(0)
  const [pauseState, setPauseState] = useState<PauseState | null>(null)

  const controllerRef = useRef<AbortController | null>(null)
  const historyRef = useRef<PcStepItem[]>([])
  const timelineRef = useRef<HTMLDivElement | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)

  const paused = pauseState !== null

  /* ---------------- автопрокрутка таймлайна ---------------- */
  useEffect(() => {
    const el = timelineRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [steps, summary])

  /* ---------------- автовысота текстового поля ---------------- */
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`
  }, [task])

  /* ---------------- список мониторов + статус Chrome CDP ---------------- */
  useEffect(() => {
    let alive = true
    void api.pc
      .listMonitors()
      .then((res) => {
        if (!alive || !Array.isArray(res.monitors) || res.monitors.length === 0) return
        setMonitors(res.monitors)
        // Автовыбор второго (не основного) монитора, если подключено 2+ экранов
        const secondary = res.monitors.find((m) => m.id > 0 && !m.is_primary)
        if (secondary) setSelectedMonitor(secondary.id)
      })
      .catch(() => {})

    const poll = async (): Promise<void> => {
      try {
        const res = await api.pc.chromeStatus()
        if (alive) setCdpOpen(Boolean(res.open))
      } catch {
        /* ignore */
      }
    }
    void poll()
    const id = window.setInterval(() => void poll(), 5000)
    return () => {
      alive = false
      window.clearInterval(id)
    }
  }, [])

  const handleOpenChrome = useCallback(async (): Promise<void> => {
    try {
      const res = await api.pc.openChromeCdp(selectedMonitor)
      setCdpOpen(Boolean(res.ok))
      onToast(
        res.ok
          ? 'Chrome агента (CDP) открыт — можешь войти в нужные аккаунты'
          : 'Не удалось запустить Chrome CDP',
      )
    } catch (e) {
      onToast(`Ошибка Chrome CDP: ${e instanceof Error ? e.message : 'неизвестно'}`)
    }
  }, [onToast, selectedMonitor])

  /* ---------------- напоминание, пока ждём юзера ---------------- */
  useEffect(() => {
    if (!paused) return
    playAttentionChime()
    const id = window.setInterval(() => playAttentionChime(), 120_000)
    const stopRepeating = (): void => window.clearInterval(id)
    window.addEventListener('mousemove', stopRepeating, { once: true })
    window.addEventListener('pointerdown', stopRepeating, { once: true })
    window.addEventListener('keydown', stopRepeating, { once: true })
    return () => {
      window.clearInterval(id)
      window.removeEventListener('mousemove', stopRepeating)
      window.removeEventListener('pointerdown', stopRepeating)
      window.removeEventListener('keydown', stopRepeating)
    }
  }, [paused, pauseState?.step])

  /* ---------------- запуск / возобновление ---------------- */
  const run = useCallback(
    async (history: PcStepItem[]): Promise<void> => {
      const ac = new AbortController()
      controllerRef.current = ac
      historyRef.current = history
      setRunning(true)
      setSummary(null)
      setPauseState(null)
      try {
        await api.pc.runStream(
          {
            task,
            max_steps: maxSteps,
            thinking: think,
            monitor: selectedMonitor,
            history: history.map((h) => ({
              step: h.step,
              active_window: h.active_window,
              thought: h.thought,
              action_log: h.actions,
            })),
          },
          {
            onStepScreen: (d) => {
              setCurrentScreenUrl(d.screen_url)
              setWindowTitle(d.page_url ? `${d.active_window} (${d.page_url})` : d.active_window)
              if (d.mode) setCaptureMode(d.mode)
            },
            onStepDone: (step) => {
              setSteps((prev) => [...prev, step])
              historyRef.current = [...historyRef.current, step]
            },
            onPause: (state) => {
              setCurrentScreenUrl(state.screen_url)
              setPauseState(state)
            },
            onDone: (d) => {
              setSummary(d.summary)
              playAttentionChime()
            },
            onError: (err) => {
              onToast(`Ошибка: ${err.message}`)
            },
          },
          ac.signal,
        )
      } catch (error: unknown) {
        if (error instanceof Error && error.name === 'AbortError') {
          onToast('Остановлено пользователем')
        } else {
          onToast(
            `Ошибка: ${error instanceof Error ? error.message : 'неизвестно'}`,
          )
        }
      } finally {
        controllerRef.current = null
        setRunning(false)
      }
    },
    [task, think, maxSteps, selectedMonitor, onToast],
  )

  const handleStart = useCallback((): void => {
    if (!task.trim()) {
      onToast('Сначала опиши задачу')
      return
    }
    setSteps([])
    historyRef.current = []
    void run([])
  }, [task, run, onToast])

  const handleStop = useCallback((): void => {
    controllerRef.current?.abort()
  }, [])

  const handleResume = useCallback((): void => {
    void run(historyRef.current)
  }, [run])

  /* ---------------- рендер ---------------- */

  const screenSrc = currentScreenUrl
    ? currentScreenUrl.startsWith('data:')
      ? currentScreenUrl
      : cacheBust(currentScreenUrl)
    : null
  const pauseScreenSrc =
    pauseState && pauseState.screen_url
      ? pauseState.screen_url.startsWith('data:')
        ? pauseState.screen_url
        : cacheBust(pauseState.screen_url)
      : null

  return (
    <div className="flex h-full w-full flex-1 min-h-0 flex-col gap-4 bg-[#111110] p-4 text-[#EAE7E1] lg:p-6">
      {/* ---------- баннер паузы ---------- */}
      {pauseState && (
        <div className="flex flex-col gap-3 rounded-xl border border-[#E04F26]/50 bg-[#E04F26]/10 p-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            <div className="text-xs uppercase tracking-wide text-[#E04F26]">
              Агент ждёт тебя · шаг {pauseState.step}
            </div>
            <div className="mt-1 text-sm text-[#EAE7E1]">{pauseState.reason}</div>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={playAttentionChime}
              className="rounded-lg border border-white/[0.08] bg-[#1D1D1A] px-3 py-2 text-sm text-[#CFCBC3] transition hover:border-white/20 hover:text-[#EAE7E1]"
            >
              Звякнуть тест
            </button>
            <button
              type="button"
              onClick={handleResume}
              className="rounded-lg bg-[#E04F26] px-5 py-2 text-sm font-semibold text-white transition hover:bg-[#f0603a]"
            >
              Продолжить
            </button>
          </div>
        </div>
      )}

      {/* ---------- рабочая область ---------- */}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-[1.2fr_1fr]">
        {/* --- левая колонка: живой экран --- */}
        <section className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-[#161614]">
          <header className="flex items-center justify-between gap-2 border-b border-white/[0.08] px-4 py-3">
            <div className="flex min-w-0 items-center gap-2">
              <h2 className="shrink-0 text-sm font-semibold text-[#EAE7E1]">
                Живой экран агента
              </h2>
              {captureMode && (
                <span
                  className={`shrink-0 rounded px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                    captureMode === 'chrome_cdp'
                      ? 'bg-emerald-500/15 text-emerald-400'
                      : 'bg-[#E04F26]/15 text-[#E04F26]'
                  }`}
                >
                  {captureMode === 'chrome_cdp' ? 'Chrome DOM' : 'OCR+UIA'}
                </span>
              )}
              <span className="truncate text-xs text-[#8B877F]">
                {windowTitle ?? 'окно не определено'}
              </span>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <select
                value={selectedMonitor}
                onChange={(e) => setSelectedMonitor(Number(e.target.value))}
                title="На каком мониторе работает агент"
                className="rounded-lg border border-white/[0.08] bg-[#191916] px-2 py-1 text-xs text-[#CFCBC3] outline-none focus:border-[#E04F26]/60"
              >
                {monitors.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => void handleOpenChrome()}
                title="Открыть отдельный профиль Chrome с CDP на выбранном мониторе (логины сохраняются)"
                className={`shrink-0 rounded-lg border px-2.5 py-1 text-xs transition ${
                  cdpOpen
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    : 'border-white/[0.08] bg-[#191916] text-[#CFCBC3] hover:border-white/20'
                }`}
              >
                {cdpOpen ? 'Chrome CDP ✓' : 'Открыть Chrome (CDP)'}
              </button>
            </div>
          </header>

          <div className="relative min-h-[220px] flex-1 bg-[#111110]">
            {screenSrc ? (
              <img
                src={screenSrc}
                alt="Скриншот, который видит агент (Set-of-Mark)"
                className="h-full w-full object-contain"
              />
            ) : pauseScreenSrc ? (
              <img
                src={pauseScreenSrc}
                alt="Скриншот на момент паузы"
                className="h-full w-full object-contain"
              />
            ) : (
              <div className="flex h-full min-h-[220px] items-center justify-center px-6 text-center text-sm text-[#8B877F]">
                Экран появится после запуска — зелёные [eN] в Chrome DOM, оранжевые [N] OCR и синие [N] иконки
              </div>
            )}

            {/* Плавающий Antigravity-style HUD поверх live-экрана */}
            {(running || steps.length > 0) && (
              <div className="pointer-events-none absolute inset-x-3 bottom-3 flex items-center justify-center">
                <div className="pointer-events-auto flex max-w-full items-center gap-2 rounded-full border border-white/15 bg-[#161614]/90 px-3 py-1.5 text-xs shadow-lg backdrop-blur">
                  <span className="truncate text-[#EAE7E1]">
                    {steps.length > 0
                      ? steps[steps.length - 1].intent ||
                        steps[steps.length - 1].thought ||
                        'Выполняется шаг…'
                      : 'Анализирую экран…'}
                  </span>
                  {running && (
                    <button
                      type="button"
                      onClick={handleStop}
                      className="shrink-0 rounded-full bg-[#C0392B] px-2.5 py-0.5 text-[11px] font-semibold text-white transition hover:bg-[#e04838]"
                    >
                      Стоп
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          <footer className="border-t border-white/[0.08] px-4 py-3 text-xs text-[#8B877F]">
            Аварийный стоп: увод мышки в левый верхний угол (0, 0) или кнопка
            Стоп
          </footer>
        </section>

        {/* --- правая колонка: таймлайн шагов --- */}
        <section className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-[#161614]">
          <header className="flex items-center justify-between gap-3 border-b border-white/[0.08] px-4 py-3">
            <h2 className="text-sm font-semibold text-[#EAE7E1]">
              Таймлайн шагов
            </h2>
            <span className="text-xs text-[#8B877F]">
              {steps.length} / {maxSteps}
            </span>
          </header>

          <div
            ref={timelineRef}
            className="min-h-[220px] flex-1 space-y-3 overflow-y-auto px-4 py-3"
          >
            {steps.length === 0 && !summary && (
              <p className="text-sm text-[#8B877F]">
                Шагов пока нет. Нажми «Запустить» — агент начнёт смотреть на
                экран и действовать.
              </p>
            )}

            {steps.map((step, index) => {
              const actions = Array.isArray(step.actions) ? step.actions : []
              return (
                <article
                  key={index}
                  className="rounded-lg border border-white/[0.08] bg-[#191916] p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="rounded bg-[#E04F26]/15 px-2 py-0.5 text-xs font-semibold text-[#E04F26]">
                      Шаг {step.step ?? index + 1}
                    </span>
                    <span className="text-[11px] text-[#8B877F]">
                      {formatElapsed(step.elapsed_ms)}
                    </span>
                  </div>

                  {step.active_window && (
                    <div className="mt-2 text-[11px] text-[#8B877F]">
                      Окно: <span className="text-[#CFCBC3]">{step.active_window}</span>
                    </div>
                  )}

                  {step.intent && (
                    <div className="mt-2 inline-block rounded bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                      {step.intent}
                    </div>
                  )}

                  {step.thought && (
                    <p className="mt-2 text-sm text-[#CFCBC3]">{step.thought}</p>
                  )}

                  {actions.length > 0 && (
                    <ul className="mt-2 space-y-1">
                      {actions.map((action, actionIndex) => (
                        <li
                          key={actionIndex}
                          className="truncate rounded bg-[#111110] px-2 py-1 font-mono text-[11px] text-[#8B877F]"
                        >
                          {formatAction(action)}
                        </li>
                      ))}
                    </ul>
                  )}
                </article>
              )
            })}

            {summary && (
              <div className="rounded-lg border border-[#E04F26]/40 bg-[#E04F26]/10 p-3">
                <div className="text-xs font-semibold uppercase tracking-wide text-[#E04F26]">
                  Итог
                </div>
                <p className="mt-1 whitespace-pre-wrap text-sm text-[#EAE7E1]">
                  {summary}
                </p>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* ---------- нижняя панель управления ---------- */}
      <div className="rounded-xl border border-white/[0.08] bg-[#161614] p-3">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end">
          <div className="min-w-0 flex-1">
            <label
              htmlFor="pc-task"
              className="mb-1 block text-[11px] uppercase tracking-wide text-[#8B877F]"
            >
              Задача для агента
            </label>
            <textarea
              id="pc-task"
              ref={textareaRef}
              value={task}
              onChange={(event) => setTask(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  handleStart()
                }
              }}
              rows={2}
              className="w-full resize-none rounded-lg border border-white/[0.08] bg-[#111110] px-3 py-2 text-sm text-[#EAE7E1] outline-none placeholder:text-[#8B877F] focus:border-[#E04F26]/60"
              placeholder="Открой Chrome, зайди на 2gis.ru, найди кофейню и запиши адрес в notes.md на рабочем столе…"
            />
          </div>

          <div className="flex flex-wrap items-end gap-3">
            <div>
              <span className="mb-1 block text-[11px] uppercase tracking-wide text-[#8B877F]">
                Мысли
              </span>
              <button
                type="button"
                onClick={() => setThink((prev) => !prev)}
                aria-pressed={think}
                className={`rounded-lg border px-3 py-2 text-sm transition ${
                  think
                    ? 'border-[#E04F26]/60 bg-[#E04F26]/15 text-[#E04F26]'
                    : 'border-white/[0.08] bg-[#191916] text-[#8B877F] hover:text-[#CFCBC3]'
                }`}
              >
                Мысли: {think ? 'ON' : 'OFF'}
              </button>
            </div>

            <div>
              <label
                htmlFor="pc-max-steps"
                className="mb-1 block text-[11px] uppercase tracking-wide text-[#8B877F]"
              >
                Макс. шагов
              </label>
              <select
                id="pc-max-steps"
                value={maxSteps}
                onChange={(event) => setMaxSteps(Number(event.target.value))}
                className="rounded-lg border border-white/[0.08] bg-[#191916] px-3 py-2 text-sm text-[#EAE7E1] outline-none focus:border-[#E04F26]/60"
              >
                <option value={0}>∞ (авто)</option>
                {MAX_STEPS_OPTIONS.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
                <option value={100}>100</option>
              </select>
            </div>

            {running ? (
              <button
                type="button"
                onClick={handleStop}
                className="rounded-lg bg-[#C0392B] px-6 py-2 text-sm font-semibold text-white transition hover:bg-[#d84a3a]"
              >
                Стоп
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStart}
                className="rounded-lg bg-[#E04F26] px-6 py-2 text-sm font-semibold text-white transition hover:bg-[#f0603a]"
              >
                Запустить
              </button>
            )}
          </div>
        </div>

        <p className="mt-2 text-[11px] text-[#8B877F]">
          Enter — запустить · Shift+Enter — новая строка · мышь в левый верхний
          угол (0, 0) — аварийный стоп
        </p>
      </div>
    </div>
  )
}

export default PcWorkspace
