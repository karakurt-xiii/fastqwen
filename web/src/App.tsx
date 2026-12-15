import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import Lenis from 'lenis';
import { api } from './api';
import { ChatSidebar } from './components/ChatSidebar';
import { CodeWorkspace } from './components/CodeWorkspace';
import { CommandDeck, type AttachedImage } from './components/CommandDeck';
import { FgMarkIcon } from './components/Icons';
import { MemoryRack } from './components/MemoryRack';
import { MessageRow, StreamingMessageRow } from './components/MessageRow';
import { PcWorkspace } from './components/PcWorkspace';
import { TelemetryBar } from './components/TelemetryBar';
import { clearMobileDraft, compressImageFile, loadMobileDraft, saveMobileDraft } from './utils/image';
import type {
  ActivatedCard,
  ChatSession,
  ChatSummaryItem,
  LoreEntry,
  MemoryCard,
  ReasoningEffort,
  SceneHud,
  ToolActivity,
  WebMode,
  WorldState,
  WorldSummary,
} from './types';

const STARTER_PROMPTS = [
  'Разбери списком 4 плюса локальных MoE-моделей с жирными заголовками',
  'Объясни математику Online Softmax с формулами LaTeX',
  'Напиши компактный warp-level reduction на CUDA с комментариями',
];

export function App() {
  const [workspaceTab, setWorkspaceTab] = useState<'chat' | 'code' | 'pc'>('chat');
  const [chats, setChats] = useState<ChatSummaryItem[]>([]);
  const [session, setSession] = useState<ChatSession | null>(null);
  const [activeTokens, setActiveTokens] = useState(0);
  const [maxCtx, setMaxCtx] = useState(65536);
  const [liveTokS, setLiveTokS] = useState(0);

  // Clean by default: drawers stay tucked away until requested!
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [rackOpen, setRackOpen] = useState(false);
  const [focusSysPrompt, setFocusSysPrompt] = useState(false);

  // Local draft settings when session === null (0 messages)
  const [draftSystemPrompt, setDraftSystemPrompt] = useState('');
  const [draftAutoRecap, setDraftAutoRecap] = useState(true);
  const [draftThresholdPct, setDraftThresholdPct] = useState(70);

  const [input, setInput] = useState('');
  const [reasoningEffort, setReasoningEffort] = useState<ReasoningEffort>('high');
  const [webMode, setWebMode] = useState<WebMode>('fast');
  const [attachedImages, setAttachedImages] = useState<AttachedImage[]>([]);
  const [isUploadingImage, setIsUploadingImage] = useState(false);
  const [directorNote, setDirectorNote] = useState('');
  const [worlds, setWorlds] = useState<WorldSummary[]>([]);
  const [world, setWorld] = useState<WorldState | null>(null);
  const [isDreaming, setIsDreaming] = useState(false);
  const [autoDream, setAutoDream] = useState(true);
  const [autoChatDream, setAutoChatDream] = useState(false);
  const [torAvailable, setTorAvailable] = useState(false);
  const [temperature, setTemperature] = useState(0.85);
  const [topK, setTopK] = useState(5);
  const [minP, setMinP] = useState(0.35);

  const [isStreaming, setIsStreaming] = useState(false);
  const [isRecapping, setIsRecapping] = useState(false);
  const [streamReasoning, setStreamReasoning] = useState('');
  const [streamContent, setStreamContent] = useState('');
  const [isThinkingNow, setIsThinkingNow] = useState(false);
  const [streamThinkMs, setStreamThinkMs] = useState(0);
  const [activatedCards, setActivatedCards] = useState<ActivatedCard[]>([]);
  const [liveTools, setLiveTools] = useState<ToolActivity[]>([]);
  const [toast, setToast] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const pendingReasonRef = useRef('');
  const pendingContentRef = useRef('');
  const rafFlushRef = useRef<number | null>(null);

  const scrollWrapperRef = useRef<HTMLDivElement>(null);
  const scrollContentRef = useRef<HTMLDivElement>(null);
  const lenisRef = useRef<Lenis | null>(null);
  const userYieldedScrollRef = useRef(false);
  const [showJumpBottom, setShowJumpBottom] = useState(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 3200);
  }, []);

  // Butter-smooth Lenis scrolling inside the chat canvas
  useEffect(() => {
    const wrapper = scrollWrapperRef.current;
    const content = scrollContentRef.current;
    if (!wrapper || !content) return;

    const lenis = new Lenis({
      wrapper,
      content,
      smoothWheel: true,
      lerp: 0.11,
      wheelMultiplier: 1.0,
      syncTouch: false,
    });
    lenisRef.current = lenis;

    let rafId = 0;
    const raf = (time: number) => {
      lenis.raf(time);
      rafId = window.requestAnimationFrame(raf);
    };
    rafId = window.requestAnimationFrame(raf);

    const handleWheel = (e: WheelEvent) => {
      if (e.deltaY < 0) {
        userYieldedScrollRef.current = true;
        setShowJumpBottom(true);
      }
    };

    const handleScroll = () => {
      const dist = wrapper.scrollHeight - wrapper.scrollTop - wrapper.clientHeight;
      if (dist <= 28) {
        userYieldedScrollRef.current = false;
        setShowJumpBottom(false);
      } else if (dist > 72) {
        userYieldedScrollRef.current = true;
        setShowJumpBottom(true);
      }
    };

    wrapper.addEventListener('wheel', handleWheel, { passive: true });
    wrapper.addEventListener('scroll', handleScroll, { passive: true });

    return () => {
      window.cancelAnimationFrame(rafId);
      wrapper.removeEventListener('wheel', handleWheel);
      wrapper.removeEventListener('scroll', handleScroll);
      lenis.destroy();
      lenisRef.current = null;
    };
  }, []);

  const scrollToBottom = useCallback((smooth = true) => {
    const wrapper = scrollWrapperRef.current;
    if (!wrapper) return;
    userYieldedScrollRef.current = false;
    setShowJumpBottom(false);
    if (lenisRef.current && smooth) {
      lenisRef.current.scrollTo(wrapper.scrollHeight, { duration: 0.45 });
    } else {
      wrapper.scrollTop = wrapper.scrollHeight;
    }
  }, []);

  // Follow live generation only if user hasn't scrolled up
  useEffect(() => {
    if (!isStreaming || userYieldedScrollRef.current) return;
    const wrapper = scrollWrapperRef.current;
    if (!wrapper) return;
    wrapper.scrollTop = wrapper.scrollHeight;
  }, [streamContent, streamReasoning, isStreaming]);

  const refreshChatList = useCallback(async () => {
    const list = await api.listChats();
    setChats(list);
    return list;
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const tel = await api.getTelemetry();
        if (!mounted) return;
        setMaxCtx(tel.max_ctx);
        if (tel.default_effort) {
          setReasoningEffort(tel.default_effort);
        } else {
          setReasoningEffort(tel.default_thinking ? 'high' : 'off');
        }
        if (typeof tel.default_temperature === 'number') setTemperature(tel.default_temperature);
        if (typeof tel.default_top_k === 'number') setTopK(tel.default_top_k);
        if (typeof tel.default_min_p === 'number') setMinP(tel.default_min_p);
        setTorAvailable(Boolean(tel.tor_available));

        const list = await api.listChats();
        if (!mounted) return;
        setChats(list);

        const draft = loadMobileDraft();
        if (draft?.input) {
          setInput(draft.input);
        }

        const nonEmpty = list.filter((c) => c.message_count > 0 || c.card_count > 0);
        const preferredChatId =
          draft?.chatId && list.some((c) => c.id === draft.chatId)
            ? draft.chatId
            : nonEmpty.length > 0
              ? nonEmpty[0].id
              : null;

        if (preferredChatId) {
          const loaded = await api.getChat(preferredChatId);
          if (!mounted) return;
          setSession(loaded.session);
          setActiveTokens(loaded.active_tokens);
          setMaxCtx(loaded.max_ctx);
          if (typeof loaded.session.temperature === 'number') setTemperature(loaded.session.temperature);
          if (typeof loaded.session.top_k === 'number') setTopK(loaded.session.top_k);
          if (typeof loaded.session.min_p === 'number') setMinP(loaded.session.min_p);
          if (loaded.session.reasoning_effort) setReasoningEffort(loaded.session.reasoning_effort);
          if (loaded.session.web_mode) setWebMode(loaded.session.web_mode);
          const lastAsst = [...loaded.session.messages].reverse().find((m) => m.role === 'assistant');
          setActivatedCards(lastAsst?.rag_cards ?? []);
        } else {
          setSession(null);
          setActiveTokens(0);
          setActivatedCards([]);
        }
      } catch (err) {
        console.error('FQ-Chat init error:', err);
        showToast('Нет связи с сервером FastQwen');
      }
    })();
    return () => {
      mounted = false;
    };
  }, [showToast]);

  useEffect(() => {
    saveMobileDraft(session?.id ?? null, input);
  }, [session?.id, input]);

  const handleSelectChat = useCallback(
    async (id: string) => {
      if (isStreaming || isRecapping || isDreaming) return;
      try {
        const res = await api.getChat(id);
        setSession(res.session);
        setActiveTokens(res.active_tokens);
        setMaxCtx(res.max_ctx);
        if (typeof res.session.temperature === 'number') setTemperature(res.session.temperature);
        if (typeof res.session.top_k === 'number') setTopK(res.session.top_k);
        if (typeof res.session.min_p === 'number') setMinP(res.session.min_p);
        if (res.session.reasoning_effort) setReasoningEffort(res.session.reasoning_effort);
        if (res.session.web_mode) setWebMode(res.session.web_mode);
        const lastAsst = [...res.session.messages].reverse().find((m) => m.role === 'assistant');
        setActivatedCards(lastAsst?.rag_cards ?? []);
        setAttachedImages([]);
        window.setTimeout(() => scrollToBottom(false), 30);
      } catch (err) {
        showToast(`Не удалось открыть чат: ${(err as Error).message}`);
      }
    },
    [isStreaming, isRecapping, isDreaming, scrollToBottom, showToast],
  );

  const handleCreateChat = useCallback(() => {
    if (isStreaming || isRecapping || isDreaming) return;
    setSession(null);
    setActiveTokens(0);
    setActivatedCards([]);
    setAttachedImages([]);
    setLiveTokS(0);
    setDraftSystemPrompt('');
    setDraftAutoRecap(true);
    setDraftThresholdPct(70);
    setRackOpen(false);
  }, [isStreaming, isRecapping, isDreaming]);

  const handleDeleteChat = useCallback(
    async (id: string) => {
      if (isStreaming || isRecapping || isDreaming) return;
      try {
        await api.deleteChat(id);
        const list = await refreshChatList();
        if (session?.id === id) {
          const nonEmpty = list.filter((c) => c.message_count > 0 || c.card_count > 0);
          if (nonEmpty.length > 0) {
            const next = await api.getChat(nonEmpty[0].id);
            setSession(next.session);
            setActiveTokens(next.active_tokens);
            if (typeof next.session.temperature === 'number') setTemperature(next.session.temperature);
            if (typeof next.session.top_k === 'number') setTopK(next.session.top_k);
            if (typeof next.session.min_p === 'number') setMinP(next.session.min_p);
            if (next.session.reasoning_effort) setReasoningEffort(next.session.reasoning_effort);
            if (next.session.web_mode) setWebMode(next.session.web_mode);
          } else {
            setSession(null);
            setActiveTokens(0);
          }
          setActivatedCards([]);
          setAttachedImages([]);
        }
      } catch (err) {
        showToast(`Ошибка удаления: ${(err as Error).message}`);
      }
    },
    [isStreaming, isRecapping, isDreaming, refreshChatList, session?.id, showToast],
  );

  const handleUpdateSession = useCallback(
    async (patch: {
      title?: string;
      system_prompt?: string;
      auto_recap?: boolean;
      recap_threshold_pct?: number;
      recap_summary?: string;
    }) => {
      if (!session) {
        if (patch.system_prompt !== undefined) setDraftSystemPrompt(patch.system_prompt);
        if (patch.auto_recap !== undefined) setDraftAutoRecap(patch.auto_recap);
        if (patch.recap_threshold_pct !== undefined) setDraftThresholdPct(patch.recap_threshold_pct);
        return;
      }
      try {
        const res = await api.patchChat(session.id, patch);
        setSession(res.session);
        setActiveTokens(res.active_tokens);
        await refreshChatList();
      } catch (err) {
        showToast(`Ошибка сохранения: ${(err as Error).message}`);
      }
    },
    [session, refreshChatList, showToast],
  );

  const handleTriggerRecap = useCallback(async () => {
    if (!session || isStreaming || isRecapping) return;
    setIsRecapping(true);
    try {
      const res = await api.triggerRecap(session.id, 2);
      setSession(res.session);
      setActiveTokens(res.active_tokens);
      await refreshChatList();
      showToast(
        `Сжато ${res.archived_count} сообщ. → добавлено ${res.added_cards.length} карт. памяти`,
      );
    } catch (err) {
      showToast(`Ошибка рекапа: ${(err as Error).message}`);
    } finally {
      setIsRecapping(false);
    }
  }, [session, isStreaming, isRecapping, refreshChatList, showToast]);

  const handleCreateCard = useCallback(
    async (card: {
      category: string;
      title: string;
      content: string;
      keywords: string[];
      pinned: boolean;
    }) => {
      if (!session) return;
      try {
        const created = await api.createCard(session.id, card);
        setSession((prev) => (prev ? { ...prev, cards: [...prev.cards, created] } : prev));
        await refreshChatList();
      } catch (err) {
        showToast(`Ошибка карточки: ${(err as Error).message}`);
      }
    },
    [session, refreshChatList, showToast],
  );

  const handlePatchCard = useCallback(
    async (
      cardId: string,
      patch: Partial<Pick<MemoryCard, 'category' | 'title' | 'content' | 'keywords' | 'pinned'>>,
    ) => {
      if (!session) return;
      try {
        const updated = await api.patchCard(session.id, cardId, patch);
        setSession((prev) =>
          prev
            ? {
                ...prev,
                cards: prev.cards.map((c) => (c.id === cardId ? updated : c)),
              }
            : prev,
        );
      } catch (err) {
        showToast(`Ошибка обновления: ${(err as Error).message}`);
      }
    },
    [session, showToast],
  );

  const handleDeleteCard = useCallback(
    async (cardId: string) => {
      if (!session) return;
      try {
        await api.deleteCard(session.id, cardId);
        setSession((prev) =>
          prev ? { ...prev, cards: prev.cards.filter((c) => c.id !== cardId) } : prev,
        );
        setActivatedCards((prev) => prev.filter((a) => a.id !== cardId));
        await refreshChatList();
      } catch (err) {
        showToast(`Ошибка удаления: ${(err as Error).message}`);
      }
    },
    [session, refreshChatList, showToast],
  );

  const handleDeleteMessage = useCallback(
    async (msgId: string) => {
      if (!session || isStreaming || isRecapping) return;
      try {
        const res = await api.deleteMessage(session.id, msgId);
        setSession(res.session);
        setActiveTokens(res.active_tokens);
        await refreshChatList();
      } catch (err) {
        showToast(`Ошибка удаления сообщения: ${(err as Error).message}`);
      }
    },
    [session, isStreaming, isRecapping, refreshChatList, showToast],
  );

  const handleDeleteThought = useCallback(
    async (msgId: string) => {
      if (!session || isStreaming || isRecapping) return;
      try {
        const res = await api.deleteThought(session.id, msgId);
        setSession(res.session);
        setActiveTokens(res.active_tokens);
      } catch (err) {
        showToast(`Ошибка очистки мыслей: ${(err as Error).message}`);
      }
    },
    [session, isStreaming, isRecapping, showToast],
  );

  const handleClearAllThoughts = useCallback(async () => {
    if (!session || isStreaming || isRecapping) return;
    try {
      const res = await api.clearAllThoughts(session.id);
      setSession(res.session);
      setActiveTokens(res.active_tokens);
      showToast(`Очищено блоков мыслей: ${res.cleared_count}`);
    } catch (err) {
      showToast(`Ошибка очистки: ${(err as Error).message}`);
    }
  }, [session, isStreaming, isRecapping, showToast]);

  const handleAbort = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  const handleAttachFiles = useCallback(
    async (files: FileList | File[], hidden = false) => {
      const list = Array.from(files);
      if (list.length === 0) return;
      saveMobileDraft(session?.id ?? null, input);
      const slotsLeft = Math.max(0, 4 - attachedImages.length);
      if (slotsLeft === 0) {
        showToast('Максимум 4 фото на одно сообщение');
        return;
      }
      setIsUploadingImage(true);
      try {
        const added: AttachedImage[] = [];
        for (const f of list.slice(0, slotsLeft)) {
          const blob = await compressImageFile(f, 1024, 0.85);
          const up = await api.uploadImage(blob, hidden);
          added.push(up);
        }
        if (added.length > 0) {
          setAttachedImages((prev) => [...prev, ...added]);
        }
      } catch (err) {
        showToast(`Ошибка фото: ${(err as Error).message}`);
      } finally {
        setIsUploadingImage(false);
      }
    },
    [attachedImages.length, input, session?.id, showToast],
  );

  const handleRemoveImage = useCallback((id: string) => {
    setAttachedImages((prev) => prev.filter((img) => img.id !== id));
  }, []);

  const streamChatTurn = useCallback(
    async (
      chatId: string,
      content: string,
      opts: { regenerate?: boolean; images?: string[] } = {},
    ) => {
      setIsStreaming(true);
      setStreamReasoning('');
      setStreamContent('');
      setIsThinkingNow(false);
      setStreamThinkMs(0);
      setActivatedCards([]);
      setLiveTools([]);
      pendingReasonRef.current = '';
      pendingContentRef.current = '';

      userYieldedScrollRef.current = false;
      setShowJumpBottom(false);
      window.setTimeout(() => scrollToBottom(true), 25);

      const ctrl = new AbortController();
      abortRef.current = ctrl;

      const scheduleFlush = () => {
        if (rafFlushRef.current !== null) return;
        rafFlushRef.current = window.requestAnimationFrame(() => {
          rafFlushRef.current = null;
          if (pendingReasonRef.current) {
            const chunk = pendingReasonRef.current;
            pendingReasonRef.current = '';
            setStreamReasoning((prev) => prev + chunk);
          }
          if (pendingContentRef.current) {
            const chunk = pendingContentRef.current;
            pendingContentRef.current = '';
            setStreamContent((prev) => prev + chunk);
          }
        });
      };

      try {
        await api.sendMessageStream(
          chatId,
          {
            content,
            enable_thinking: reasoningEffort !== 'off',
            reasoning_effort: reasoningEffort,
            temperature,
            top_k: topK,
            min_p: minP,
            web_mode: webMode,
            director_note:
              reasoningEffort === 'rp' && directorNote.trim() ? directorNote.trim() : undefined,
            regenerate: Boolean(opts.regenerate),
            images: opts.images ?? [],
            max_tokens: 24576,
          },
          {
            onRecapStart: () => {
              setIsRecapping(true);
              showToast('Сжимаю ранние сообщения в карточки памяти…');
            },
            onRecapDone: (data) => {
              setIsRecapping(false);
              setActiveTokens(data.active_tokens);
              setSession((prev) =>
                prev
                  ? {
                      ...prev,
                      recap_summary: data.recap_summary,
                      cards: data.cards,
                      recap_count: prev.recap_count + 1,
                    }
                  : prev,
              );
              showToast(`Память обновлена: +${data.added_cards.length} карт.`);
            },
            onRag: (data) => {
              setActivatedCards(data.activated_cards);
              if (data.title) {
                setSession((prev) => (prev ? { ...prev, title: data.title } : prev));
              }
            },
            onPrefillDone: (data) => {
              setActiveTokens(data.prompt_tokens);
              setMaxCtx(data.max_ctx);
            },
            onDelta: (d) => {
              if (d.reasoning) {
                setIsThinkingNow(true);
                pendingReasonRef.current += d.reasoning;
                scheduleFlush();
              }
              if (d.content) {
                setIsThinkingNow(false);
                pendingContentRef.current += d.content;
                scheduleFlush();
              }
              setLiveTokS(d.tok_s);
              setActiveTokens(d.active_tokens);
            },
            onThoughtDone: (d) => {
              setIsThinkingNow(false);
              setStreamThinkMs(d.think_ms);
            },
            onToolCall: (d) => {
              setIsThinkingNow(false);
              setLiveTools((prev) => [
                ...prev,
                {
                  id: `${d.round}-${d.id}`,
                  name: d.name,
                  target: d.target,
                  mode: d.mode,
                  status: 'running',
                },
              ]);
            },
            onToolDone: (d) => {
              setLiveTools((prev) =>
                prev.map((item) =>
                  item.id.endsWith(`-${d.id}`) && item.status === 'running'
                    ? { ...item, status: 'done', summary: d.summary }
                    : item,
                ),
              );
            },
            onDone: (d) => {
              setLiveTokS(d.tok_s);
              setActiveTokens(d.active_tokens);
              setMaxCtx(d.max_ctx);
              setSession((prev) => {
                if (!prev) return prev;
                if (prev.messages.some((m) => m.id === d.message.id)) return prev;
                return { ...prev, messages: [...prev.messages, d.message] };
              });
              if (reasoningEffort === 'rp' && autoDream) {
                setIsDreaming(true);
                void api
                  .triggerMicroDream(chatId)
                  .then((res) => {
                    setWorld(res.world);
                    setSession((prev) =>
                      prev && prev.world_id !== res.world.id
                        ? { ...prev, world_id: res.world.id }
                        : prev,
                    );
                    void api.listWorlds().then(setWorlds).catch(() => {});
                  })
                  .catch(() => {})
                  .finally(() => setIsDreaming(false));
              } else if (reasoningEffort !== 'rp' && autoChatDream) {
                setIsDreaming(true);
                void api
                  .triggerChatDream(chatId)
                  .then((res) => {
                    setSession(res.session);
                    setActiveTokens(res.active_tokens);
                    void refreshChatList();
                  })
                  .catch(() => {})
                  .finally(() => setIsDreaming(false));
              }
            },
          },
          ctrl.signal,
        );
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          showToast(`Ошибка генерации: ${(err as Error).message}`);
        }
      } finally {
        if (rafFlushRef.current !== null) {
          window.cancelAnimationFrame(rafFlushRef.current);
          rafFlushRef.current = null;
        }
        setIsStreaming(false);
        setIsRecapping(false);
        setIsThinkingNow(false);
        abortRef.current = null;

        try {
          const fresh = await api.getChat(chatId);
          setSession(fresh.session);
          setActiveTokens(fresh.active_tokens);
          await refreshChatList();
        } catch {
          // ignore
        }
      }
    },
    [
      reasoningEffort,
      webMode,
      directorNote,
      autoDream,
      autoChatDream,
      temperature,
      topK,
      minP,
      scrollToBottom,
      refreshChatList,
      showToast,
    ],
  );

  const sendText = useCallback(
    async (rawText: string, imageIds?: string[]) => {
      const content = rawText.trim();
      const imgs = imageIds ?? attachedImages.map((x) => x.id);
      if ((!content && imgs.length === 0) || isStreaming || isRecapping || isDreaming) return;

      let activeSession = session;
      if (!activeSession) {
        try {
          const titleDraft = (content || 'Фото').slice(0, 42);
          const created = await api.createChat({
            title: titleDraft || 'Новый чат',
            system_prompt: draftSystemPrompt || undefined,
            auto_recap: draftAutoRecap,
            recap_threshold_pct: draftThresholdPct,
            temperature,
            top_k: topK,
            min_p: minP,
            reasoning_effort: reasoningEffort,
            web_mode: webMode,
          });
          activeSession = created.session;
          setSession(activeSession);
        } catch (err) {
          showToast(`Ошибка создания чата: ${(err as Error).message}`);
          return;
        }
      }

      const chatId = activeSession.id;
      const optimisticUserMsg = {
        id: `temp-u-${Date.now()}`,
        role: 'user' as const,
        content,
        reasoning: '',
        archived: false,
        tok_s: 0,
        gen_tokens: 0,
        think_ms: 0,
        rag_cards: [],
        images: imgs,
        timestamp: Math.floor(Date.now() / 1000),
      };

      setSession((prev) =>
        prev ? { ...prev, messages: [...prev.messages, optimisticUserMsg] } : prev,
      );
      setInput('');
      setAttachedImages([]);
      clearMobileDraft();

      await streamChatTurn(chatId, content, { regenerate: false, images: imgs });
    },
    [
      session,
      attachedImages,
      draftSystemPrompt,
      draftAutoRecap,
      draftThresholdPct,
      temperature,
      topK,
      minP,
      reasoningEffort,
      webMode,
      isStreaming,
      isRecapping,
      isDreaming,
      streamChatTurn,
      showToast,
    ],
  );

  // Synthetic draft session so Memory & System Prompt drawer works cleanly even on 0 messages!
  const effectiveSession: ChatSession = useMemo(
    () =>
      session ?? {
        id: '__draft__',
        title: 'Новый чат',
        created_at: 0,
        updated_at: 0,
        messages: [],
        system_prompt: draftSystemPrompt,
        recap_summary: '',
        cards: [],
        recap_threshold_pct: draftThresholdPct,
        auto_recap: draftAutoRecap,
        recap_count: 0,
      },
    [session, draftSystemPrompt, draftThresholdPct, draftAutoRecap],
  );

  const firstActiveIndex = useMemo(() => {
    if (!session) return -1;
    const hasArchived = session.messages.some((m) => m.archived);
    if (!hasArchived) return -1;
    return session.messages.findIndex((m) => !m.archived);
  }, [session]);

  const refreshWorlds = useCallback(async () => {
    try {
      const list = await api.listWorlds();
      setWorlds(list);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void refreshWorlds();
  }, [refreshWorlds]);

  useEffect(() => {
    const wid = session?.world_id;
    if (!wid) {
      setWorld(null);
      return;
    }
    let alive = true;
    api
      .getWorld(wid)
      .then((w) => {
        if (alive) setWorld(w);
      })
      .catch(() => {
        if (alive) setWorld(null);
      });
    return () => {
      alive = false;
    };
  }, [session?.world_id, session?.id]);

  const handleSelectWorld = useCallback(
    async (worldId: string) => {
      try {
        const w = await api.getWorld(worldId);
        setWorld(w);
        if (session) {
          const res = await api.patchChat(session.id, { world_id: worldId });
          setSession(res.session);
        }
        showToast(`Мир подключён: ${w.name}`);
      } catch (err) {
        showToast(`Ошибка мира: ${(err as Error).message}`);
      }
    },
    [session, showToast],
  );

  const handleCreateWorld = useCallback(
    async (name: string) => {
      try {
        const w = await api.createWorld(name);
        setWorld(w);
        await refreshWorlds();
        if (session) {
          const res = await api.patchChat(session.id, { world_id: w.id });
          setSession(res.session);
        }
        showToast(`Создан мир: ${w.name}`);
      } catch (err) {
        showToast(`Ошибка создания мира: ${(err as Error).message}`);
      }
    },
    [session, refreshWorlds, showToast],
  );

  const handleSaveScene = useCallback(
    async (scene: SceneHud) => {
      if (!world) return;
      try {
        const updated = await api.saveWorldScene(world.id, scene);
        setWorld(updated);
        showToast('Трекер сцены обновлён');
      } catch (err) {
        showToast(`Ошибка сцены: ${(err as Error).message}`);
      }
    },
    [world, showToast],
  );

  const handleCreateWorldEntry = useCallback(
    async (entry: { kind: string; name: string; triggers: string[]; pinned: boolean; compiled_truth: string }) => {
      let targetWorld = world;
      if (!targetWorld) {
        const created = await api.createWorld(session?.title || 'Новый мир');
        targetWorld = created;
        setWorld(created);
        await refreshWorlds();
        if (session) {
          const res = await api.patchChat(session.id, { world_id: created.id });
          setSession(res.session);
        }
      }
      try {
        const updated = await api.createWorldEntry(targetWorld.id, entry);
        setWorld(updated);
        await refreshWorlds();
        showToast(`Добавлено в лорбук: ${entry.name}`);
      } catch (err) {
        showToast(`Ошибка лорбука: ${(err as Error).message}`);
      }
    },
    [world, session, refreshWorlds, showToast],
  );

  const handlePatchWorldEntry = useCallback(
    async (entryId: string, patch: Partial<Pick<LoreEntry, 'kind' | 'name' | 'triggers' | 'pinned' | 'compiled_truth'>>) => {
      if (!world) return;
      try {
        const updated = await api.patchWorldEntry(world.id, entryId, patch);
        setWorld(updated);
      } catch (err) {
        showToast(`Ошибка правки: ${(err as Error).message}`);
      }
    },
    [world, showToast],
  );

  const handleDeleteWorldEntry = useCallback(
    async (entryId: string) => {
      if (!world) return;
      try {
        const updated = await api.deleteWorldEntry(world.id, entryId);
        setWorld(updated);
        await refreshWorlds();
      } catch (err) {
        showToast(`Ошибка удаления: ${(err as Error).message}`);
      }
    },
    [world, refreshWorlds, showToast],
  );

  const handleDeleteWorld = useCallback(
    async (worldId: string) => {
      if (isStreaming || isRecapping || isDreaming) return;
      try {
        await api.deleteWorld(worldId);
        if (world?.id === worldId) {
          setWorld(null);
        }
        if (session && session.world_id === worldId) {
          const res = await api.patchChat(session.id, { world_id: '' });
          setSession(res.session);
        }
        await refreshWorlds();
        showToast('Мир удалён');
      } catch (err) {
        showToast(`Ошибка удаления мира: ${(err as Error).message}`);
      }
    },
    [isStreaming, isRecapping, isDreaming, world?.id, session, refreshWorlds, showToast],
  );

  const handleTriggerChatDream = useCallback(async () => {
    if (!session || isStreaming || isRecapping || isDreaming) return;
    setIsDreaming(true);
    showToast('Сон: перевариваю диалог в память чата…');
    try {
      const res = await api.triggerChatDream(session.id);
      setSession(res.session);
      setActiveTokens(res.active_tokens);
      await refreshChatList();
      showToast(`Сон готов (${res.elapsed_sec}s): обновлено карточек ${res.cards_updated}`);
    } catch (err) {
      showToast(`Ошибка Сна: ${(err as Error).message}`);
    } finally {
      setIsDreaming(false);
    }
  }, [session, isStreaming, isRecapping, isDreaming, refreshChatList, showToast]);

  const handleTriggerDream = useCallback(async () => {
    if (!session || isStreaming || isRecapping || isDreaming) return;
    setIsDreaming(true);
    showToast('Dreaming: перевариваю сцену в память мира…');
    try {
      const res = await api.triggerDream(session.id);
      setWorld(res.world);
      if (session.world_id !== res.world.id) {
        setSession((prev) => (prev ? { ...prev, world_id: res.world.id } : prev));
      }
      await refreshWorlds();
      showToast(`Dreaming готов (${res.elapsed_sec}s): сущностей ${res.entries_updated}, событий +${res.events_added}`);
    } catch (err) {
      showToast(`Ошибка Dreaming: ${(err as Error).message}`);
    } finally {
      setIsDreaming(false);
    }
  }, [session, isStreaming, isRecapping, isDreaming, refreshWorlds, showToast]);

  const handleRegenerate = useCallback(
    async (msgId: string) => {
      if (!session || isStreaming || isRecapping || isDreaming) return;
      const msgs = session.messages;
      const idx = msgs.findIndex((m) => m.id === msgId);
      if (idx === -1) return;
      const target = msgs[idx];

      if (target.role === 'user') {
        if (idx !== msgs.length - 1) return;
        await streamChatTurn(session.id, target.content, {
          regenerate: true,
          images: target.images ?? [],
        });
        return;
      }

      // Target is an assistant message: locate the preceding user message, truncate from target onward, then regenerate
      let userIdx = idx - 1;
      while (userIdx >= 0 && msgs[userIdx].role !== 'user') {
        userIdx -= 1;
      }
      if (userIdx < 0) return;
      const prevUser = msgs[userIdx];

      try {
        const afterDel = await api.deleteMessage(session.id, target.id, true);
        setSession(afterDel.session);
        setActiveTokens(afterDel.active_tokens);
        await streamChatTurn(session.id, prevUser.content, {
          regenerate: true,
          images: prevUser.images ?? [],
        });
      } catch (err) {
        showToast(`Ошибка перегенерации: ${(err as Error).message}`);
      }
    },
    [session, isStreaming, isRecapping, isDreaming, streamChatTurn, showToast],
  );

  const lastAssistantIdx = useMemo(() => {
    if (!session) return -1;
    for (let i = session.messages.length - 1; i >= 0; i--) {
      if (session.messages[i].role === 'assistant') return i;
    }
    return -1;
  }, [session]);

  const archivedCount = useMemo(
    () => (session ? session.messages.filter((m) => m.archived).length : 0),
    [session],
  );

  return (
    <div className="h-[100dvh] w-full flex flex-col bg-[#111110] text-[#EAE7E1] overflow-hidden">
      {/* Minimal Header */}
      <TelemetryBar
        workspaceTab={workspaceTab}
        onChangeWorkspaceTab={(tab) => {
          setWorkspaceTab(tab);
          setSidebarOpen(false);
          setRackOpen(false);
        }}
        title={session?.title ?? 'Новый чат'}
        onRenameTitle={(t) => handleUpdateSession({ title: t })}
        activeTokens={activeTokens}
        maxCtx={maxCtx}
        recapThresholdPct={session?.recap_threshold_pct ?? 70}
        autoRecap={session?.auto_recap ?? true}
        liveTokS={liveTokS}
        isStreaming={isStreaming}
        isRecapping={isRecapping}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => {
          setSidebarOpen((v) => !v);
          setRackOpen(false);
        }}
        onNewChat={handleCreateChat}
        rackOpen={rackOpen}
        onToggleRack={() => {
          setRackOpen((v) => !v);
          setSidebarOpen(false);
        }}
        cardCount={session?.cards.length ?? 0}
        activatedCardCount={activatedCards.length}
      />

      {/* Main Clean Canvas + Slide-Over Drawers */}
      <div className="flex-1 flex min-h-0 overflow-hidden relative">
        {/* Quiet Toast */}
        <AnimatePresence>
          {toast && (
            <motion.div
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="absolute top-3 left-1/2 -translate-x-1/2 z-50 px-3.5 py-2 bg-[#1D1D1A] border border-white/20 text-[12.5px] text-[#EAE7E1] shadow-[0_8px_24px_rgba(0,0,0,0.45)]"
            >
              {toast}
            </motion.div>
          )}
        </AnimatePresence>

        {workspaceTab === 'code' ? (
          <CodeWorkspace onToast={showToast} onLiveTokS={setLiveTokS} />
        ) : workspaceTab === 'pc' ? (
          <PcWorkspace onToast={showToast} />
        ) : (
        <>

        {/* Full-canvas backdrop (covers composer too!) when any drawer is open */}
        <AnimatePresence>
          {(sidebarOpen || rackOpen) && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              onClick={() => {
                setSidebarOpen(false);
                setRackOpen(false);
              }}
              className="absolute inset-0 bg-black/50 z-30"
            />
          )}
        </AnimatePresence>

        {/* Left Slide-Over Sessions Drawer */}
        <AnimatePresence>
          {sidebarOpen && (
            <motion.div
              initial={{ x: -300 }}
              animate={{ x: 0 }}
              exit={{ x: -300 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              className="absolute left-0 top-0 bottom-0 z-40"
            >
              <ChatSidebar
                chats={chats}
                activeChatId={session?.id ?? null}
                onSelectChat={handleSelectChat}
                onCreateChat={handleCreateChat}
                onDeleteChat={handleDeleteChat}
                onClose={() => setSidebarOpen(false)}
                disabled={isStreaming || isRecapping}
              />
            </motion.div>
          )}
        </AnimatePresence>

        {/* Right Slide-Over Memory & Recap Drawer (works on 0 messages too!) */}
        <AnimatePresence>
          {rackOpen && (
            <motion.div
              initial={{ x: 370 }}
              animate={{ x: 0 }}
              exit={{ x: 370 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              className="absolute right-0 top-0 bottom-0 z-40"
            >
              <MemoryRack
                session={effectiveSession}
                isDraft={!session}
                focusSystemPrompt={focusSysPrompt}
                activeTokens={activeTokens}
                maxCtx={maxCtx}
                activatedCards={activatedCards}
                isRecapping={isRecapping}
                isStreaming={isStreaming}
                onTriggerRecap={handleTriggerRecap}
                onUpdateSettings={handleUpdateSession}
                onCreateCard={handleCreateCard}
                onPatchCard={handlePatchCard}
                onDeleteCard={handleDeleteCard}
                onClearAllThoughts={handleClearAllThoughts}
                isRpMode={reasoningEffort === 'rp' || Boolean(session?.world_id)}
                world={world}
                worlds={worlds}
                isDreaming={isDreaming}
                autoDream={autoDream}
                onToggleAutoDream={setAutoDream}
                onSelectWorld={handleSelectWorld}
                onCreateWorld={handleCreateWorld}
                onDeleteWorld={handleDeleteWorld}
                onSaveScene={handleSaveScene}
                onCreateWorldEntry={handleCreateWorldEntry}
                onPatchWorldEntry={handlePatchWorldEntry}
                onDeleteWorldEntry={handleDeleteWorldEntry}
                onTriggerDream={handleTriggerDream}
                onTriggerChatDream={handleTriggerChatDream}
                autoChatDream={autoChatDream}
                onToggleAutoChatDream={setAutoChatDream}
                onClose={() => {
                  setRackOpen(false);
                  setFocusSysPrompt(false);
                }}
              />
            </motion.div>
          )}
        </AnimatePresence>

        {/* Center: Pure Uncluttered Chat Column */}
        <main className="flex-1 min-w-0 flex flex-col relative overflow-hidden">
          <div
            ref={scrollWrapperRef}
            className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-6 pt-8 pb-6"
          >
            <div ref={scrollContentRef} className="max-w-[740px] mx-auto space-y-7 pb-10">
              {!session || (session.messages.length === 0 && !isStreaming) ? (
                /* Quiet Editorial Empty State */
                <div className="min-h-[58vh] flex flex-col justify-center items-start py-12">
                  <div className="mb-4 text-[#EAE7E1]">
                    <FgMarkIcon size={28} />
                  </div>
                  <h1 className="font-serif text-[28px] sm:text-[32px] font-normal tracking-tight text-[#F5F2EC] mb-2">
                    Чем займёмся?
                  </h1>
                  <p className="text-[13.5px] text-[#7D7971] mb-8">
                    Qwen 4 35B-A3B · локально · окно {(maxCtx / 1024).toFixed(0)}k · MTP + Engram
                  </p>

                  <div className="w-full space-y-2 max-w-[540px]">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => sendText(prompt)}
                        className="w-full text-left px-3.5 py-2.5 bg-[#161614] border border-white/[0.08] hover:border-white/25 hover:bg-[#1C1C19] text-[13.5px] text-[#CFCBC3] hover:text-white transition-colors cursor-pointer"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <>
                  <AnimatePresence initial={false}>
                    {session.messages.map((msg, idx) => (
                      <motion.div
                        key={msg.id}
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, height: 0, marginTop: 0, marginBottom: 0, overflow: 'hidden' }}
                        transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                      >
                        {idx === firstActiveIndex && archivedCount > 0 && (
                          <div className="py-2 mb-5 flex items-center gap-3 select-none">
                            <div className="flex-1 h-[1px] bg-white/[0.09]" />
                            <button
                              type="button"
                              onClick={() => setRackOpen(true)}
                              className="text-[11.5px] text-[#7D7971] hover:text-[#EAE7E1] transition-colors cursor-pointer"
                            >
                              Выше сжато в память ({archivedCount})
                            </button>
                            <div className="flex-1 h-[1px] bg-white/[0.09]" />
                          </div>
                        )}
                        <MessageRow
                          msg={msg}
                          index={idx}
                          disabled={isStreaming || isRecapping || isDreaming}
                          isLastAssistant={idx === lastAssistantIdx && idx === session.messages.length - 1}
                          isOrphanLastUser={
                            msg.role === 'user' && idx === session.messages.length - 1
                          }
                          onClickRagBadge={() => setRackOpen(true)}
                          onDeleteMessage={handleDeleteMessage}
                          onDeleteThought={handleDeleteThought}
                          onRegenerate={handleRegenerate}
                        />
                      </motion.div>
                    ))}
                  </AnimatePresence>

                  {isStreaming && (
                    <StreamingMessageRow
                      reasoning={streamReasoning}
                      content={streamContent}
                      isThinkingNow={isThinkingNow}
                      thinkMs={streamThinkMs}
                      liveTokS={liveTokS}
                      activatedCards={activatedCards}
                      liveTools={liveTools}
                      onClickRagBadge={() => setRackOpen(true)}
                    />
                  )}
                </>
              )}
            </div>
          </div>

          {/* Clean Composer with anchored centered scroll-to-bottom button */}
          <CommandDeck
            value={input}
            onChange={setInput}
            onSend={() => {
              const txt = input;
              void sendText(txt);
              if (directorNote.trim()) setDirectorNote('');
            }}
            onAbort={handleAbort}
            isStreaming={isStreaming}
            isRecapping={isRecapping}
            isDreaming={isDreaming}
            reasoningEffort={reasoningEffort}
            onChangeReasoningEffort={(v) => {
              setReasoningEffort(v);
              if (session) void api.patchChat(session.id, { reasoning_effort: v }).catch(() => {});
            }}
            webMode={webMode}
            onChangeWebMode={(v) => {
              setWebMode(v);
              if (session) void api.patchChat(session.id, { web_mode: v }).catch(() => {});
            }}
            attachedImages={attachedImages}
            isUploadingImage={isUploadingImage}
            onAttachFiles={handleAttachFiles}
            onRemoveImage={handleRemoveImage}
            directorNote={directorNote}
            onChangeDirectorNote={setDirectorNote}
            torAvailable={torAvailable}
            temperature={temperature}
            onChangeTemperature={(v) => {
              setTemperature(v);
              if (session) void api.patchChat(session.id, { temperature: v }).catch(() => {});
            }}
            topK={topK}
            onChangeTopK={(v) => {
              setTopK(v);
              if (session) void api.patchChat(session.id, { top_k: v }).catch(() => {});
            }}
            minP={minP}
            onChangeMinP={(v) => {
              setMinP(v);
              if (session) void api.patchChat(session.id, { min_p: v }).catch(() => {});
            }}
            hasSystemPrompt={Boolean(effectiveSession.system_prompt?.trim())}
            onOpenSystemPrompt={() => {
              setSidebarOpen(false);
              setFocusSysPrompt(true);
              setRackOpen(true);
            }}
            activeTokens={activeTokens}
            maxCtx={maxCtx}
            onOpenMemory={() => {
              setSidebarOpen(false);
              setFocusSysPrompt(false);
              setRackOpen(true);
            }}
            showJumpBottom={showJumpBottom}
            onJumpBottom={() => scrollToBottom(true)}
          />
        </main>
        </>
        )}
      </div>
    </div>
  );
}

export default App;
