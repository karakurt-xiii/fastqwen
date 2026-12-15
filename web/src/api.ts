import type {
  ChatSessionResponse,
  ChatSummaryItem,
  MemoryCard,
  RecapResponse,
  StreamCallbacks,
  TelemetryData,
} from './types';

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getTelemetry: () => jsonReq<TelemetryData>('/api/telemetry'),
  getWebStatus: () =>
    jsonReq<{ tor_available: boolean; tor_proxy: string | null; searxng_configured: boolean }>(
      '/api/web/status',
    ),

  listWiki: () => jsonReq<import('./types').WikiListResponse>('/api/wiki'),
  getWikiPage: (slug: string) => jsonReq<import('./types').WikiPage>(`/api/wiki/${encodeURIComponent(slug)}`),
  saveWikiPage: (slug: string, content: string) =>
    jsonReq<import('./types').WikiPage>(`/api/wiki/${encodeURIComponent(slug)}`, {
      method: 'PUT',
      body: JSON.stringify({ content }),
    }),
  deleteWikiPage: (slug: string) =>
    jsonReq<{ ok: boolean }>(`/api/wiki/${encodeURIComponent(slug)}`, { method: 'DELETE' }),
  ingestWiki: (opts: { chat_id?: string; text?: string }) =>
    jsonReq<import('./types').WikiIngestResponse>('/api/wiki/ingest', {
      method: 'POST',
      body: JSON.stringify(opts),
    }),

  listWorlds: () => jsonReq<import('./types').WorldSummary[]>('/api/worlds'),
  createWorld: (name: string) =>
    jsonReq<import('./types').WorldState>('/api/worlds', {
      method: 'POST',
      body: JSON.stringify({ name }),
    }),
  getWorld: (id: string) => jsonReq<import('./types').WorldState>(`/api/worlds/${encodeURIComponent(id)}`),
  deleteWorld: (id: string) =>
    jsonReq<{ ok: boolean }>(`/api/worlds/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  saveWorldScene: (id: string, scene: import('./types').SceneHud) =>
    jsonReq<import('./types').WorldState>(`/api/worlds/${encodeURIComponent(id)}/scene`, {
      method: 'PUT',
      body: JSON.stringify(scene),
    }),
  createWorldEntry: (
    worldId: string,
    entry: { kind: string; name: string; triggers: string[]; pinned: boolean; compiled_truth: string },
  ) =>
    jsonReq<import('./types').WorldState>(`/api/worlds/${encodeURIComponent(worldId)}/entries`, {
      method: 'POST',
      body: JSON.stringify(entry),
    }),
  patchWorldEntry: (
    worldId: string,
    entryId: string,
    patch: Partial<Pick<import('./types').LoreEntry, 'kind' | 'name' | 'triggers' | 'pinned' | 'compiled_truth'>>,
  ) =>
    jsonReq<import('./types').WorldState>(
      `/api/worlds/${encodeURIComponent(worldId)}/entries/${encodeURIComponent(entryId)}`,
      {
        method: 'PATCH',
        body: JSON.stringify(patch),
      },
    ),
  deleteWorldEntry: (worldId: string, entryId: string) =>
    jsonReq<import('./types').WorldState>(
      `/api/worlds/${encodeURIComponent(worldId)}/entries/${encodeURIComponent(entryId)}`,
      { method: 'DELETE' },
    ),
  triggerDream: (chatId: string) =>
    jsonReq<import('./types').DreamResponse>(`/api/chats/${chatId}/dream`, { method: 'POST' }),
  triggerMicroDream: (chatId: string) =>
    jsonReq<import('./types').DreamResponse>(`/api/chats/${chatId}/micro-dream`, { method: 'POST' }),
  triggerChatDream: (chatId: string) =>
    jsonReq<import('./types').ChatDreamResponse>(`/api/chats/${chatId}/chat-dream`, { method: 'POST' }),

  async uploadImage(blob: Blob, hidden = false): Promise<{ id: string; url: string }> {
    const res = await fetch(hidden ? '/api/uploads?hidden=1' : '/api/uploads', {
      method: 'POST',
      headers: { 'Content-Type': blob.type || 'image/jpeg' },
      body: blob,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => res.statusText);
      throw new Error(`Upload HTTP ${res.status}: ${txt}`);
    }
    return res.json() as Promise<{ id: string; url: string }>;
  },

  listChats: () => jsonReq<ChatSummaryItem[]>('/api/chats'),

  createChat: (opts?: {
    title?: string;
    system_prompt?: string;
    auto_recap?: boolean;
    recap_threshold_pct?: number;
    temperature?: number;
    top_k?: number;
    min_p?: number;
    reasoning_effort?: string;
    web_mode?: string;
    world_id?: string | null;
  }) =>
    jsonReq<ChatSessionResponse>('/api/chats', {
      method: 'POST',
      body: JSON.stringify({
        title: opts?.title ?? null,
        system_prompt: opts?.system_prompt ?? null,
        auto_recap: opts?.auto_recap ?? null,
        recap_threshold_pct: opts?.recap_threshold_pct ?? null,
        temperature: opts?.temperature ?? null,
        top_k: opts?.top_k ?? null,
        min_p: opts?.min_p ?? null,
        reasoning_effort: opts?.reasoning_effort ?? null,
        web_mode: opts?.web_mode ?? null,
        world_id: opts?.world_id ?? null,
      }),
    }),

  getChat: (id: string) => jsonReq<ChatSessionResponse>(`/api/chats/${id}`),

  patchChat: (
    id: string,
    patch: {
      title?: string;
      system_prompt?: string;
      auto_recap?: boolean;
      recap_threshold_pct?: number;
      recap_summary?: string;
      temperature?: number;
      top_k?: number;
      min_p?: number;
      reasoning_effort?: string;
      web_mode?: string;
      world_id?: string | null;
    },
  ) =>
    jsonReq<ChatSessionResponse>(`/api/chats/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),

  deleteChat: (id: string) =>
    jsonReq<{ ok: boolean }>(`/api/chats/${id}`, { method: 'DELETE' }),

  createCard: (
    chatId: string,
    card: {
      category: string;
      title: string;
      content: string;
      keywords: string[];
      pinned?: boolean;
    },
  ) =>
    jsonReq<MemoryCard>(`/api/chats/${chatId}/cards`, {
      method: 'POST',
      body: JSON.stringify(card),
    }),

  patchCard: (
    chatId: string,
    cardId: string,
    patch: Partial<Pick<MemoryCard, 'category' | 'title' | 'content' | 'keywords' | 'pinned'>>,
  ) =>
    jsonReq<MemoryCard>(`/api/chats/${chatId}/cards/${cardId}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),

  deleteCard: (chatId: string, cardId: string) =>
    jsonReq<{ ok: boolean }>(`/api/chats/${chatId}/cards/${cardId}`, {
      method: 'DELETE',
    }),

  deleteMessage: (chatId: string, messageId: string, truncate = false) =>
    jsonReq<ChatSessionResponse>(
      `/api/chats/${chatId}/messages/${encodeURIComponent(messageId)}${truncate ? '?truncate=1' : ''}`,
      { method: 'DELETE' },
    ),

  deleteThought: (chatId: string, messageId: string) =>
    jsonReq<ChatSessionResponse>(`/api/chats/${chatId}/messages/${messageId}/thought`, {
      method: 'DELETE',
    }),

  clearAllThoughts: (chatId: string) =>
    jsonReq<ChatSessionResponse & { cleared_count: number }>(
      `/api/chats/${chatId}/clear-thoughts`,
      { method: 'POST' },
    ),

  triggerRecap: (chatId: string, keepRecent = 2) =>
    jsonReq<RecapResponse>(`/api/chats/${chatId}/recap`, {
      method: 'POST',
      body: JSON.stringify({ keep_recent: keepRecent }),
    }),

  async sendMessageStream(
    chatId: string,
    payload: {
      content: string;
      enable_thinking: boolean;
      reasoning_effort: import('./types').ReasoningEffort;
      temperature: number;
      top_k: number;
      min_p: number;
      web_mode: 'off' | 'fast' | 'tor';
      director_note?: string;
      regenerate?: boolean;
      images?: string[];
      max_tokens?: number;
    },
    callbacks: StreamCallbacks,
    signal: AbortSignal,
  ): Promise<void> {
    const res = await fetch(`/api/chats/${chatId}/send`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        content: payload.content,
        enable_thinking: payload.enable_thinking,
        reasoning_effort: payload.reasoning_effort,
        temperature: payload.temperature,
        top_k: payload.top_k,
        min_p: payload.min_p,
        web_mode: payload.web_mode,
        director_note: payload.director_note?.trim() ? payload.director_note.trim() : null,
        regenerate: payload.regenerate ?? false,
        images: payload.images && payload.images.length > 0 ? payload.images : [],
        max_tokens: payload.max_tokens ?? 24576,
      }),
      signal,
    });

    if (!res.ok || !res.body) {
      const txt = await res.text().catch(() => res.statusText);
      throw new Error(`Stream error HTTP ${res.status}: ${txt}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    const dispatchBlock = (block: string) => {
      let evName = 'message';
      const dataLines: string[] = [];
      for (const rawLine of block.split(/\r?\n/)) {
        if (rawLine.startsWith('event:')) {
          evName = rawLine.slice(6).trim();
        } else if (rawLine.startsWith('data:')) {
          dataLines.push(rawLine.slice(5).trim());
        }
      }
      if (dataLines.length === 0) return;
      const rawData = dataLines.join('\n');
      try {
        const parsed = JSON.parse(rawData);
        switch (evName) {
          case 'recap_start':
            callbacks.onRecapStart?.(parsed);
            break;
          case 'recap_done':
            callbacks.onRecapDone?.(parsed);
            break;
          case 'rag':
            callbacks.onRag?.(parsed);
            break;
          case 'prefill_done':
            callbacks.onPrefillDone?.(parsed);
            break;
          case 'delta':
            callbacks.onDelta?.(parsed);
            break;
          case 'thought_done':
            callbacks.onThoughtDone?.(parsed);
            break;
          case 'tool_call':
            callbacks.onToolCall?.(parsed);
            break;
          case 'tool_done':
            callbacks.onToolDone?.(parsed);
            break;
          case 'done':
            callbacks.onDone?.(parsed);
            break;
        }
      } catch {
        // Ignore malformed SSE fragment
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx: number;
        while ((idx = buffer.indexOf('\n\n')) !== -1) {
          const chunk = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          if (chunk.trim()) dispatchBlock(chunk);
        }
      }
      if (buffer.trim()) dispatchBlock(buffer);
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') {
        return;
      }
      callbacks.onError?.(err as Error);
      throw err;
    }
  },

  code: {
    listProjects: () => jsonReq<{ projects: import('./types').CodeProject[] }>('/api/code/projects'),

    createProject: (payload: {
      name: string;
      root_path: string;
      verify_cmd?: string;
      full_access?: boolean;
    }) =>
      jsonReq<{ project: import('./types').CodeProject }>('/api/code/projects', {
        method: 'POST',
        body: JSON.stringify(payload),
      }),

    updateProject: (
      pid: string,
      payload: Partial<{ name: string; root_path: string; verify_cmd: string; full_access: boolean }>,
    ) =>
      jsonReq<{ project: import('./types').CodeProject }>(`/api/code/projects/${encodeURIComponent(pid)}`, {
        method: 'PATCH',
        body: JSON.stringify(payload),
      }),

    deleteProject: (pid: string) =>
      jsonReq<{ ok: boolean }>(`/api/code/projects/${encodeURIComponent(pid)}`, { method: 'DELETE' }),

    reindexProject: (pid: string) =>
      jsonReq<{ ok: boolean; chars: number; code_map: string }>(
        `/api/code/projects/${encodeURIComponent(pid)}/reindex`,
        { method: 'POST', body: '{}' },
      ),

    verifyProject: (pid: string, cmd?: string) =>
      jsonReq<{ exit_code: number; ok: boolean; output: string }>(
        `/api/code/projects/${encodeURIComponent(pid)}/verify`,
        { method: 'POST', body: JSON.stringify({ cmd: cmd ?? null }) },
      ),

    scanEnv: () =>
      jsonReq<{ ok: boolean; env_map: string }>('/api/code/env/scan', {
        method: 'POST',
        body: '{}',
      }),

    listWiki: (pid?: string | null) =>
      jsonReq<import('./types').CodeWikiListResponse>(
        pid ? `/api/code/wiki?project_id=${encodeURIComponent(pid)}` : '/api/code/wiki',
      ),

    readWiki: (scope: string, slug: string, pid?: string | null) =>
      jsonReq<{ scope: string; slug: string; content: string }>(
        `/api/code/wiki/${encodeURIComponent(scope)}/${encodeURIComponent(slug)}${
          pid ? `?project_id=${encodeURIComponent(pid)}` : ''
        }`,
      ),

    writeWiki: (scope: string, slug: string, content: string, pid?: string | null) =>
      jsonReq<{ ok: boolean }>(
        `/api/code/wiki/${encodeURIComponent(scope)}/${encodeURIComponent(slug)}${
          pid ? `?project_id=${encodeURIComponent(pid)}` : ''
        }`,
        { method: 'PUT', body: JSON.stringify({ content }) },
      ),

    deleteWiki: (scope: string, slug: string, pid?: string | null) =>
      jsonReq<{ ok: boolean }>(
        `/api/code/wiki/${encodeURIComponent(scope)}/${encodeURIComponent(slug)}${
          pid ? `?project_id=${encodeURIComponent(pid)}` : ''
        }`,
        { method: 'DELETE' },
      ),

    listChats: (pid: string) =>
      jsonReq<{ chats: import('./types').CodeChatSummary[] }>(
        `/api/code/projects/${encodeURIComponent(pid)}/chats`,
      ),

    createChat: (pid: string, title?: string) =>
      jsonReq<{ session: import('./types').CodeChatSession }>(
        `/api/code/projects/${encodeURIComponent(pid)}/chats`,
        { method: 'POST', body: JSON.stringify({ title: title ?? null }) },
      ),

    getChat: (pid: string, cid: string) =>
      jsonReq<{ session: import('./types').CodeChatSession }>(
        `/api/code/projects/${encodeURIComponent(pid)}/chats/${encodeURIComponent(cid)}`,
      ),

    deleteChat: (pid: string, cid: string) =>
      jsonReq<{ ok: boolean }>(
        `/api/code/projects/${encodeURIComponent(pid)}/chats/${encodeURIComponent(cid)}`,
        { method: 'DELETE' },
      ),

    rollbackCheckpoint: (pid: string, cid: string, cpId: string) =>
      jsonReq<{ ok: boolean; restored: string[]; session: import('./types').CodeChatSession }>(
        `/api/code/projects/${encodeURIComponent(pid)}/chats/${encodeURIComponent(cid)}/rollback/${encodeURIComponent(cpId)}`,
        { method: 'POST', body: '{}' },
      ),

    async sendStream(
      pid: string,
      cid: string,
      payload: {
        content: string;
        mode: import('./types').CodeAgentMode;
        web_mode: import('./types').WebMode;
        full_access: boolean;
        approve_plan?: boolean;
        images?: string[];
        thinking?: boolean;
      },
      callbacks: import('./types').CodeStreamCallbacks,
      signal: AbortSignal,
    ): Promise<void> {
      const res = await fetch(
        `/api/code/projects/${encodeURIComponent(pid)}/chats/${encodeURIComponent(cid)}/send`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal,
        },
      );
      if (!res.ok || !res.body) {
        const txt = await res.text().catch(() => res.statusText);
        throw new Error(`Code stream HTTP ${res.status}: ${txt}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      const dispatch = (block: string) => {
        let ev = 'message';
        const lines: string[] = [];
        for (const raw of block.split(/\r?\n/)) {
          if (raw.startsWith('event:')) ev = raw.slice(6).trim();
          else if (raw.startsWith('data:')) lines.push(raw.slice(5).trim());
        }
        if (lines.length === 0) return;
        try {
          const parsed = JSON.parse(lines.join('\n'));
          if (ev === 'plan_update') callbacks.onPlanUpdate?.(parsed);
          else if (ev === 'tool_call') callbacks.onToolCall?.(parsed);
          else if (ev === 'tool_done') callbacks.onToolDone?.(parsed);
          else if (ev === 'file_diff') callbacks.onFileDiff?.(parsed);
          else if (ev === 'checkpoint') callbacks.onCheckpoint?.(parsed);
          else if (ev === 'delta') callbacks.onDelta?.(parsed);
          else if (ev === 'thought_done') callbacks.onThoughtDone?.(parsed);
          else if (ev === 'done') callbacks.onDone?.(parsed);
          else if (ev === 'error') callbacks.onError?.(new Error(parsed.error || 'Agent error'));
        } catch {
          // ignore partial fragment
        }
      };
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let idx: number;
          while ((idx = buffer.indexOf('\n\n')) !== -1) {
            const chunk = buffer.slice(0, idx);
            buffer = buffer.slice(idx + 2);
            if (chunk.trim()) dispatch(chunk);
          }
        }
        if (buffer.trim()) dispatch(buffer);
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          callbacks.onError?.(err as Error);
        }
        throw err;
      } finally {
        reader.releaseLock();
      }
    },
  },

  pc: {
    listMonitors: () =>
      jsonReq<{
        monitors: Array<{
          id: number;
          label: string;
          is_primary: boolean;
          left: number;
          top: number;
          w: number;
          h: number;
        }>;
      }>('/api/pc/monitors'),
    chromeStatus: () => jsonReq<{ open: boolean; chrome_exe?: string | null }>('/api/pc/chrome/status'),
    openChromeCdp: (monitor?: number) =>
      jsonReq<{ ok: boolean; port?: number; monitor?: number; profile?: string }>('/api/pc/chrome/open', {
        method: 'POST',
        body: JSON.stringify({ monitor: monitor ?? 0 }),
      }),
    async runStream(
      payload: {
        task: string;
        max_steps?: number;
        thinking?: boolean;
        monitor?: number;
        history?: { step: number; active_window: string; thought: string; action_log: string[] }[];
      },
      callbacks: import('./types').PcStreamCallbacks,
      signal: AbortSignal,
    ): Promise<void> {
      const res = await fetch('/api/pc/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal,
      });
      if (!res.ok || !res.body) {
        const txt = await res.text().catch(() => res.statusText);
        throw new Error(`PC stream HTTP ${res.status}: ${txt}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      const dispatch = (block: string) => {
        let ev = 'message';
        const lines: string[] = [];
        for (const raw of block.split(/\r?\n/)) {
          if (raw.startsWith('event:')) ev = raw.slice(6).trim();
          else if (raw.startsWith('data:')) lines.push(raw.slice(5).trim());
        }
        if (lines.length === 0) return;
        try {
          const parsed = JSON.parse(lines.join('\n'));
          if (ev === 'step_screen') callbacks.onStepScreen?.(parsed);
          else if (ev === 'step_done') callbacks.onStepDone?.(parsed);
          else if (ev === 'pause') callbacks.onPause?.(parsed);
          else if (ev === 'done') callbacks.onDone?.(parsed);
          else if (ev === 'error') callbacks.onError?.(new Error(parsed.error || 'PC agent error'));
        } catch {
          // ignore partial fragment
        }
      };
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let idx: number;
          while ((idx = buffer.indexOf('\n\n')) !== -1) {
            const chunk = buffer.slice(0, idx);
            buffer = buffer.slice(idx + 2);
            if (chunk.trim()) dispatch(chunk);
          }
        }
        if (buffer.trim()) dispatch(buffer);
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          callbacks.onError?.(err as Error);
        }
        throw err;
      } finally {
        reader.releaseLock();
      }
    },
  },
};
