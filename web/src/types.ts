export type CardCategory = 'FACT' | 'DECISION' | 'CODE' | 'PREF' | 'ENTITY' | string;
export type ReasoningEffort = 'off' | 'low' | 'high' | 'xhigh' | 'rp' | 'sherlock';
export type WebMode = 'off' | 'fast' | 'tor';

export interface ToolActivity {
  id: string;
  name: string;
  target: string;
  mode: WebMode;
  status: 'running' | 'done';
  summary?: string;
}

export interface MemoryCard {
  id: string;
  category: CardCategory;
  title: string;
  content: string;
  keywords: string[];
  pinned: boolean;
  created_at: number;
}

export interface ActivatedCard {
  id: string;
  title: string;
  category: CardCategory;
  match_pct: number;
  pinned: boolean;
}

export interface ChatMsg {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning: string;
  archived: boolean;
  tok_s: number;
  gen_tokens: number;
  think_ms: number;
  rag_cards: ActivatedCard[];
  images?: string[];
  timestamp: number;
}

export interface ChatSession {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  messages: ChatMsg[];
  system_prompt: string;
  recap_summary: string;
  cards: MemoryCard[];
  recap_threshold_pct: number;
  auto_recap: boolean;
  recap_count: number;
  temperature?: number;
  top_k?: number;
  min_p?: number;
  reasoning_effort?: ReasoningEffort;
  web_mode?: WebMode;
  world_id?: string | null;
}

export interface ChatSummaryItem {
  id: string;
  title: string;
  updated_at: number;
  message_count: number;
  active_message_count: number;
  card_count: number;
  recap_count: number;
}

export interface ChatSessionResponse {
  session: ChatSession;
  active_tokens: number;
  max_ctx: number;
}

export interface TelemetryData {
  model: string;
  max_ctx: number;
  vram_free_mb: number;
  vram_total_mb: number;
  vram_cache_slots: number;
  vram_hit_pct: number;
  cache_promotions: number;
  kv_cached_tokens: number;
  engram_hit_pct?: number;
  mtp_enabled?: boolean;
  mtp_accept_pct?: number;
  ssd_inference_writes: number;
  default_thinking: boolean;
  default_effort?: ReasoningEffort;
  default_temperature?: number;
  default_top_k?: number;
  default_min_p?: number;
  tor_available?: boolean;
}

export interface RecapResponse {
  session: ChatSession;
  archived_count: number;
  added_cards: MemoryCard[];
  elapsed_sec: number;
  active_tokens: number;
  max_ctx: number;
}

export interface StreamCallbacks {
  onRecapStart?: (data: { active_tokens: number; threshold_tokens: number }) => void;
  onRecapDone?: (data: {
    archived_count: number;
    added_cards: MemoryCard[];
    recap_summary: string;
    cards: MemoryCard[];
    active_tokens: number;
    elapsed_sec: number;
  }) => void;
  onRag?: (data: { activated_cards: ActivatedCard[]; title: string }) => void;
  onPrefillDone?: (data: {
    prompt_tokens: number;
    newly_prefilled: number;
    prefill_ms: number;
    max_ctx: number;
  }) => void;
  onDelta?: (data: {
    reasoning?: string | null;
    content?: string | null;
    tok_s: number;
    gen_tokens: number;
    active_tokens: number;
    vram_hit_pct: number;
  }) => void;
  onThoughtDone?: (data: { think_ms: number }) => void;
  onToolCall?: (data: {
    id: string;
    name: string;
    target: string;
    mode: WebMode;
    round: number;
  }) => void;
  onToolDone?: (data: {
    id: string;
    name: string;
    target: string;
    mode: WebMode;
    summary: string;
    elapsed_ms: number;
  }) => void;
  onDone?: (data: {
    message: ChatMsg;
    active_tokens: number;
    max_ctx: number;
    tok_s: number;
    vram_hit_pct: number;
  }) => void;
  onError?: (err: Error) => void;
}

export interface WikiPageSummary {
  slug: string;
  folder?: string;
  title: string;
  summary: string;
  updated_at: number;
  bytes: number;
}

export interface WikiPage {
  slug: string;
  folder?: string;
  title: string;
  content: string;
  updated_at: number;
}

export interface WikiListResponse {
  pages: WikiPageSummary[];
  index: string;
  log: string;
}

export interface WikiIngestResponse {
  updated_pages: string[];
  pages: WikiPageSummary[];
  index: string;
  log: string;
  elapsed_sec: number;
}

export interface TimelineEvent {
  id: string;
  event: string;
  witnesses: string[];
  timestamp: number;
}

export interface LoreEntry {
  id: string;
  kind: 'CHARACTER' | 'LOCATION' | 'LORE' | 'ITEM' | 'FACTION' | string;
  name: string;
  triggers: string[];
  pinned: boolean;
  compiled_truth: string;
  voice_profile?: string;
  timeline: TimelineEvent[];
  links: string[];
  updated_at: number;
}

export interface SceneHud {
  location: string;
  time: string;
  present_characters: string[];
  absent_characters: string[];
  active_hooks: string[];
  notes: string;
}

export interface WorldState {
  id: string;
  name: string;
  created_at: number;
  updated_at: number;
  scene: SceneHud;
  entries: LoreEntry[];
  dream_count: number;
}

export interface WorldSummary {
  id: string;
  name: string;
  entry_count: number;
  dream_count: number;
  updated_at: number;
}

export interface DreamResponse {
  world: WorldState;
  entries_updated: number;
  events_added: number;
  elapsed_sec: number;
}

export interface ChatDreamResponse {
  session: ChatSession;
  cards_updated: number;
  elapsed_sec: number;
  active_tokens: number;
  max_ctx: number;
}

// ============================================================================
// FastQwen Code (Isolated Coding Agent Types)
// ============================================================================
export type CodeAgentMode = 'plan' | 'code' | 'sherlock';

export interface CodeProject {
  id: string;
  name: string;
  root_path: string;
  verify_cmd: string;
  full_access: boolean;
  created_at: number;
  updated_at: number;
}

export interface CodePlanStep {
  title: string;
  status: 'pending' | 'in_progress' | 'done' | 'failed' | string;
  detail?: string;
}

export interface FileDiffEntry {
  path: string;
  was_new: boolean;
  added: number;
  removed: number;
  diff: string;
}

export interface CheckpointMeta {
  id: string;
  created_at: number;
  label: string;
  files: FileDiffEntry[];
  rolled_back: boolean;
}

export interface CodeToolTrace {
  id: string;
  name: string;
  args_preview: string;
  output_preview: string;
  ok: boolean;
  duration_ms: number;
}

export interface CodeChatMsg {
  role: 'user' | 'assistant' | string;
  content: string;
  thinking: string;
  mode: string;
  images: string[];
  tool_traces: CodeToolTrace[];
  checkpoint_id?: string | null;
  diffs: FileDiffEntry[];
  tok_s: number;
  ts: number;
}

export interface CodeChatSummary {
  id: string;
  title: string;
  updated_at: number;
  msg_count: number;
  plan_count: number;
}

export interface CodeChatSession {
  id: string;
  project_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  mode: string;
  web_mode: string;
  plan: CodePlanStep[];
  plan_approved: boolean;
  checkpoints: CheckpointMeta[];
  messages: CodeChatMsg[];
}

export interface CodeWikiPageMeta {
  scope: 'global' | 'skill' | 'project' | string;
  slug: string;
  title: string;
  size_bytes: number;
  updated_at: number;
}

export interface CodeWikiListResponse {
  global: CodeWikiPageMeta[];
  skills: CodeWikiPageMeta[];
  project: CodeWikiPageMeta[];
}

export interface CodeStreamCallbacks {
  onPlanUpdate?: (data: { plan: CodePlanStep[] }) => void;
  onToolCall?: (data: { id: string; name: string; args_preview: string; round: number }) => void;
  onToolDone?: (data: {
    id: string;
    name: string;
    summary: string;
    output_preview: string;
    ok: boolean;
    duration_ms: number;
  }) => void;
  onFileDiff?: (data: FileDiffEntry) => void;
  onCheckpoint?: (data: CheckpointMeta) => void;
  onDelta?: (data: {
    reasoning?: string | null;
    content?: string | null;
    tok_s?: number;
    round?: number;
  }) => void;
  onThoughtDone?: (data: { think_ms: number }) => void;
  onDone?: (data: { session: CodeChatSession; tok_s: number; checkpoint?: CheckpointMeta | null }) => void;
  onError?: (err: Error) => void;
}

// ============================================================================
// FastQwen PC (Universal Computer Use Types)
// ============================================================================
export interface PcStepItem {
  step: number;
  screen_url: string;
  active_window: string;
  mode?: string;
  intent?: string;
  thought: string;
  actions: string[];
  elapsed_ms: number;
  ok: boolean;
}

export interface PcStreamCallbacks {
  onStepScreen?: (data: {
    step: number;
    screen_url: string;
    active_window: string;
    mode?: string;
    page_url?: string;
    elem_count: number;
  }) => void;
  onStepDone?: (data: PcStepItem) => void;
  onPause?: (data: { step: number; reason: string; screen_url: string }) => void;
  onDone?: (data: { summary: string; steps: number; failsafe?: boolean }) => void;
  onError?: (err: Error) => void;
}
