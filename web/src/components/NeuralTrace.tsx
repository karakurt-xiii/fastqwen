import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronIcon, CloseIcon } from './Icons';

interface NeuralTraceProps {
  reasoning: string;
  isThinkingNow: boolean;
  thinkMs: number;
  onRemoveThought?: () => void;
}

export const NeuralTrace: React.FC<NeuralTraceProps> = React.memo(
  ({ reasoning, isThinkingNow, thinkMs, onRemoveThought }) => {
    const [expanded, setExpanded] = useState(false);
    const [liveElapsedMs, setLiveElapsedMs] = useState(0);
    const startRef = useRef<number>(Date.now());
    const previewRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
      if (isThinkingNow) {
        startRef.current = Date.now();
        const id = window.setInterval(() => {
          setLiveElapsedMs(Date.now() - startRef.current);
        }, 100);
        return () => window.clearInterval(id);
      } else {
        setExpanded(false);
      }
    }, [isThinkingNow]);

    useEffect(() => {
      if (isThinkingNow && previewRef.current) {
        previewRef.current.scrollTop = previewRef.current.scrollHeight;
      }
    }, [reasoning, isThinkingNow]);

    const displaySec = ((isThinkingNow ? liveElapsedMs : thinkMs) / 1000).toFixed(1);

    if (!reasoning && !isThinkingNow) return null;

    return (
      <div className="mb-3.5">
        {/* Clean single-line toggle + optional strip thought button */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="group inline-flex items-center gap-2 py-1 text-left cursor-pointer select-none"
          >
            <span
              className={`w-[6px] h-[6px] shrink-0 transition-colors ${
                isThinkingNow
                  ? 'bg-[#E04F26] animate-pulse'
                  : 'bg-white/25 group-hover:bg-white/55'
              }`}
            />
            <span className="text-[12.5px] font-medium text-[#8C887F] group-hover:text-[#CFCBC3] transition-colors">
              {isThinkingNow ? 'Размышляет' : 'Размышления'}
            </span>
            <span className="font-mono text-[11px] text-[#63605A] tabular-nums">
              {displaySec} с
            </span>
            <ChevronIcon
              size={12}
              rotated={expanded}
              className="text-[#63605A] group-hover:text-[#A8A49C]"
            />
          </button>

          {!isThinkingNow && onRemoveThought && (
            <button
              type="button"
              onClick={onRemoveThought}
              title="Удалить блок размышлений"
              className="opacity-0 group-hover:opacity-100 focus:opacity-100 inline-flex items-center gap-1 px-1.5 py-0.5 text-[11px] text-[#6B6861] hover:text-[#E04F26] hover:bg-white/[0.04] transition-all cursor-pointer select-none"
            >
              <CloseIcon size={10} />
              <span>убрать</span>
            </button>
          )}
        </div>

        {/* While actively thinking (and not manually expanded): quiet 3-line drifting preview */}
        {isThinkingNow && !expanded && reasoning && (
          <div
            ref={previewRef}
            className="mt-1 pl-3.5 border-l border-white/15 max-h-[72px] overflow-hidden font-serif italic text-[13px] leading-[1.6] text-[#848078] fg-thought-fade whitespace-pre-wrap break-words"
          >
            {reasoning}
          </div>
        )}

        {/* Full expanded marginalia notes */}
        <AnimatePresence initial={false}>
          {expanded && (
            <motion.div
              key="thought-full"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
              className="overflow-hidden"
            >
              <div
                data-lenis-prevent
                className="mt-1.5 mb-1 pl-3.5 pr-2 py-1 border-l border-white/15 max-h-[280px] overflow-y-auto font-serif text-[13.5px] leading-[1.68] text-[#9A968D] whitespace-pre-wrap break-words"
              >
                {reasoning}
                {isThinkingNow && <span className="fg-cursor-sq" />}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    );
  },
);

NeuralTrace.displayName = 'NeuralTrace';
