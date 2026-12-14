import React, { useState } from 'react';
import type { CodePlanStep } from '../types';

export interface CodePlanBarProps {
  steps: CodePlanStep[];
  approved: boolean;
  isRunning: boolean;
  onApproveAndRun: () => void;
}

const StatusBadge: React.FC<{ status: CodePlanStep['status'] }> = ({ status }) => {
  switch (status) {
    case 'pending':
      return <span className="mt-[5px] h-2.5 w-2.5 shrink-0 rounded-full border border-[#8B877F]" />;
    case 'in_progress':
      return <span className="mt-[5px] h-2.5 w-2.5 shrink-0 animate-pulse rounded-full bg-[#E04F26]" />;
    case 'done':
      return (
        <svg className="mt-[3px] h-3.5 w-3.5 shrink-0 text-[#7FB069]" viewBox="0 0 14 14" fill="none" aria-hidden="true">
          <path d="M2.5 7.5L5.5 10.5L11.5 3.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'failed':
      return (
        <svg className="mt-[3px] h-3.5 w-3.5 shrink-0 text-[#D9534F]" viewBox="0 0 14 14" fill="none" aria-hidden="true">
          <path d="M3.5 3.5L10.5 10.5M10.5 3.5L3.5 10.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        </svg>
      );
    default:
      return null;
  }
};

export const CodePlanBar: React.FC<CodePlanBarProps> = ({ steps, approved, isRunning, onApproveAndRun }) => {
  const [expanded, setExpanded] = useState(true);

  if (steps.length === 0) return null;

  const done = steps.filter((s) => s.status === 'done').length;
  const total = steps.length;

  return (
    <div className="border-b border-white/[0.08] bg-[#161614]">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 px-3 py-2 sm:px-4">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex min-w-0 flex-1 items-center gap-2 text-left"
        >
          <svg
            className={`h-3.5 w-3.5 shrink-0 text-[#8B877F] transition-transform duration-150 ${expanded ? 'rotate-180' : ''}`}
            viewBox="0 0 14 14"
            fill="none"
            aria-hidden="true"
          >
            <path d="M3 5.5L7 9.5L11 5.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span className="truncate text-xs font-medium text-[#CFCBC3]">
            План: <span className="text-[#EAE7E1]">{done}/{total}</span>
          </span>
        </button>
        {!approved && !isRunning && (
          <button
            type="button"
            onClick={onApproveAndRun}
            className="shrink-0 rounded bg-[#E04F26] px-3 py-1 text-xs font-medium text-[#111110] transition-colors hover:bg-[#F0603A] active:bg-[#C7431E]"
          >
            Одобрить и выполнить
          </button>
        )}
      </div>
      {expanded && (
        <ul className="border-t border-white/[0.08] px-3 py-1.5 sm:px-4">
          {steps.map((step, i) => (
            <li key={i} className="flex items-start gap-2.5 py-1.5">
              <StatusBadge status={step.status} />
              <div className="min-w-0">
                <div className={`text-xs leading-snug ${step.status === 'done' ? 'text-[#8B877F] line-through' : 'text-[#EAE7E1]'}`}>
                  {step.title}
                </div>
                {step.detail && <div className="mt-0.5 text-[11px] leading-snug text-[#8B877F]">{step.detail}</div>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};
