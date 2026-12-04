import React, { useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { CheckIcon, CopyIcon } from './Icons';

interface ChromaticMarkdownProps {
  content: string;
  isStreaming?: boolean;
}

const REMARK_PLUGINS = [remarkGfm, remarkMath];
const REHYPE_PLUGINS = [rehypeKatex];

function extractPlainText(node: React.ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractPlainText).join('');
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractPlainText(node.props.children);
  }
  return '';
}

function cleanTopicLabel(raw: string): string {
  return raw.replace(/[.。:：—–-]\s*$/, '').trim();
}

function trimLeadingPunctuation(node: React.ReactNode): React.ReactNode {
  if (typeof node === 'string') {
    return node.replace(/^\s*[.。:：—–-]\s*/, '');
  }
  return node;
}

/** Wrap text words in stable keyed spans so ONLY newly arrived words animate smoothly */
function animateStreamWords(children: React.ReactNode): React.ReactNode {
  return React.Children.map(children, (child, cIdx) => {
    if (typeof child === 'string') {
      const parts = child.split(/(\s+)/);
      return parts.map((part, pIdx) => {
        if (!part) return null;
        if (/^\s+$/.test(part)) return part;
        return (
          <span key={`w-${cIdx}-${pIdx}`} className="fg-word-in">
            {part}
          </span>
        );
      });
    }
    return child;
  });
}

function transformListItemChildren(children: React.ReactNode, streaming: boolean): React.ReactNode {
  const arr = React.Children.toArray(children);
  if (arr.length === 0) return children;

  const tryTransformInlineSequence = (nodes: React.ReactNode[]): React.ReactNode[] | null => {
    let firstIdx = 0;
    while (
      firstIdx < nodes.length &&
      typeof nodes[firstIdx] === 'string' &&
      (nodes[firstIdx] as string).trim() === ''
    ) {
      firstIdx++;
    }
    if (firstIdx >= nodes.length) return null;

    const first = nodes[firstIdx];
    if (React.isValidElement<{ children?: React.ReactNode }>(first) && first.type === 'strong') {
      const rawText = extractPlainText(first.props.children).trim();
      if (rawText.length >= 2 && rawText.length <= 96) {
        const cleanLabel = cleanTopicLabel(rawText);
        const rest = nodes.slice(firstIdx + 1);
        if (rest.length > 0) {
          rest[0] = trimLeadingPunctuation(rest[0]);
        }
        return [
          <span key="fg-topic" className="fg-topic-chip">
            {cleanLabel}
          </span>,
          ...(streaming ? [animateStreamWords(rest)] : rest),
        ];
      }
    }
    return null;
  };

  const direct = tryTransformInlineSequence(arr);
  if (direct) return direct;

  const firstElIdx = arr.findIndex((n) => !(typeof n === 'string' && n.trim() === ''));
  if (firstElIdx !== -1) {
    const firstEl = arr[firstElIdx];
    if (React.isValidElement<{ children?: React.ReactNode }>(firstEl) && firstEl.type === 'p') {
      const pChildren = React.Children.toArray(firstEl.props.children);
      const transformedP = tryTransformInlineSequence(pChildren);
      if (transformedP) {
        return [
          ...arr.slice(0, firstElIdx),
          <p key="fg-p-0" className="mb-1.5">
            {transformedP}
          </p>,
          ...arr.slice(firstElIdx + 1),
        ];
      }
    }
  }

  return streaming ? animateStreamWords(children) : children;
}

const CodeBlock: React.FC<{ language: string; code: string }> = ({ language, code }) => {
  const [copied, setCopied] = useState(false);
  const cleanCode = code.replace(/\n$/, '');
  const lines = cleanCode.split('\n').length;

  const handleCopy = () => {
    navigator.clipboard.writeText(cleanCode).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="my-4 border border-white/[0.09] bg-[#151513] overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2 border-b border-white/[0.06] bg-[#181816] select-none">
        <div className="flex items-center gap-2 font-mono text-[11px] text-[#8E8A82]">
          <span className="text-[#CFCBC3]">{language || 'code'}</span>
          <span className="text-[#5C5953]">·</span>
          <span>{lines} стр.</span>
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 px-2 py-0.5 text-[11.5px] text-[#9E9A92] hover:text-[#EAE7E1] hover:bg-white/[0.06] transition-colors cursor-pointer"
        >
          {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
          <span>{copied ? 'Скопировано' : 'Копировать'}</span>
        </button>
      </div>
      <pre
        data-lenis-prevent
        className="m-0 p-4 overflow-x-auto font-mono text-[12.5px] leading-[1.65] text-[#DDD9D0]"
      >
        <code>{cleanCode}</code>
      </pre>
    </div>
  );
};

// Module-level stable component maps! Prevents React from unmounting/remounting
// paragraphs & list items on every streaming token (eliminates all jitter!).
function buildMarkdownComponents(streaming: boolean): Components {
  const wrap = (children: React.ReactNode) =>
    streaming ? animateStreamWords(children) : children;

  return {
    p: ({ children }) => <p>{wrap(children)}</p>,
    h1: ({ children }) => (
      <h1 className="font-serif text-[22px] font-semibold tracking-tight text-[#F6F3EC] mt-6 mb-3 pb-2 border-b border-white/10">
        {wrap(children)}
      </h1>
    ),
    h2: ({ children }) => (
      <h2 className="font-serif text-[18px] font-semibold tracking-tight text-[#F2EFE8] mt-5 mb-2.5">
        {wrap(children)}
      </h2>
    ),
    h3: ({ children }) => (
      <h3 className="text-[14.5px] font-semibold text-[#EAE7E1] mt-4 mb-2">{wrap(children)}</h3>
    ),
    ul: ({ children }) => <ul className="my-3 pl-0 space-y-3 list-none">{children}</ul>,
    ol: ({ children }) => (
      <ol className="my-3 pl-5 space-y-3 list-decimal marker:font-mono marker:text-[12px] marker:text-[#7F7B73]">
        {children}
      </ol>
    ),
    li: ({ children }) => (
      <li className="fg-li-item relative pl-4 leading-[1.74] text-[#E4E0D8]">
        <span
          aria-hidden="true"
          className="fg-li-bullet absolute left-0 top-[0.72em] w-[5px] h-[5px] bg-white/30"
        />
        {transformListItemChildren(children, streaming)}
      </li>
    ),
    blockquote: ({ children }) => (
      <blockquote className="my-3.5 pl-4 py-1 border-l-2 border-[#E04F26]/70 font-serif italic text-[#BDB8AE]">
        {children}
      </blockquote>
    ),
    table: ({ children }) => (
      <div className="my-4 overflow-x-auto border border-white/[0.09]">
        <table className="w-full border-collapse text-left text-[13px]">{children}</table>
      </div>
    ),
    thead: ({ children }) => <thead className="bg-[#191916] text-[#CFCBC3]">{children}</thead>,
    th: ({ children }) => (
      <th className="px-3.5 py-2.5 border-b border-r border-white/[0.08] last:border-r-0 font-medium">
        {children}
      </th>
    ),
    td: ({ children }) => (
      <td className="px-3.5 py-2 border-b border-r border-white/[0.05] last:border-r-0 text-[#DDD9D0]">
        {children}
      </td>
    ),
    tr: ({ children }) => <tr className="even:bg-[#141412] odd:bg-[#111110]">{children}</tr>,
    pre: ({ children }) => <>{children}</>,
    code: ({ className, children }) => {
      const match = /language-([\w+#.-]+)/.exec(className || '');
      const text = String(children ?? '');
      const isBlock = Boolean(match) || text.includes('\n');
      if (isBlock) {
        return <CodeBlock language={match?.[1] ?? 'code'} code={text} />;
      }
      return (
        <code className="px-1.5 py-0.5 mx-0.5 bg-[#1B1B18] border border-white/[0.08] font-mono text-[0.83em] text-[#E8C99B]">
          {children}
        </code>
      );
    },
  };
}

const STATIC_COMPONENTS = buildMarkdownComponents(false);
const STREAMING_COMPONENTS = buildMarkdownComponents(true);

export const ChromaticMarkdown: React.FC<ChromaticMarkdownProps> = React.memo(
  ({ content, isStreaming = false }) => {
    return (
      <div className="fg-prose">
        <ReactMarkdown
          remarkPlugins={REMARK_PLUGINS}
          rehypePlugins={REHYPE_PLUGINS}
          components={isStreaming ? STREAMING_COMPONENTS : STATIC_COMPONENTS}
        >
          {content}
        </ReactMarkdown>
      </div>
    );
  },
);

ChromaticMarkdown.displayName = 'ChromaticMarkdown';
