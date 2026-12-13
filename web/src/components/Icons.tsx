import React from 'react';

interface IconProps {
  className?: string;
  size?: number;
}

/** Minimal geometric square mark */
export const FgMarkIcon: React.FC<IconProps> = ({ className = '', size = 18 }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <rect x="2" y="2" width="16" height="16" stroke="currentColor" strokeWidth="1.4" />
    <rect x="5.5" y="5.5" width="4.5" height="9" fill="currentColor" />
    <rect x="11.5" y="5.5" width="3" height="3" fill="#E04F26" />
  </svg>
);

/** Clean sidebar drawer toggle */
export const ChatsIcon: React.FC<IconProps> = ({ className = '', size = 16 }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <rect x="2.5" y="3.5" width="15" height="13" stroke="currentColor" strokeWidth="1.35" />
    <path d="M7.5 3.5V16.5" stroke="currentColor" strokeWidth="1.35" />
  </svg>
);

/** Stacked memory cards icon */
export const MemoryIcon: React.FC<IconProps> = ({ className = '', size = 15 }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <rect x="2.5" y="4" width="12" height="9" stroke="currentColor" strokeWidth="1.35" />
    <path d="M5.5 16H17.5V7" stroke="currentColor" strokeWidth="1.35" />
  </svg>
);

/** Minimal thought / reflection icon */
export const ThoughtIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 18 18" fill="none" className={className}>
    <rect x="2.5" y="2.5" width="13" height="13" stroke="currentColor" strokeWidth="1.3" />
    <path d="M5.5 7H12.5M5.5 10.5H10" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);

/** Compress / recap icon */
export const RecapIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 18 18" fill="none" className={className}>
    <path d="M3 5.5H15M5.5 9H12.5M7.5 12.5H10.5" stroke="currentColor" strokeWidth="1.4" />
  </svg>
);

/** Pin icon */
export const PinIcon: React.FC<IconProps & { filled?: boolean }> = ({
  className = '',
  size = 13,
  filled = false,
}) => (
  <svg width={size} height={size} viewBox="0 0 18 18" fill="none" className={className}>
    <path
      d="M6 3H12V5L11 6.5V10L13 11.5V12.5H9.65V16H8.35V12.5H5V11.5L7 10V6.5L6 5V3Z"
      fill={filled ? 'currentColor' : 'none'}
      stroke="currentColor"
      strokeWidth="1.3"
    />
  </svg>
);

/** Arrow up send icon */
export const SendArrowIcon: React.FC<IconProps> = ({ className = '', size = 16 }) => (
  <svg width={size} height={size} viewBox="0 0 18 18" fill="none" className={className}>
    <path d="M9 14.5V4M4.5 8.5L9 4L13.5 8.5" stroke="currentColor" strokeWidth="1.6" />
  </svg>
);

/** Stop square */
export const StopIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <rect x="3.5" y="3.5" width="9" height="9" fill="currentColor" />
  </svg>
);

/** Plus */
export const PlusIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M8 3V13M3 8H13" stroke="currentColor" strokeWidth="1.5" />
  </svg>
);

/** Trash */
export const TrashIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M3 4.5H13M6 4.5V3H10V4.5M4.5 4.5L5 13H11L11.5 4.5" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);

/** Copy */
export const CopyIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <rect x="5.5" y="5.5" width="7.5" height="7.5" stroke="currentColor" strokeWidth="1.3" />
    <path d="M3.5 10.5H3V3H10.5V3.5" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);

/** Check */
export const CheckIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M3 8.5L6.5 12L13 4.5" stroke="currentColor" strokeWidth="1.6" />
  </svg>
);

/** Chevron */
export const ChevronIcon: React.FC<IconProps & { rotated?: boolean }> = ({
  className = '',
  size = 13,
  rotated = false,
}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    className={`transition-transform duration-150 ${rotated ? 'rotate-90' : ''} ${className}`}
  >
    <path d="M6 4L10 8L6 12" stroke="currentColor" strokeWidth="1.4" />
  </svg>
);

/** Down arrow */
export const DownArrowIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M8 3V12.5M4.5 9L8 12.5L11.5 9" stroke="currentColor" strokeWidth="1.5" />
  </svg>
);

/** Edit pen */
export const EditIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M3 13H5.5L12.5 6L10 3.5L3 10.5V13Z" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);

/** Close X */
export const CloseIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M4 4L12 12M12 4L4 12" stroke="currentColor" strokeWidth="1.4" />
  </svg>
);

/** Regenerate circular arrow */
export const RegenerateIcon: React.FC<IconProps> = ({ className = '', size = 13 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M12.5 8A4.5 4.5 0 1 1 11.1 4.8L13 6.5M13 3.2V6.5H9.7"
      stroke="currentColor"
      strokeWidth="1.35"
      strokeLinecap="square"
    />
  </svg>
);

/** Image / photo attachment */
export const ImageIcon: React.FC<IconProps> = ({ className = '', size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <rect x="2.2" y="3" width="11.6" height="10" stroke="currentColor" strokeWidth="1.3" />
    <circle cx="5.7" cy="6.2" r="1.1" fill="currentColor" />
    <path d="M2.6 11.4L6.2 8.2L8.8 10.6L11 8.8L13.5 11.4" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);
