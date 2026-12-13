export interface MobileDraft {
  chatId: string | null;
  input: string;
  updatedAt: number;
}

const DRAFT_KEY = 'fq_mobile_draft_v1';

export function saveMobileDraft(chatId: string | null, input: string): void {
  const draft: MobileDraft = {
    chatId,
    input,
    updatedAt: Date.now(),
  };
  try {
    sessionStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
  } catch {
    // Ignore storage errors (e.g., private browsing limits)
  }
}

export function loadMobileDraft(): MobileDraft | null {
  try {
    const raw = sessionStorage.getItem(DRAFT_KEY);
    if (!raw) return null;

    const draft = JSON.parse(raw) as MobileDraft;
    const thirtyMinutes = 30 * 60 * 1000;

    if (Date.now() - draft.updatedAt > thirtyMinutes) {
      return null;
    }

    return draft;
  } catch {
    return null;
  }
}

export function clearMobileDraft(): void {
  try {
    sessionStorage.removeItem(DRAFT_KEY);
  } catch {
    // Ignore storage errors
  }
}

export async function compressImageFile(
  file: File,
  maxDim = 1024,
  quality = 0.85
): Promise<Blob> {
  if (!file.type.startsWith('image/')) {
    throw new Error('Файл не является изображением');
  }

  const url = URL.createObjectURL(file);
  const img = new Image();

  try {
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Ошибка загрузки изображения'));
      img.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }

  let w = img.width;
  let h = img.height;

  if (Math.max(w, h) > maxDim) {
    const ratio = maxDim / Math.max(w, h);
    w = Math.round(w * ratio);
    h = Math.round(h * ratio);
  }

  w = Math.max(32, Math.round(w / 32) * 32);
  h = Math.max(32, Math.round(h / 32) * 32);

  const canvas = document.createElement('canvas');

  try {
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Не удалось получить контекст canvas');
    }

    ctx.fillStyle = '#111110';
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', quality);
    });

    if (!blob || blob.size === 0) {
      throw new Error('Результат сжатия пуст');
    }

    if (blob.size > 6 * 1024 * 1024) {
      throw new Error('Размер изображения превышает 6 MB');
    }

    return blob;
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}