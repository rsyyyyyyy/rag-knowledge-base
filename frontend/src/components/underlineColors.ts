const key = 'nexusmind.reader.underlineColor';
const defaultColor = '#2563eb';
export const underlineColors = [
  ['蓝色', defaultColor], ['绿色', '#16a34a'], ['橙色', '#ea850c'],
  ['红色', '#dc3648'], ['紫色', '#9333ea'],
] as const;

export function readUnderlineColor() {
  try {
    const saved = localStorage.getItem(key);
    return underlineColors.find(([, value]) => value === saved)?.[1] ?? defaultColor;
  } catch {
    return defaultColor;
  }
}

export function rememberUnderlineColor(color: string) {
  try {
    localStorage.setItem(key, color);
  } catch {
    // Browsers may disable site storage. The active reader still keeps its state.
  }
}
