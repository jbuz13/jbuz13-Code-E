import type { ProgrammingLanguage } from './types';

export const SUPPORTED_LANGUAGES: ProgrammingLanguage[] = [
  { value: 'auto', label: 'Multi-language' },
  { value: 'javascript', label: 'JavaScript', extensions: ['js', 'jsx', 'mjs', 'cjs'] },
  { value: 'typescript', label: 'TypeScript', extensions: ['ts', 'tsx'] },
  { value: 'python', label: 'Python', extensions: ['py'] },
  { value: 'java', label: 'Java', extensions: ['java'] },
  { value: 'csharp', label: 'C#', extensions: ['cs'] },
  { value: 'go', label: 'Go', extensions: ['go'] },
  { value: 'rust', label: 'Rust', extensions: ['rs'] },
  { value: 'sql', label: 'SQL', extensions: ['sql'] },
  { value: 'html', label: 'HTML', extensions: ['html', 'htm'] },
  { value: 'css', label: 'CSS', extensions: ['css'] },
  { value: 'bash', label: 'Bash/Shell', extensions: ['sh', 'bash'] },
  { value: 'json', label: 'JSON', extensions: ['json'] },
];
