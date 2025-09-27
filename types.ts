export interface ProgrammingLanguage {
  value: string;
  label: string;
  extensions?: string[];
}

export interface ChatMessage {
  role: 'user' | 'model';
  parts: { text: string }[];
}
