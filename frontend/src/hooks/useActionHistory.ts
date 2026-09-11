import { useCallback, useState } from 'react';

export type ActionType =
  | 'CRITICAL_ALERT'
  | 'HIGH_ALERT'
  | 'VERIFY_CALLER'
  | 'ESCALATE_INCIDENT'
  | 'ALERT_COLLAPSED'
  | 'ALERT_DISMISSED';

export interface ActionEntry {
  id: string;
  timestamp: Date;
  type: ActionType;
  label: string;
  detail?: string;
}

const MAX_HISTORY = 20;

export function useActionHistory() {
  const [history, setHistory] = useState<ActionEntry[]>([]);

  const addEntry = useCallback((type: ActionType, label: string, detail?: string) => {
    const entry: ActionEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date(),
      type,
      label,
      detail,
    };
    setHistory((prev) => {
      const next = [entry, ...prev];
      return next.length > MAX_HISTORY ? next.slice(0, MAX_HISTORY) : next;
    });
    return entry;
  }, []);

  const clearHistory = useCallback(() => setHistory([]), []);

  return { history, addEntry, clearHistory };
}
