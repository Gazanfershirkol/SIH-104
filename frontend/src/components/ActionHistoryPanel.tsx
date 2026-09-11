import { AlertTriangle, CheckCircle, ChevronDown, ChevronUp, Clock, Siren } from 'lucide-react';
import { useState } from 'react';
import type { ActionEntry } from '../hooks/useActionHistory';

const ACTION_ICON: Record<string, React.ReactNode> = {
  CRITICAL_ALERT:     <Siren size={13} />,
  HIGH_ALERT:         <AlertTriangle size={13} />,
  VERIFY_CALLER:      <CheckCircle size={13} />,
  ESCALATE_INCIDENT:  <Siren size={13} />,
  ALERT_COLLAPSED:    <ChevronUp size={13} />,
  ALERT_DISMISSED:    <ChevronDown size={13} />,
};

const ACTION_COLOR: Record<string, string> = {
  CRITICAL_ALERT:     '#ef4444',
  HIGH_ALERT:         '#f97316',
  VERIFY_CALLER:      '#38bdf8',
  ESCALATE_INCIDENT:  '#f59e0b',
  ALERT_COLLAPSED:    '#64748b',
  ALERT_DISMISSED:    '#64748b',
};

interface ActionHistoryPanelProps {
  history: ActionEntry[];
}

function formatTime(d: Date): string {
  return d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function ActionHistoryPanel({ history }: ActionHistoryPanelProps) {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <div className="ah-panel" aria-label="Action History">
      <div className="ah-header">
        <div className="ah-title-group">
          <Clock size={14} className="ah-icon" aria-hidden="true" />
          <span className="ah-title">Action History</span>
          <span className="ah-count" aria-label={`${history.length} logged actions`}>
            {history.length}
          </span>
        </div>
        <button
          type="button"
          className="ah-collapse-btn"
          onClick={() => setCollapsed((c) => !c)}
          aria-expanded={!collapsed}
          aria-label={collapsed ? 'Expand action history' : 'Collapse action history'}
        >
          {collapsed ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
        </button>
      </div>

      {!collapsed && (
        <div className="ah-list" aria-label="Logged actions">
          {history.length === 0 ? (
            <div className="ah-empty">No actions logged this session.</div>
          ) : (
            history.map((entry) => {
              const color = ACTION_COLOR[entry.type] ?? '#64748b';
              return (
                <div key={entry.id} className="ah-entry" style={{ borderLeftColor: color }}>
                  <span className="ah-time" aria-label={`Time: ${formatTime(entry.timestamp)}`}>
                    {formatTime(entry.timestamp)}
                  </span>
                  <span className="ah-entry-icon" style={{ color }} aria-hidden="true">
                    {ACTION_ICON[entry.type]}
                  </span>
                  <div className="ah-entry-content">
                    <span className="ah-entry-label" style={{ color }}>
                      {entry.label}
                    </span>
                    {entry.detail && (
                      <span className="ah-entry-detail">{entry.detail}</span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
