import { CheckCircle, Mic2, Shield, ShieldAlert, ShieldCheck, X } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';
import { extractRiskLevel, extractRiskScore, formatPercent, getRiskBg, getRiskBorder, getRiskColor } from '../utils/riskUtils';

interface IncidentSummaryProps {
  latest: AnalysisFrame | null;
}

export function IncidentSummary({ latest }: IncidentSummaryProps) {
  if (!latest) return null;

  const level = extractRiskLevel(latest);
  const score = extractRiskScore(latest);
  const color = getRiskColor(level);
  const bg = getRiskBg(level);
  const border = getRiskBorder(level);
  const isThreat = level === 'HIGH' || level === 'CRITICAL';

  const rows: { icon: React.ReactNode; label: string; value: React.ReactNode }[] = [
    {
      icon: <ShieldAlert size={13} />,
      label: 'Risk',
      value: (
        <span style={{ color, fontWeight: 700 }}>
          {Math.round(score)}<span style={{ color: '#64748b', fontWeight: 400 }}>/100</span>
        </span>
      ),
    },
    {
      icon: <Shield size={13} />,
      label: 'Severity',
      value: (
        <span className={`risk-tag tag-${level.toLowerCase()}`} style={{ fontSize: 10 }}>
          {level}
        </span>
      ),
    },
    {
      icon: <CheckCircle size={13} />,
      label: 'Analysis',
      value: <span style={{ fontFamily: 'var(--font-mono)', color: '#a5f3fc' }}>#{latest.sequence}</span>,
    },
    {
      icon: <CheckCircle size={13} />,
      label: 'Audio',
      value: `${latest.audio_duration.toFixed(2)}s`,
    },
    {
      icon: <Mic2 size={13} />,
      label: 'Speaker',
      value: (
        <span style={{ color: latest.speaker.match ? '#10b981' : '#f97316', fontWeight: 600 }}>
          {latest.speaker.match ? 'MATCH' : 'MISMATCH'}
          {' '}
          <span style={{ color: '#64748b', fontWeight: 400 }}>
            ({(latest.speaker.similarity * 100).toFixed(1)}%)
          </span>
        </span>
      ),
    },
    {
      icon: <ShieldCheck size={13} />,
      label: 'Anti-Spoof',
      value: (
        <span style={{ color: latest.aasist.spoof_risk >= 80 ? '#ef4444' : '#f59e0b', fontWeight: 600 }}>
          {formatPercent(latest.aasist.spoof_risk)}
        </span>
      ),
    },
  ];

  return (
    <div
      className="incident-summary-card"
      style={{ borderColor: border, background: bg }}
      aria-label="Incident Summary"
    >
      <div className="is-header">
        <div className="card-title-group">
          {isThreat ? (
            <ShieldAlert size={16} style={{ color }} aria-hidden="true" />
          ) : (
            <Shield size={16} style={{ color }} aria-hidden="true" />
          )}
          <span className="is-title">Incident Summary</span>
          <span className="is-subtitle">Potential AI Voice Impersonation</span>
        </div>
      </div>

      <div className="is-rows">
        {rows.map((row, i) => (
          <div key={i} className="is-row">
            <span className="is-row-icon" style={{ color: '#64748b' }} aria-hidden="true">
              {row.icon}
            </span>
            <span className="is-row-label">{row.label}</span>
            <span className="is-row-value">{row.value}</span>
          </div>
        ))}
      </div>

      {/* Recommended Action */}
      <div className="is-recommended">
        <div className="is-rec-label">Recommended Action</div>
        <div className="is-rec-text" style={{ color }} aria-label={`Recommended action: ${latest.risk.recommended_action}`}>
          {latest.risk.recommended_action}
        </div>
      </div>

      {/* Threat Reasons */}
      {latest.risk.reasons.length > 0 && (
        <div className="is-threats">
          <div className="is-rec-label">Threat Indicators</div>
          <ul className="is-threat-list" aria-label="Threat indicators">
            {latest.risk.reasons.map((r, i) => (
              <li key={i} className="is-threat-item" style={{ borderLeftColor: color }}>
                <X size={11} style={{ color, flexShrink: 0, marginTop: 1 }} aria-hidden="true" />
                {r}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

