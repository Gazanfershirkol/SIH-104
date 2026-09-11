import { AlertTriangle, FileText, Siren, X } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';
import { extractRiskLevel, extractRiskScore, getRiskColor } from '../utils/riskUtils';

interface EscalateModalProps {
  latest: AnalysisFrame | null;
  onClose: () => void;
}

export function EscalateModal({ latest, onClose }: EscalateModalProps) {
  if (!latest) return null;

  const level = extractRiskLevel(latest);
  const score = extractRiskScore(latest);
  const color = getRiskColor(level);
  const ts = new Date().toISOString();

  const incidentLines: { label: string; value: string }[] = [
    { label: 'Timestamp', value: ts },
    { label: 'Risk Score', value: `${Math.round(score)} / 100` },
    { label: 'Risk Level', value: level },
    { label: 'Analysis Seq', value: `#${latest.sequence}` },
    { label: 'Audio Duration', value: `${latest.audio_duration.toFixed(2)}s` },
    { label: 'Speaker Match', value: latest.speaker.match ? 'YES' : 'NO' },
    { label: 'Speaker Sim', value: `${(latest.speaker.similarity * 100).toFixed(1)}%` },
    { label: 'Spoof Risk', value: `${latest.aasist.spoof_risk.toFixed(1)}%` },
    { label: 'Action', value: latest.risk.recommended_action },
  ];

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="em-title"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div className="modal-panel em-panel">
        {/* Header */}
        <div className="modal-header">
          <div className="modal-title-group">
            <Siren size={18} className="modal-icon modal-icon-escalate" aria-hidden="true" style={{ color }} />
            <div>
              <div className="modal-eyebrow">Demo Incident Record</div>
              <h2 id="em-title" className="modal-title">Incident Escalation Initiated</h2>
            </div>
          </div>
          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            aria-label="Close incident escalation dialog"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="modal-body">
          <div className="em-demo-notice" aria-label="Demo disclaimer">
            <FileText size={14} aria-hidden="true" />
            <span>
              This is a <strong>demo incident record</strong>. No real SOC ticket or external incident system
              has been updated.
            </span>
          </div>

          {/* Incident table */}
          <div className="em-incident-table" aria-label="Incident details">
            {incidentLines.map((row) => (
              <div key={row.label} className="em-row">
                <span className="em-row-label">{row.label}</span>
                <span className="em-row-value">{row.value}</span>
              </div>
            ))}
          </div>

          {/* Threat Reasons */}
          <div className="em-reasons">
            <div className="em-reasons-label">
              <AlertTriangle size={13} aria-hidden="true" />
              Threat Indicators
            </div>
            <ul className="em-reasons-list" aria-label="Threat indicators in incident">
              {latest.risk.reasons.length > 0
                ? latest.risk.reasons.map((r, i) => (
                    <li key={i} className="em-reason-item" style={{ borderLeftColor: color }}>
                      {r}
                    </li>
                  ))
                : <li className="em-reason-item">No specific indicators reported.</li>}
            </ul>
          </div>
        </div>

        {/* Footer */}
        <div className="modal-footer">
          <button
            type="button"
            className="modal-btn modal-btn-escalate"
            onClick={onClose}
            aria-label="Acknowledge escalation and close"
          >
            Acknowledged
          </button>
        </div>
      </div>
    </div>
  );
}

