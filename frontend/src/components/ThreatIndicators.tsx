import { ShieldX, CheckCircle } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';

interface ThreatIndicatorsProps {
  latest: AnalysisFrame | null;
}

export function ThreatIndicators({ latest }: ThreatIndicatorsProps) {
  if (!latest) {
    return (
      <div className="vox-card threat-card">
        <div className="card-header-row">
          <div className="card-title-group">
            <ShieldX size={18} className="card-icon" />
            <h2>Threat Indicators</h2>
          </div>
        </div>
        <div className="ai-empty">No threat data available.</div>
      </div>
    );
  }

  const { reasons } = latest.risk;

  return (
    <div className="vox-card threat-card">
      <div className="card-header-row">
        <div className="card-title-group">
          <ShieldX size={18} className="card-icon" style={{ color: '#f97316' }} />
          <h2>Threat Indicators</h2>
        </div>
        <span className="threat-count-badge">
          {reasons.length} indicator{reasons.length !== 1 ? 's' : ''}
        </span>
      </div>

      {reasons.length === 0 ? (
        <div className="threat-none">
          <CheckCircle size={18} className="threat-none-icon" />
          <span>No significant threat indicators reported.</span>
        </div>
      ) : (
        <ul className="threat-list" aria-label="Threat indicators">
          {reasons.map((reason, idx) => (
            <li key={idx} className="threat-item">
              <span className="threat-dot" aria-hidden="true">›</span>
              <span className="threat-text">{reason}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

