import { AlertOctagon, AlertTriangle, Info, CheckCircle } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';
import type { RiskLevel } from '../types/analysis';

interface RecommendedActionProps {
  latest: AnalysisFrame | null;
}

function ActionIcon({ level }: { level: RiskLevel | null }) {
  if (level === 'CRITICAL' || level === 'HIGH') return <AlertOctagon size={22} />;
  if (level === 'MEDIUM') return <AlertTriangle size={22} />;
  if (level === 'LOW') return <CheckCircle size={22} />;
  return <Info size={22} />;
}

const levelStyles: Record<RiskLevel, { bg: string; border: string; color: string }> = {
  LOW:      { bg: 'rgba(16,185,129,0.1)',  border: 'rgba(16,185,129,0.3)',  color: '#34d399' },
  MEDIUM:   { bg: 'rgba(245,158,11,0.1)',  border: 'rgba(245,158,11,0.3)',  color: '#fbbf24' },
  HIGH:     { bg: 'rgba(249,115,22,0.12)', border: 'rgba(249,115,22,0.35)', color: '#fb923c' },
  CRITICAL: { bg: 'rgba(239,68,68,0.15)',  border: 'rgba(239,68,68,0.4)',   color: '#f87171' },
};

export function RecommendedAction({ latest }: RecommendedActionProps) {
  if (!latest) {
    return (
      <div className="vox-card action-card">
        <div className="card-header-row">
          <div className="card-title-group">
            <Info size={18} className="card-icon" />
            <h2>Recommended Action</h2>
          </div>
        </div>
        <div className="ai-empty">Awaiting security assessment…</div>
      </div>
    );
  }

  const { risk } = latest;
  const style = levelStyles[risk.level] ?? { bg: 'rgba(100,116,139,0.1)', border: 'rgba(100,116,139,0.25)', color: '#94a3b8' };

  return (
    <div className="vox-card action-card" style={{ borderColor: style.border }}>
      <div className="card-header-row">
        <div className="card-title-group">
          <ActionIcon level={risk.level} />
          <h2>Recommended Action</h2>
        </div>
        <span className={`risk-tag tag-${risk.level.toLowerCase()}`}>{risk.level}</span>
      </div>

      <div className="action-body" style={{ background: style.bg, borderColor: style.border }}>
        <span className="action-text" style={{ color: style.color }}>
          {risk.recommended_action}
        </span>
      </div>
    </div>
  );
}

