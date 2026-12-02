import { AlertOctagon, AlertTriangle, Info, CheckCircle, Clock } from 'lucide-react';
import type { AnalysisFrame, CanonicalAction, RiskLevel } from '../types/analysis';

interface RecommendedActionProps {
  latest: AnalysisFrame | null;
}

function ActionIcon({ canonical }: { canonical: CanonicalAction }) {
  if (canonical === 'ESCALATE' || canonical === 'WARN / PAUSE') return <AlertOctagon size={22} />;
  if (canonical === 'VERIFY') return <AlertTriangle size={22} />;
  if (canonical === 'CONTINUE') return <CheckCircle size={22} />;
  return <Clock size={22} />;
}

const levelStyles: Record<RiskLevel, { bg: string; border: string; color: string }> = {
  LOW:      { bg: 'rgba(16,185,129,0.1)',  border: 'rgba(16,185,129,0.3)',  color: '#34d399' },
  MEDIUM:   { bg: 'rgba(245,158,11,0.1)',  border: 'rgba(245,158,11,0.3)',  color: '#fbbf24' },
  HIGH:     { bg: 'rgba(249,115,22,0.12)', border: 'rgba(249,115,22,0.35)', color: '#fb923c' },
  CRITICAL: { bg: 'rgba(239,68,68,0.15)',  border: 'rgba(239,68,68,0.4)',   color: '#f87171' },
};

function getCanonicalAction(level: RiskLevel, temporalState?: string): CanonicalAction {
  if (temporalState === 'INSUFFICIENT_EVIDENCE') {
    return 'INSUFFICIENT EVIDENCE';
  }
  switch (level) {
    case 'LOW':
      return 'CONTINUE';
    case 'MEDIUM':
      return 'VERIFY';
    case 'HIGH':
      return 'WARN / PAUSE';
    case 'CRITICAL':
      return 'ESCALATE';
    default:
      return 'VERIFY';
  }
}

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

  const { risk, temporal } = latest;
  const canonical = getCanonicalAction(risk.level, temporal?.state);
  const style = levelStyles[risk.level] ?? {
    bg: 'rgba(100,116,139,0.1)',
    border: 'rgba(100,116,139,0.25)',
    color: '#94a3b8',
  };

  const isInsufficient = temporal?.state === 'INSUFFICIENT_EVIDENCE';

  return (
    <div className="vox-card action-card" style={{ borderColor: style.border }}>
      <div className="card-header-row">
        <div className="card-title-group">
          <ActionIcon canonical={canonical} />
          <h2>Recommended Action</h2>
        </div>
        <div className="action-tag-group">
          {isInsufficient && (
            <span className="risk-tag tag-insufficient" title="Awaiting sufficient temporal windows">
              INSUFFICIENT EVIDENCE
            </span>
          )}
          <span className={`risk-tag tag-${risk.level.toLowerCase()}`}>{risk.level}</span>
        </div>
      </div>

      <div className="action-body" style={{ background: style.bg, borderColor: style.border }}>
        <div className="action-primary-line">
          <span className="action-canonical-label" style={{ color: style.color }}>
            [{canonical}]
          </span>
          <span className="action-text" style={{ color: style.color }}>
            {risk.recommended_action}
          </span>
        </div>

        {isInsufficient && temporal && (
          <div className="action-temporal-note">
            <Clock size={13} />
            <span>
              Window {temporal.valid_window_count}/3: Awaiting sufficient temporal evidence for high confidence.
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

