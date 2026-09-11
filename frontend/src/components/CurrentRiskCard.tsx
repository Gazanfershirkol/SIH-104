import { ShieldAlert, ShieldCheck, ShieldOff, Shield } from 'lucide-react';
import { getRiskBg, getRiskBorder, getRiskColor, getRiskInterpretation } from '../utils/riskUtils';
import { RiskGauge } from './RiskGauge';
import type { AnalysisFrame } from '../types/analysis';

interface CurrentRiskCardProps {
  latest: AnalysisFrame | null;
  isConnected: boolean;
  isStreaming: boolean;
}

function RiskIcon({ level }: { level: string | null }) {
  const size = 28;
  if (level === 'LOW') return <ShieldCheck size={size} />;
  if (level === 'MEDIUM') return <Shield size={size} />;
  if (level === 'HIGH') return <ShieldAlert size={size} />;
  if (level === 'CRITICAL') return <ShieldAlert size={size} />;
  return <ShieldOff size={size} />;
}

export function CurrentRiskCard({ latest, isConnected, isStreaming }: CurrentRiskCardProps) {
  if (!latest) {
    return (
      <div className="vox-card current-risk-card">
        <div className="card-header-row">
          <span className="card-eyebrow">CURRENT RISK</span>
          <span className="risk-tag tag-unknown">AWAITING</span>
        </div>
        <div className="risk-empty-state">
          <ShieldOff size={40} className="empty-icon" />
          {isConnected && isStreaming ? (
            <p>Waiting for sufficient audio to analyze…</p>
          ) : isConnected ? (
            <p>Start microphone capture to begin real-time detection.</p>
          ) : (
            <p>Connect to the backend to begin voice security monitoring.</p>
          )}
        </div>
      </div>
    );
  }

  const { risk } = latest;
  const color = getRiskColor(risk.level);
  const bg = getRiskBg(risk.level);
  const border = getRiskBorder(risk.level);
  const interpretation = getRiskInterpretation(risk.level);

  const tagClass = {
    LOW: 'tag-low',
    MEDIUM: 'tag-medium',
    HIGH: 'tag-high',
    CRITICAL: 'tag-critical',
  }[risk.level] ?? 'tag-unknown';

  return (
    <div className="vox-card current-risk-card" style={{ borderColor: border }}>
      <div className="card-header-row">
        <span className="card-eyebrow">CURRENT RISK</span>
        <span className={`risk-tag ${tagClass}`}>{risk.level}</span>
      </div>

      <div className="risk-icon-row" style={{ color }}>
        <RiskIcon level={risk.level} />
        <span className="risk-interpretation">{interpretation}</span>
      </div>

      <RiskGauge score={risk.score} level={risk.level} size="lg" />

      <div className="risk-meta-row">
        <div className="risk-meta-pill" style={{ background: bg, borderColor: border, color }}>
          Seq #{latest.sequence}
        </div>
        <div className="risk-meta-pill">
          Audio: {latest.audio_duration.toFixed(1)}s
        </div>
      </div>
    </div>
  );
}

