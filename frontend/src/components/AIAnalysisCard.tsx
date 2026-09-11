import { Brain, Mic, UserCheck, AlertTriangle } from 'lucide-react';
import { getRiskBg, getRiskBorder, getRiskColor } from '../utils/riskUtils';
import type { AnalysisFrame } from '../types/analysis';

interface AIAnalysisCardProps {
  latest: AnalysisFrame | null;
}

interface MetricRowProps {
  label: string;
  value: string;
  sub?: string;
  accent?: string;
  icon?: React.ReactNode;
}

function MetricRow({ label, value, sub, accent, icon }: MetricRowProps) {
  return (
    <div className="ai-metric-row">
      <div className="ai-metric-left">
        {icon && <span className="ai-metric-icon">{icon}</span>}
        <span className="ai-metric-label">{label}</span>
      </div>
      <div className="ai-metric-right">
        <span className="ai-metric-value" style={accent ? { color: accent } : undefined}>
          {value}
        </span>
        {sub && <span className="ai-metric-sub">{sub}</span>}
      </div>
    </div>
  );
}

export function AIAnalysisCard({ latest }: AIAnalysisCardProps) {
  if (!latest) {
    return (
      <div className="vox-card ai-analysis-card">
        <div className="card-header-row">
          <div className="card-title-group">
            <Brain size={18} className="card-icon highlight-icon" />
            <h2>AI Analysis</h2>
          </div>
        </div>
        <div className="ai-empty">No analysis data yet.</div>
      </div>
    );
  }

  const { aasist, speaker, risk } = latest;

  const spoofColor = aasist.spoof_risk > 70
    ? getRiskColor('CRITICAL')
    : aasist.spoof_risk > 40
      ? getRiskColor('HIGH')
      : getRiskColor('LOW');

  const riskColor = getRiskColor(risk.level);
  const riskBg = getRiskBg(risk.level);
  const riskBorder = getRiskBorder(risk.level);

  return (
    <div className="vox-card ai-analysis-card">
      <div className="card-header-row">
        <div className="card-title-group">
          <Brain size={18} className="card-icon highlight-icon" />
          <h2>AI Analysis</h2>
        </div>
      </div>

      <div className="ai-metrics-list">
        <MetricRow
          label="Anti-Spoof Risk"
          value={`${aasist.spoof_risk.toFixed(2)}%`}
          sub="AASIST neural detector (synthetic speech likelihood)"
          accent={spoofColor}
          icon={<AlertTriangle size={15} />}
        />

        <MetricRow
          label="Speaker Similarity"
          value={speaker.similarity.toFixed(4)}
          sub="Resemblyzer biometric embedding cosine (0.0 – 1.0)"
          icon={<Mic size={15} />}
        />

        <MetricRow
          label="Speaker Match"
          value={speaker.match ? 'VERIFIED' : 'NOT VERIFIED'}
          sub="Biometric match against enrolled trusted profile"
          accent={speaker.match ? getRiskColor('LOW') : getRiskColor('HIGH')}
          icon={<UserCheck size={15} />}
        />

        <MetricRow
          label="Context Risk"
          value={`${((latest.context_risk ?? 0.0) * 100).toFixed(0)}%`}
          sub={
            (latest.context_risk ?? 0.0) >= 0.8
              ? 'High-risk authorization prior'
              : (latest.context_risk ?? 0.0) >= 0.5
              ? 'Human-impostor evaluation prior'
              : 'Standard monitoring prior (0%)'
          }
        />

        <div
          className="ai-overall-row"
          style={{ background: riskBg, borderColor: riskBorder }}
        >
          <span className="ai-overall-label">Overall Risk Score</span>
          <span className="ai-overall-value" style={{ color: riskColor }}>
            {Math.round(risk.score)} / 100
          </span>
        </div>
      </div>
    </div>
  );
}

