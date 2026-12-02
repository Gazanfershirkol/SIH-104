import { Brain, Mic, UserCheck, AlertTriangle, Activity, Clock } from 'lucide-react';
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
            <h2>AI Analysis & Evidence</h2>
          </div>
        </div>
        <div className="ai-empty">No analysis data yet.</div>
      </div>
    );
  }

  const { aasist, speaker, risk, temporal } = latest;

  const spoofColor = aasist.spoof_risk > 70
    ? getRiskColor('CRITICAL')
    : aasist.spoof_risk > 40
      ? getRiskColor('HIGH')
      : getRiskColor('LOW');

  const riskColor = getRiskColor(risk.level);
  const riskBg = getRiskBg(risk.level);
  const riskBorder = getRiskBorder(risk.level);

  const temporalStateColor = (() => {
    if (!temporal) return '#64748b';
    switch (temporal.state) {
      case 'OK': return '#10b981';
      case 'INSUFFICIENT_EVIDENCE': return '#f59e0b';
      case 'DEGRADED': return '#f97316';
      case 'STREAM_INTERRUPTED': return '#ef4444';
      default: return '#64748b';
    }
  })();

  return (
    <div className="vox-card ai-analysis-card">
      <div className="card-header-row">
        <div className="card-title-group">
          <Brain size={18} className="card-icon highlight-icon" />
          <h2>AI Analysis & Evidence</h2>
        </div>
        {temporal && (
          <span
            className="temporal-badge-header"
            style={{
              color: temporalStateColor,
              borderColor: `${temporalStateColor}50`,
              background: `${temporalStateColor}15`,
            }}
          >
            {temporal.state}
          </span>
        )}
      </div>

      <div className="ai-metrics-list">
        {/* Detector Evidence */}
        <MetricRow
          label="Anti-Spoof Risk"
          value={`${aasist.spoof_risk.toFixed(2)}%`}
          sub="AASIST neural detector (synthetic speech likelihood)"
          accent={spoofColor}
          icon={<AlertTriangle size={15} />}
        />

        <MetricRow
          label="AASIST Logit Margin"
          value={`${aasist.margin >= 0 ? '+' : ''}${aasist.margin.toFixed(4)}`}
          sub="Bona fide minus spoof logit (higher = bona fide)"
          icon={<Brain size={15} />}
        />

        {/* Biometrics */}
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

        {/* Context */}
        <MetricRow
          label="Context Threat Prior"
          value={`${((latest.context_risk ?? 0.0) * 100).toFixed(0)}%`}
          sub={
            (latest.context_risk ?? 0.0) >= 0.8
              ? 'High-risk authorization prior'
              : (latest.context_risk ?? 0.0) >= 0.5
              ? 'Human-impostor evaluation prior'
              : 'Standard monitoring prior (0%)'
          }
        />

        {/* Temporal Evidence Section */}
        {temporal && (
          <>
            <div className="ai-subhead-row">
              <Activity size={14} style={{ color: temporalStateColor }} />
              <span className="ai-subhead-title">Temporal Aggregation Evidence</span>
            </div>

            <MetricRow
              label="Temporal Windows"
              value={`${temporal.valid_window_count} valid (${temporal.window_count} total)`}
              sub={
                temporal.valid_window_count < 3
                  ? 'Accumulating initial windows (min 3 for confidence)'
                  : 'Sufficient rolling window history'
              }
              accent={temporal.valid_window_count < 3 ? '#f59e0b' : '#10b981'}
              icon={<Clock size={15} />}
            />

            <MetricRow
              label="Median Spoof Logit Diff"
              value={`${temporal.score_median >= 0 ? '+' : ''}${temporal.score_median.toFixed(4)}`}
              sub="Rolling median model score (-margin; >0 = spoof)"
            />

            <MetricRow
              label="Persistent Spoof Fraction"
              value={`${(temporal.persistent_spoof_fraction * 100).toFixed(1)}%`}
              sub="Fraction of history showing persistent spoof evidence"
              accent={temporal.persistent_spoof_fraction > 0.5 ? '#ef4444' : undefined}
            />

            <MetricRow
              label="Temporal Confidence"
              value={`${(temporal.confidence * 100).toFixed(1)}%`}
              sub="Continuity and statistical stability metric"
            />
          </>
        )}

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

