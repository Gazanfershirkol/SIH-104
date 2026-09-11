import { ArrowDownRight, ArrowRight, ArrowUpRight, Clock, Layers, ShieldAlert, TrendingUp, WifiOff } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';
import { extractRiskLevel, extractRiskScore, getRiskBg, getRiskBorder, getRiskColor } from '../utils/riskUtils';
import { RiskTimeline } from './RiskTimeline';

interface RiskTrendProps {
  history: AnalysisFrame[];
  isConnected?: boolean;
}

export function RiskTrend({ history, isConnected = true }: RiskTrendProps) {
  // Empty State
  if (history.length === 0) {
    return (
      <div className="vox-card trend-card">
        <div className="card-header-row">
          <div className="card-title-group">
            <TrendingUp size={18} className="card-icon highlight-icon" />
            <h2>RISK TIMELINE</h2>
          </div>
        </div>
        <div className="trend-empty-state">
          <div className="trend-empty-title">Waiting for analysis data...</div>
          <div className="trend-empty-sub">Start microphone capture to begin monitoring.</div>
        </div>
      </div>
    );
  }

  const latest = history[history.length - 1];
  const latestScore = extractRiskScore(latest);
  const latestLevel = extractRiskLevel(latest);
  const latestColor = getRiskColor(latestLevel);

  // Direction & Change Metric Calculation (strictly derived from real history)
  let directionText = 'Waiting for additional analysis...';
  let directionIcon = <ArrowRight size={15} />;
  let directionColor = '#94a3b8';
  let changeText: string | null = null;
  let changeColor = '#94a3b8';

  if (history.length >= 2) {
    const prev = history[history.length - 2];
    const prevScore = extractRiskScore(prev);
    const diff = latestScore - prevScore;

    if (diff > 2.0) {
      directionText = 'Increasing';
      directionIcon = <ArrowUpRight size={15} />;
      directionColor = latestScore >= 60 ? '#ef4444' : '#f59e0b';
      changeText = `+${diff.toFixed(1)} points`;
      changeColor = '#ef4444';
    } else if (diff < -2.0) {
      directionText = 'Decreasing';
      directionIcon = <ArrowDownRight size={15} />;
      directionColor = '#10b981';
      changeText = `${diff.toFixed(1)} points`;
      changeColor = '#10b981';
    } else {
      directionText = 'Stable';
      directionIcon = <ArrowRight size={15} />;
      directionColor = '#38bdf8';
      changeText = `${diff >= 0 ? '+' : ''}${diff.toFixed(1)} points`;
      changeColor = '#94a3b8';
    }
  }

  const isThreat = latestLevel === 'HIGH' || latestLevel === 'CRITICAL';

  return (
    <div className="vox-card trend-card">
      {/* Header Row */}
      <div className="card-header-row">
        <div className="card-title-group">
          <TrendingUp size={18} className="card-icon highlight-icon" />
          <h2>Risk Timeline</h2>
          <span className="trend-badge-latest" style={{ color: latestColor, borderColor: getRiskBorder(latestLevel), background: getRiskBg(latestLevel) }}>
            LATEST: #{latest.sequence} ({Math.round(latestScore)} {latestLevel})
          </span>
        </div>

        <div className="trend-header-right">
          {!isConnected && (
            <span className="trend-offline-badge" title="Live stream is disconnected">
              <WifiOff size={12} />
              HISTORICAL DATA · STREAM OFFLINE
            </span>
          )}
          <span className="trend-count">
            {history.length} frame{history.length !== 1 ? 's' : ''}
          </span>
        </div>
      </div>

      {/* Metadata Bar */}
      <div className="trend-meta-bar">
        <div className="trend-meta-chip">
          <Layers size={13} className="chip-icon" />
          <span className="chip-label">Frames:</span>
          <span className="chip-val">{history.length}</span>
        </div>
        <div className="trend-meta-chip">
          <span className="chip-label">Latest Seq:</span>
          <span className="chip-val">#{latest.sequence}</span>
        </div>
        <div className="trend-meta-chip">
          <Clock size={13} className="chip-icon" />
          <span className="chip-label">Audio Analyzed:</span>
          <span className="chip-val">{latest.audio_duration.toFixed(2)}s</span>
        </div>
        <div className="trend-meta-chip">
          <span className="chip-label">Latest Risk:</span>
          <span className="chip-val" style={{ color: latestColor, fontWeight: 700 }}>
            {Math.round(latestScore)}/100
          </span>
        </div>

        {/* Direction Indicator */}
        <div className="trend-meta-chip trend-chip-direction" style={{ borderColor: `${directionColor}40` }}>
          <span className="chip-label">Risk Direction:</span>
          <span className="chip-direction-val" style={{ color: directionColor }}>
            {directionIcon}
            <span>{directionText}</span>
          </span>
        </div>

        {/* Change Metric */}
        {changeText && (
          <div className="trend-meta-chip">
            <span className="chip-label">Change vs Prev:</span>
            <span className="chip-val" style={{ color: changeColor, fontWeight: 700 }}>
              {changeText}
            </span>
          </div>
        )}

        {/* Threat Warning Pill */}
        {isThreat && (
          <div className="trend-meta-chip trend-threat-pill" style={{ borderColor: latestColor, color: latestColor }}>
            <ShieldAlert size={13} />
            <span>Elevated Risk Detected</span>
          </div>
        )}
      </div>

      {/* SVG Timeline Chart */}
      <div className="trend-chart-area">
        <RiskTimeline history={history} />
      </div>

      {/* Single Point / Footer Note */}
      {history.length === 1 && (
        <div className="trend-single-note">
          Waiting for additional analysis frames to calculate direction and delta...
        </div>
      )}

      {/* Threshold Reference Legend */}
      <div className="trend-footer-row">
        <div className="trend-legend">
          <span className="legend-item" style={{ color: '#10b981' }}>
            <span className="legend-dot" style={{ background: '#10b981' }} />
            LOW (0–30)
          </span>
          <span className="legend-item" style={{ color: '#f59e0b' }}>
            <span className="legend-dot" style={{ background: '#f59e0b' }} />
            MEDIUM (31–60)
          </span>
          <span className="legend-item" style={{ color: '#f97316' }}>
            <span className="legend-dot" style={{ background: '#f97316' }} />
            HIGH (61–80)
          </span>
          <span className="legend-item" style={{ color: '#ef4444' }}>
            <span className="legend-dot" style={{ background: '#ef4444' }} />
            CRITICAL (81–100)
          </span>
        </div>
        <div className="trend-axis-hint">
          Fixed Y-axis (0–100) · X-axis analysis sequences (real time)
        </div>
      </div>
    </div>
  );
}

