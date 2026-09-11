import { clamp, getRiskBorder, getRiskColor } from '../utils/riskUtils';
import type { RiskLevel } from '../types/analysis';

interface RiskGaugeProps {
  score: number;
  level: RiskLevel;
  size?: 'sm' | 'lg';
}

export function RiskGauge({ score, level, size = 'lg' }: RiskGaugeProps) {
  const pct = clamp(score, 0, 100);
  const color = getRiskColor(level);
  const border = getRiskBorder(level);
  const isLarge = size === 'lg';

  const barHeight = isLarge ? 10 : 6;
  const fontSize = isLarge ? 56 : 32;
  const labelSize = isLarge ? 13 : 11;

  return (
    <div className="risk-gauge-wrap">
      <div className="risk-gauge-score" style={{ fontSize, color }}>
        {Math.round(pct)}
        <span className="risk-gauge-denom">/100</span>
      </div>

      <div
        className="risk-gauge-bar-track"
        style={{ height: barHeight, borderColor: border }}
        role="progressbar"
        aria-valuenow={Math.round(pct)}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={`Risk score: ${Math.round(pct)} out of 100`}
      >
        <div
          className="risk-gauge-bar-fill"
          style={{
            width: `${pct}%`,
            backgroundColor: color,
            height: barHeight,
            boxShadow: `0 0 8px ${color}80`,
          }}
        />
        {/* Tick marks at 25, 50, 75 */}
        {[25, 50, 75].map((tick) => (
          <div
            key={tick}
            className="risk-gauge-tick"
            style={{ left: `${tick}%` }}
          />
        ))}
      </div>

      <div className="risk-gauge-labels" style={{ fontSize: labelSize }}>
        <span>0</span>
        <span>Low</span>
        <span>Med</span>
        <span>High</span>
        <span>100</span>
      </div>
    </div>
  );
}
