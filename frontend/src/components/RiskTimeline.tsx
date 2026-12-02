import { useState } from 'react';
import type { AnalysisFrame } from '../types/analysis';
import { extractRiskLevel, extractRiskScore, getRiskColor } from '../utils/riskUtils';

interface RiskTimelineProps {
  history: AnalysisFrame[];
}

const SVG_WIDTH = 840;
const SVG_HEIGHT = 270;
const PADDING = {
  top: 32,
  right: 90,
  bottom: 34,
  left: 44,
};

const PLOT_WIDTH = SVG_WIDTH - PADDING.left - PADDING.right;
const PLOT_HEIGHT = SVG_HEIGHT - PADDING.top - PADDING.bottom;

function getY(score: number): number {
  const clamped = Math.max(0, Math.min(100, score));
  return PADDING.top + PLOT_HEIGHT - (clamped / 100) * PLOT_HEIGHT;
}

function getX(index: number, total: number): number {
  if (total <= 1) {
    return PADDING.left + PLOT_WIDTH / 2;
  }
  return PADDING.left + (index / (total - 1)) * PLOT_WIDTH;
}

export function RiskTimeline({ history }: RiskTimelineProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  if (history.length === 0) {
    return null;
  }

  // Map each real analysis frame strictly to chart coordinates
  const points = history.map((frame, index) => {
    const score = extractRiskScore(frame);
    const level = extractRiskLevel(frame);
    const x = getX(index, history.length);
    const y = getY(score);
    const isLatest = index === history.length - 1;
    const isThreat = level === 'HIGH' || level === 'CRITICAL';
    return {
      frame,
      index,
      score,
      level,
      x,
      y,
      sequence: frame.sequence,
      duration: frame.audio_duration,
      isLatest,
      isThreat,
    };
  });

  // Construct SVG area and line paths if 2 or more points exist
  let linePath = '';
  let areaPath = '';
  if (points.length >= 2) {
    linePath = points.reduce((acc, pt, i) => {
      return `${acc} ${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
    }, '');
    const baselineY = (PADDING.top + PLOT_HEIGHT).toFixed(1);
    const firstX = points[0].x.toFixed(1);
    const lastX = points[points.length - 1].x.toFixed(1);
    areaPath = `${linePath} L ${lastX},${baselineY} L ${firstX},${baselineY} Z`;
  }

  // Fixed Y-ticks: 0, 25, 50, 75, 100
  const yTicks = [0, 25, 50, 75, 100];

  // Threshold definitions matching backend VeylixRiskEngine
  const thresholds = [
    { label: 'CRIT (81-100)', min: 81, max: 100, color: '#ef4444', yLine: getY(80) },
    { label: 'HIGH (61-80)',   min: 61, max: 80,  color: '#f97316', yLine: getY(60) },
    { label: 'MED (31-60)',    min: 31, max: 60,  color: '#f59e0b', yLine: getY(30) },
    { label: 'LOW (0-30)',     min: 0,  max: 30,  color: '#10b981', yLine: getY(0)  },
  ];

  const latestPt = points[points.length - 1];
  const hovered = hoveredIdx !== null && hoveredIdx < points.length ? points[hoveredIdx] : null;

  return (
    <div className="timeline-svg-container">
      <svg
        viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
        className="timeline-svg"
        preserveAspectRatio="none"
        role="img"
        aria-label="Real-time Risk Score Timeline Chart"
      >
        <defs>
          {/* Subtle area gradient based on latest risk */}
          <linearGradient id="timelineAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={getRiskColor(latestPt.level)} stopOpacity="0.32" />
            <stop offset="65%" stopColor={getRiskColor(latestPt.level)} stopOpacity="0.08" />
            <stop offset="100%" stopColor={getRiskColor(latestPt.level)} stopOpacity="0.0" />
          </linearGradient>

          {/* Stroke line gradient along the path */}
          <linearGradient id="timelineLineGrad" x1="0" y1="0" x2="1" y2="0">
            {points.map((pt, i) => (
              <stop
                key={pt.sequence}
                offset={`${(points.length > 1 ? (i / (points.length - 1)) * 100 : 50).toFixed(0)}%`}
                stopColor={getRiskColor(pt.level)}
              />
            ))}
          </linearGradient>

          {/* Glow filter for threat & latest points */}
          <filter id="threatGlow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* 1. Subtle Risk Band Backgrounds */}
        <rect
          x={PADDING.left}
          y={getY(100)}
          width={PLOT_WIDTH}
          height={getY(80) - getY(100)}
          fill="rgba(239, 68, 68, 0.04)"
        />
        <rect
          x={PADDING.left}
          y={getY(80)}
          width={PLOT_WIDTH}
          height={getY(60) - getY(80)}
          fill="rgba(249, 115, 22, 0.03)"
        />
        <rect
          x={PADDING.left}
          y={getY(60)}
          width={PLOT_WIDTH}
          height={getY(30) - getY(60)}
          fill="rgba(245, 158, 11, 0.025)"
        />
        <rect
          x={PADDING.left}
          y={getY(30)}
          width={PLOT_WIDTH}
          height={getY(0) - getY(30)}
          fill="rgba(16, 185, 129, 0.02)"
        />

        {/* 2. Horizontal Fixed Y-Axis Grid Lines & Labels */}
        {yTicks.map((val) => {
          const y = getY(val);
          return (
            <g key={`ytick-${val}`} className="timeline-grid-group">
              <line
                x1={PADDING.left}
                y1={y}
                x2={PADDING.left + PLOT_WIDTH}
                y2={y}
                stroke="#1e293b"
                strokeWidth="1"
              />
              <text
                x={PADDING.left - 8}
                y={y + 4}
                textAnchor="end"
                className="timeline-axis-text"
              >
                {val}
              </text>
            </g>
          );
        })}

        {/* 3. Risk Threshold Reference Lines & Right Labels */}
        {thresholds.map((th) => (
          <g key={th.label}>
            {th.min > 0 && (
              <line
                x1={PADDING.left}
                y1={th.yLine}
                x2={PADDING.left + PLOT_WIDTH}
                y2={th.yLine}
                stroke={th.color}
                strokeWidth="1"
                strokeDasharray="3 4"
                opacity="0.4"
              />
            )}
            {/* Zone tag on right margin */}
            <text
              x={PADDING.left + PLOT_WIDTH + 8}
              y={th.yLine + 12}
              fill={th.color}
              fontSize="9"
              fontWeight="600"
              opacity="0.85"
              className="timeline-zone-label"
            >
              {th.label}
            </text>
          </g>
        ))}

        {/* 4. Area Gradient Fill under Curve */}
        {areaPath && (
          <path
            d={areaPath}
            fill="url(#timelineAreaGrad)"
            className="timeline-area"
          />
        )}

        {/* 5. Main Risk Trend Line */}
        {linePath && (
          <path
            d={linePath}
            fill="none"
            stroke="url(#timelineLineGrad)"
            strokeWidth="2.75"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="timeline-line"
          />
        )}

        {/* 6. X-Axis Reference Baseline & Sequence Ticks */}
        <line
          x1={PADDING.left}
          y1={PADDING.top + PLOT_HEIGHT}
          x2={PADDING.left + PLOT_WIDTH}
          y2={PADDING.top + PLOT_HEIGHT}
          stroke="#334155"
          strokeWidth="1"
        />

        {points.map((pt, i) => {
          // Show label for first, last, or every few points to avoid crowding
          const showLabel =
            points.length <= 10 ||
            i === 0 ||
            i === points.length - 1 ||
            i % Math.ceil(points.length / 8) === 0;

          return (
            <g key={`xtick-${pt.sequence}`}>
              <line
                x1={pt.x}
                y1={PADDING.top + PLOT_HEIGHT}
                x2={pt.x}
                y2={PADDING.top + PLOT_HEIGHT + 4}
                stroke="#334155"
                strokeWidth="1"
              />
              {showLabel && (
                <text
                  x={pt.x}
                  y={PADDING.top + PLOT_HEIGHT + 16}
                  textAnchor="middle"
                  className="timeline-axis-text"
                >
                  #{pt.sequence} ({pt.duration.toFixed(1)}s)
                </text>
              )}
            </g>
          );
        })}

        {/* 7. Data Points */}
        {points.map((pt) => {
          const color = getRiskColor(pt.level);
          const isHovered = hoveredIdx === pt.index;

          return (
            <g
              key={`pt-${pt.sequence}`}
              className="timeline-point-group"
              onMouseEnter={() => setHoveredIdx(pt.index)}
              onMouseLeave={() => setHoveredIdx(null)}
              tabIndex={0}
              role="button"
              aria-label={`Analysis #${pt.sequence}: Risk ${pt.score.toFixed(1)}/100, ${pt.level}`}
              onFocus={() => setHoveredIdx(pt.index)}
              onBlur={() => setHoveredIdx(null)}
            >
              {/* Invisible wider hit-target for effortless hover / tap */}
              <circle
                cx={pt.x}
                y={pt.y}
                r="16"
                fill="transparent"
                style={{ cursor: 'pointer' }}
              />

              {/* Attack / Threat Halo for HIGH or CRITICAL points */}
              {pt.isThreat && (
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r="9"
                  fill="none"
                  stroke={color}
                  strokeWidth="1.5"
                  strokeDasharray="2 2"
                  opacity={isHovered ? 1 : 0.75}
                  filter="url(#threatGlow)"
                  className="timeline-threat-halo"
                />
              )}

              {/* Latest Point Pulsating Ring */}
              {pt.isLatest && (
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={isHovered ? 11 : 9}
                  fill="none"
                  stroke={color}
                  strokeWidth="2"
                  opacity="0.85"
                  className="timeline-pulse-ring"
                />
              )}

              {/* Central Data Point Circle */}
              <circle
                cx={pt.x}
                cy={pt.y}
                r={isHovered ? 6 : pt.isLatest ? 5.5 : 4}
                fill={color}
                stroke="#0b1120"
                strokeWidth={pt.isLatest || isHovered ? 2.5 : 1.5}
                className="timeline-point-core"
                style={{
                  transition: 'r 0.2s ease, stroke-width 0.2s ease',
                  cursor: 'pointer',
                }}
              />
            </g>
          );
        })}

        {/* 8. Floating Latest Indicator Tag */}
        {latestPt && (
          <g
            className="timeline-latest-badge"
            transform={`translate(${latestPt.x}, ${Math.max(PADDING.top - 8, latestPt.y - 18)})`}
          >
            <rect
              x="-36"
              y="-12"
              width="72"
              height="15"
              rx="4"
              fill="#060d1b"
              stroke={getRiskColor(latestPt.level)}
              strokeWidth="1.2"
            />
            <text
              x="0"
              y="-1"
              textAnchor="middle"
              fill={getRiskColor(latestPt.level)}
              fontSize="9"
              fontWeight="700"
              letterSpacing="0.04em"
            >
              LATEST #{latestPt.sequence}
            </text>
          </g>
        )}

        {/* 9. Interactive SVG Tooltip */}
        {hovered && (
          <g
            className="timeline-tooltip"
            transform={`translate(${Math.min(
              Math.max(hovered.x, PADDING.left + 70),
              PADDING.left + PLOT_WIDTH - 70
            )}, ${Math.max(PADDING.top + 45, hovered.y - 16)})`}
            style={{ pointerEvents: 'none' }}
          >
            <rect
              x="-70"
              y="-56"
              width="140"
              height="50"
              rx="6"
              fill="#090f1d"
              stroke="#334155"
              strokeWidth="1.2"
              filter="drop-shadow(0 4px 12px rgba(0,0,0,0.6))"
            />
            <text x="0" y="-40" textAnchor="middle" fill="#94a3b8" fontSize="10" fontWeight="600">
              Analysis #{hovered.sequence} · {hovered.duration.toFixed(2)}s
            </text>
            <text
              x="0"
              y="-24"
              textAnchor="middle"
              fill={getRiskColor(hovered.level)}
              fontSize="12"
              fontWeight="700"
            >
              Risk: {hovered.score.toFixed(1)}/100
            </text>
            <text x="0" y="-10" textAnchor="middle" fill="#cbd5e1" fontSize="9" fontWeight="600">
              Level: {hovered.level}
            </text>
          </g>
        )}
      </svg>
    </div>
  );
}

