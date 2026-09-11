import type { RiskLevel } from '../types/analysis';

export function getRiskColor(level: RiskLevel | null | undefined): string {
  switch (level) {
    case 'LOW':      return '#10b981'; // green
    case 'MEDIUM':   return '#f59e0b'; // amber
    case 'HIGH':     return '#f97316'; // orange
    case 'CRITICAL': return '#ef4444'; // red
    default:         return '#64748b'; // gray
  }
}

export function getRiskBg(level: RiskLevel | null | undefined): string {
  switch (level) {
    case 'LOW':      return 'rgba(16, 185, 129, 0.12)';
    case 'MEDIUM':   return 'rgba(245, 158, 11, 0.12)';
    case 'HIGH':     return 'rgba(249, 115, 22, 0.12)';
    case 'CRITICAL': return 'rgba(239, 68, 68, 0.15)';
    default:         return 'rgba(100, 116, 139, 0.1)';
  }
}

export function getRiskBorder(level: RiskLevel | null | undefined): string {
  switch (level) {
    case 'LOW':      return 'rgba(16, 185, 129, 0.35)';
    case 'MEDIUM':   return 'rgba(245, 158, 11, 0.35)';
    case 'HIGH':     return 'rgba(249, 115, 22, 0.35)';
    case 'CRITICAL': return 'rgba(239, 68, 68, 0.4)';
    default:         return 'rgba(100, 116, 139, 0.25)';
  }
}

export function getRiskInterpretation(level: RiskLevel | null | undefined): string {
  switch (level) {
    case 'LOW':      return 'Caller appears safe';
    case 'MEDIUM':   return 'Additional verification recommended';
    case 'HIGH':     return 'Sensitive action should be paused';
    case 'CRITICAL': return 'Potential voice impersonation detected';
    default:         return 'Awaiting analysis';
  }
}

export function formatPercent(value: number, decimals = 1): string {
  return `${(value).toFixed(decimals)}%`;
}

export function formatSimilarity(value: number): string {
  return value.toFixed(4);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function extractRiskScore(frame: { risk: { score?: number; risk_score?: number } }): number {
  return frame.risk.risk_score ?? frame.risk.score ?? 0;
}

export function extractRiskLevel(frame: { risk: { level?: RiskLevel; risk_level?: RiskLevel } }): RiskLevel {
  return frame.risk.risk_level ?? frame.risk.level ?? 'LOW';
}

