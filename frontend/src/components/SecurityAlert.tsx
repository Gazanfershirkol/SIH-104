import { AlertTriangle, ChevronDown, ChevronUp, PhoneCall, Siren, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { AnalysisFrame } from '../types/analysis';
import { extractRiskLevel, extractRiskScore, getRiskBg, getRiskBorder, getRiskColor } from '../utils/riskUtils';

interface SecurityAlertProps {
  latest: AnalysisFrame | null;
  onVerifyCaller: () => void;
  onEscalateIncident: () => void;
  onCollapse: (collapsed: boolean) => void;
}

export function SecurityAlert({
  latest,
  onVerifyCaller,
  onEscalateIncident,
  onCollapse,
}: SecurityAlertProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [isNew, setIsNew] = useState(false);
  const prevSequenceRef = useRef<number | null>(null);

  const level = latest ? extractRiskLevel(latest) : null;
  const score = latest ? extractRiskScore(latest) : 0;
  const isHighOrCritical = level === 'HIGH' || level === 'CRITICAL';
  const isCritical = level === 'CRITICAL';

  // Trigger entrance animation only when a genuinely NEW HIGH/CRITICAL analysis arrives
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    if (!latest || !isHighOrCritical) {
      prevSequenceRef.current = null;
      if (timerRef.current) clearTimeout(timerRef.current);
      timerRef.current = setTimeout(() => setIsNew(false), 0);
      return () => { if (timerRef.current) clearTimeout(timerRef.current); };
    }
    if (prevSequenceRef.current !== latest.sequence) {
      prevSequenceRef.current = latest.sequence;
      setIsNew(true);
      timerRef.current = setTimeout(() => setIsNew(false), 1400);
      return () => { if (timerRef.current) clearTimeout(timerRef.current); };
    }
  }, [latest, isHighOrCritical]);

  if (!latest || !isHighOrCritical) {
    return null;
  }

  const color = getRiskColor(level);
  const bg = getRiskBg(level);
  const border = getRiskBorder(level);
  const reasons = latest.risk.reasons ?? [];
  const action = latest.risk.recommended_action ?? 'Follow security protocol';

  const handleToggleCollapse = () => {
    const next = !collapsed;
    setCollapsed(next);
    onCollapse(next);
  };

  return (
    <div
      className={`security-alert ${isCritical ? 'security-alert-critical' : 'security-alert-high'} ${isNew ? 'security-alert-entrance' : ''}`}
      style={{ borderColor: border, background: bg }}
      role="alert"
      aria-live="assertive"
      aria-atomic="true"
      aria-label={`Security Alert: ${level} risk level detected`}
    >
      {/* Alert Header */}
      <div className="sa-header">
        <div className="sa-title-group">
          {isCritical ? (
            <Siren size={18} className="sa-icon sa-icon-critical" aria-hidden="true" />
          ) : (
            <AlertTriangle size={18} className="sa-icon sa-icon-high" aria-hidden="true" />
          )}
          <div>
            <div className="sa-eyebrow">SECURITY ALERT</div>
            <div className="sa-title">Potential AI Voice Impersonation</div>
          </div>
        </div>

        <div className="sa-header-right">
          {/* Risk Score + Level Badges */}
          <div className="sa-badges">
            <span
              className="sa-score-badge"
              style={{ color, borderColor: border }}
              aria-label={`Risk score: ${Math.round(score)} out of 100`}
            >
              {Math.round(score)}<span className="sa-score-denom">/100</span>
            </span>
            <span
              className={`risk-tag ${isCritical ? 'tag-critical' : 'tag-high'}`}
              aria-label={`Risk level: ${level}`}
            >
              {level}
            </span>
          </div>

          {/* Collapse Toggle — never hides the critical indicator */}
          <button
            type="button"
            className="sa-collapse-btn"
            onClick={handleToggleCollapse}
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand security alert details' : 'Collapse security alert details'}
            title={collapsed ? 'Expand alert' : 'Collapse alert'}
          >
            {collapsed ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
          </button>
        </div>
      </div>

      {/* Alert Body — collapsible, but status chip always stays visible in header */}
      {!collapsed && (
        <div className="sa-body">
          {/* Threat Indicators */}
          <div className="sa-section">
            <div className="sa-section-label">
              <X size={13} className="sa-section-icon" aria-hidden="true" />
              Threat Indicators
            </div>
            <ul className="sa-reasons-list" aria-label="Detected threat indicators">
              {reasons.length > 0 ? (
                reasons.map((reason, i) => (
                  <li key={i} className="sa-reason-item" style={{ borderLeftColor: color }}>
                    {reason}
                  </li>
                ))
              ) : (
                <li className="sa-reason-item sa-reason-none">No threat indicators reported.</li>
              )}
            </ul>
          </div>

          {/* Recommended Action */}
          <div className="sa-section">
            <div className="sa-section-label">
              <AlertTriangle size={13} className="sa-section-icon" aria-hidden="true" />
              Recommended Response
            </div>
            <div
              className="sa-action-display"
              style={{ borderColor: border, background: `${color}12` }}
              aria-label={`Recommended action: ${action}`}
            >
              {action}
            </div>
          </div>

          {/* Response Action Buttons */}
          <div className="sa-action-row" role="group" aria-label="Security response actions">
            <button
              type="button"
              id="btn-verify-caller"
              className="sa-btn sa-btn-verify"
              onClick={onVerifyCaller}
              aria-label="Open caller verification workflow"
            >
              <PhoneCall size={15} aria-hidden="true" />
              Verify Caller
            </button>
            <button
              type="button"
              id="btn-escalate"
              className={`sa-btn ${isCritical ? 'sa-btn-escalate-critical' : 'sa-btn-escalate'}`}
              onClick={onEscalateIncident}
              aria-label="Open incident escalation workflow"
            >
              <Siren size={15} aria-hidden="true" />
              Escalate Incident
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

