import { AlertTriangle, UserCheck, UserX } from 'lucide-react';
import { getRiskColor } from '../utils/riskUtils';
import type { AnalysisFrame } from '../types/analysis';

interface SpeakerVerificationCardProps {
  latest: AnalysisFrame | null;
}

export function SpeakerVerificationCard({ latest }: SpeakerVerificationCardProps) {
  if (!latest) {
    return (
      <div className="vox-card speaker-card">
        <div className="card-header-row">
          <div className="card-title-group">
            <UserCheck size={18} className="card-icon" />
            <h2>Speaker Verification</h2>
          </div>
        </div>
        <div className="ai-empty">Awaiting speaker analysis…</div>
      </div>
    );
  }

  const { speaker, aasist, risk } = latest;
  const isMatch = speaker.match;
  const color = isMatch ? getRiskColor('LOW') : getRiskColor('HIGH');

  // Key security insight: MATCH does NOT automatically mean SAFE
  // In an AI voice clone attack, the clone matches the biometric voice profile while AASIST detects synthetic artifacts
  const isSpoofConflict = isMatch && (aasist.spoof_risk > 50 || risk.level === 'HIGH' || risk.level === 'CRITICAL');
  const backendConflictReason = risk.reasons?.find(
    (r) => r.toLowerCase().includes('voice matches') || r.toLowerCase().includes('synthetic')
  );

  // Similarity bar width clamped 0-1 -> 0-100%
  const simPct = Math.max(0, Math.min(100, speaker.similarity * 100));

  return (
    <div
      className="vox-card speaker-card"
      style={{ borderColor: isSpoofConflict ? 'rgba(239,68,68,0.35)' : isMatch ? 'rgba(16,185,129,0.3)' : 'rgba(249,115,22,0.3)' }}
    >
      <div className="card-header-row">
        <div className="card-title-group">
          {isMatch
            ? <UserCheck size={18} style={{ color: getRiskColor('LOW') }} />
            : <UserX size={18} style={{ color: getRiskColor('HIGH') }} />
          }
          <h2>Speaker Verification</h2>
        </div>
      </div>

      <div
        className="speaker-match-banner"
        style={{
          background: isMatch ? 'rgba(16,185,129,0.1)' : 'rgba(249,115,22,0.1)',
          borderColor: color,
        }}
      >
        <span className="speaker-match-label">Biometric Identity</span>
        <span className="speaker-match-value" style={{ color }}>
          {isMatch ? 'VERIFIED' : 'NOT VERIFIED'}
        </span>
      </div>

      <div className="speaker-sim-section">
        <div className="speaker-sim-header">
          <span className="sim-label">Cosine Similarity</span>
          <span className="sim-value" style={{ color }}>
            {speaker.similarity.toFixed(4)}
          </span>
        </div>

        <div className="sim-bar-track">
          <div
            className="sim-bar-fill"
            style={{
              width: `${simPct}%`,
              backgroundColor: color,
              boxShadow: `0 0 6px ${color}60`,
            }}
          />
        </div>

        <div className="sim-bar-labels">
          <span>0.0</span>
          <span>Trusted Profile Match Threshold: 0.68</span>
          <span>1.0</span>
        </div>
      </div>

      {/* Security Insight: Biometric match conflict warning */}
      {isSpoofConflict && (
        <div
          className="speaker-conflict-alert"
          role="status"
          aria-label="Security Warning: Biometric match does not imply safe caller"
        >
          <AlertTriangle size={15} className="speaker-conflict-icon" aria-hidden="true" />
          <div className="speaker-conflict-content">
            <span className="speaker-conflict-badge">MATCH ≠ SAFE</span>
            <p className="speaker-conflict-msg">
              {backendConflictReason ?? 'Identity matches trusted profile, but synthetic-speech indicators were detected.'}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}


