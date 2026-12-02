import { Activity, Radio, Mic } from 'lucide-react';
import type { ConnectionState } from '../types/websocket';
import type { BackendStatusMessage } from '../types/websocket';
import type { MicrophoneState } from '../types/audio';

interface SessionStatusProps {
  connectionState: ConnectionState;
  status: BackendStatusMessage | null;
  analysisCount: number;
  micState: MicrophoneState;
  isStreaming: boolean;
  totalBytesSent: number;
  mode: 'LIVE_MONITORING' | 'AUTHORIZED_EVALUATION' | 'HUMAN_IMPOSTOR_EVALUATION';
  contextRisk: number;
  noSpeechCount?: number;
}

export function SessionStatus({
  connectionState,
  status,
  analysisCount,
  micState,
  isStreaming,
  totalBytesSent,
  mode,
  contextRisk,
  noSpeechCount = 0,
}: SessionStatusProps) {
  const isConnected = connectionState === 'CONNECTED';

  const wsStatusLabel = {
    CONNECTED:    'Online',
    CONNECTING:   'Connecting…',
    DISCONNECTED: 'Offline',
    ERROR:        'Error',
  }[connectionState];

  const wsStatusColor = {
    CONNECTED:    '#10b981',
    CONNECTING:   '#f59e0b',
    DISCONNECTED: '#64748b',
    ERROR:        '#ef4444',
  }[connectionState];

  return (
    <div className="vox-card session-card">
      <div className="card-header-row">
        <div className="card-title-group">
          <Activity size={18} className="card-icon highlight-icon" />
          <h2>Session Status</h2>
        </div>
        {isConnected && isStreaming && (
          <span className="live-pill">
            <Radio size={12} className="spinning" />
            LIVE
          </span>
        )}
      </div>

      <div className="session-grid">
        <div className="session-row">
          <span className="session-label">Mode</span>
          <span
            className="session-value"
            style={{
              color:
                mode === 'AUTHORIZED_EVALUATION'
                  ? '#a855f7'
                  : mode === 'HUMAN_IMPOSTOR_EVALUATION'
                  ? '#f59e0b'
                  : '#10b981',
              fontWeight: 600,
            }}
          >
            {mode === 'AUTHORIZED_EVALUATION'
              ? 'Authorized Evaluation'
              : mode === 'HUMAN_IMPOSTOR_EVALUATION'
              ? 'Human Impostor Eval'
              : 'Live Monitoring'}
          </span>
        </div>

        <div className="session-row">
          <span className="session-label">Context Risk</span>
          <span className="session-value">
            {contextRisk >= 0.8
              ? 'High-Risk Authorization (80%)'
              : contextRisk >= 0.5
              ? 'Impostor Threat Prior (50%)'
              : 'Standard (0%)'}
          </span>
        </div>

        <div className="session-row">
          <span className="session-label">Backend</span>
          <span className="session-value" style={{ color: wsStatusColor }}>
            ● {wsStatusLabel}
          </span>
        </div>

        <div className="session-row">
          <span className="session-label">Microphone</span>
          <span className="session-value" style={{ color: micState === 'ACTIVE' ? '#10b981' : '#64748b' }}>
            <Mic size={13} />
            {micState}
          </span>
        </div>

        {status && (
          <>
            <div className="session-row">
              <span className="session-label">Session ID</span>
              <code className="session-code">{status.session_id.substring(0, 16)}…</code>
            </div>

            <div className="session-row">
              <span className="session-label">Format</span>
              <span className="session-value">
                {status.sample_rate / 1000} kHz · {status.channels}ch · {status.sample_format}
              </span>
            </div>
          </>
        )}

        <div className="session-row">
          <span className="session-label">Analysis Frames</span>
          <span className="session-value">{analysisCount}</span>
        </div>

        {noSpeechCount > 0 && (
          <div className="session-row">
            <span className="session-label">Speech Gate Skip</span>
            <span className="session-value" style={{ color: '#94a3b8', fontSize: '0.8rem' }}>
              {noSpeechCount} window{noSpeechCount > 1 ? 's' : ''} (&lt; 0.01 RMS)
            </span>
          </div>
        )}

        {totalBytesSent > 0 && (
          <div className="session-row">
            <span className="session-label">Audio Sent</span>
            <span className="session-value">{(totalBytesSent / 1024).toFixed(1)} KB</span>
          </div>
        )}
      </div>
    </div>
  );
}
