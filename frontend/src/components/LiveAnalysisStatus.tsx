import { Activity, Radio } from 'lucide-react';
import type { AnalysisFrame } from '../types/analysis';
import type { ConnectionState } from '../types/websocket';
import type { MicrophoneState } from '../types/audio';

interface LiveAnalysisStatusProps {
  latest: AnalysisFrame | null;
  connectionState: ConnectionState;
  micState: MicrophoneState;
  isStreaming: boolean;
  isStreamingEval?: boolean;
  mode?: 'LIVE_MONITORING' | 'AUTHORIZED_EVALUATION' | 'HUMAN_IMPOSTOR_EVALUATION';
  noSpeechCount?: number;
}

export function LiveAnalysisStatus({
  latest,
  connectionState,
  micState,
  isStreaming,
  isStreamingEval = false,
  mode = 'LIVE_MONITORING',
  noSpeechCount = 0,
}: LiveAnalysisStatusProps) {
  let label: string;
  let dotClass: string;
  let detail: string | null = null;

  if (connectionState === 'DISCONNECTED' || connectionState === 'ERROR') {
    label = connectionState === 'ERROR' ? 'Connection Error' : 'Stream Disconnected';
    dotClass = connectionState === 'ERROR' ? 'dot-red' : 'dot-gray';
  } else if (connectionState === 'CONNECTING') {
    label = 'Connecting…';
    dotClass = 'dot-amber';
  } else if (isStreamingEval || mode === 'AUTHORIZED_EVALUATION') {
    label = 'Authorized Evaluation';
    dotClass = 'dot-cyan blink';
    detail = latest
      ? `Analysis #${latest.sequence} · Evaluation Clone Stream (${latest.audio_duration.toFixed(1)}s)`
      : 'Streaming authorized sample (identity_clone_02.wav · context 80%)…';
  } else if (mode === 'HUMAN_IMPOSTOR_EVALUATION') {
    label = 'Human Impostor Eval';
    dotClass = 'dot-amber blink';
    detail = latest
      ? `Analysis #${latest.sequence} · Impostor Stream (${latest.audio_duration.toFixed(1)}s)`
      : 'Streaming non-matching speaker sample (context 50%)…';
  } else if (!isStreaming || micState !== 'ACTIVE') {
    label = 'Live Monitoring';
    dotClass = 'dot-gray';
    detail = latest
      ? `Microphone paused · Analysis #${latest.sequence} preserved`
      : 'Context Risk: Standard (0.0). Start microphone capture to begin real-time detection.';
  } else if (!latest) {
    label = 'Live Monitoring';
    dotClass = 'dot-cyan blink';
    detail = noSpeechCount > 0
      ? `Listening · Speech energy below gate (${noSpeechCount} window(s) skipped) · Please speak clearly…`
      : 'Listening · Waiting for sufficient speech audio (~4s window)…';
  } else {
    label = 'Live Monitoring';
    dotClass = 'dot-cyan blink';
    detail = `Live Analysis #${latest.sequence} · Audio: ${latest.audio_duration.toFixed(2)}s · Context: Standard (0%)`;
  }

  return (
    <div className="live-status-bar">
      <div className="live-left">
        <span className={`live-dot ${dotClass}`} />
        <Activity size={15} className="live-icon" />
        <span className="live-label">{label}</span>
      </div>
      {detail && <span className="live-detail">{detail}</span>}
      {isStreaming && micState === 'ACTIVE' && (
        <span className="live-streaming-badge">
          <Radio size={12} />
          Mic Stream
        </span>
      )}
      {isStreamingEval && (
        <span className="live-streaming-badge" style={{ color: '#38bdf8' }}>
          <Radio size={12} />
          Eval Audio
        </span>
      )}
    </div>
  );
}


