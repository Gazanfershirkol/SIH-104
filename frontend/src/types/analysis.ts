export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type TemporalState = 'OK' | 'INSUFFICIENT_EVIDENCE' | 'DEGRADED' | 'STREAM_INTERRUPTED';
export type CanonicalAction = 'CONTINUE' | 'VERIFY' | 'WARN / PAUSE' | 'ESCALATE' | 'INSUFFICIENT EVIDENCE';

export interface AasistResult {
  spoof_risk: number;
  margin: number;
}

export interface SpeakerResult {
  similarity: number;
  match: boolean;
}

export interface RiskResult {
  score: number;
  risk_score?: number;
  level: RiskLevel;
  risk_level?: RiskLevel;
  reasons: string[];
  recommended_action: string;
}

export interface TemporalResult {
  state: TemporalState;
  window_count: number;
  valid_window_count: number;
  score_median: number;
  score_p95: number;
  score_volatility: number;
  missing_window_fraction: number;
  persistent_spoof_fraction: number;
  confidence: number;
  latest_score: number;
}

/** A real ML analysis result produced when sufficient speech energy is present. */
export interface AnalysisFrame {
  type: 'analysis';
  session_id: string;
  timestamp: string;
  sequence: number;
  window_start_sample: number;
  window_end_sample: number;
  window_duration: number;
  audio_duration: number;
  aasist: AasistResult;
  speaker: SpeakerResult;
  risk: RiskResult;
  context_risk?: number;
  temporal?: TemporalResult;
}

/** Returned by the backend when a rolling window has insufficient speech energy
 *  (silence or mic noise floor). No ML inference is performed. */
export interface NoSpeechFrame {
  type: 'no_speech';
  session_id: string;
  timestamp: string;
  sequence: number;
  window_start_sample: number;
  window_end_sample: number;
  window_duration: number;
  audio_duration: number;
  rms_energy: number;
  speech_threshold: number;
  temporal?: TemporalResult;
}

/** Union of all message types returned by the streaming pipeline. */
export type StreamingAnalysisResult = AnalysisFrame | NoSpeechFrame;
