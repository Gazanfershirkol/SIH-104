export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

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
}

/** Union of all message types returned by the streaming pipeline. */
export type StreamingAnalysisResult = AnalysisFrame | NoSpeechFrame;
