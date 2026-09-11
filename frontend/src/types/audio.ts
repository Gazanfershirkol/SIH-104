export type MicrophoneState = 'OFF' | 'STARTING' | 'ACTIVE' | 'ERROR';
export type StreamingState = 'OFF' | 'ACTIVE';

export interface AudioDiagnostics {
  inputSampleRate: number;
  outputSampleRate: number;
  channels: number;
  sampleFormat: string;
  chunksSent: number;
  totalBytesSent: number;
}
