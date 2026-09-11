export type ConnectionState = 'DISCONNECTED' | 'CONNECTING' | 'CONNECTED' | 'ERROR';

export interface BackendStatusMessage {
  type: 'status';
  session_id: string;
  sample_rate: number;
  channels: number;
  sample_format: string;
}

export interface BackendErrorMessage {
  type: 'error';
  detail: string;
}

export type BackendMessage = BackendStatusMessage | BackendErrorMessage | { type: string; [key: string]: unknown };
