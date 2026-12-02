import type { BackendStatusMessage, ConnectionState } from '../types/websocket';

export interface VeylixSocketOptions {
  url?: string;
  onStateChange?: (state: ConnectionState) => void;
  onStatus?: (status: BackendStatusMessage) => void;
  onAnalysis?: (analysis: unknown) => void;
  onError?: (errorMsg: string) => void;
  onClose?: (event: CloseEvent) => void;
}

export class VeylixWebSocketClient {
  private ws: WebSocket | null = null;
  private url: string;
  private state: ConnectionState = 'DISCONNECTED';
  private onStateChange?: (state: ConnectionState) => void;
  private onStatus?: (status: BackendStatusMessage) => void;
  private onAnalysis?: (analysis: unknown) => void;
  private onError?: (errorMsg: string) => void;
  private onClose?: (event: CloseEvent) => void;

  constructor(options: VeylixSocketOptions = {}) {
    this.url = options.url || 'ws://127.0.0.1:8000/ws/stream';
    this.onStateChange = options.onStateChange;
    this.onStatus = options.onStatus;
    this.onAnalysis = options.onAnalysis;
    this.onError = options.onError;
    this.onClose = options.onClose;
  }

  public getState(): ConnectionState {
    return this.state;
  }

  public isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN && this.state === 'CONNECTED';
  }

  public getUrl(): string {
    return this.url;
  }

  public setUrl(url: string): void {
    this.url = url;
  }

  public connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.updateState('CONNECTING');

    try {
      this.ws = new WebSocket(this.url);
      this.ws.binaryType = 'arraybuffer';

      this.ws.onopen = () => {
        // Will transition to CONNECTED when status message is received or immediately upon open
      };

      this.ws.onmessage = (event: MessageEvent) => {
        if (typeof event.data === 'string') {
          try {
            const data = JSON.parse(event.data);
            if (data && data.type === 'status') {
              this.updateState('CONNECTED');
              if (this.onStatus) {
                this.onStatus(data as BackendStatusMessage);
              }
            } else if (data && data.type === 'analysis') {
              if (this.onAnalysis) {
                this.onAnalysis(data);
              }
            } else if (data && data.type === 'no_speech') {
              // Silent/insufficient-energy window — pass to handler but
              // the hook will NOT add it to analysisHistory.
              if (this.onAnalysis) {
                this.onAnalysis(data);
              }
            } else if (data && data.type === 'error') {
              const errMsg = data.detail || 'Received error from backend';
              if (this.onError) {
                this.onError(errMsg);
              }
            }
          } catch (err) {
            console.error('Failed to parse WebSocket JSON frame:', err);
          }
        }
      };

      this.ws.onerror = (event: Event) => {
        console.warn('WebSocket error encountered:', event);
        this.updateState('ERROR');
        if (this.onError) {
          this.onError('Failed to connect to VEYLIX backend. Ensure backend server is active at ' + this.url);
        }
      };

      this.ws.onclose = (event: CloseEvent) => {
        console.info(`WebSocket closed [code: ${event.code}, reason: ${event.reason || 'None'}]`);
        if (this.state !== 'ERROR') {
          this.updateState('DISCONNECTED');
        }
        if (this.onClose) {
          this.onClose(event);
        }
        this.ws = null;
      };
    } catch (err) {
      console.error('Exception opening WebSocket connection:', err);
      this.updateState('ERROR');
      if (this.onError) {
        this.onError('Exception opening WebSocket: ' + String(err));
      }
    }
  }

  public sendAudioChunk(chunk: ArrayBuffer | Float32Array): boolean {
    if (!this.isConnected() || !this.ws) {
      console.warn('Cannot send chunk: WebSocket is not open and connected');
      return false;
    }

    try {
      const data = chunk instanceof Float32Array ? (chunk.buffer as ArrayBuffer) : chunk;
      this.ws.send(data);
      return true;
    } catch (err) {
      console.error('Error transmitting binary audio frame:', err);
      if (this.onError) {
        this.onError('Failed to send audio chunk over WebSocket');
      }
      return false;
    }
  }

  public disconnect(): void {
    if (this.ws) {
      this.ws.close(1000, 'Client requested disconnect');
      this.ws = null;
    }
    this.updateState('DISCONNECTED');
  }

  private updateState(newState: ConnectionState): void {
    if (this.state !== newState) {
      this.state = newState;
      if (this.onStateChange) {
        this.onStateChange(newState);
      }
    }
  }
}

// Backward-compatibility aliases
export type VoxShieldSocketOptions = VeylixSocketOptions;
export const VoxShieldWebSocketClient = VeylixWebSocketClient;
