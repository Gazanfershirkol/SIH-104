import { useCallback, useEffect, useRef, useState } from 'react';
import { AudioStreamManager } from '../services/audioStreamManager';
import type { AudioDiagnostics, MicrophoneState, StreamingState } from '../types/audio';

export interface UseMicrophoneStreamOptions {
  onAudioChunk: (chunk: ArrayBuffer) => void;
  isWebSocketConnected: boolean;
}

export function useMicrophoneStream({ onAudioChunk, isWebSocketConnected }: UseMicrophoneStreamOptions) {
  const [micState, setMicState] = useState<MicrophoneState>('OFF');
  const [diagnostics, setDiagnostics] = useState<AudioDiagnostics | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const audioManagerRef = useRef<AudioStreamManager | null>(null);
  const onAudioChunkRef = useRef(onAudioChunk);
  const isWebSocketConnectedRef = useRef(isWebSocketConnected);

  // Keep references fresh
  useEffect(() => {
    onAudioChunkRef.current = onAudioChunk;
  }, [onAudioChunk]);

  useEffect(() => {
    isWebSocketConnectedRef.current = isWebSocketConnected;
  }, [isWebSocketConnected]);

  const startMicrophone = useCallback(async () => {
    if (!isWebSocketConnectedRef.current) {
      setErrorMessage('Cannot start microphone streaming: WebSocket is disconnected.');
      setMicState('ERROR');
      return;
    }

    setErrorMessage(null);

    // Stop any existing session
    if (audioManagerRef.current) {
      audioManagerRef.current.stop();
    }

    const manager = new AudioStreamManager({
      onStateChange: (state) => {
        setMicState(state);
      },
      onError: (err) => {
        setErrorMessage(err);
      },
      onDiagnostics: (diag) => {
        setDiagnostics(diag);
      },
      onAudioChunk: (chunk) => {
        if (isWebSocketConnectedRef.current) {
          onAudioChunkRef.current(chunk);
        }
      },
    });

    audioManagerRef.current = manager;
    await manager.start();
  }, []);

  const stopMicrophone = useCallback(() => {
    if (audioManagerRef.current) {
      audioManagerRef.current.stop();
      audioManagerRef.current = null;
    }
  }, []);

  // If WebSocket disconnects while microphone is streaming, gracefully halt audio capture
  useEffect(() => {
    if (!isWebSocketConnected && audioManagerRef.current) {
      audioManagerRef.current.stop();
      audioManagerRef.current = null;
    }
  }, [isWebSocketConnected]);

  // Clean unmount
  useEffect(() => {
    return () => {
      if (audioManagerRef.current) {
        audioManagerRef.current.stop();
        audioManagerRef.current = null;
      }
    };
  }, []);

  const streamingState: StreamingState =
    micState === 'ACTIVE' && isWebSocketConnected ? 'ACTIVE' : 'OFF';

  return {
    micState,
    streamingState,
    diagnostics,
    errorMessage,
    startMicrophone,
    stopMicrophone,
  };
}
