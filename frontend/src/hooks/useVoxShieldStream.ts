import { useCallback, useEffect, useRef, useState } from 'react';
import { VoxShieldWebSocketClient } from '../services/websocket';
import type { AnalysisFrame, StreamingAnalysisResult } from '../types/analysis';
import type { BackendStatusMessage, ConnectionState } from '../types/websocket';

const MAX_HISTORY = 50;

export function useVoxShieldStream(initialUrl: string = 'ws://127.0.0.1:8000/ws/stream?context_risk=0.0') {
  const [connectionState, setConnectionState] = useState<ConnectionState>('DISCONNECTED');
  const [status, setStatus] = useState<BackendStatusMessage | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [latestAnalysis, setLatestAnalysis] = useState<AnalysisFrame | null>(null);
  const [analysisHistory, setAnalysisHistory] = useState<AnalysisFrame[]>([]);
  const [activeUrl, setActiveUrl] = useState<string>(initialUrl);
  const [noSpeechCount, setNoSpeechCount] = useState<number>(0);
  const clientRef = useRef<VoxShieldWebSocketClient | null>(null);

  const handleAnalysis = useCallback((raw: unknown) => {
    const result = raw as StreamingAnalysisResult;

    // no_speech frames: increment counter only — do NOT update latestAnalysis
    // or analysisHistory with silence data.
    if (result.type === 'no_speech') {
      setNoSpeechCount((prev) => prev + 1);
      return;
    }

    // Real analysis result (type === 'analysis'): update state normally.
    setLatestAnalysis(result);
    setAnalysisHistory((prev) => {
      const next = [...prev, result];
      return next.length > MAX_HISTORY ? next.slice(next.length - MAX_HISTORY) : next;
    });
  }, []);

  const connect = useCallback((targetUrl?: string) => {
    if (clientRef.current) {
      clientRef.current.disconnect();
    }

    setErrorMessage(null);
    setStatus(null);
    setLatestAnalysis(null);
    setAnalysisHistory([]);
    setNoSpeechCount(0);

    const effectiveUrl = targetUrl || initialUrl;
    setActiveUrl(effectiveUrl);

    const client = new VoxShieldWebSocketClient({
      url: effectiveUrl,
      onStateChange: (state) => {
        setConnectionState(state);
      },
      onStatus: (statusMsg) => {
        setStatus(statusMsg);
        setErrorMessage(null);
      },
      onAnalysis: handleAnalysis,
      onError: (err) => {
        setErrorMessage(err);
      },
      onClose: () => {
        setStatus(null);
      },
    });

    clientRef.current = client;
    client.connect();
  }, [initialUrl, handleAnalysis]);

  const disconnect = useCallback(() => {
    if (clientRef.current) {
      clientRef.current.disconnect();
      clientRef.current = null;
    }
    setConnectionState('DISCONNECTED');
    setStatus(null);
    setErrorMessage(null);
  }, []);

  const sendAudioChunk = useCallback((chunk: ArrayBuffer) => {
    if (clientRef.current && clientRef.current.isConnected()) {
      clientRef.current.sendBinary(chunk);
    }
  }, []);

  // Automatically connect on mount
  useEffect(() => {
    const client = new VoxShieldWebSocketClient({
      url: initialUrl,
      onStateChange: (state) => {
        setConnectionState(state);
      },
      onStatus: (statusMsg) => {
        setStatus(statusMsg);
        setErrorMessage(null);
      },
      onAnalysis: handleAnalysis,
      onError: (err) => {
        setErrorMessage(err);
      },
      onClose: () => {
        setStatus(null);
      },
    });

    clientRef.current = client;
    client.connect();

    return () => {
      client.disconnect();
      clientRef.current = null;
    };
  }, [initialUrl, handleAnalysis]);

  const resetAnalysis = useCallback(() => {
    setLatestAnalysis(null);
    setAnalysisHistory([]);
    setNoSpeechCount(0);
  }, []);

  return {
    connectionState,
    status,
    errorMessage,
    latestAnalysis,
    analysisHistory,
    analysisCount: analysisHistory.length,
    noSpeechCount,
    resetAnalysis,
    activeUrl,
    connect,
    disconnect,
    sendAudioChunk,
    isConnected: connectionState === 'CONNECTED',
  };
}
