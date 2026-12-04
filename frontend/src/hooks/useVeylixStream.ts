import { useCallback, useEffect, useRef, useState } from 'react';
import { VeylixWebSocketClient } from '../services/websocket';
import type { AnalysisFrame, StreamingAnalysisResult } from '../types/analysis';
import type { BackendStatusMessage, ConnectionState } from '../types/websocket';

const MAX_HISTORY = 50;

export function useVeylixStream(initialUrl: string = 'ws://127.0.0.1:8000/ws/stream') {
  const [connectionState, setConnectionState] = useState<ConnectionState>('DISCONNECTED');
  const [status, setStatus] = useState<BackendStatusMessage | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [latestAnalysis, setLatestAnalysis] = useState<AnalysisFrame | null>(null);
  const [analysisHistory, setAnalysisHistory] = useState<AnalysisFrame[]>([]);
  const [activeUrl, setActiveUrl] = useState<string>(initialUrl);
  const [noSpeechCount, setNoSpeechCount] = useState<number>(0);
  const clientRef = useRef<VeylixWebSocketClient | null>(null);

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

    const client = new VeylixWebSocketClient({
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
        // Closed callback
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
  }, []);

  const reconnect = useCallback((targetUrl?: string) => {
    disconnect();
    const effectiveUrl = targetUrl || activeUrl;
    setActiveUrl(effectiveUrl);

    const client = new VeylixWebSocketClient({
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
    });

    clientRef.current = client;
    client.connect();
  }, [activeUrl, disconnect, handleAnalysis]);

  const sendAudioChunk = useCallback((chunk: ArrayBuffer | Float32Array): boolean => {
    if (!clientRef.current || !clientRef.current.isConnected()) {
      return false;
    }
    return clientRef.current.sendAudioChunk(chunk);
  }, []);

  const clearHistory = useCallback(() => {
    setAnalysisHistory([]);
    setLatestAnalysis(null);
    setNoSpeechCount(0);
  }, []);

  useEffect(() => {
    return () => {
      if (clientRef.current) {
        clientRef.current.disconnect();
        clientRef.current = null;
      }
    };
  }, []);

  return {
    connectionState,
    status,
    errorMessage,
    latestAnalysis,
    analysisHistory,
    activeUrl,
    noSpeechCount,
    connect,
    disconnect,
    reconnect,
    sendAudioChunk,
    clearHistory,
    resetAnalysis: clearHistory,
    analysisCount: analysisHistory.length,
    isConnected: connectionState === 'CONNECTED',
  };
}

// Backward compatibility alias
export const useVoxShieldStream = useVeylixStream;
