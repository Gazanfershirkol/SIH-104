import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Shield,
  Wifi,
  WifiOff,
  Mic,
  MicOff,
  RefreshCw,
  AlertCircle,
  Play,
} from 'lucide-react';
import { useVeylixStream } from './hooks/useVeylixStream';
import { useMicrophoneStream } from './hooks/useMicrophoneStream';
import { useActionHistory } from './hooks/useActionHistory';
import { CurrentRiskCard } from './components/CurrentRiskCard';
import { AIAnalysisCard } from './components/AIAnalysisCard';
import { SpeakerVerificationCard } from './components/SpeakerVerificationCard';
import { ThreatIndicators } from './components/ThreatIndicators';
import { RecommendedAction } from './components/RecommendedAction';
import { SessionStatus } from './components/SessionStatus';
import { RiskTrend } from './components/RiskTrend';
import { LiveAnalysisStatus } from './components/LiveAnalysisStatus';
import { SecurityAlert } from './components/SecurityAlert';
import { IncidentSummary } from './components/IncidentSummary';
import { PreventionWorkflow } from './components/PreventionWorkflow';
import { VerifyCallerModal } from './components/VerifyCallerModal';
import { EscalateModal } from './components/EscalateModal';
import { ActionHistoryPanel } from './components/ActionHistoryPanel';
import { extractRiskLevel } from './utils/riskUtils';
import './App.css';

export type MonitoringMode = 'LIVE_MONITORING' | 'AUTHORIZED_EVALUATION' | 'HUMAN_IMPOSTOR_EVALUATION';

const WS_BASE_URL = 'ws://127.0.0.1:8000/ws/stream';
const LIVE_WS_URL = WS_BASE_URL;
const CLONE_EVAL_WS_URL = WS_BASE_URL;
const IMPOSTOR_EVAL_WS_URL = WS_BASE_URL;

export function App() {
  const [mode, setMode] = useState<MonitoringMode>('LIVE_MONITORING');
  const [evalError, setEvalError] = useState<string | null>(null);

  const {
    connectionState,
    status,
    errorMessage: wsError,
    latestAnalysis,
    analysisHistory,
    noSpeechCount,
    activeUrl,
    connect,
    disconnect,
    sendAudioChunk,
    isConnected,
    resetAnalysis,
    analysisCount,
  } = useVeylixStream(LIVE_WS_URL);

  const {
    micState,
    streamingState,
    diagnostics,
    errorMessage: micError,
    startMicrophone,
    stopMicrophone,
  } = useMicrophoneStream({
    onAudioChunk: sendAudioChunk,
    isWebSocketConnected: isConnected,
  });

  const handleStartMicrophone = useCallback(async () => {
    setEvalError(null);
    // If switching back from an evaluation mode, reconnect cleanly with system default context
    if (mode !== 'LIVE_MONITORING' || activeUrl !== LIVE_WS_URL) {
      setMode('LIVE_MONITORING');
      await connect(LIVE_WS_URL);
    } else {
      resetAnalysis();
    }
    await startMicrophone();
  }, [mode, activeUrl, connect, resetAnalysis, startMicrophone]);

  const { history: actionHistory, addEntry } = useActionHistory();

  const isStreaming = streamingState === 'ACTIVE';

  // — Eval audio streaming —
  const [isStreamingEval, setIsStreamingEval] = useState(false);

  const streamEvalAudio = useCallback(
    async (evalType: 'clone' | 'impostor' = 'clone') => {
      if (isStreamingEval) return;

      // Stop mic if active
      if (micState === 'ACTIVE') {
        stopMicrophone();
      }

      const targetUrl = evalType === 'clone' ? CLONE_EVAL_WS_URL : IMPOSTOR_EVAL_WS_URL;
      const audioUrl = evalType === 'clone' ? '/eval_audio.wav' : '/impostor_eval.wav';
      const nextMode: MonitoringMode =
        evalType === 'clone' ? 'AUTHORIZED_EVALUATION' : 'HUMAN_IMPOSTOR_EVALUATION';

      setEvalError(null);
      setIsStreamingEval(true);

      try {
        const response = await fetch(audioUrl);
        const contentType = (response.headers.get('content-type') || '').toLowerCase();
        if (!response.ok || contentType.includes('text/html')) {
          throw new Error(
            `Evaluation sample (${audioUrl}) is not bundled in this repository. Use live microphone monitoring or place local WAV samples under frontend/public/ for local testing.`
          );
        }

        const arrayBuffer = await response.arrayBuffer();
        const AudioCtxClass =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const audioCtx = new AudioCtxClass({ sampleRate: 16000 });
        try {
          const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
          setMode(nextMode);
          await connect(targetUrl);

          const channelData = audioBuffer.getChannelData(0);
          const chunkSize = 16000;
          for (let offset = 0; offset < channelData.length; offset += chunkSize) {
            const slice = channelData.slice(offset, offset + chunkSize);
            if (slice.length === 0) continue;
            sendAudioChunk(slice.buffer);
            await new Promise((r) => setTimeout(r, 450));
          }
        } finally {
          await audioCtx.close();
        }
      } catch (e) {
        const message =
          e instanceof Error
            ? e.message
            : `Unable to load evaluation audio sample (${audioUrl}).`;
        console.error('Error streaming eval audio:', e);
        setEvalError(message);
      } finally {
        setIsStreamingEval(false);
      }
    },
    [isStreamingEval, micState, stopMicrophone, connect, sendAudioChunk],
  );

  // — Alert state —
  const [showVerifyModal, setShowVerifyModal] = useState(false);
  const [showEscalateModal, setShowEscalateModal] = useState(false);
  const [verifiedSeq, setVerifiedSeq] = useState<number | null>(null);
  const [preventedSeq, setPreventedSeq] = useState<number | null>(null);

  const verifiedCompleted = latestAnalysis !== null && verifiedSeq === latestAnalysis.sequence;
  const preventCompleted = latestAnalysis !== null && preventedSeq === latestAnalysis.sequence;

  // Track previous analysis sequence to log only NEW alerts
  const prevAlertSeqRef = useRef<number | null>(null);
  useEffect(() => {
    if (!latestAnalysis) return;
    const level = extractRiskLevel(latestAnalysis);
    const seq = latestAnalysis.sequence;
    if ((level === 'HIGH' || level === 'CRITICAL') && prevAlertSeqRef.current !== seq) {
      prevAlertSeqRef.current = seq;
      addEntry(
        level === 'CRITICAL' ? 'CRITICAL_ALERT' : 'HIGH_ALERT',
        `${level} ALERT`,
        `Detection triggered — Score: ${Math.round(latestAnalysis.risk.score ?? latestAnalysis.risk.risk_score ?? 0)}/100 @ seq #${seq}`,
      );
    }
  }, [latestAnalysis, addEntry]);

  // — Workflow step derived purely from real analysis state —
  const workflowStep = (() => {
    if (!latestAnalysis) return 'detect' as const;
    const level = extractRiskLevel(latestAnalysis);
    if (level === 'LOW') return 'detect' as const;
    if (level === 'MEDIUM') return 'assess' as const;
    if (level === 'HIGH') return 'alert' as const;
    return 'alert' as const; // CRITICAL stays at alert until verify/prevent clicked
  })();

  const handleVerifyCaller = useCallback(() => {
    setShowVerifyModal(true);
    addEntry('VERIFY_CALLER', 'VERIFY CALLER', 'Verification workflow opened');
  }, [addEntry]);

  const handleEscalateIncident = useCallback(() => {
    setShowEscalateModal(true);
    addEntry(
      'ESCALATE_INCIDENT',
      'ESCALATE INCIDENT',
      `Demo incident record created — Seq #${latestAnalysis?.sequence ?? '?'}`,
    );
  }, [addEntry, latestAnalysis]);

  const handleAlertCollapse = useCallback((collapsed: boolean) => {
    if (collapsed) addEntry('ALERT_COLLAPSED', 'ALERT COLLAPSED', 'Security alert details hidden');
  }, [addEntry]);

  // window.__veylix (and __voxshield alias) for authorized console testing
  useEffect(() => {
    if (typeof window !== 'undefined') {
      const testBridge = {
        streamEvalAudio,
        sendAudioChunk,
        isConnected,
        analysisHistory,
        latestAnalysis,
      };
      (window as unknown as { __veylix?: unknown; __voxshield?: unknown }).__veylix = testBridge;
      (window as unknown as { __veylix?: unknown; __voxshield?: unknown }).__voxshield = testBridge;
    }
  }, [streamEvalAudio, sendAudioChunk, isConnected, analysisHistory, latestAnalysis]);

  const handleToggleConnection = () => {
    if (connectionState === 'CONNECTED' || connectionState === 'CONNECTING') {
      stopMicrophone();
      disconnect();
    } else {
      const target =
        mode === 'AUTHORIZED_EVALUATION'
          ? CLONE_EVAL_WS_URL
          : mode === 'HUMAN_IMPOSTOR_EVALUATION'
          ? IMPOSTOR_EVAL_WS_URL
          : LIVE_WS_URL;
      connect(target);
    }
  };

  // Header visuals - Security UI Rule: LIVE only when connected AND audio streaming is active
  const isAudioActive = isStreaming || isStreamingEval;

  const headerDotColor = (() => {
    if (connectionState === 'ERROR') return '#ef4444';
    if (connectionState === 'CONNECTING') return '#f59e0b';
    if (connectionState === 'DISCONNECTED') return '#64748b';
    if (mode === 'AUTHORIZED_EVALUATION') return '#a855f7';
    if (mode === 'HUMAN_IMPOSTOR_EVALUATION') return '#f59e0b';
    return isAudioActive ? '#10b981' : '#38bdf8';
  })();

  const headerStatus = (() => {
    if (connectionState === 'ERROR') return 'ERROR';
    if (connectionState === 'CONNECTING') return 'CONNECTING';
    if (connectionState === 'DISCONNECTED') return 'OFFLINE';
    if (mode === 'AUTHORIZED_EVALUATION') return 'AUTHORIZED EVALUATION';
    if (mode === 'HUMAN_IMPOSTOR_EVALUATION') return 'HUMAN IMPOSTOR EVAL';
    return 'LIVE MONITORING';
  })();

  const currentContextRisk = (() => {
    if (latestAnalysis?.context_risk !== undefined) return latestAnalysis.context_risk;
    if (mode === 'AUTHORIZED_EVALUATION') return 0.8;
    if (mode === 'HUMAN_IMPOSTOR_EVALUATION') return 0.5;
    return 0.0;
  })();

  const errorMsg = micError || wsError || evalError;

  const latestLevel = latestAnalysis ? extractRiskLevel(latestAnalysis) : null;
  const isHighThreat = latestLevel === 'HIGH' || latestLevel === 'CRITICAL';

  return (
    <div className="vox-root">
      {/* HEADER */}
      <header className="vox-header">
        <div className="brand-wrap">
          <div className="brand-icon">
            <Shield size={26} className="shield-icon" />
          </div>
          <div className="brand-text">
            <span className="brand-title">VEYLIX</span>
            <span className="brand-sub">AI Voice Security Monitor</span>
          </div>
        </div>

        <div className="header-center">
          <LiveAnalysisStatus
            latest={latestAnalysis}
            connectionState={connectionState}
            micState={micState}
            isStreaming={isStreaming}
            isStreamingEval={isStreamingEval}
            mode={mode}
            noSpeechCount={noSpeechCount}
          />
        </div>

        <div className="header-right">
          <div className="header-live-indicator">
            <span
              className="header-dot"
              style={{
                backgroundColor: headerDotColor,
                boxShadow:
                  connectionState === 'CONNECTED' ? `0 0 8px ${headerDotColor}` : 'none',
              }}
            />
            <span className="header-live-label" style={{ color: headerDotColor }}>
              {headerStatus}
            </span>
          </div>

          <div className="header-controls">
            <button
              type="button"
              className={`btn-icon ${isConnected ? 'btn-icon-danger' : 'btn-icon-primary'}`}
              onClick={handleToggleConnection}
              disabled={connectionState === 'CONNECTING'}
              title={isConnected ? 'Disconnect from backend' : 'Connect to backend'}
              aria-label={isConnected ? 'Disconnect' : 'Connect'}
            >
              {isConnected ? <WifiOff size={16} /> : <Wifi size={16} />}
            </button>

            {connectionState === 'ERROR' && (
              <button
                type="button"
                className="btn-icon btn-icon-secondary"
                onClick={() =>
                  connect(
                    mode === 'AUTHORIZED_EVALUATION'
                      ? CLONE_EVAL_WS_URL
                      : mode === 'HUMAN_IMPOSTOR_EVALUATION'
                      ? IMPOSTOR_EVAL_WS_URL
                      : LIVE_WS_URL,
                  )
                }
                title="Retry connection"
                aria-label="Retry connection"
              >
                <RefreshCw size={16} />
              </button>
            )}

            {/* AI Clone Eval Button */}
            <button
              type="button"
              id="btn-stream-eval"
              className={`btn-eval ${isStreamingEval && mode === 'AUTHORIZED_EVALUATION' ? 'btn-eval-active' : ''}`}
              onClick={() => streamEvalAudio('clone')}
              disabled={isStreamingEval}
              title={
                isStreamingEval
                  ? 'Streaming Authorized Evaluation Sample...'
                  : 'Stream local evaluation sample (/eval_audio.wav if present locally)'
              }
              aria-label="Run Authorized Evaluation Sample"
            >
              <Play size={13} className={isStreamingEval && mode === 'AUTHORIZED_EVALUATION' ? 'spinning' : ''} aria-hidden="true" />
              <span>{isStreamingEval && mode === 'AUTHORIZED_EVALUATION' ? 'Evaluating Clone…' : 'Run Evaluation Sample'}</span>
            </button>

            {/* Human Impostor Eval Button */}
            <button
              type="button"
              id="btn-stream-impostor"
              className={`btn-eval btn-eval-impostor ${isStreamingEval && mode === 'HUMAN_IMPOSTOR_EVALUATION' ? 'btn-eval-active' : ''}`}
              onClick={() => streamEvalAudio('impostor')}
              disabled={isStreamingEval}
              title={
                isStreamingEval
                  ? 'Streaming Human Impostor Evaluation Sample...'
                  : 'Stream local impostor sample (/impostor_eval.wav if present locally)'
              }
              aria-label="Run Human Impostor Evaluation Sample"
            >
              <Play size={13} className={isStreamingEval && mode === 'HUMAN_IMPOSTOR_EVALUATION' ? 'spinning' : ''} aria-hidden="true" />
              <span>{isStreamingEval && mode === 'HUMAN_IMPOSTOR_EVALUATION' ? 'Evaluating Impostor…' : 'Impostor Eval'}</span>
            </button>

            {micState !== 'ACTIVE' ? (
              <button
                type="button"
                id="btn-start-mic"
                className={`btn-icon ${!isConnected ? 'btn-icon-disabled' : 'btn-icon-green'}`}
                onClick={handleStartMicrophone}
                disabled={!isConnected || micState === 'STARTING'}
                title="Start microphone"
                aria-label="Start microphone"
              >
                <Mic size={16} />
              </button>
            ) : (
              <button
                type="button"
                id="btn-stop-mic"
                className="btn-icon btn-icon-danger"
                onClick={stopMicrophone}
                title="Stop microphone"
                aria-label="Stop microphone"
              >
                <MicOff size={16} />
              </button>
            )}
          </div>
        </div>
      </header>

      {/* ERROR BANNER */}
      {errorMsg && (
        <div className="error-banner-global" role="alert">
          <AlertCircle size={16} />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* HISTORICAL WARNING */}
      {connectionState !== 'CONNECTED' && latestAnalysis && (
        <div className="info-banner-global">
          Displaying historical analysis data — stream is {connectionState === 'ERROR' ? 'in an error state' : 'offline'}.
        </div>
      )}

      {/* SECURITY ALERT — pinned above grid for HIGH/CRITICAL */}
      {isHighThreat && (
        <div className="alert-zone" role="region" aria-label="Security Alert Zone">
          <SecurityAlert
            latest={latestAnalysis}
            onVerifyCaller={handleVerifyCaller}
            onEscalateIncident={handleEscalateIncident}
            onCollapse={handleAlertCollapse}
          />
        </div>
      )}

      {/* MAIN GRID */}
      <main className={`vox-grid ${isHighThreat ? 'vox-grid-alert' : ''}`}>
        {/* Row 1: Risk + Session */}
        <div className="grid-area-risk">
          <CurrentRiskCard
            latest={latestAnalysis}
            isConnected={isConnected}
            isStreaming={isStreaming}
          />
        </div>

        <div className="grid-area-session">
          <SessionStatus
            connectionState={connectionState}
            status={status}
            analysisCount={analysisCount}
            micState={micState}
            isStreaming={isStreaming}
            totalBytesSent={diagnostics?.totalBytesSent ?? 0}
            mode={mode}
            contextRisk={currentContextRisk}
            noSpeechCount={noSpeechCount}
          />
        </div>

        {/* Row 2: AI Analysis + Speaker Verification */}
        <div className="grid-area-ai">
          <AIAnalysisCard latest={latestAnalysis} />
        </div>

        <div className="grid-area-speaker">
          <SpeakerVerificationCard latest={latestAnalysis} />
        </div>

        {/* Row 3: Threat Indicators + Recommended Action */}
        <div className="grid-area-threats">
          <ThreatIndicators latest={latestAnalysis} />
        </div>

        <div className="grid-area-action">
          <RecommendedAction latest={latestAnalysis} />
        </div>

        {/* Row 4: Incident Summary + Prevention Workflow (shown when there's any analysis) */}
        {latestAnalysis && (
          <>
            <div className="grid-area-incident">
              <IncidentSummary latest={latestAnalysis} />
            </div>
            <div className="grid-area-workflow">
              <PreventionWorkflow
                activeStep={workflowStep}
                verifiedCompleted={verifiedCompleted}
                preventCompleted={preventCompleted}
                isHighThreat={isHighThreat}
              />
            </div>
          </>
        )}

        {/* Row 5: Risk Timeline (full width) */}
        <div className="grid-area-trend">
          <RiskTrend history={analysisHistory} isConnected={isConnected} />
        </div>

        {/* Row 6: Action History (full width) */}
        {actionHistory.length > 0 && (
          <div className="grid-area-actions">
            <ActionHistoryPanel history={actionHistory} />
          </div>
        )}
      </main>

      {/* FOOTER */}
      <footer className="vox-footer">
        <span>VEYLIX Prototype — AI Voice Impersonation Defense</span>
        <span>AASIST Anti-Spoof · Resemblyzer Biometrics · Multi-Signal Fusion Engine</span>
      </footer>

      {/* MODALS */}
      {showVerifyModal && (
        <VerifyCallerModal
          onClose={() => {
            setShowVerifyModal(false);
            setVerifiedSeq(latestAnalysis?.sequence ?? null);
          }}
        />
      )}
      {showEscalateModal && (
        <EscalateModal
          latest={latestAnalysis}
          onClose={() => {
            setShowEscalateModal(false);
            setPreventedSeq(latestAnalysis?.sequence ?? null);
          }}
        />
      )}
    </div>
  );
}

export default App;
