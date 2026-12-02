import type { AudioDiagnostics, MicrophoneState } from '../types/audio';

export interface AudioStreamOptions {
  onAudioChunk?: (chunk: ArrayBuffer) => void;
  onStateChange?: (state: MicrophoneState) => void;
  onError?: (errorMessage: string) => void;
  onDiagnostics?: (diagnostics: AudioDiagnostics) => void;
}

export class AudioStreamManager {
  private mediaStream: MediaStream | null = null;
  private audioContext: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private muteGainNode: GainNode | null = null;

  private state: MicrophoneState = 'OFF';
  private onAudioChunk?: (chunk: ArrayBuffer) => void;
  private onStateChange?: (state: MicrophoneState) => void;
  private onError?: (errorMessage: string) => void;
  private onDiagnostics?: (diagnostics: AudioDiagnostics) => void;

  private chunksSent = 0;
  private totalBytesSent = 0;
  private inputSampleRate = 0;
  private readonly targetSampleRate = 16000;

  constructor(options: AudioStreamOptions = {}) {
    this.onAudioChunk = options.onAudioChunk;
    this.onStateChange = options.onStateChange;
    this.onError = options.onError;
    this.onDiagnostics = options.onDiagnostics;
  }

  public getState(): MicrophoneState {
    return this.state;
  }

  public async start(): Promise<void> {
    if (this.state === 'STARTING' || this.state === 'ACTIVE') {
      return;
    }

    this.updateState('STARTING');
    this.chunksSent = 0;
    this.totalBytesSent = 0;

    // 1. Verify Browser Support
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = 'Your browser does not support audio capture (navigator.mediaDevices.getUserMedia is unavailable).';
      this.handleFailure(err);
      return;
    }

    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioContextClass) {
      const err = 'Your browser does not support the Web Audio API (AudioContext is unavailable).';
      this.handleFailure(err);
      return;
    }

    try {
      // 2. Request Microphone Access
      // autoGainControl: true enables standard browser AGC so conversational laptop mic
      // speech reaches target AASIST dynamic range (RMS ~0.03-0.10) instead of being blocked.
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      this.mediaStream = stream;

      // Handle track stop from external browser controls
      stream.getAudioTracks().forEach((track) => {
        track.onended = () => {
          this.stop();
        };
      });

      // 3. Initialize AudioContext
      const ctx = new AudioContextClass();
      this.audioContext = ctx;

      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      this.inputSampleRate = ctx.sampleRate;
      const downsampleRatio = ctx.sampleRate / this.targetSampleRate;
      console.info(
        `[AudioStreamManager] AudioContext initialized at ${ctx.sampleRate} Hz. ` +
        `Target: ${this.targetSampleRate} Hz (worklet downsample ratio: ${downsampleRatio.toFixed(2)}).`
      );

      // 4. Load AudioWorklet Processor Module
      try {
        await ctx.audioWorklet.addModule('/audio-processor.js');
      } catch (workletErr) {
        throw new Error(
          `Failed to load AudioWorklet module (/audio-processor.js): ${
            workletErr instanceof Error ? workletErr.message : String(workletErr)
          }`,
          { cause: workletErr }
        );
      }

      // 5. Build Audio Graph
      this.sourceNode = ctx.createMediaStreamSource(stream);
      this.workletNode = new AudioWorkletNode(ctx, 'veylix-audio-processor', {
        processorOptions: {
          targetSampleRate: this.targetSampleRate,
        },
      });

      // Mute gain node connected to destination to ensure active clocking without audio feedback
      this.muteGainNode = ctx.createGain();
      this.muteGainNode.gain.setValueAtTime(0, ctx.currentTime);

      this.sourceNode.connect(this.workletNode);
      this.workletNode.connect(this.muteGainNode);
      this.muteGainNode.connect(ctx.destination);

      // 6. Worklet Message Handler for 16kHz Float32 PCM Chunks
      this.workletNode.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
        const chunk = event.data;
        if (!chunk || chunk.byteLength === 0) {
          return;
        }

        this.chunksSent += 1;
        this.totalBytesSent += chunk.byteLength;

        if (this.onAudioChunk) {
          this.onAudioChunk(chunk);
        }

        this.emitDiagnostics();
      };

      this.updateState('ACTIVE');
      this.emitDiagnostics();
    } catch (err) {
      let message = 'Microphone access failed.';
      if (err instanceof DOMException) {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          message = 'Microphone permission denied by user or browser policy.';
        } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
          message = 'No microphone device found on this system.';
        } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
          message = 'Microphone hardware is busy or in use by another application.';
        } else {
          message = `Microphone error (${err.name}): ${err.message}`;
        }
      } else if (err instanceof Error) {
        message = err.message;
      }
      this.handleFailure(message);
    }
  }

  public stop(): void {
    if (this.state === 'OFF') {
      return;
    }

    // 1. Stop all media tracks
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => {
        track.stop();
        track.onended = null;
      });
      this.mediaStream = null;
    }

    // 2. Disconnect nodes
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }

    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }

    if (this.muteGainNode) {
      this.muteGainNode.disconnect();
      this.muteGainNode = null;
    }

    // 3. Close AudioContext
    if (this.audioContext) {
      if (this.audioContext.state !== 'closed') {
        this.audioContext.close().catch((e) => console.warn('Error closing AudioContext:', e));
      }
      this.audioContext = null;
    }

    this.updateState('OFF');
  }

  private handleFailure(errorMessage: string): void {
    this.stop();
    this.updateState('ERROR');
    if (this.onError) {
      this.onError(errorMessage);
    }
  }

  private updateState(newState: MicrophoneState): void {
    if (this.state !== newState) {
      this.state = newState;
      if (this.onStateChange) {
        const cb = this.onStateChange;
        queueMicrotask(() => cb(newState));
      }
    }
  }

  private emitDiagnostics(): void {
    if (this.onDiagnostics) {
      const cb = this.onDiagnostics;
      const diag: AudioDiagnostics = {
        inputSampleRate: this.inputSampleRate,
        outputSampleRate: this.targetSampleRate,
        channels: 1,
        sampleFormat: 'Float32 PCM',
        chunksSent: this.chunksSent,
        totalBytesSent: this.totalBytesSent,
      };
      queueMicrotask(() => cb(diag));
    }
  }
}
