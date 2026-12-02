/**
 * VEYLIX AudioWorklet Processor
 * Converts microphone input (typically 44.1kHz or 48kHz) to:
 * - 16,000 Hz
 * - Mono (channel averaging)
 * - Float32 PCM
 * 
 * Uses an anti-aliasing box-integration resampler and emits
 * chunks of 2048 samples (~128ms) as binary ArrayBuffers.
 */
class VeylixAudioProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();

    this.targetSampleRate =
      (options && options.processorOptions && options.processorOptions.targetSampleRate) || 16000;
    this.sourceSampleRate = sampleRate; // global sampleRate in AudioWorkletGlobalScope
    this.ratio = this.sourceSampleRate / this.targetSampleRate;

    // 2048 samples at 16kHz = 128ms
    this.chunkSize = 2048;
    this.outputBuffer = new Float32Array(this.chunkSize);
    this.outputIndex = 0;

    // Retained unprocessed tail of input samples across process() calls
    this.inputTail = new Float32Array(0);
    this.cursor = 0.0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const numChannels = input.length;
    const numSamples = input[0].length;
    if (numSamples === 0) {
      return true;
    }

    // 1. Downmix to mono float32
    let mono;
    if (numChannels === 1) {
      mono = input[0];
    } else {
      mono = new Float32Array(numSamples);
      for (let i = 0; i < numSamples; i++) {
        let sum = 0;
        for (let ch = 0; ch < numChannels; ch++) {
          sum += input[ch][i];
        }
        mono[i] = sum / numChannels;
      }
    }

    // 2. Concatenate with tail from previous block
    const totalInputLength = this.inputTail.length + numSamples;
    const fullInput = new Float32Array(totalInputLength);
    fullInput.set(this.inputTail, 0);
    fullInput.set(mono, this.inputTail.length);

    // 3. Resample using weighted interval integration (anti-aliasing)
    while (this.cursor + this.ratio <= totalInputLength) {
      const s = this.cursor;
      const e = s + this.ratio;
      const i0 = Math.floor(s);
      const i1 = Math.floor(e);

      let sum = 0;
      if (i0 === i1) {
        sum = (e - s) * fullInput[i0];
      } else {
        sum += (i0 + 1 - s) * fullInput[i0];
        for (let k = i0 + 1; k < i1; k++) {
          sum += fullInput[k];
        }
        if (i1 < totalInputLength) {
          sum += (e - i1) * fullInput[i1];
        }
      }

      this.outputBuffer[this.outputIndex++] = sum / this.ratio;
      this.cursor += this.ratio;

      if (this.outputIndex >= this.chunkSize) {
        // Transfer ArrayBuffer ownership to main thread
        this.port.postMessage(this.outputBuffer.buffer, [this.outputBuffer.buffer]);
        this.outputBuffer = new Float32Array(this.chunkSize);
        this.outputIndex = 0;
      }
    }

    // 4. Retain leftover input samples for next process() invocation
    const shift = Math.floor(this.cursor);
    this.inputTail = fullInput.slice(shift);
    this.cursor -= shift;

    return true;
  }
}

registerProcessor('veylix-audio-processor', VeylixAudioProcessor);
// Compatibility alias
registerProcessor('voxshield-audio-processor', VeylixAudioProcessor);
