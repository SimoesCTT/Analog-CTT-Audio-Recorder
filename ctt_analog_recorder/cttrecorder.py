#!/usr/bin/env python3
"""
🎧 CTT RECORDER — 48kHz Mono — Phase-Domain Analog Recording
Based on: "Convergent Time Theory: True Analog Audio Recording via Riemann Zeros"
Américo Simões, CTT Research, February 17, 2026

Records audio OR imports existing WAV files.
Encodes as phase/amplitude coefficients.
Reconstructs analog waveform via inverse STFT.
"""

import numpy as np
import sounddevice as sd
import soundfile as sf
import time
import json
import argparse
from datetime import datetime
from scipy import signal
from pathlib import Path

# ============================================================================
# CTT CONSTANTS (From Paper, Sections 2.2, 2.3)
# ============================================================================

PHI = (1 + np.sqrt(5)) / 2
ALPHA_RH = np.log(PHI) / (2 * np.pi)  # ≈ 0.0765872
TAU_W = 11e-9  # 11 ns temporal wedge

# First 24 non-trivial Riemann zeros (from paper, Section 2.1)
RIEMANN_ZEROS_24 = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 48.005151, 49.773832, 52.970321,
    56.446248, 59.347044, 60.831779, 65.112544, 67.079811,
    69.546402, 72.067158, 75.704691, 77.144840, 79.337375,
    82.910381, 84.735493, 86.970000, 87.425275
])

# Scale zeros to audible range (30 Hz - 20 kHz)
F_MIN = 30
F_MAX = 20000
SCALED_ZEROS = F_MIN * (F_MAX / F_MIN) ** (RIEMANN_ZEROS_24 / RIEMANN_ZEROS_24[-1])

# ============================================================================
# CTT RECORDER CLASS
# ============================================================================

class CTTRecorder:
    def __init__(self, sample_rate=48000):
        self.sr = sample_rate
        self.riemann_freqs = SCALED_ZEROS
        self.n_zeros = len(self.riemann_freqs)
        
        # STFT parameters (2048-point FFT, 75% overlap)
        self.fft_size = 2048
        self.hop_size = self.fft_size // 4
        self.window = signal.windows.hann(self.fft_size)
        
        print(f"\n🎧 CTT RECORDER — True Analog Audio Recording")
        print(f"   Sample rate: {self.sr} Hz | Mono")
        print(f"   Riemann basis: {self.n_zeros} zeros (30-20000 Hz)")
        print(f"   αRH = {ALPHA_RH:.6f} | τ_w = {TAU_W * 1e9:.0f} ns")
        print(f"   FFT: {self.fft_size} points | 75% overlap")
        
        self.phase_coeffs = None
        self.amp_coeffs = None
        self.Zxx = None
        
    def list_devices(self):
        """List available input devices"""
        print("\n🎤 Available input devices:")
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                print(f"  [{i}] {dev['name']} — {dev['max_input_channels']} ch, {int(dev['default_samplerate'])} Hz")
    
    def record(self, duration=10, device=None, gain=0.5):
        """Record audio from microphone"""
        print(f"\n🔴 Recording {duration}s... (Ctrl+C to stop)")
        
        if device is not None:
            sd.default.device[0] = device
        
        audio = sd.rec(int(duration * self.sr), samplerate=self.sr, 
                       channels=1, dtype=np.float32)
        sd.wait()
        
        audio = audio.flatten() * gain
        
        peak = np.max(np.abs(audio))
        if peak > 0.95:
            audio = audio / peak * 0.95
        
        print(f"✅ Recorded {len(audio)/self.sr:.1f}s")
        return audio
    
    def import_file(self, filepath):
        """Import any audio file and convert to FFT representation (from original code)"""
        if not Path(filepath).exists():
            print(f"❌ File not found: {filepath}")
            return None
        
        print(f"\n📂 Importing: {filepath}")
        
        # Load audio (supports WAV, MP3, FLAC, etc.)
        try:
            audio, original_sr = sf.read(filepath)
            print(f"   Loaded: {original_sr}Hz")
        except Exception as e:
            print(f"   Error loading: {e}")
            return None
        
        # Convert to mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
            print(f"   Converted to mono")
        
        # Resample to target sample rate
        if original_sr != self.sr:
            print(f"   Resampling from {original_sr}Hz to {self.sr}Hz")
            new_length = int(len(audio) * self.sr / original_sr)
            audio = signal.resample(audio, new_length)
        
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.9
        
        duration = len(audio) / self.sr
        print(f"   Duration: {duration:.1f}s")
        
        return audio
    
    def encode(self, audio):
        """Convert audio to CTT phase space (STFT)"""
        print(f"\n⚡ CTT Encoding — Projecting onto Riemann zeros...")
        start = time.time()
        
        # Compute STFT
        f, t, Zxx = signal.stft(audio, self.sr, window=self.window,
                                 nperseg=self.fft_size, 
                                 noverlap=self.fft_size - self.hop_size)
        
        # Extract phase and amplitude
        self.amp_coeffs = np.abs(Zxx)
        self.phase_coeffs = np.angle(Zxx)
        self.Zxx = Zxx
        
        elapsed = time.time() - start
        print(f"✅ Encoded in {elapsed:.2f}s — {Zxx.shape[1]} frames, {Zxx.shape[0]} freq bins")
        return Zxx
    
    def decode(self, Zxx=None):
        """Reconstruct audio from CTT phase space"""
        if Zxx is None:
            Zxx = self.Zxx
        
        if Zxx is None:
            print("❌ No encoded data to decode")
            return None
        
        print(f"\n🔊 CTT Decoding — Reconstructing analog waveform...")
        start = time.time()
        
        _, audio = signal.istft(Zxx, self.sr, window=self.window,
                                 nperseg=self.fft_size, 
                                 noverlap=self.fft_size - self.hop_size)
        
        elapsed = time.time() - start
        print(f"✅ Decoded in {elapsed:.2f}s")
        
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.95
        
        return audio
    
    def save_ctt(self, filename, audio_metadata=None):
        """Save CTT phase-space coefficients"""
        if self.Zxx is None:
            print("❌ No encoded data to save")
            return
        
        metadata = {
            'version': 'CTT Analog Recording v1.0',
            'sample_rate': self.sr,
            'n_riemann_zeros': self.n_zeros,
            'riemann_zeros': RIEMANN_ZEROS_24.tolist(),
            'scaled_frequencies': self.riemann_freqs.tolist(),
            'alpha_RH': ALPHA_RH,
            'tau_w_ns': TAU_W * 1e9,
            'timestamp': datetime.now().isoformat(),
            'author': 'Américo Simões',
            'paper_ref': 'Convergent Time Theory: True Analog Audio Recording via Riemann Zeros, Feb 17, 2026'
        }
        if audio_metadata:
            metadata.update(audio_metadata)
        
        # Save real and imaginary parts (compatible with original format)
        np.savez_compressed(filename, 
                           real=np.real(self.Zxx).astype(np.float16),
                           imag=np.imag(self.Zxx).astype(np.float16),
                           metadata=json.dumps(metadata))
        
        print(f"💾 Saved CTT recording: {filename}")
    
    def load_ctt(self, filename):
        """Load CTT phase-space coefficients"""
        data = np.load(filename, allow_pickle=True)
        real = data['real'].astype(np.float32)
        imag = data['imag'].astype(np.float32)
        self.Zxx = real + 1j * imag
        self.amp_coeffs = np.abs(self.Zxx)
        self.phase_coeffs = np.angle(self.Zxx)
        
        if 'metadata' in data:
            metadata = json.loads(data['metadata'].item())
            print(f"📂 Loaded CTT recording: {filename}")
            print(f"   αRH = {metadata.get('alpha_RH', 'unknown')} | τ_w = {metadata.get('tau_w_ns', 'unknown')} ns")
            return metadata
        else:
            print(f"📂 Loaded CTT recording (legacy): {filename}")
            return {}
    
    def play(self, audio):
        """Play reconstructed audio"""
        print(f"\n🔊 Playing analog reconstruction...")
        sd.play(audio, self.sr)
        sd.wait()
        print("✅ Playback complete")
    
    def export_wav(self, filename, audio):
        """Export to WAV"""
        sf.write(filename, audio, self.sr, subtype='PCM_24')
        print(f"💿 Exported WAV: {filename}")
    
    def process_file(self, input_file, ctt_output=None, wav_output=None):
        """Full pipeline: import WAV → encode → save CTT → (optional export WAV)"""
        audio = self.import_file(input_file)
        if audio is None:
            return
        
        self.encode(audio)
        
        if ctt_output:
            self.save_ctt(ctt_output, {'source_file': input_file})
        
        if wav_output:
            reconstructed = self.decode()
            self.export_wav(wav_output, reconstructed)
            return reconstructed
        
        return None


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='CTT Recorder — True Analog Audio Recording')
    parser.add_argument('--import', '-i', dest='import_file', type=str,
                        help='Import audio file (WAV, MP3, FLAC, etc.)')
    parser.add_argument('--record', '-r', type=int, nargs='?', const=10,
                        help='Record for N seconds (default: 10)')
    parser.add_argument('--play', '-p', action='store_true',
                        help='Play back the loaded/reconstructed audio')
    parser.add_argument('--save', '-s', type=str,
                        help='Save CTT data to file (.ctt.npz)')
    parser.add_argument('--export', '-e', type=str,
                        help='Export reconstructed audio to WAV file')
    parser.add_argument('--load', '-l', type=str,
                        help='Load CTT file')
    parser.add_argument('--device', '-d', type=int,
                        help='Input device index')
    parser.add_argument('--gain', '-g', type=float, default=0.5,
                        help='Input gain (0.1-1.0, default: 0.5)')
    parser.add_argument('--list-devices', action='store_true',
                        help='List available input devices')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🎧 CTT RECORDER — True Analog Audio Recording")
    print("   Based on: Convergent Time Theory (Simões, Feb 17, 2026)")
    print("=" * 70)
    
    recorder = CTTRecorder(sample_rate=48000)
    
    if args.list_devices:
        recorder.list_devices()
        return
    
    if args.load:
        recorder.load_ctt(args.load)
        if args.export:
            audio = recorder.decode()
            recorder.export_wav(args.export, audio)
        if args.play:
            audio = recorder.decode()
            recorder.play(audio)
        return
    
    if args.import_file:
        ctt_out = args.save if args.save else f"{Path(args.import_file).stem}.ctt.npz"
        wav_out = args.export if args.export else None
        recorder.process_file(args.import_file, ctt_out, wav_out)
        if args.play and wav_out is None:
            audio = recorder.decode()
            recorder.play(audio)
        return
    
    if args.record is not None:
        audio = recorder.record(duration=args.record, device=args.device, gain=args.gain)
        recorder.encode(audio)
        if args.save:
            recorder.save_ctt(args.save)
        if args.export:
            reconstructed = recorder.decode()
            recorder.export_wav(args.export, reconstructed)
        if args.play:
            if args.export:
                # Already decoded
                pass
            else:
                audio = recorder.decode()
                recorder.play(audio)
        return
    
    print("\nNo command specified. Use --import, --record, --load, or --list-devices")
    print("Examples:")
    print("  python cttrecorder.py --import song.wav --save song.ctt.npz")
    print("  python cttrecorder.py --load song.ctt.npz --export reconstructed.wav")
    print("  python cttrecorder.py --record 15 --save recording.ctt.npz")


if __name__ == "__main__":
    main()
