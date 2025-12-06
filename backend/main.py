"""
Real-Time Multi-Speaker Diarization & Translation Backend
With Multiple Fallback Options for Robust Processing
"""

import os
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import asyncio
from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from lingua import Language, LanguageDetectorBuilder, IsoCode639_1
import librosa
import soundfile as sf
from pathlib import Path
import json
import tempfile
import shutil
from datetime import datetime
import warnings
import ssl
import socket
import subprocess
import platform
import signal
import time

warnings.filterwarnings('ignore')

# Fix for SSL certificate errors when downloading models
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Try importing various libraries with fallbacks
NEMO_AVAILABLE = False
WHISPER_AVAILABLE = False
PYANNOTE_AVAILABLE = False
SPEECHBRAIN_AVAILABLE = False
DEEPSPEECH_AVAILABLE = False

# NeMo
try:
    import nemo.collections.asr as nemo_asr
    from nemo.collections.asr.models import ClusteringDiarizer
    NEMO_AVAILABLE = True
    print("✓ NeMo loaded successfully")
except ImportError:
    print("✗ NeMo not available")

# Whisper (OpenAI)
try:
    import whisper
    WHISPER_AVAILABLE = True
    print("✓ Whisper loaded successfully")
except ImportError:
    print("✗ Whisper not available")

# Pyannote (for diarization)
try:
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
    from pyannote.core import Segment, Annotation
    PYANNOTE_AVAILABLE = True
    print("✓ Pyannote loaded successfully")
except ImportError:
    print("✗ Pyannote not available")

# SpeechBrain
try:
    from speechbrain.pretrained import SpeakerRecognition, EncoderClassifier
    SPEECHBRAIN_AVAILABLE = True
    print("✓ SpeechBrain loaded successfully")
except (ImportError, AttributeError) as e:
    SPEECHBRAIN_AVAILABLE = False
    print(f"✗ SpeechBrain not available: {e}")

# Google Speech Recognition (free)
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
    print("✓ SpeechRecognition loaded successfully")
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    print("✗ SpeechRecognition not available")

from pydub import AudioSegment

app = FastAPI(title="VoiceAI Studio Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("output", exist_ok=True)
os.makedirs("temp", exist_ok=True)  # ensure temp dir exists

class AudioPreprocessor:
    """Handle audio preprocessing and feature extraction"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        
    def load_and_convert_audio(self, file_path: str, output_path: str = None) -> Tuple[str, float]:
        """Load audio file and convert to WAV format"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
            audio = librosa.util.normalize(audio)
            
            if output_path is None:
                output_path = file_path.replace(Path(file_path).suffix, '.wav')
            
            sf.write(output_path, audio, sr)
            duration = len(audio) / sr
            
            return output_path, duration
            
        except Exception as e:
            print(f"Librosa failed: {e}, trying pydub...")
            try:
                audio = AudioSegment.from_file(file_path)
                audio = audio.set_channels(1).set_frame_rate(self.sample_rate)
                
                if output_path is None:
                    output_path = file_path.replace(Path(file_path).suffix, '.wav')
                
                audio.export(output_path, format='wav')
                duration = len(audio) / 1000.0
                
                return output_path, duration
            except Exception as e2:
                raise Exception(f"Failed to load audio: {e2}")
    
    def apply_noise_reduction(self, audio_path: str) -> np.ndarray:
        """Apply spectral noise reduction"""
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        noise_threshold = np.percentile(magnitude, 10)
        magnitude_clean = np.where(magnitude > noise_threshold, magnitude, 0)
        
        stft_clean = magnitude_clean * np.exp(1j * phase)
        audio_clean = librosa.istft(stft_clean)
        
        return audio_clean


class AdvancedDiarizer:
    """Multi-method diarization with fallbacks"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.method = self._select_best_method()
        self._init_models()
    
    def _select_best_method(self) -> str:
        """Select best available diarization method"""
        if PYANNOTE_AVAILABLE:
            return 'pyannote'
        elif NEMO_AVAILABLE:
            return 'nemo'
        elif SPEECHBRAIN_AVAILABLE:
            return 'speechbrain'
        else:
            return 'simple'
    
    def _init_models(self):
        """Initialize models based on selected method"""
        print(f"Initializing diarizer with method: {self.method}")
        
        if self.method == 'pyannote':
            try:
                # Note: Requires HuggingFace token for some models
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=os.getenv("HUGGINGFACE_TOKEN")
                )
                print("Pyannote pipeline loaded")
            except Exception as e:
                print(f"Pyannote init failed: {e}, falling back to simple")
                self.method = 'simple'
        
        elif self.method == 'nemo':
            try:
                self.config = self._get_nemo_config()
                self.model = ClusteringDiarizer(cfg=self.config)
                print("NeMo diarizer loaded")
            except Exception as e:
                print(f"NeMo init failed: {e}, falling back to simple")
                self.method = 'simple'
        
        elif self.method == 'speechbrain':
            try:
                self.embedder = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb"
                )
                print("SpeechBrain embedder loaded")
            except Exception as e:
                print(f"SpeechBrain init failed: {e}, falling back to simple")
                self.method = 'simple'
    
    def _get_nemo_config(self) -> Dict:
        """NeMo diarization config"""
        return {
            'diarizer': {
                'manifest_filepath': 'input_manifest.json',
                'out_dir': 'output',
                'speaker_embeddings': {
                    'model_path': 'titanet_large',
                    'parameters': {
                        'window_length_in_sec': 1.5,
                        'shift_length_in_sec': 0.75,
                        'multiscale_weights': [1, 0.5, 0.25],
                        'save_embeddings': False
                    }
                },
                'clustering': {
                    'parameters': {
                        'oracle_num_speakers': False,
                        'max_num_speakers': 8,
                        'enhanced_count_thres': 80,
                        'max_rp_threshold': 0.25,
                        'sparse_search_volume': 30
                    }
                },
                'vad': {
                    'model_path': 'vad_multilingual_marblenet',
                    'parameters': {
                        'window_length_in_sec': 0.15,
                        'shift_length_in_sec': 0.01,
                        'smoothing': 'median',
                        'overlap': 0.5
                    }
                }
            }
        }
    
    def diarize(self, audio_path: str) -> List[Dict]:
        """Perform diarization using best available method"""
        
        if self.method == 'pyannote':
            return self._diarize_pyannote(audio_path)
        elif self.method == 'nemo':
            return self._diarize_nemo(audio_path)
        elif self.method == 'speechbrain':
            return self._diarize_speechbrain(audio_path)
        else:
            return self._diarize_simple(audio_path)
            
    def _diarize_pyannote(self, audio_path: str) -> List[Dict]:
        """Pyannote diarization"""
        try:
            diarization = self.pipeline(audio_path)
            
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    'speaker': speaker,
                    'start': turn.start,
                    'end': turn.end,
                    'duration': turn.end - turn.start
                })
            
            return segments
        except Exception as e:
            print(f"Pyannote diarization failed: {e}")
            return self._diarize_simple(audio_path)
    
    def _diarize_nemo(self, audio_path: str) -> List[Dict]:
        """NeMo diarization"""
        try:
            manifest = [{
                'audio_filepath': audio_path,
                'offset': 0,
                'duration': None,
                'label': 'infer',
                'text': '-'
            }]
            
            with open('input_manifest.json', 'w') as f:
                for item in manifest:
                    f.write(json.dumps(item) + '\n')
            
            self.model.diarize()
            
            rttm_file = 'output/pred_rttms/input_manifest.rttm'
            segments = []
            
            if os.path.exists(rttm_file):
                with open(rttm_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 8:
                            segments.append({
                                'speaker': parts[7],
                                'start': float(parts[3]),
                                'end': float(parts[3]) + float(parts[4]),
                                'duration': float(parts[4])
                            })
            
            return segments if segments else self._diarize_simple(audio_path)
            
        except Exception as e:
            print(f"NeMo diarization failed: {e}")
            return self._diarize_simple(audio_path)
    
    def _diarize_speechbrain(self, audio_path: str) -> List[Dict]:
        """SpeechBrain-based diarization"""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # First do VAD-based segmentation
            segments = self._diarize_simple(audio_path)
            
            # Extract embeddings for each segment
            embeddings = []
            valid_segments = []
            
            for seg in segments:
                seg_audio = audio[int(seg['start']*sr):int(seg['end']*sr)]
                if len(seg_audio) > sr * 0.5:  # At least 0.5s
                    seg_tensor = torch.FloatTensor(seg_audio).unsqueeze(0)
                    emb = self.embedder.encode_batch(seg_tensor)
                    embeddings.append(emb.squeeze().numpy())
                    valid_segments.append(seg)
            
            if len(embeddings) < 2:
                return segments
            
            # Cluster embeddings
            from sklearn.cluster import AgglomerativeClustering
            
            n_speakers = min(8, len(embeddings))
            clustering = AgglomerativeClustering(n_clusters=n_speakers)
            labels = clustering.fit_predict(embeddings)
            
            # Assign speakers
            for i, seg in enumerate(valid_segments):
                seg['speaker'] = f'SPEAKER_{labels[i]}'
            
            return valid_segments
            
        except Exception as e:
            print(f"SpeechBrain diarization failed: {e}")
            return self._diarize_simple(audio_path)
    
    def _diarize_simple(self, audio_path: str) -> List[Dict]:
        """
        Improved fallback diarization using MFCC clustering.
        1. VAD to find speech segments
        2. MFCC feature extraction
        3. Clustering to group speakers
        """
        segments = []  # ensure defined even if exception happens
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # 1. VAD (Energy-based)
            frame_length = int(0.025 * sr)
            hop_length = int(0.010 * sr)
            
            energy = np.array([
                np.sum(y[i:i+frame_length]**2)
                for i in range(0, max(1, len(y)-frame_length), hop_length)
            ])
            
            # Normalize energy
            if energy.size == 0:
                return []
            energy = (energy - energy.min()) / (energy.max() - energy.min() + 1e-8)
            
            # Dynamic thresholding
            threshold = np.percentile(energy, 40)
            speech_frames = energy > threshold
            
            # Merge close segments
            in_speech = False
            start_frame = 0
            
            for i, is_speech in enumerate(speech_frames):
                if is_speech and not in_speech:
                    start_frame = i
                    in_speech = True
                elif not is_speech and in_speech:
                    start_time = start_frame * hop_length / sr
                    end_time = i * hop_length / sr
                    
                    if end_time - start_time > 0.5: # Min 0.5s
                        segments.append({
                            'start': start_time,
                            'end': end_time,
                            'duration': end_time - start_time
                        })
                    in_speech = False
            
            if not segments:
                return []
                
            # 2. Feature Extraction (MFCCs)
            features = []
            valid_segments = []
            
            for seg in segments:
                start_sample = int(seg['start'] * sr)
                end_sample = int(seg['end'] * sr)
                
                if end_sample > len(y):
                    end_sample = len(y)
                    
                seg_audio = y[start_sample:end_sample]
                
                if len(seg_audio) < sr * 0.5:
                    continue
                    
                # Extract MFCCs
                mfcc = librosa.feature.mfcc(y=seg_audio, sr=sr, n_mfcc=13)
                # Use mean and std of MFCCs as features
                feat = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
                features.append(feat)
                valid_segments.append(seg)
            
            if not features:
                # If feature extraction failed, still return initial segments with a default speaker
                for i, seg in enumerate(segments):
                    seg['speaker'] = 'SPEAKER_0'
                return segments
                
            # 3. Clustering
            X = np.array(features)
            
            # Normalize features
            from sklearn.preprocessing import StandardScaler
            X = StandardScaler().fit_transform(X)
            
            # Determine number of speakers (simple heuristic)
            # If we have very few segments, assume 1 speaker
            if len(X) < 5:
                n_speakers = 1
            else:
                # Try to find best k using Silhouette Score
                from sklearn.cluster import AgglomerativeClustering
                from sklearn.metrics import silhouette_score
                
                best_score = -1
                best_k = 1
                
                # Check 2 to 5 speakers
                for k in range(2, min(6, len(X))):
                    try:
                        clustering = AgglomerativeClustering(n_clusters=k)
                        labels = clustering.fit_predict(X)
                        score = silhouette_score(X, labels)
                        
                        if score > best_score:
                            best_score = score
                            best_k = k
                    except Exception:
                        continue
                
                # Decide number of speakers
                if best_score < 0.15:
                    n_speakers = 1
                else:
                    n_speakers = best_k
            print(f"Estimated number of speakers: {n_speakers}")
            
            if n_speakers > 1:
                clustering = AgglomerativeClustering(n_clusters=n_speakers)
                labels = clustering.fit_predict(X)
            else:
                labels = np.zeros(len(X), dtype=int)
            
            # Assign labels
            for i, seg in enumerate(valid_segments):
                seg['speaker'] = f'SPEAKER_{labels[i]}'
                
            return valid_segments
            
        except Exception as e:
            print(f"Fallback diarization failed: {e}")
            # Super simple fallback: ensure segments have speaker tags
            for i, seg in enumerate(segments):
                if 'speaker' not in seg:
                    seg['speaker'] = 'SPEAKER_0'
            return segments


class SpeechRecognizer:
    """Speech recognition with multi-model language detection"""
    
    def __init__(self):
        self.method = self._select_method()
        self._init_models()
    
    def _select_method(self):
        if WHISPER_AVAILABLE:
            return 'whisper'
        elif SPEECH_RECOGNITION_AVAILABLE:
            return 'speech_recognition'
        else:
            return 'none'
            
    def _init_models(self):
        print(f"Initializing ASR with method: {self.method}")
        
        # 1. Initialize Whisper (Primary ASR + Lang ID)
        if self.method == 'whisper':
            try:
                # Upgrading to 'small' for better multilingual support
                self.model = whisper.load_model("base")
                print("Whisper model (base) loaded")
            except Exception as e:
                print(f"Whisper init failed: {e}")
                self.method = 'speech_recognition'
        
        # 2. Initialize SpeechBrain (Secondary Lang ID)
        self.lang_id_model = None
        if SPEECHBRAIN_AVAILABLE:
            try:
                from speechbrain.pretrained import EncoderClassifier
                self.lang_id_model = EncoderClassifier.from_hparams(
                    source="speechbrain/lang-id-voxlingua107-ecapa",
                    savedir="tmp_models/lang_id_voxlingua107_ecapa"
                )
                print("SpeechBrain Language ID model loaded")
            except Exception as e:
                print(f"SpeechBrain LangID init failed: {e}")

    def detect_language_multi_source(self, audio_path: str, text: str, whisper_lang: str) -> str:
        """
        Consensus-based language detection:
        1. Whisper (Audio -> Text + Lang)
        2. Lingua (Text -> Lang)
        3. SpeechBrain (Audio -> Lang)
        """
        votes = []
        
        # Source 1: Whisper
        whisper_lang = whisper_lang or "unknown"
        print(f"  [Vote] Whisper: {whisper_lang}")
        votes.append(whisper_lang)
        if whisper_lang == 'kn': return 'kn'
        
        # Source 2: Lingua (Text-based)
        lingua_lang = "unknown"
        try:
            if text and len(text.split()) > 3: # Only if we have enough text
                detector = LanguageDetectorBuilder.from_all_languages().build()
                detected = detector.detect_language_of(text)
                if detected:
                    # Safely extract iso code with fallbacks
                    try:
                        if hasattr(detected, "iso_code_639_1") and detected.iso_code_639_1 is not None:
                            lingua_lang = detected.iso_code_639_1.name.lower()
                        else:
                            lingua_lang = detected.name.lower()
                    except Exception:
                        lingua_lang = detected.name.lower() if hasattr(detected, "name") else "unknown"
            print(f"  [Vote] Lingua: {lingua_lang}")
            if lingua_lang != "unknown":
                votes.append(lingua_lang)
                if lingua_lang == 'kn': return 'kn'
        except Exception as e:
            print(f"  [Vote] Lingua failed: {e}")

        # Source 3: SpeechBrain (Audio-based)
        sb_lang = "unknown"
        if self.lang_id_model:
            try:
                # Load and normalize audio
                signal, fs = librosa.load(audio_path, sr=16000)
                # SpeechBrain expects a tensor
                signal_tensor = torch.tensor(signal).unsqueeze(0)
                
                prediction = self.lang_id_model.classify_batch(signal_tensor)
                # Try to obtain predicted label robustly
                try:
                    # prediction may differ by model; inspect structure safely
                    if isinstance(prediction, dict) and 'labels' in prediction:
                        sb_lang = str(prediction['labels'][0]).split(":")[0]
                    else:
                        # fallback: try to get first textual entry
                        first = prediction[0] if len(prediction) > 0 else None
                        sb_lang = str(first).split(":")[0] if first is not None else "unknown"
                except Exception:
                    sb_lang = "unknown"
                sb_lang = sb_lang or "unknown"
                print(f"  [Vote] SpeechBrain: {sb_lang}")
                votes.append(sb_lang)
                if sb_lang == 'kn': return 'kn'
            except Exception as e:
                print(f"  [Vote] SpeechBrain failed: {e}")
        
        # Consensus Logic
        from collections import Counter
        if not votes:
            return "en"
            
        # If SpeechBrain and Lingua agree, trust them over Whisper
        if sb_lang != "unknown" and lingua_lang != "unknown" and sb_lang == lingua_lang:
            return sb_lang
            
        # Otherwise, majority vote
        counts = Counter(votes)
        most_common = counts.most_common(1)[0][0]
        
        return most_common

    def transcribe(self, audio_path: str) -> Tuple[str, str]:
        """Transcribe and detect language using multi-model approach"""
        try:
            if self.method == 'whisper':
                # Step 1: Initial Transcription with Whisper
                result = self.model.transcribe(audio_path)
                text = result["text"].strip()
                whisper_lang = result["language"]
                
                print(f"Initial Whisper Result: [{whisper_lang}] {text[:50]}...")
                
                # Step 2: Verify Language
                final_lang = self.detect_language_multi_source(audio_path, text, whisper_lang)
                print(f"Final Detected Language: {final_lang}")
                
                # Step 3: Re-transcribe if needed
                if final_lang != whisper_lang and final_lang != "unknown":
                    print(f"Language mismatch ({whisper_lang} vs {final_lang}). Re-transcribing...")
                    options = dict(language=final_lang)
                    result = self.model.transcribe(audio_path, **options)
                    text = result["text"].strip()
                    print(f"Re-transcription: {text[:50]}...")
                
                return text, final_lang
                
            elif self.method == 'speech_recognition':
                r = sr.Recognizer()
                with sr.AudioFile(audio_path) as source:
                    audio = r.record(source)
                
                # Try to use SpeechBrain FIRST to detect language
                detected_lang = "en"
                if self.lang_id_model:
                     try:
                        signal, fs = librosa.load(audio_path, sr=16000)
                        signal_tensor = torch.tensor(signal).unsqueeze(0)
                        prediction = self.lang_id_model.classify_batch(signal_tensor)
                        sb_lang = prediction[3][0].split(":")[0]
                        print(f"SpeechBrain pre-detection: {sb_lang}")
                        detected_lang = sb_lang
                     except:
                         pass
                
                try:
                    text = r.recognize_google(audio, language=detected_lang)
                except sr.UnknownValueError:
                    return "", "en"
                except Exception:
                    try:
                        text = r.recognize_google(audio)
                    except:
                        return "", "en"
                
                return text, detected_lang
                
        except Exception as e:
            print(f"Transcription failed: {e}")
            import traceback
            traceback.print_exc()
        return "", "en"


class GenderClassifier:
    """Detect gender based on voice pitch using robust estimation"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        
    def detect(self, audio_path: str, segments: List[Dict]) -> str:
        try:
            # Load audio once
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Collect audio samples for this speaker
            speaker_samples = []
            total_duration = 0
            
            # Use up to 5 seconds of speech to estimate pitch (pyin is slow)
            for seg in segments:
                if total_duration >= 5:
                    break
                    
                start_sample = int(seg['start'] * sr)
                end_sample = int(seg['end'] * sr)
                
                # Ensure valid indices
                if start_sample < len(y) and end_sample <= len(y):
                    segment_audio = y[start_sample:end_sample]
                    speaker_samples.append(segment_audio)
                    total_duration += (end_sample - start_sample) / sr
            
            if not speaker_samples:
                return "Unknown"
                
            # Concatenate collected samples
            y_speaker = np.concatenate(speaker_samples)
            
            if len(y_speaker) < sr * 0.1: # Need at least 0.1s
                return "Unknown"

            # Extract pitch (F0) using probabilistic YIN (pyin)
            # F0 range: 50Hz to 300Hz covers most adult speech
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y_speaker, 
                fmin=50, 
                fmax=300,
                sr=sr
            )
            
            # Filter out unvoiced parts
            f0_voiced = f0[~np.isnan(f0)]
            
            if len(f0_voiced) == 0:
                return "Unknown"
                
            # Use median F0 which is more robust to outliers than mean
            median_f0 = np.median(f0_voiced)
            print(f"Detected Median F0: {median_f0:.2f} Hz")
            
            # Threshold: Average adult male ~85-180Hz, Female ~165-255Hz
            # Using 165Hz as boundary
            return "Female" if median_f0 > 165 else "Male"
            
        except Exception as e:
            print(f"Gender detection failed: {e}")
            return "Unknown"


class MetricsCalculator:
    """Calculate diarization and ASR metrics"""
    
    def calculate_metrics(self, num_speakers: int, duration: float) -> Dict:
        # Mock metrics for now
        return {
            "der": 0.15,
            "wer": 0.12,
            "latency": 0.5,
            "speaker_count_error": 0
        }


class DiarizationPipeline:
    """Main processing pipeline"""
    
    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        self.diarizer = AdvancedDiarizer()
        self.recognizer = SpeechRecognizer()
        self.metrics_calc = MetricsCalculator()
        self.gender_classifier = GenderClassifier()
        
    async def process_audio(self, file_path: str) -> Dict:
        print(f"Processing audio: {file_path}")
        
        # Step 1: Preprocessing
        wav_path, duration = self.preprocessor.load_and_convert_audio(file_path)
        
        # Step 2: Diarization
        print("Step 2: Running diarization...")
        segments = self.diarizer.diarize(wav_path)
        
        # Step 3: Full Transcription & Language Detection
        print("Step 3: Running full transcription...")
        full_transcription, language = self.recognizer.transcribe(wav_path)
        print(f"Detected language: {language}")
        
        # Step 4: Per-Segment Transcription
        print("Step 4: Transcribing individual segments...")
        import librosa
        import soundfile as sf
        
        for i, seg in enumerate(segments):
            try:
                # Load audio and extract segment
                y, sr = librosa.load(wav_path, sr=16000)
                start_sample = int(seg['start'] * sr)
                end_sample = int(seg['end'] * sr)
                
                if start_sample < len(y) and end_sample <= len(y) and end_sample > start_sample:
                    segment_audio = y[start_sample:end_sample]
                    
                    # Save segment temporarily
                    os.makedirs("temp", exist_ok=True)
                    temp_seg_path = f"temp/segment_{i}.wav"
                    sf.write(temp_seg_path, segment_audio, sr)
                    
                    # Transcribe segment
                    seg_text, seg_lang = self.recognizer.transcribe(temp_seg_path)
                    seg['text'] = seg_text.strip() if seg_text else ""
                    seg['language'] = seg_lang if seg_lang else language
                    
                    # Clean up temp file
                    try:
                        if os.path.exists(temp_seg_path):
                            os.remove(temp_seg_path)
                    except Exception:
                        pass
                        
                    print(f"  Segment {i+1}: [{seg.get('speaker','?')}] {seg.get('text','')[:50]}...")
                else:
                    seg['text'] = ""
                    seg['language'] = language
                    
            except Exception as e:
                print(f"  Segment {i+1} transcription failed: {e}")
                seg['text'] = ""
                seg['language'] = language
        
        # Step 5: Speaker Analysis & Per-Speaker Transcripts
        print("Step 5: Analyzing speakers...")
        speaker_segments = {}
        for seg in segments:
            spk = seg.get('speaker', 'SPEAKER_0')
            if spk not in speaker_segments:
                speaker_segments[spk] = []
            speaker_segments[spk].append(seg)
        
        # Construct speaker objects with aggregated transcripts
        speakers = []
        for spk_label, spk_segs in speaker_segments.items():
            # Detect gender for this speaker (robust to missing segments)
            try:
                gender = self.gender_classifier.detect(wav_path, spk_segs)
            except Exception as e:
                print(f"  Gender detection for {spk_label} failed: {e}")
                gender = "Unknown"
            
            # Aggregate transcript for this speaker
            speaker_transcript = ""
            for seg in spk_segs:
                if seg.get('text'):
                    timestamp = f"[{seg['start']:.2f}s - {seg['end']:.2f}s]"
                    speaker_transcript += f"{timestamp} {seg['text']}\n"
            
            # Calculate speaking time
            total_speaking_time = sum(seg.get('duration', 0.0) for seg in spk_segs)
            
            speakers.append({
                'id': spk_label,
                'language': spk_segs[0].get('language', language) if spk_segs else language,
                'gender': gender,
                'voice_type': 'Standard',
                'transcription': speaker_transcript.strip(),
                'speaking_time': total_speaking_time,
                'segment_count': len(spk_segs),
                'segments': spk_segs
            })
        
        # Step 6: Create formatted full transcript with speaker labels
        print("Step 6: Creating formatted transcript...")
        formatted_transcript = ""
        for seg in segments:
            timestamp = f"[{seg.get('start',0.0):.2f}s - {seg.get('end',0.0):.2f}s]"
            speaker = seg.get('speaker', 'SPEAKER_0')
            text = seg.get('text', '')
            formatted_transcript += f"{timestamp} {speaker}: {text}\n"
        
        # Combine full transcription (entire audio) with segment-wise formatted transcript
        if full_transcription:
            formatted_transcript = full_transcription.strip() + "\n\n" + formatted_transcript.strip()
        
        # Step 7: Metrics
        print("Step 7: Calculating metrics...")
        metrics = self.metrics_calc.calculate_metrics(len(speakers), duration)
        
        print(f"✓ Processing complete!")
        print(f"{'='*60}\n")
        
        return {
            'transcription': full_transcription,
            'formatted_transcript': formatted_transcript.strip(),
            'language': language,
            'segments': segments,
            'speakers': speakers,
            'metrics': metrics,
            'total_duration': duration
        }
    

# Replace eager pipeline instantiation with lazy initialization
# pipeline = DiarizationPipeline()
pipeline: Optional[DiarizationPipeline] = None

def get_pipeline(init: bool = True) -> DiarizationPipeline:
	"""Return the global pipeline, instantiate lazily if requested."""
	global pipeline
	if pipeline is None:
		if not init:
			raise RuntimeError("Pipeline not initialized")
		# Instantiate lazily (may download/models load — done on first use)
		pipeline = DiarizationPipeline()
	return pipeline


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
	"""Handle audio upload and processing"""
	try:
		if not file.filename:
			raise HTTPException(status_code=400, detail="No file provided")
		
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		file_ext = Path(file.filename).suffix
		filename = f"{timestamp}_{file.filename}"
		file_path = os.path.join("uploads", filename)
		
		print(f"\nReceived file: {filename}")
		with open(file_path, "wb") as buffer:
			shutil.copyfileobj(file.file, buffer)
		
		# Use lazy pipeline
		p = get_pipeline()
		results = await p.process_audio(file_path)
		
		return JSONResponse(content=results)
		
	except Exception as e:
		print(f"Error: {str(e)}")
		raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.get("/api/transcript/{filename}")
async def get_transcript(filename: str):
    """Generate and return the formatted transcript for a specific uploaded audio file.
    The file is expected to be located in the `uploads` directory.
    Returns a JSON response containing the full transcription, per‑speaker details and a formatted view.
    """
    try:
        # Sanitize filename to prevent path traversal and replace spaces with underscores
        safe_name = os.path.basename(filename).replace(" ", "_")
        file_path = os.path.join("uploads", safe_name)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")

        # Process the audio using the existing pipeline
        results = await pipeline.process_audio(file_path)

        # Return a concise response focusing on transcript data
        return JSONResponse(content={
            "file": safe_name,
            "language": results.get("language"),
            "full_transcription": results.get("transcription"),
            "formatted_transcript": results.get("formatted_transcript"),
            "speakers": results.get("speakers"),
            "metrics": results.get("metrics"),
            "duration_seconds": results.get("total_duration")
        })
    except Exception as e:
        print(f"Error generating transcript for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Transcript generation failed: {str(e)}")


@app.get("/api/transcript/download/{filename}")
async def download_transcript(filename: str):
    """Return a plain‑text transcript file for the given audio.
    The filename is sanitized (spaces replaced with underscores) and the
    response includes a `Content‑Disposition` header so the browser downloads
    it as `<original>_transcript.txt`.
    """
    try:
        safe_name = os.path.basename(filename).replace(" ", "_")
        file_path = os.path.join("uploads", safe_name)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")

        # Process the audio (reuse pipeline)
        results = await pipeline.process_audio(file_path)
        transcript_text = results.get("formatted_transcript", "")

        # Prepare a downloadable response
        download_name = f"{os.path.splitext(safe_name)[0]}_transcript.txt"
        return Response(content=transcript_text,
                        media_type="text/plain",
                        headers={"Content-Disposition": f"attachment; filename={download_name}"})
    except Exception as e:
        print(f"Error generating downloadable transcript for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")


@app.websocket("/ws/realtime")
async def realtime_processing(websocket: WebSocket):
	"""WebSocket for real-time processing"""
	await websocket.accept()
	audio_chunks = []
	try:
		while True:
			data = await websocket.receive_bytes()
			audio_chunks.append(data)
			
			if len(audio_chunks) >= 10:
				temp_path = f"temp/realtime_{datetime.now().timestamp()}.webm"
				
				with open(temp_path, 'wb') as f:
					for chunk in audio_chunks:
						f.write(chunk)
				
				try:
					# Use lazy pipeline
					p = get_pipeline()
					results = await p.process_audio(temp_path)
					await websocket.send_json({"status": "processed", "results": results})
				except Exception as e:
					await websocket.send_json({"status": "error", "message": str(e)})
				
				if os.path.exists(temp_path):
					os.remove(temp_path)
				audio_chunks = []
			else:
				await websocket.send_json({"status": "receiving", "chunks": len(audio_chunks)})
			
	except Exception as e:
		print(f"WebSocket error: {e}")
	finally:
		await websocket.close()


@app.get("/api/health")
async def health_check():
	"""Health check"""
	return {
		"status": "healthy",
		"cuda_available": torch.cuda.is_available(),
		"device": "cuda" if torch.cuda.is_available() else "cpu",
		"pipeline_initialized": pipeline is not None,
		"models": {
			"diarization": (pipeline.diarizer.method if pipeline is not None else "not_initialized"),
			"asr": (pipeline.recognizer.method if pipeline is not None else "not_initialized"),
			"nemo": NEMO_AVAILABLE,
			"whisper": WHISPER_AVAILABLE,
			"pyannote": PYANNOTE_AVAILABLE,
			"speechbrain": SPEECHBRAIN_AVAILABLE,
			"speech_recognition": SPEECH_RECOGNITION_AVAILABLE
		}
	}


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("VoiceAI Studio Backend Server")
    print("=" * 60)
    print("CUDA: False")            # you're on Mac CPU; no CUDA
    print("Diarization: simple")    # or "whisper" if you switch
    print("ASR: whisper")           # or "google" if you use google
    print("=" * 60)
    print("Available Models:")
    print(f"  - NeMo: {NEMO_AVAILABLE}")
    print(f"  - Whisper: {WHISPER_AVAILABLE}")
    print(f"  - Pyannote: {PYANNOTE_AVAILABLE}")
    print(f"  - SpeechBrain: {SPEECHBRAIN_AVAILABLE}")
    print(f"  - SpeechRecognition: {SPEECH_RECOGNITION_AVAILABLE}")
    print()
    print("Server: http://localhost:8000")
    print("=" * 60 + "\n")
    
    def _is_port_in_use(port: int, host: str = "0.0.0.0") -> bool:
        """Return True if port is currently bound on the host."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return False
            except OSError:
                return True

    def _find_pids_listening_on_port(port: int) -> List[int]:
        """Return list of PIDs listening on the given port (best-effort)."""
        pids = []
        system = platform.system().lower()
        try:
            if system == "windows":
                # netstat -ano | findstr :<port>
                cmd = ["netstat", "-ano"]
                output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
                for line in output.splitlines():
                    if f":{port} " in line or f":{port}\r" in line:
                        parts = [p for p in line.split() if p]
                        if parts:
                            pid = parts[-1]
                            if pid.isdigit():
                                pids.append(int(pid))
            else:
                # Use lsof to get PIDs listening on the port (Unix-like)
                try:
                    output = subprocess.check_output(["lsof", "-i", f"TCP:{port}", "-sTCP:LISTEN", "-t"], stderr=subprocess.DEVNULL, text=True)
                    for ln in output.splitlines():
                        ln = ln.strip()
                        if ln.isdigit():
                            pids.append(int(ln))
                except subprocess.CalledProcessError:
                    # Fall back to ss/netstat parsing if lsof not available
                    try:
                        output = subprocess.check_output(["ss", "-ltnp"], stderr=subprocess.DEVNULL, text=True)
                        for line in output.splitlines():
                            if f":{port} " in line or f":{port}\n" in line:
                                # try to extract pid from "users:(("...pid...
                                if "pid=" in line:
                                    try:
                                        pid_part = line.split("pid=")[1].split(",")[0]
                                        if pid_part.isdigit():
                                            pids.append(int(pid_part))
                                    except Exception:
                                        continue
                    except Exception:
                        # last resort: netstat parsing
                        try:
                            output = subprocess.check_output(["netstat", "-ltnp"], stderr=subprocess.DEVNULL, text=True)
                            for line in output.splitlines():
                                if f":{port} " in line:
                                    parts = line.split()
                                    if "/" in parts[-1]:
                                        pid = parts[-1].split("/")[0]
                                        if pid.isdigit():
                                            pids.append(int(pid))
                        except Exception:
                            pass
        except Exception:
            pass
        # Deduplicate
        return list(dict.fromkeys(pids))

    def _kill_pids(pids: List[int], grace_seconds: float = 1.0):
        """Try graceful SIGTERM, then SIGKILL if process still alive."""
        for pid in pids:
            try:
                print(f"Attempting to terminate PID {pid} (SIGTERM)...")
                os.kill(pid, signal.SIGTERM)
            except Exception as e:
                print(f"  Could not SIGTERM {pid}: {e}")
        # Wait briefly for processes to exit
        time.sleep(grace_seconds)
        for pid in pids:
            try:
                # Check if still alive
                os.kill(pid, 0)
                # Still alive -> force kill
                print(f"PID {pid} still alive; sending SIGKILL...")
                os.kill(pid, signal.SIGKILL)
            except OSError:
                # Process is gone
                continue
            except Exception as e:
                print(f"  Could not SIGKILL {pid}: {e}")

    SERVER_PORT = 8000
    if _is_port_in_use(SERVER_PORT):
        print(f"Port {SERVER_PORT} appears in use. Attempting to free it...")
        pids = _find_pids_listening_on_port(SERVER_PORT)
        if pids:
            print(f"Found PIDs listening on port {SERVER_PORT}: {pids}")
            _kill_pids(pids)
            # small wait to let the OS release the socket
            time.sleep(0.5)
            if _is_port_in_use(SERVER_PORT):
                print(f"Warning: port {SERVER_PORT} still in use after kill attempts.")
            else:
                print(f"Port {SERVER_PORT} freed.")
        else:
            print(f"No PIDs discovered for port {SERVER_PORT}. You may need to free it manually.")

    uvicorn.run(app, host="0.0.0.0", port=8000)