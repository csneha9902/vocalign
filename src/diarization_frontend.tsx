import React, { useState, useRef, useEffect } from 'react';
import { Mic, Upload, Play, Pause, Download, Volume2, AlertCircle } from 'lucide-react';

// API Client
class APIClient {
  private baseURL: string;
  private ws: WebSocket | null = null;

  constructor(baseURL: string = 'http://localhost:8000') {
    this.baseURL = baseURL;
  }

  async uploadAudio(file: File): Promise<any> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseURL}/api/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Upload failed: ${response.statusText}`);
    }

    return await response.json();
  }

  async healthCheck(): Promise<any> {
    const response = await fetch(`${this.baseURL}/api/health`);
    return await response.json();
  }

  connectRealtime(onMessage: (data: any) => void, onError: (error: Event) => void): WebSocket {
    this.ws = new WebSocket(`ws://localhost:8000/ws/realtime`);
    this.ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      onMessage(data);
    };
    this.ws.onerror = onError;
    return this.ws;
  }

  sendAudioChunk(audioData: ArrayBuffer): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(audioData);
    }
  }

  disconnectRealtime(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

const App = () => {
  const [view, setView] = useState('home');
  const [recording, setRecording] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [results, setResults] = useState<any>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const apiClient = useRef(new APIClient('http://localhost:8000'));

  useEffect(() => {
    checkBackendHealth();
    const interval = setInterval(checkBackendHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.addEventListener('timeupdate', handleTimeUpdate);
      audioRef.current.addEventListener('ended', handleAudioEnded);
      return () => {
        audioRef.current?.removeEventListener('timeupdate', handleTimeUpdate);
        audioRef.current?.removeEventListener('ended', handleAudioEnded);
      };
    }
  }, []);

  const checkBackendHealth = async () => {
    try {
      await apiClient.current.healthCheck();
      setBackendStatus('online');
      setError(null);
    } catch (err) {
      setBackendStatus('offline');
      setError('Backend server is not running. Please start the Python backend.');
    }
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
    }
  };

  const handleAudioEnded = () => {
    setIsPlaying(false);
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (backendStatus !== 'online') {
      setError('Backend server is offline. Please start the Python backend first.');
      return;
    }

    setAudioFile(file);
    setProcessing(true);
    setError(null);

    // Create audio URL for playback
    const url = URL.createObjectURL(file);
    setAudioUrl(url);

    try {
      const result = await apiClient.current.uploadAudio(file);
      setResults(result);
      setProcessing(false);
      setView('results');
    } catch (err: any) {
      setError(`Processing failed: ${err.message}`);
      setProcessing(false);
    }
  };

  const startRecording = async () => {
    if (backendStatus !== 'online') {
      setError('Backend server is offline. Please start the Python backend first.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: 'audio/webm',
      });

      mediaRecorderRef.current = mediaRecorder;
      audioChunksRef.current = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        const audioFile = new File([audioBlob], 'recording.webm', { type: 'audio/webm' });

        // Create audio URL for playback
        const url = URL.createObjectURL(audioBlob);
        setAudioUrl(url);

        setProcessing(true);

        try {
          const result = await apiClient.current.uploadAudio(audioFile);
          setResults(result);
          setProcessing(false);
          setView('results');
        } catch (err: any) {
          setError(`Processing failed: ${err.message}`);
          setProcessing(false);
        }
      };

      mediaRecorder.start(1000);
      setRecording(true);
      setError(null);
    } catch (err: any) {
      setError(`Failed to access microphone: ${err.message}`);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
      mediaRecorderRef.current.stream.getTracks().forEach(track => track.stop());
      setRecording(false);
    }
  };

  const togglePlayback = () => {
    if (audioRef.current) {
      if (isPlaying) {
        audioRef.current.pause();
      } else {
        audioRef.current.play();
      }
      setIsPlaying(!isPlaying);
    }
  };

  const generateWaveformData = (speakers: any[]) => {
    // Generate waveform visualization based on speaker segments
    const totalDuration = Math.max(...speakers.flatMap(s => s.segments.map((seg: any) => seg.end)));
    const points = 100;
    const data = Array(points).fill(0);

    speakers.forEach((speaker, idx) => {
      speaker.segments.forEach((seg: any) => {
        const startIdx = Math.floor((seg.start / totalDuration) * points);
        const endIdx = Math.floor((seg.end / totalDuration) * points);
        for (let i = startIdx; i < endIdx && i < points; i++) {
          data[i] = Math.max(data[i], 30 + Math.random() * 40);
        }
      });
    });

    return data.map(val => val || Math.random() * 20);
  };

  const Waveform = ({ data, currentTime, duration }: any) => {
    const progress = duration > 0 ? (currentTime / duration) * 100 : 0;

    return (
      <div className="relative w-full h-32 bg-gradient-to-r from-blue-900/30 to-purple-900/30 rounded-lg p-4 overflow-hidden">
        <div className="flex items-center justify-around h-full">
          {data.map((height: number, i: number) => (
            <div
              key={i}
              className={`w-1 rounded-full transition-all ${(i / data.length) * 100 <= progress
                ? 'bg-gradient-to-t from-cyan-400 to-blue-500'
                : 'bg-blue-700/50'
                }`}
              style={{ height: `${Math.abs(height)}%` }}
            />
          ))}
        </div>
        <div
          className="absolute top-0 left-0 h-full w-1 bg-white shadow-lg shadow-white/50 transition-all"
          style={{ left: `${progress}%` }}
        />
      </div>
    );
  };

  const SpeakerCard = ({ speaker, index }: any) => {
    const [selectedLang, setSelectedLang] = useState('default');
    const [selectedVoice, setSelectedVoice] = useState('original');
    const [cardPlaying, setCardPlaying] = useState(false);
    const [translatedText, setTranslatedText] = useState(speaker.transcription);

    const handlePlaySegment = () => {
      if (audioRef.current && speaker.segments.length > 0) {
        const firstSegment = speaker.segments[0];
        audioRef.current.currentTime = firstSegment.start;
        audioRef.current.play();
        setCardPlaying(true);
        setIsPlaying(true);

        // Auto-pause at segment end
        const checkTime = setInterval(() => {
          if (audioRef.current && audioRef.current.currentTime >= firstSegment.end) {
            audioRef.current.pause();
            setCardPlaying(false);
            setIsPlaying(false);
            clearInterval(checkTime);
          }
        }, 100);
      }
    };

    return (
      <div className="bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-xl p-6 hover:border-cyan-500/50 transition-all duration-300 hover:shadow-lg hover:shadow-cyan-500/10">
        <div className="flex items-start justify-between mb-4">
          <div>
            <h3 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500">
              Speaker {index + 1}
            </h3>
            <div className="flex gap-3 mt-2 text-sm">
              <span className="px-3 py-1 bg-blue-500/20 text-blue-300 rounded-full border border-blue-500/30">
                {speaker.gender}
              </span>
              <span className="px-3 py-1 bg-purple-500/20 text-purple-300 rounded-full border border-purple-500/30">
                {speaker.language}
              </span>
            </div>
          </div>
          <Volume2 className="text-cyan-400" size={24} />
        </div>

        <div className="mb-4">
          <p className="text-xs text-slate-400 mb-1">Voice Characteristics</p>
          <p className="text-sm text-slate-300 italic">{speaker.voice_type}</p>
        </div>

        <div className="mb-4">
          <p className="text-xs text-slate-400 mb-2">Transcription</p>
          <div className="bg-slate-900/50 p-4 rounded-lg border border-slate-700/30">
            <p className="text-sm text-slate-200 leading-relaxed">
              {speaker.transcription}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 mb-4">
          <div>
            <label className="text-xs text-slate-400 block mb-2">Translation</label>
            <select
              value={selectedLang}
              onChange={(e) => setSelectedLang(e.target.value)}
              className="w-full bg-slate-900/50 border border-slate-700/50 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-cyan-500/50 transition-colors"
            >
              <option value="default">Default ({speaker.language})</option>
              <option value="en">English</option>
              <option value="es">Spanish</option>
              <option value="fr">French</option>
              <option value="de">German</option>
              <option value="zh">Chinese</option>
              <option value="ja">Japanese</option>
              <option value="ar">Arabic</option>
              <option value="hi">Hindi</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-2">Voice Style</label>
            <select
              value={selectedVoice}
              onChange={(e) => setSelectedVoice(e.target.value)}
              className="w-full bg-slate-900/50 border border-slate-700/50 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-cyan-500/50 transition-colors"
            >
              <option value="original">Original</option>
              <option value="professional">Professional</option>
              <option value="casual">Casual</option>
              <option value="energetic">Energetic</option>
            </select>
          </div>
        </div>

        <button
          onClick={handlePlaySegment}
          className="w-full bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-600 hover:to-blue-700 text-white rounded-lg py-3 flex items-center justify-center gap-2 transition-all duration-300 hover:shadow-lg hover:shadow-cyan-500/20"
        >
          {cardPlaying ? <Pause size={18} /> : <Play size={18} />}
          <span className="font-medium">
            {cardPlaying ? 'Playing' : 'Play'} Speaker {index + 1}
          </span>
        </button>
      </div>
    );
  };

  if (processing) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-950 flex items-center justify-center">
        <div className="text-center">
          <div className="relative w-32 h-32 mx-auto mb-6">
            <div className="absolute inset-0 border-4 border-cyan-500/30 rounded-full"></div>
            <div className="absolute inset-0 border-4 border-transparent border-t-cyan-500 rounded-full animate-spin"></div>
          </div>
          <p className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500">
            Processing Audio...
          </p>
          <p className="text-slate-400 mt-2">Applying AI-powered diarization and analysis</p>
          <p className="text-slate-500 mt-4 text-sm">This may take a few minutes for longer audio files</p>
        </div>
      </div>
    );
  }

  if (view === 'home') {
    return (
      <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-950 p-8">
        <div className="max-w-6xl mx-auto">
          {/* Logo */}
          <div className="text-center mb-16 pt-8">
            <div className="inline-flex items-center gap-3 px-8 py-4 bg-gradient-to-r from-cyan-500/20 to-blue-500/20 rounded-2xl border border-cyan-500/30 backdrop-blur-sm">
              <Volume2 className="text-cyan-400" size={40} />
              <h1 className="text-5xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-blue-400 to-purple-500">
                VoiceAI Studio
              </h1>
            </div>
            <p className="text-slate-400 mt-4 text-lg">
              Real-time Multi-Speaker Diarization & Translation
            </p>

            {/* Backend Status */}
            <div className="mt-4">
              <span className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-sm ${backendStatus === 'online'
                ? 'bg-green-500/20 text-green-300 border border-green-500/30'
                : backendStatus === 'offline'
                  ? 'bg-red-500/20 text-red-300 border border-red-500/30'
                  : 'bg-yellow-500/20 text-yellow-300 border border-yellow-500/30'
                }`}>
                <div className={`w-2 h-2 rounded-full ${backendStatus === 'online' ? 'bg-green-400' :
                  backendStatus === 'offline' ? 'bg-red-400' : 'bg-yellow-400'
                  } ${backendStatus === 'checking' ? 'animate-pulse' : ''}`} />
                Backend: {backendStatus === 'checking' ? 'Checking...' : backendStatus}
              </span>
            </div>
          </div>

          {/* Error Message */}
          {error && (
            <div className="max-w-2xl mx-auto mb-8 bg-red-500/10 border border-red-500/30 rounded-xl p-4 flex items-start gap-3">
              <AlertCircle className="text-red-400 flex-shrink-0 mt-0.5" size={20} />
              <div>
                <p className="text-red-300 font-medium">Error</p>
                <p className="text-red-200 text-sm mt-1">{error}</p>
                {backendStatus === 'offline' && (
                  <p className="text-red-200 text-xs mt-2">
                    Run: <code className="bg-red-900/30 px-2 py-1 rounded">uvicorn backend.main:app --reload --port 8000</code>
                  </p>
                )}

                {/* Raw Full Transcript */}
                {results?.transcription && (
                  <div className="mb-8 bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-2xl p-6">
                    <h2 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500 mb-4">
                      Full Transcript (Raw)
                    </h2>
                    <pre className="text-sm text-slate-200 whitespace-pre-wrap">
                      {results.transcription}
                    </pre>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Cards */}
          <div className="grid md:grid-cols-2 gap-8 max-w-4xl mx-auto">
            {/* Upload Card */}
            <div className="group relative">
              <div className="absolute inset-0 bg-gradient-to-r from-cyan-500 to-blue-600 rounded-2xl blur-xl opacity-20 group-hover:opacity-30 transition-opacity"></div>
              <div className="relative bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-2xl p-8 hover:border-cyan-500/50 transition-all duration-300">
                <div className="text-center">
                  <div className="w-20 h-20 mx-auto mb-6 bg-gradient-to-br from-cyan-500/20 to-blue-500/20 rounded-2xl flex items-center justify-center border border-cyan-500/30">
                    <Upload className="text-cyan-400" size={36} />
                  </div>
                  <h2 className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500 mb-3">
                    Upload Audio
                  </h2>
                  <p className="text-slate-400 mb-6 text-sm">
                    Upload pre-recorded conversations for analysis
                  </p>
                  <label className="cursor-pointer">
                    <input
                      type="file"
                      accept="audio/*"
                      onChange={handleFileUpload}
                      className="hidden"
                      disabled={backendStatus !== 'online'}
                    />
                    <div className={`bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-600 hover:to-blue-700 text-white px-8 py-4 rounded-xl font-medium transition-all duration-300 hover:shadow-lg hover:shadow-cyan-500/20 inline-block ${backendStatus !== 'online' ? 'opacity-50 cursor-not-allowed' : ''
                      }`}>
                      Choose File
                    </div>
                  </label>
                </div>
              </div>
            </div>

            {/* Record Card */}
            <div className="group relative">
              <div className="absolute inset-0 bg-gradient-to-r from-purple-500 to-pink-600 rounded-2xl blur-xl opacity-20 group-hover:opacity-30 transition-opacity"></div>
              <div className="relative bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-2xl p-8 hover:border-purple-500/50 transition-all duration-300">
                <div className="text-center">
                  <div className="w-20 h-20 mx-auto mb-6 bg-gradient-to-br from-purple-500/20 to-pink-500/20 rounded-2xl flex items-center justify-center border border-purple-500/30">
                    <Mic className={`text-purple-400 ${recording ? 'animate-pulse' : ''}`} size={36} />
                  </div>
                  <h2 className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-purple-400 to-pink-500 mb-3">
                    Record Live
                  </h2>
                  <p className="text-slate-400 mb-6 text-sm">
                    Capture real-time conversations for instant analysis
                  </p>
                  <button
                    onClick={recording ? stopRecording : startRecording}
                    disabled={backendStatus !== 'online'}
                    className={`bg-gradient-to-r from-purple-500 to-pink-600 hover:from-purple-600 hover:to-pink-700 text-white px-8 py-4 rounded-xl font-medium transition-all duration-300 hover:shadow-lg hover:shadow-purple-500/20 ${backendStatus !== 'online' ? 'opacity-50 cursor-not-allowed' : ''
                      }`}
                  >
                    {recording ? 'Stop Recording' : 'Start Recording'}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Results View
  const waveformData = results?.speakers ? generateWaveformData(results.speakers) : [];
  const totalDuration = results?.total_duration || 30;

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-950 p-8">
      <div className="max-w-7xl mx-auto">
        {/* Logo */}
        <div className="text-center mb-8">
          <button
            onClick={() => {
              setView('home');
              setResults(null);
              setAudioUrl(null);
              if (audioRef.current) {
                audioRef.current.pause();
                audioRef.current.currentTime = 0;
              }
            }}
            className="inline-flex items-center gap-3 px-6 py-3 bg-gradient-to-r from-cyan-500/20 to-blue-500/20 rounded-xl border border-cyan-500/30 backdrop-blur-sm hover:border-cyan-500/50 transition-all"
          >
            <Volume2 className="text-cyan-400" size={32} />
            <h1 className="text-3xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500">
              VoiceAI Studio
            </h1>
          </button>
          {/* Hidden Audio Element */}
          {audioUrl && <audio ref={audioRef} src={audioUrl} />}

          {/* Original Audio Section */}
          <div className="mb-8 bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-2xl p-6">
            <h2 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500 mb-4">
              Original Conversation
            </h2>
            <Waveform data={waveformData} currentTime={currentTime} duration={totalDuration} />
            <div className="flex items-center justify-center gap-4 mt-4">
              <span className="text-sm text-slate-400">
                {Math.floor(currentTime / 60)}:{Math.floor(currentTime % 60).toString().padStart(2, '0')} /
                {Math.floor(totalDuration / 60)}:{Math.floor(totalDuration % 60).toString().padStart(2, '0')}
              </span>
              <button
                onClick={togglePlayback}
                className="bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-600 hover:to-blue-700 p-4 rounded-full transition-all duration-300 hover:shadow-lg hover:shadow-cyan-500/20"
              >
                {isPlaying ? <Pause size={24} className="text-white" /> : <Play size={24} className="text-white" />}
              </button>
            </div>
          </div>

          {/* Full Transcript */}
          {results?.formatted_transcript && (
            <div className="mb-8 bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm border border-slate-700/50 rounded-2xl p-6">
              <h2 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500 mb-4">
                Full Transcript
              </h2>
              <pre className="text-sm text-slate-200 whitespace-pre-wrap">
                {results.formatted_transcript}
              </pre>
            </div>
          )}

          {/* Speaker Cards */}
          {results?.speakers && results.speakers.length > 0 ? (
            <div className="mb-8">
              <h2 className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500 mb-6">
                Speaker Analysis ({results.speakers.length} speaker{results.speakers.length !== 1 ? 's' : ''} detected)
              </h2>
              <div className="grid gap-6">
                {results.speakers.map((speaker: any, index: number) => (
                  <SpeakerCard key={speaker.id} speaker={speaker} index={index} />
                ))}
              </div>
            </div>
          ) : (
            <div className="mb-8 text-center text-slate-400">
              No speakers detected in the audio.
            </div>
          )}

          {/* Metrics */}
          {results?.metrics && (
            <div className="bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-xl border border-slate-700/60 rounded-3xl p-6 space-y-4">
              <h2 className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-emerald-400 to-sky-400">
                Quality Metrics
              </h2>

              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
                {Object.entries(results.metrics).map(
                  ([key, value]: [string, any]) => (
                    <div
                      key={key}
                      className="bg-slate-900/50 p-4 rounded-xl border border-slate-700"
                    >
                      <p className="text-xs text-slate-400 mb-2">{key}</p>
                      <p className="text-2xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-emerald-400 to-sky-400">
                        {typeof value === "number" ? value.toFixed(1) : value}%
                      </p>
                    </div>
                  )
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default App;