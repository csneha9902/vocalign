// api-client.ts - API Client for Backend Communication

interface SpeakerSegment {
  start: number;
  end: number;
  duration: number;
}

interface Speaker {
  id: string;
  gender: string;
  language: string;
  voice_type: string;
  transcription: string;
  segments: SpeakerSegment[];
}

interface Metrics {
  DER: number;
  WER: number;
  JER: number;
  Precision: number;
  Recall: number;
  F1Score: number;
}

interface ProcessingResult {
  speakers: Speaker[];
  metrics: Metrics;
  total_duration: number;
}

class APIClient {
  private baseURL: string;
  private ws: WebSocket | null = null;

  constructor(baseURL: string = 'http://localhost:8000') {
    this.baseURL = baseURL;
  }

  /**
   * Upload audio file for processing
   */
  async uploadAudio(file: File): Promise<ProcessingResult> {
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

  /**
   * Connect to WebSocket for real-time processing
   */
  connectRealtime(
    onMessage: (data: any) => void,
    onError: (error: Event) => void
  ): WebSocket {
    this.ws = new WebSocket(`ws://localhost:8000/ws/realtime`);

    this.ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      onMessage(data);
    };

    this.ws.onerror = onError;

    return this.ws;
  }

  /**
   * Send audio chunk for real-time processing
   */
  sendAudioChunk(audioData: ArrayBuffer): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(audioData);
    }
  }

  /**
   * Disconnect real-time processing
   */
  disconnectRealtime(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  /**
   * Health check
   */
  async healthCheck(): Promise<any> {
    const response = await fetch(`${this.baseURL}/api/health`);
    return await response.json();
  }

  /**
   * Translate text
   */
  async translate(
    text: string,
    srcLang: string,
    tgtLang: string
  ): Promise<string> {
    const response = await fetch(`${this.baseURL}/api/translate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        text,
        src_lang: srcLang,
        tgt_lang: tgtLang,
      }),
    });

    const result = await response.json();
    return result.translation;
  }
}

export default APIClient;


// ===== TAURI CONFIGURATION =====

// tauri.conf.json
export const tauriConfig = {
  "build": {
    "beforeDevCommand": "npm run dev",
    "beforeBuildCommand": "npm run build",
    "devPath": "http://localhost:1420",
    "distDir": "../dist"
  },
  "package": {
    "productName": "VoiceAI Studio",
    "version": "1.0.0"
  },
  "tauri": {
    "allowlist": {
      "all": false,
      "fs": {
        "all": true,
        "readFile": true,
        "writeFile": true,
        "readDir": true,
        "copyFile": true,
        "createDir": true,
        "removeFile": true,
        "scope": ["$AUDIO/*", "$DOWNLOAD/*"]
      },
      "dialog": {
        "all": true,
        "open": true,
        "save": true
      },
      "http": {
        "all": true,
        "request": true,
        "scope": ["http://localhost:8000/**"]
      },
      "shell": {
        "all": false,
        "open": true
      }
    },
    "bundle": {
      "active": true,
      "targets": "all",
      "identifier": "com.voiceai.studio",
      "icon": [
        "icons/32x32.png",
        "icons/128x128.png",
        "icons/128x128@2x.png",
        "icons/icon.icns",
        "icons/icon.ico"
      ]
    },
    "security": {
      "csp": "default-src 'self'; connect-src 'self' http://localhost:8000 ws://localhost:8000; img-src 'self' data:; style-src 'self' 'unsafe-inline'"
    },
    "windows": [
      {
        "fullscreen": false,
        "height": 800,
        "resizable": true,
        "title": "VoiceAI Studio",
        "width": 1200,
        "minHeight": 600,
        "minWidth": 800
      }
    ]
  }
};


// ===== AUDIO RECORDER HOOK =====

// useAudioRecorder.ts
import { useState, useRef, useCallback } from 'react';

interface AudioRecorderConfig {
  sampleRate?: number;
  channelCount?: number;
  echoCancellation?: boolean;
}

export const useAudioRecorder = (config: AudioRecorderConfig = {}) => {
  const [isRecording, setIsRecording] = useState(false);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: config.sampleRate || 16000,
          channelCount: config.channelCount || 1,
          echoCancellation: config.echoCancellation !== false,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      streamRef.current = stream;
      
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

      mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, {
          type: 'audio/webm',
        });
        setAudioBlob(audioBlob);
      };

      mediaRecorder.start(100); // Collect data every 100ms
      setIsRecording(true);
    } catch (error) {
      console.error('Error starting recording:', error);
      throw error;
    }
  }, [config]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }
      
      setIsRecording(false);
    }
  }, [isRecording]);

  const getAudioChunks = useCallback(() => {
    return audioChunksRef.current;
  }, []);

  return {
    isRecording,
    audioBlob,
    startRecording,
    stopRecording,
    getAudioChunks,
  };
};


// ===== MAIN APP INTEGRATION =====

// App.tsx with Tauri integration
import { useState, useEffect } from 'react';
import { invoke } from '@tauri-apps/api/tauri';
import { open, save } from '@tauri-apps/api/dialog';
import { readBinaryFile, writeBinaryFile } from '@tauri-apps/api/fs';
import APIClient from './api-client';
import { useAudioRecorder } from './useAudioRecorder';

const apiClient = new APIClient('http://localhost:8000');

export const TauriIntegratedApp = () => {
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const { isRecording, audioBlob, startRecording, stopRecording } = useAudioRecorder();

  useEffect(() => {
    checkBackendHealth();
  }, []);

  const checkBackendHealth = async () => {
    try {
      await apiClient.healthCheck();
      setBackendStatus('online');
    } catch (error) {
      setBackendStatus('offline');
      console.error('Backend not available:', error);
    }
  };

  const handleFileSelect = async () => {
    try {
      const selected = await open({
        multiple: false,
        filters: [
          {
            name: 'Audio',
            extensions: ['mp3', 'wav', 'ogg', 'flac', 'm4a', 'webm'],
          },
        ],
      });

      if (selected && typeof selected === 'string') {
        const fileData = await readBinaryFile(selected);
        const blob = new Blob([fileData]);
        const file = new File([blob], selected.split('/').pop() || 'audio.wav');
        
        // Process with backend
        const results = await apiClient.uploadAudio(file);
        console.log('Processing results:', results);
      }
    } catch (error) {
      console.error('Error selecting file:', error);
    }
  };

  const handleRecordingStart = async () => {
    try {
      await startRecording();
    } catch (error) {
      console.error('Failed to start recording:', error);
    }
  };

  const handleRecordingStop = async () => {
    stopRecording();
    
    if (audioBlob) {
      const file = new File([audioBlob], 'recording.webm', {
        type: 'audio/webm',
      });
      
      const results = await apiClient.uploadAudio(file);
      console.log('Recording processed:', results);
    }
  };

  const exportResults = async (results: any) => {
    try {
      const savePath = await save({
        filters: [
          {
            name: 'JSON',
            extensions: ['json'],
          },
        ],
      });

      if (savePath) {
        const jsonData = JSON.stringify(results, null, 2);
        await writeBinaryFile(savePath, new TextEncoder().encode(jsonData));
      }
    } catch (error) {
      console.error('Error exporting results:', error);
    }
  };

  return (
    <div className="app">
      <div className="status-indicator">
        Backend: {backendStatus}
      </div>
      {/* Rest of your UI */}
    </div>
  );
};


// ===== RUST BACKEND HELPER (Optional) =====

// src-tauri/src/main.rs
/*
#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use tauri::Manager;
use std::process::{Command, Child};
use std::sync::Mutex;

struct PythonBackend {
    process: Mutex<Option<Child>>,
}

#[tauri::command]
fn start_python_backend() -> Result<String, String> {
    let child = Command::new("python")
        .arg("backend/main.py")
        .spawn()
        .map_err(|e| e.to_string())?;
    
    Ok("Backend started".to_string())
}

#[tauri::command]
fn stop_python_backend(state: tauri::State<PythonBackend>) -> Result<String, String> {
    let mut process = state.process.lock().unwrap();
    if let Some(mut child) = process.take() {
        child.kill().map_err(|e| e.to_string())?;
        Ok("Backend stopped".to_string())
    } else {
        Ok("No backend running".to_string())
    }
}

fn main() {
    tauri::Builder::default()
        .manage(PythonBackend {
            process: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            start_python_backend,
            stop_python_backend
        ])
        .setup(|app| {
            // Auto-start Python backend
            let _ = start_python_backend();
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
*/