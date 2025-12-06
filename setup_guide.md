# VoiceAI Studio - Installation & Setup Guide

## 🎯 Overview
Real-time multi-speaker diarization and translation system using NVIDIA NeMo, PyTorch, and Tauri.

## 📋 Prerequisites

### System Requirements
- **OS**: Windows 10/11, macOS 10.15+, or Linux (Ubuntu 20.04+)
- **GPU**: NVIDIA GPU with CUDA 11.8+ (recommended for optimal performance)
- **RAM**: 16GB minimum, 32GB recommended
- **Storage**: 10GB free space for models

### Software Requirements
- **Python**: 3.8-3.10
- **Node.js**: 16+ and npm
- **Rust**: Latest stable (for Tauri)
- **CUDA Toolkit**: 11.8+ (if using GPU)

---

## 🔧 Backend Setup (Python)

### 1. Create Virtual Environment

```bash
# Navigate to project directory
cd voiceai-studio

# Create virtual environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support (GPU)
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# OR for CPU only:
# pip install torch torchvision torchaudio

# Install NVIDIA NeMo with ASR support
pip install nemo_toolkit[asr]
#If nemo didn't work
pip install pyannote.audio

# Install additional dependencies
pip install fastapi uvicorn websockets python-multipart
pip install librosa soundfile pydub numpy scipy
pip install transformers sentencepiece
pip install jiwer pyannote.metrics
pip install python-dotenv aiofiles
```

### 3. Download NeMo Models

```python
# Create a setup script: download_models.py
import nemo.collections.asr as nemo_asr

# Download ASR model
asr_model = nemo_asr.models.ASRModel.from_pretrained('stt_en_conformer_ctc_large')

# Download speaker diarization models
from nemo.collections.asr.models import ClusteringDiarizer
# Models will auto-download on first use

print("Models downloaded successfully!")
```

Run the script:
```bash
python download_models.py
```

### 4. Project Structure

```
voiceai-studio/
├── backend/
│   ├── main.py                 # FastAPI server
│   ├── models/                 # NeMo models cache
│   ├── uploads/                # Temporary audio storage
│   ├── output/                 # Processing results
│   └── requirements.txt
├── src/                        # Frontend React/Tauri
├── src-tauri/                  # Rust backend
└── public/
```

### 5. Create requirements.txt

```txt
torch>=2.0.0
torchaudio>=2.0.0
nemo-toolkit[asr]>=1.22.0
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
websockets>=12.0
python-multipart>=0.0.6
librosa>=0.10.0
soundfile>=0.12.0
pydub>=0.25.0
numpy>=1.24.0
scipy>=1.11.0
transformers>=4.35.0
sentencepiece>=0.1.99
jiwer>=3.0.0
pyannote.metrics>=3.2.0
python-dotenv>=1.0.0
aiofiles>=23.2.0
```

### 6. Start Backend Server

```bash
# Development mode
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## 🎨 Frontend Setup (Tauri + React)

### 1. Install Node Dependencies

```bash
# Install frontend dependencies
npm install

# Install Tauri CLI
npm install --save-dev @tauri-apps/cli

# Install Tauri API
npm install @tauri-apps/api
```

### 2. Install Additional Frontend Libraries

```bash
npm install lucide-react
npm install clsx tailwind-merge
npm install axios
```

### 3. Setup Tailwind CSS

```bash
npm install -D tailwindcss postcss autoprefixer
npx tailwindcss init -p
```

**tailwind.config.js:**
```javascript
/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'slate': {
          950: '#020617',
        }
      }
    },
  },
  plugins: [],
}
```

### 4. Install Rust and Tauri

```bash
# Install Rust (if not installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Initialize Tauri
npm install @tauri-apps/cli
npx tauri init
```

### 5. Configure Tauri

Update `src-tauri/tauri.conf.json`:
```json
{
  "build": {
    "beforeDevCommand": "npm run dev",
    "beforeBuildCommand": "npm run build",
    "devPath": "http://localhost:5173",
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
        "scope": ["$AUDIO/*", "$DOWNLOAD/*"]
      },
      "dialog": {
        "all": true
      },
      "http": {
        "all": true,
        "scope": ["http://localhost:8000/**"]
      }
    },
    "bundle": {
      "active": true,
      "identifier": "com.voiceai.studio",
      "icon": [
        "icons/icon.png"
      ]
    },
    "windows": [
      {
        "title": "VoiceAI Studio",
        "width": 1200,
        "height": 800
      }
    ]
  }
}
```

### 6. Run Development Server

```bash
# Start frontend dev server
npm run dev

# In another terminal, start Tauri
npm run tauri dev
```

---

## 🚀 Running the Application

### Development Mode

**Terminal 1 - Python Backend:**
```bash
cd voiceai-studio
source venv/bin/activate  # or venv\Scripts\activate on Windows
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 - Tauri Frontend:**
```bash
npm run tauri dev
```

### Production Build

```bash
# Build frontend and Tauri app
npm run tauri build

# Executable will be in:
# src-tauri/target/release/bundle/
```

---

## 🧪 Testing

### Test Backend API

```bash
# Test health endpoint
curl http://localhost:8000/api/health

# Test with sample audio
curl -X POST -F "file=@sample.wav" http://localhost:8000/api/upload
```

### Test Frontend

```bash
npm test
```

---

## 📊 Model Performance Optimization

### GPU Acceleration

```python
# Check CUDA availability
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
```

### Memory Optimization

```python
# In main.py, add:
torch.cuda.empty_cache()  # Clear GPU memory
torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
```

### Batch Processing

For real-time processing, use smaller chunk sizes (0.5-1 second) to reduce latency.

---

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```python
# Reduce batch size or use CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU
```

**2. NeMo Model Download Fails**
```bash
# Manually download models
export NEMO_CACHE_DIR=/path/to/cache
```

**3. Tauri Build Fails**
```bash
# Update Rust
rustup update stable

# Clear cache
rm -rf src-tauri/target
```

**4. WebSocket Connection Issues**
- Check firewall settings
- Ensure backend is running on correct port
- Verify CORS configuration

---

## 📈 Performance Metrics

Expected performance on recommended hardware:

- **Diarization Accuracy**: DER < 10%
- **Transcription Accuracy**: WER < 8%
- **Processing Speed**: 2-3x real-time on GPU
- **Latency**: < 500ms for real-time processing

---

## 🔐 Security Considerations

1. **Never expose API keys** in frontend code
2. **Validate all audio inputs** for malicious content
3. **Rate limit API endpoints** to prevent abuse
4. **Use HTTPS** in production
5. **Sanitize file uploads** and limit file sizes

---

## 📚 Additional Resources

- [NVIDIA NeMo Documentation](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/)
- [Tauri Documentation](https://tauri.app/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

## 🤝 Support

For issues and questions:
1. Check the troubleshooting section
2. Review logs in `backend/logs/`
3. Open an issue on GitHub

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🎉 Next Steps

1. **Customize the UI** to match your brand
2. **Add more languages** for translation
3. **Implement user authentication**
4. **Add cloud storage integration**
5. **Deploy to production server**

Happy coding! 🚀