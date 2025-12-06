#!/bin/bash
# ============================================================
# VoiceAI Studio - Installation Scripts
# Choose your installation option
# ============================================================

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}→ $1${NC}"
}

# ============================================================
# OPTION 1: MINIMAL INSTALLATION
# ============================================================
install_minimal() {
    print_header "Installing VoiceAI Studio - MINIMAL"
    
    print_info "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    print_success "Virtual environment created"
    
    print_info "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_info "Installing core dependencies..."
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install SpeechRecognition scikit-learn
    pip install python-dotenv aiofiles
    
    print_success "Minimal installation complete!"
    print_info "What you have: Basic diarization + Google Speech API"
    print_info "Start server: python backend/main.py"
}

# ============================================================
# OPTION 2: RECOMMENDED INSTALLATION
# ============================================================
install_recommended() {
    print_header "Installing VoiceAI Studio - RECOMMENDED"
    
    print_info "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    print_success "Virtual environment created"
    
    print_info "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_info "Installing core dependencies..."
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy
    pip install scikit-learn jiwer python-dotenv aiofiles
    
    print_info "Installing PyTorch (CPU)..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    
    print_info "Installing Whisper (this may take a few minutes)..."
    pip install openai-whisper
    
    print_info "Installing backup ASR..."
    pip install SpeechRecognition
    
    print_success "Recommended installation complete!"
    print_info "What you have: Good diarization + Whisper ASR (99+ languages)"
    print_info "Start server: python backend/main.py"
}

# ============================================================
# OPTION 3: ADVANCED INSTALLATION (GPU)
# ============================================================
install_advanced() {
    print_header "Installing VoiceAI Studio - ADVANCED (GPU)"
    
    print_info "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    print_success "Virtual environment created"
    
    print_info "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_info "Installing core dependencies..."
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy
    pip install scikit-learn jiwer python-dotenv aiofiles
    
    print_info "Installing PyTorch with CUDA support..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
    
    print_info "Installing Whisper..."
    pip install openai-whisper
    
    print_info "Installing Pyannote (advanced diarization)..."
    pip install pyannote.audio
    
    print_info "Installing backup ASR..."
    pip install SpeechRecognition
    
    print_success "Advanced installation complete!"
    print_info "What you have: Excellent diarization (Pyannote) + Whisper ASR"
    print_info "Note: Pyannote requires HuggingFace token for some models"
    print_info "Get token: https://huggingface.co/settings/tokens"
    print_info "Set token: export HUGGINGFACE_TOKEN=your_token"
    print_info "Start server: python backend/main.py"
}

# ============================================================
# OPTION 4: FULL INSTALLATION
# ============================================================
install_full() {
    print_header "Installing VoiceAI Studio - FULL (All Features)"
    
    print_info "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    print_success "Virtual environment created"
    
    print_info "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_info "Installing core dependencies..."
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy
    pip install scikit-learn jiwer python-dotenv aiofiles
    
    print_info "Installing PyTorch with CUDA support..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
    
    print_info "Installing Whisper..."
    pip install openai-whisper
    
    print_info "Installing Pyannote..."
    pip install pyannote.audio
    
    print_info "Installing SpeechBrain..."
    pip install speechbrain
    
    print_info "Installing NeMo (this will take several minutes)..."
    pip install Cython
    pip install nemo_toolkit[asr]
    
    print_info "Installing backup ASR..."
    pip install SpeechRecognition
    
    print_success "Full installation complete!"
    print_info "What you have: ALL models and features"
    print_info "- NeMo: Best accuracy"
    print_info "- Whisper: Multilingual ASR"
    print_info "- Pyannote: Advanced diarization"
    print_info "- SpeechBrain: Additional features"
    print_info "Start server: python backend/main.py"
}

# ============================================================
# SYSTEM DEPENDENCY CHECK
# ============================================================
check_system_deps() {
    print_header "Checking System Dependencies"
    
    # Check Python
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version)
        print_success "Python: $PYTHON_VERSION"
    else
        print_error "Python 3 not found. Please install Python 3.8+"
        exit 1
    fi
    
    # Check pip
    if command -v pip3 &> /dev/null; then
        print_success "pip3 found"
    else
        print_error "pip3 not found. Please install pip"
        exit 1
    fi
    
    # Check ffmpeg
    if command -v ffmpeg &> /dev/null; then
        print_success "ffmpeg found"
    else
        print_error "ffmpeg not found"
        print_info "Install: sudo apt-get install ffmpeg (Ubuntu)"
        print_info "Install: brew install ffmpeg (macOS)"
    fi
    
    # Check CUDA (optional)
    if command -v nvidia-smi &> /dev/null; then
        print_success "NVIDIA GPU detected"
        nvidia-smi --query-gpu=name --format=csv,noheader
    else
        print_info "No NVIDIA GPU detected (CPU mode will be used)"
    fi
    
    echo ""
}

# ============================================================
# VERIFICATION
# ============================================================
verify_installation() {
    print_header "Verifying Installation"
    
    source venv/bin/activate
    
    print_info "Checking Python packages..."
    python3 << EOF
import sys
print(f"Python: {sys.version}")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
except ImportError:
    print("✗ PyTorch not installed")

try:
    import librosa
    print(f"✓ Librosa {librosa.__version__}")
except ImportError:
    print("✗ Librosa not installed")

try:
    import fastapi
    print(f"✓ FastAPI {fastapi.__version__}")
except ImportError:
    print("✗ FastAPI not installed")

try:
    import whisper
    print("✓ Whisper loaded")
except ImportError:
    print("✗ Whisper not available")

try:
    import nemo.collections.asr as nemo_asr
    print("✓ NeMo loaded")
except ImportError:
    print("✗ NeMo not available")

try:
    from pyannote.audio import Pipeline
    print("✓ Pyannote loaded")
except ImportError:
    print("✗ Pyannote not available")

try:
    import speech_recognition
    print("✓ SpeechRecognition loaded")
except ImportError:
    print("✗ SpeechRecognition not available")

print("\n✓ Core libraries verified!")
EOF
}

# ============================================================
# CREATE PROJECT STRUCTURE
# ============================================================
create_structure() {
    print_header "Creating Project Structure"
    
    mkdir -p backend
    mkdir -p uploads
    mkdir -p output
    mkdir -p temp
    mkdir -p frontend/src
    
    print_success "Directories created"
    print_info "Project structure:"
    print_info "  backend/     - Python backend code"
    print_info "  uploads/     - Uploaded audio files"
    print_info "  output/      - Processing results"
    print_info "  temp/        - Temporary files"
    print_info "  frontend/    - React frontend"
}

# ============================================================
# MAIN MENU
# ============================================================
show_menu() {
    clear
    print_header "VoiceAI Studio - Installation"
    echo ""
    echo "Select installation option:"
    echo ""
    echo "1) Minimal      - Quick start, basic features (~2GB, 5 min)"
    echo "2) Recommended  - Best balance (~5GB, 15 min) [RECOMMENDED]"
    echo "3) Advanced     - Better accuracy, needs GPU (~7GB, 20 min)"
    echo "4) Full         - All features (~15GB, 45 min)"
    echo ""
    echo "5) Check system dependencies"
    echo "6) Verify existing installation"
    echo "7) Create project structure"
    echo ""
    echo "0) Exit"
    echo ""
    read -p "Enter choice [0-7]: " choice
    
    case $choice in
        1)
            check_system_deps
            install_minimal
            verify_installation
            ;;
        2)
            check_system_deps
            install_recommended
            verify_installation
            ;;
        3)
            check_system_deps
            install_advanced
            verify_installation
            ;;
        4)
            check_system_deps
            install_full
            verify_installation
            ;;
        5)
            check_system_deps
            ;;
        6)
            verify_installation
            ;;
        7)
            create_structure
            ;;
        0)
            echo "Exiting..."
            exit 0
            ;;
        *)
            print_error "Invalid option"
            sleep 2
            show_menu
            ;;
    esac
}

# ============================================================
# WINDOWS POWERSHELL VERSION
# ============================================================
# Save as: install.ps1
: << 'POWERSHELL_SCRIPT'
# VoiceAI Studio - Windows Installation Script

function Install-Minimal {
    Write-Host "Installing VoiceAI Studio - MINIMAL" -ForegroundColor Blue
    
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    
    pip install --upgrade pip setuptools wheel
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install SpeechRecognition scikit-learn
    
    Write-Host "Installation complete!" -ForegroundColor Green
}

function Install-Recommended {
    Write-Host "Installing VoiceAI Studio - RECOMMENDED" -ForegroundColor Blue
    
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    
    pip install --upgrade pip setuptools wheel
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy scikit-learn jiwer
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install openai-whisper
    pip install SpeechRecognition
    
    Write-Host "Installation complete!" -ForegroundColor Green
}

function Install-Advanced {
    Write-Host "Installing VoiceAI Studio - ADVANCED" -ForegroundColor Blue
    
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    
    pip install --upgrade pip setuptools wheel
    pip install fastapi uvicorn[standard] websockets python-multipart
    pip install librosa soundfile pydub numpy scipy scikit-learn jiwer
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install openai-whisper
    pip install pyannote.audio
    
    Write-Host "Installation complete!" -ForegroundColor Green
}

Write-Host "VoiceAI Studio - Windows Installation" -ForegroundColor Cyan
Write-Host "1) Minimal"
Write-Host "2) Recommended"
Write-Host "3) Advanced"
$choice = Read-Host "Select option [1-3]"

switch ($choice) {
    1 { Install-Minimal }
    2 { Install-Recommended }
    3 { Install-Advanced }
}
POWERSHELL_SCRIPT

# ============================================================
# RUN
# ============================================================

# Check if running as script
if [ "${BASH_SOURCE[0]}" -ef "$0" ]; then
    show_menu
fi