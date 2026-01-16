"""
FastAPI application for real-time lip-syncing with TTS integration.
Accepts text input and generates lip-synced video using Wav2Lip.
"""

import os
import io
import tempfile
from typing import Optional, Literal

import cv2
import numpy as np
import torch
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

import audio
from models import Wav2Lip
from batch_face import RetinaFace
from hparams import hparams as hp


# Configuration
TTS_SERVER_URL = os.getenv("TTS_SERVER_URL", "http://tts:8000/generate")
ELEVENLABS_API_KEY_FILE = os.getenv("ELEVENLABS_API_KEY_FILE", "/run/secrets/elevenlabs_api_key")
VOICE_ID = os.getenv("VOICE_ID", "TX3LPaxmHKxFdv7VOQHJ")
DEFAULT_IMAGE_PATH = "/app/img/avatar.jpg"
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "./checkpoints/wav2lip_gan.pth")
FACE_DETECTION_MODEL_PATH = os.getenv("FACE_DETECTION_MODEL_PATH", "./checkpoints/mobilenet.pth")


def load_elevenlabs_api_key() -> str:
    """Load ElevenLabs API key from secrets file."""
    try:
        with open(ELEVENLABS_API_KEY_FILE, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        return os.getenv("ELEVENLABS_API_KEY", "")


app = FastAPI(
    title="Wav2Lip API",
    description="Real-time lip-syncing API with TTS integration",
    version="1.0.0"
)


class GenerateRequest(BaseModel):
    """Request model for video generation endpoint."""
    text: str
    tts_preference: Literal["elevenlabs", "coqui"] = "coqui"
    source_aud: str = ""
    split_sentences: bool = True
    streaming: bool = False
    speed: float = 1.0


class Wav2LipInference:
    """Inference pipeline for Wav2Lip lip-syncing."""
    
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.img_size = 96
        self.mel_step_size = 16
        self.wav2lip_batch_size = 8
        self.fps = 25.0
        self.pads = [0, 10, 0, 0]
        
        print(f'Using {self.device} for inference.')
        
        self.model = self._load_model()
        self.detector = self._load_face_detector()
        
    def _load_model(self) -> Wav2Lip:
        """Load Wav2Lip model with weights."""
        model = Wav2Lip()
        print(f"Loading checkpoint from: {CHECKPOINT_PATH}")
        
        if self.device == 'cuda':
            checkpoint = torch.load(CHECKPOINT_PATH)
        else:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=lambda storage, loc: storage)
        
        state_dict = checkpoint["state_dict"]
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        
        model = model.to(self.device)
        return model.eval()
    
    def _load_face_detector(self) -> RetinaFace:
        """Load RetinaFace face detector."""
        gpu_id = 0 if self.device == 'cuda' else -1
        return RetinaFace(
            gpu_id=gpu_id,
            model_path=FACE_DETECTION_MODEL_PATH,
            network="mobilenet"
        )
    
    def get_mel_chunks(self, wav_data: np.ndarray) -> list:
        """Convert audio waveform to mel-spectrogram chunks."""
        mel = audio.melspectrogram(wav_data)
        
        if np.isnan(mel.reshape(-1)).sum() > 0:
            raise ValueError('Mel contains NaN values!')
        
        mel_chunks = []
        mel_idx_multiplier = 80.0 / self.fps
        i = 0
        
        while True:
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + self.mel_step_size > len(mel[0]):
                mel_chunks.append(mel[:, len(mel[0]) - self.mel_step_size:])
                break
            mel_chunks.append(mel[:, start_idx:start_idx + self.mel_step_size])
            i += 1
        
        return mel_chunks
    
    def face_detect(self, images: list) -> list:
        """Detect faces in images and return bounding boxes."""
        results = []
        pady1, pady2, padx1, padx2 = self.pads
        
        for image in images:
            faces = self.detector([image])
            if faces and faces[0]:
                box, landmarks, score = faces[0][0]
                rect = tuple(map(int, box))
                
                y1 = max(0, rect[1] - pady1)
                y2 = min(image.shape[0], rect[3] + pady2)
                x1 = max(0, rect[0] - padx1)
                x2 = min(image.shape[1], rect[2] + padx2)
                
                results.append([image[y1:y2, x1:x2], (y1, y2, x1, x2)])
            else:
                raise ValueError('Face not detected in image!')
        
        return results
    
    def generate_video(self, image_path: str, audio_data: np.ndarray) -> bytes:
        """Generate lip-synced video from image and audio."""
        # Load image
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Get mel chunks
        mel_chunks = self.get_mel_chunks(audio_data)
        full_frames = [frame] * len(mel_chunks)
        
        # Detect face
        face_det_results = self.face_detect([frame])
        
        # Generate predictions
        predictions = []
        img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
        
        for i, m in enumerate(mel_chunks):
            face, coords = face_det_results[0]
            face = cv2.resize(face, (self.img_size, self.img_size))
            
            img_batch.append(face)
            mel_batch.append(m)
            frame_batch.append(full_frames[i].copy())
            coords_batch.append(coords)
            
            if len(img_batch) >= self.wav2lip_batch_size:
                predictions.extend(
                    self._process_batch(img_batch, mel_batch, frame_batch, coords_batch)
                )
                img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
        
        # Process remaining batch
        if img_batch:
            predictions.extend(
                self._process_batch(img_batch, mel_batch, frame_batch, coords_batch)
            )
        
        # Encode video
        return self._encode_video(predictions)
    
    def _process_batch(
        self, 
        img_batch: list, 
        mel_batch: list, 
        frame_batch: list, 
        coords_batch: list
    ) -> list:
        """Process a batch of frames through the model."""
        img_batch = np.asarray(img_batch)
        mel_batch = np.asarray(mel_batch)
        
        img_masked = img_batch.copy()
        img_masked[:, self.img_size // 2:] = 0
        
        img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.0
        mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])
        
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(self.device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(self.device)
        
        with torch.no_grad():
            pred = self.model(mel_batch, img_batch)
        
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        
        results = []
        for p, f, c in zip(pred, frame_batch, coords_batch):
            y1, y2, x1, x2 = c
            p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
            f[y1:y2, x1:x2] = p
            results.append(f)
        
        return results
    
    def _encode_video(self, frames: list) -> bytes:
        """Encode frames to MP4 video."""
        if not frames:
            raise ValueError("No frames to encode")
        
        height, width = frames[0].shape[:2]
        
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(tmp_path, fourcc, self.fps, (width, height))
            
            for frame in frames:
                out.write(frame)
            out.release()
            
            with open(tmp_path, 'rb') as f:
                video_bytes = f.read()
            
            return video_bytes
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


# Initialize inference pipeline at startup
inference_pipeline: Optional[Wav2LipInference] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the inference pipeline on startup."""
    global inference_pipeline
    inference_pipeline = Wav2LipInference()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": inference_pipeline.device if inference_pipeline else "not initialized"
    }


async def call_coqui_tts(request: GenerateRequest) -> bytes:
    """Call Coqui TTS server to generate audio."""
    payload = {
        "text": request.text,
        "source_aud": request.source_aud,
        "split_sentences": request.split_sentences,
        "streaming": request.streaming,
        "speed": request.speed
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(TTS_SERVER_URL, json=payload)
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"TTS server error: {response.text}"
            )
        
        return response.content


async def call_elevenlabs_tts(text: str) -> bytes:
    """Call ElevenLabs API to generate audio."""
    api_key = load_elevenlabs_api_key()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="ElevenLabs API key not configured"
        )
    
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}"
    
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": api_key
    }
    
    payload = {
        "text": text,
        "model_id": "eleven_monolingual_v1",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.5
        }
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(url, json=payload, headers=headers)
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"ElevenLabs API error: {response.text}"
            )
        
        return response.content


def audio_bytes_to_numpy(audio_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Convert audio bytes to numpy array."""
    import librosa
    
    audio_io = io.BytesIO(audio_bytes)
    wav_data, _ = librosa.load(audio_io, sr=sample_rate)
    return wav_data


@app.post("/generate")
async def generate_video(request: GenerateRequest):
    """
    Generate a lip-synced video from text input.
    
    The text is first converted to audio using the specified TTS provider,
    then the audio is used to generate a lip-synced video with the predefined avatar.
    """
    if inference_pipeline is None:
        raise HTTPException(status_code=503, detail="Inference pipeline not initialized")
    
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    # Get audio from TTS
    if request.tts_preference == "elevenlabs":
        audio_bytes = await call_elevenlabs_tts(request.text)
    else:
        audio_bytes = await call_coqui_tts(request)
    
    # Convert audio to numpy array
    audio_data = audio_bytes_to_numpy(audio_bytes)
    
    # Generate video
    video_bytes = inference_pipeline.generate_video(DEFAULT_IMAGE_PATH, audio_data)
    
    return Response(
        content=video_bytes,
        media_type="video/mp4",
        headers={"Content-Disposition": "attachment; filename=output.mp4"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004, reload=True)
