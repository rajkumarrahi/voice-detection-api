from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64
import io
import librosa
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_API_KEY = "my_secret_key_12345"

class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

def extract_audio_features(audio_data):
    try:
        y, sr = librosa.load(io.BytesIO(audio_data), sr=22050, mono=True)
        
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        pitch_std = np.std(pitch_values) if len(pitch_values) > 0 else 0
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        zcr_std = np.std(zcr)
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_std = np.std(spectral_centroids)
        rms = librosa.feature.rms(y=y)[0]
        rms_std = np.std(rms)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_std = np.std(mfccs)
        
        return {
            'pitch_std': float(pitch_std),
            'zcr_std': float(zcr_std),
            'spectral_std': float(spectral_std),
            'rms_std': float(rms_std),
            'mfcc_std': float(mfcc_std)
        }
    except Exception as e:
        logger.error(f"Feature extraction error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Audio processing failed")

def detect_ai_voice(features, language):
    score = 0.0
    reasons = []
    
    if features['pitch_std'] < 30:
        score += 0.25
        reasons.append("unnaturally consistent pitch")
    if features['spectral_std'] < 150:
        score += 0.25
        reasons.append("synthetic spectral patterns")
    if features['zcr_std'] < 0.04:
        score += 0.20
        reasons.append("robotic speech rhythm")
    if features['rms_std'] < 0.02:
        score += 0.15
        reasons.append("uniform energy distribution")
    if features['mfcc_std'] < 10:
        score += 0.15
        reasons.append("artificial vocal characteristics")
    
    is_ai = score > 0.50
    confidence = min(0.99, max(0.65, score if is_ai else (1 - score)))
    classification = "AI_GENERATED" if is_ai else "HUMAN"
    
    if is_ai and reasons:
        explanation = f"Detected {', '.join(reasons[:2])} characteristic of synthetic voice"
    elif is_ai:
        explanation = "AI-generated voice signatures detected"
    else:
        explanation = "Natural human voice with normal variations and organic speech patterns"
    
    return classification, confidence, explanation

@app.post("/api/voice-detection")
async def detect_voice(request: VoiceRequest, x_api_key: str = Header(...)):
    logger.info(f"Request received for language: {request.language}")
    
    if x_api_key != SECRET_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    valid_languages = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
    if request.language not in valid_languages:
        return {"status": "error", "language": request.language, "classification": "UNKNOWN", "confidenceScore": 0.0, "explanation": f"Language must be one of: {', '.join(valid_languages)}"}
    
    if request.audioFormat.lower() != "mp3":
        return {"status": "error", "language": request.language, "classification": "UNKNOWN", "confidenceScore": 0.0, "explanation": "Only MP3 format supported"}
    
    try:
        audio_bytes = base64.b64decode(request.audioBase64)
        logger.info(f"Audio decoded: {len(audio_bytes)} bytes")
    except:
        return {"status": "error", "language": request.language, "classification": "UNKNOWN", "confidenceScore": 0.0, "explanation": "Invalid base64 audio"}
    
    try:
        features = extract_audio_features(audio_bytes)
    except:
        return {"status": "error", "language": request.language, "classification": "UNKNOWN", "confidenceScore": 0.0, "explanation": "Audio processing failed"}
    
    try:
        classification, confidence, explanation = detect_ai_voice(features, request.language)
    except:
        return {"status": "error", "language": request.language, "classification": "UNKNOWN", "confidenceScore": 0.0, "explanation": "Detection failed"}
    
    return {"status": "success", "language": request.language, "classification": classification, "confidenceScore": round(confidence, 2), "explanation": explanation}

@app.get("/")
async def root():
    return {"message": "Voice Detection API is running!", "status": "healthy"}

@app.get("/health")
async def health():
    return {"status": "healthy"}