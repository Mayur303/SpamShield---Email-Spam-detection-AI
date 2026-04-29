"""
═══════════════════════════════════════════════════════════════════
 SpamShield AI — FastAPI Backend Server
 REST API for email spam detection using fine-tuned BERT model.
 Supports Mock Mode for testing without a trained model.
═══════════════════════════════════════════════════════════════════

 Usage:
   python app.py                  # Start in auto-detect mode
   python app.py --mock           # Force mock mode (no model needed)
   python app.py --port 8000      # Custom port
═══════════════════════════════════════════════════════════════════
"""

import os
import re
import sys
import json
import random
import logging
import argparse
from typing import Optional

import torch
import nltk
from nltk.stem import WordNetLemmatizer

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SpamShield-API")

# ═══════════════ CONFIGURATION ═══════════════

MODEL_DIR = "model"
MOCK_MODE = False  # Set True to bypass model loading, auto-detected if model not found

# ═══════════════ NLTK SETUP ═══════════════

def setup_nltk():
    """Download NLTK resources for lemmatization."""
    for pkg in ["wordnet", "omw-1.4"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

# Initialize lazily — don't call at import time
lemmatizer = WordNetLemmatizer()

# ═══════════════ SPAM INDICATOR KEYWORDS ═══════════════

SPAM_INDICATORS = {
    "high": [
        "congratulations", "winner", "lottery", "prize", "claim",
        "urgent", "act now", "free", "cash", "million", "billion",
        "bank account", "social security", "ssn", "password",
        "suspended", "compromised", "verify your account",
        "click here", "limited time", "expires tonight", "forfeited",
    ],
    "medium": [
        "offer", "discount", "deal", "guaranteed", "opportunity",
        "selected", "exclusive", "promotion", "unsubscribe", "opt-out",
        "credit card", "investment", "earn money", "work from home",
        "risk free",
    ],
    "low": [
        "dear customer", "valued customer", "dear friend", "dear sir",
        "automated message", "do not reply", "bulk mail", ".tk", ".xyz",
    ],
}

# ═══════════════ LEMMATIZATION MAP ═══════════════
# Extended dictionary for common transformations to show in the UI

LEMMA_MAP = {
    "running": "run", "selected": "select", "congratulations": "congratulate",
    "winning": "win", "winner": "win", "claimed": "claim", "claiming": "claim",
    "immediately": "immediate", "expires": "expire", "forfeited": "forfeit",
    "suspended": "suspend", "unauthorized": "unauthorized", "detected": "detect",
    "verified": "verify", "required": "require", "working": "work",
    "finished": "finish", "passing": "pass", "rescheduled": "reschedule",
    "completed": "complete", "scheduled": "schedule", "contributions": "contribution",
    "discussions": "discussion", "outstanding": "outstanding", "looking": "look",
    "automated": "automate", "randomly": "random", "personal": "person",
    "information": "inform", "entries": "entry", "worldwide": "world",
    "permanently": "permanent", "confirmation": "confirm", "regarding": "regard",
    "discussed": "discuss", "reviewing": "review", "submitted": "submit",
    "waiting": "wait", "processing": "process", "received": "receive",
    "collected": "collect", "transferred": "transfer",
}


# ═══════════════ MODEL LOADING ═══════════════

tokenizer_model = None
bert_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """Load the fine-tuned BERT model from disk."""
    global tokenizer_model, bert_model

    if MOCK_MODE:
        logger.info("🔶 Running in MOCK MODE — no model loaded")
        return

    if not os.path.exists(MODEL_DIR):
        logger.warning(f"⚠️  Model directory '{MODEL_DIR}/' not found.")
        logger.warning("   Falling back to MOCK MODE.")
        logger.warning("   Run `python train.py` first to train the model.")
        return

    try:
        from transformers import BertTokenizer, BertForSequenceClassification

        logger.info(f"🧠 Loading BERT model from ./{MODEL_DIR}/...")
        tokenizer_model = BertTokenizer.from_pretrained(MODEL_DIR)
        bert_model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
        bert_model.to(device)
        bert_model.eval()
        logger.info(f"   ✅ Model loaded on {device}")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        logger.warning("   Falling back to MOCK MODE.")


# ═══════════════ ANALYSIS FUNCTIONS ═══════════════

def detect_indicators(text: str) -> list:
    """Detect spam indicator keywords in the text, grouped by severity."""
    text_lower = text.lower()
    detected = []

    for kw in SPAM_INDICATORS["high"]:
        if kw in text_lower:
            detected.append({"text": kw, "level": "high"})

    for kw in SPAM_INDICATORS["medium"]:
        if kw in text_lower:
            detected.append({"text": kw, "level": "medium"})

    for kw in SPAM_INDICATORS["low"]:
        if kw in text_lower:
            detected.append({"text": kw, "level": "low"})

    # ALL CAPS detection
    caps = re.findall(r"\b[A-Z]{3,}\b", text)
    if len(caps) > 2:
        detected.append({"text": f"{len(caps)} ALL-CAPS words", "level": "medium"})

    # Excessive punctuation
    punct = re.findall(r"[!?]{2,}", text)
    if punct:
        detected.append({"text": "Excessive punctuation", "level": "medium"})

    # Suspicious URLs
    urls = re.findall(r"https?://\S+", text, re.IGNORECASE)
    suspicious = [u for u in urls if any(s in u for s in [".tk", ".xyz", "verify", "login"])]
    if suspicious:
        detected.append({"text": "Suspicious URLs", "level": "high"})

    return detected[:10]  # Limit to 10 indicators


def get_tokens(text: str) -> list:
    """Tokenize text using the BERT WordPiece tokenizer."""
    if tokenizer_model is not None:
        # Real BERT tokenization
        tokens = tokenizer_model.tokenize(text[:1000])  # Limit for display
        return tokens[:50]
    else:
        # Simulated WordPiece tokenization (mock mode)
        words = text.split()
        tokens = []
        for word in words:
            clean = re.sub(r"[^a-zA-Z0-9']", "", word).lower()
            if not clean:
                continue
            if len(clean) > 8 and random.random() > 0.4:
                mid = len(clean) // 2
                tokens.append(clean[:mid])
                tokens.append("##" + clean[mid:])
            else:
                tokens.append(clean)
        return tokens[:50]


def get_lemmas(text: str) -> list:
    """Find words that have different lemma (base) forms."""
    words = text.split()
    unique_words = list(dict.fromkeys(
        re.sub(r"[^a-zA-Z]", "", w).lower()
        for w in words if len(re.sub(r"[^a-zA-Z]", "", w)) > 3
    ))

    lemmas = []
    for word in unique_words[:20]:
        # Check our extended map first
        if word in LEMMA_MAP:
            if LEMMA_MAP[word] != word:
                lemmas.append({"original": word, "lemma": LEMMA_MAP[word]})
        else:
            # Use NLTK lemmatizer
            lemma = lemmatizer.lemmatize(word)
            if lemma != word:
                lemmas.append({"original": word, "lemma": lemma})

    return lemmas[:10]


def predict_with_model(text: str) -> dict:
    """Run BERT inference on the text. Returns spam probability and confidence scores."""
    if bert_model is None or tokenizer_model is None:
        return None

    encoding = tokenizer_model.encode_plus(
        text,
        add_special_tokens=True,
        max_length=256,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    ham_prob = float(probs[0])
    spam_prob = float(probs[1])

    return {
        "spam_probability": spam_prob,
        "confidence_scores": {
            "spam": round(spam_prob * 100, 1),
            "ham": round(ham_prob * 100, 1),
        },
    }


def predict_mock(text: str) -> dict:
    """Mock prediction based on keyword heuristic. Used when no model is trained."""
    text_lower = text.lower()
    score = 0.0

    for kw in SPAM_INDICATORS["high"]:
        if kw in text_lower:
            score += 12 + random.random() * 5

    for kw in SPAM_INDICATORS["medium"]:
        if kw in text_lower:
            score += 5 + random.random() * 3

    for kw in SPAM_INDICATORS["low"]:
        if kw in text_lower:
            score += 2 + random.random() * 2

    caps = re.findall(r"\b[A-Z]{3,}\b", text)
    if len(caps) > 2:
        score += len(caps) * 2

    punct = re.findall(r"[!?]{2,}", text)
    if punct:
        score += len(punct) * 3

    urls = re.findall(r"https?://\S+", text, re.IGNORECASE)
    suspicious = [u for u in urls if any(s in u for s in [".tk", ".xyz", "verify", "login"])]
    if suspicious:
        score += len(suspicious) * 8

    # Normalize to 0-100
    score = min(100, max(0, score + random.uniform(-3, 3)))
    score = round(score, 1)
    ham = round(100 - score, 1)

    return {
        "spam_probability": score / 100,
        "confidence_scores": {
            "spam": score,
            "ham": ham,
        },
    }


# ═══════════════ FASTAPI APP ═══════════════

app = FastAPI(
    title="SpamShield AI API",
    description="Email spam detection using BERT NLP model",
    version="3.2.0",
)

# CORS — allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files
app.mount("/static", StaticFiles(directory="."), name="static")


# ── Request / Response Models ──

class AnalyzeRequest(BaseModel):
    subject: Optional[str] = ""
    body: str


class IndicatorItem(BaseModel):
    text: str
    level: str  # "high", "medium", "low"


class LemmaItem(BaseModel):
    original: str
    lemma: str


class AnalyzeResponse(BaseModel):
    spam_probability: float
    confidence_scores: dict
    tokens: list
    lemmas: list
    indicators: list
    is_mock: bool


# ── Routes ──

@app.get("/style.css")
async def serve_css():
    """Serve the stylesheet."""
    return FileResponse("style.css", media_type="text/css")


@app.get("/app.js")
async def serve_js():
    """Serve the JavaScript."""
    return FileResponse("app.js", media_type="application/javascript")


@app.get("/")
async def serve_frontend():
    """Serve the frontend index.html."""
    return FileResponse("index.html")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": bert_model is not None,
        "mock_mode": bert_model is None,
        "device": device,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_email(request: AnalyzeRequest):
    """
    Analyze an email for spam probability.
    Returns spam score, BERT confidence, tokens, lemmas, and indicators.
    """
    body = request.body.strip()
    subject = (request.subject or "").strip()

    if not body:
        raise HTTPException(status_code=400, detail="Email body is required")

    full_text = f"{subject} {body}".strip()

    logger.info(f"📧 Analyzing email ({len(body)} chars) | Subject: {subject[:50]}...")

    # ── Step 1: Predict ──
    if bert_model is not None:
        prediction = predict_with_model(full_text)
        is_mock = False
        logger.info(f"   🧠 BERT prediction: {prediction['confidence_scores']}")
    else:
        prediction = predict_mock(full_text)
        is_mock = True
        logger.info(f"   🔶 Mock prediction: {prediction['confidence_scores']}")

    # ── Step 2: Tokenization ──
    tokens = get_tokens(body)
    logger.info(f"   🔤 Tokens: {len(tokens)}")

    # ── Step 3: Lemmatization ──
    lemmas = get_lemmas(body)
    logger.info(f"   📖 Lemmas: {len(lemmas)}")

    # ── Step 4: Indicators ──
    indicators = detect_indicators(full_text)
    logger.info(f"   🚩 Indicators: {len(indicators)}")

    return AnalyzeResponse(
        spam_probability=prediction["spam_probability"],
        confidence_scores=prediction["confidence_scores"],
        tokens=tokens,
        lemmas=lemmas,
        indicators=indicators,
        is_mock=is_mock,
    )


# ═══════════════ STARTUP ═══════════════

@app.on_event("startup")
async def startup_event():
    """Load model on server startup."""
    logger.info("📦 Setting up NLTK data...")
    setup_nltk()
    load_model()
    mode = "MOCK" if bert_model is None else "BERT"
    logger.info("")
    logger.info("═" * 50)
    logger.info(f"  🚀 SpamShield AI API running [{mode} MODE]")
    logger.info(f"  📡 http://localhost:8000")
    logger.info(f"  📡 http://localhost:8000/docs  (Swagger UI)")
    logger.info("═" * 50)
    logger.info("")


# ═══════════════ MAIN ═══════════════

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="SpamShield AI API Server")
    parser.add_argument("--mock", action="store_true", help="Force mock mode")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    args = parser.parse_args()

    if args.mock:
        MOCK_MODE = True

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
