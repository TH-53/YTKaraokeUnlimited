from faster_whisper import WhisperModel
from typing import List, Dict, Any

class WhisperAligner:
    def __init__(self, model_size: str = "medium", device: str = "cuda"):
        compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_with_timestamps(self, audio_path: str, prompt: str = None) -> List[Dict[str, Any]]:
        # Multilingual prompt primes the model to allow English, Spanish, German tokens simultaneously
        multilingual_prompt = (
            prompt or "Multilingual lyrics switching between Spanish, English, Deutsch, and Spanglish."
        )

        segments, _ = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            task="transcribe",
            vad_filter=True, # Isolate speech segments to stop language bleeding
            vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=multilingual_prompt # Unlocks multilingual BPE vocabulary
        )

        word_timestamps = []
        for segment in segments:
            for word in segment.words:
                word_timestamps.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "confidence": round(word.probability, 2)
                })

        return word_timestamps