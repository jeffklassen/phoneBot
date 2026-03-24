from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""

    # LLM provider: "anthropic", "claude-code", or "ollama"
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-4-6"

    # Anthropic (when llm_provider = "anthropic")
    anthropic_api_key: str = ""

    # Ollama (when llm_provider = "ollama")
    ollama_base_url: str = "http://localhost:11434"

    # Provider selection: "elevenlabs" or "qwen3"
    tts_provider: str = "elevenlabs"
    # Provider selection: "deepgram" or "qwen3"
    stt_provider: str = "deepgram"

    # ElevenLabs (when tts_provider = "elevenlabs")
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_turbo_v2"

    # Qwen3-TTS (when tts_provider = "qwen3")
    qwen3_tts_model: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    qwen3_tts_voice: str = ""
    qwen3_tts_ref_audio: str = ""
    qwen3_tts_speed: float = 1.0

    # Deepgram (when stt_provider = "deepgram")
    deepgram_api_key: str = ""

    # Qwen3-ASR (when stt_provider = "qwen3")
    qwen3_asr_model: str = "mlx-community/Qwen3-ASR-0.6B-8bit"
    qwen3_asr_chunk_duration_s: float = 2.0

    # Server
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    public_base_url: str = "http://localhost:8000"

    # Database
    database_path: str = "./data/phonebot.db"

    # Hold detection
    silence_threshold_rms: float = 200.0
    hold_confirm_ms: int = 3000
    speech_resume_threshold_rms: float = 800.0
    speech_confirm_ms: int = 500
    music_energy_ratio_threshold: float = 0.70
    music_variance_threshold: float = 5000.0

    # Bot behavior
    max_call_duration_minutes: int = 30
    max_hold_wait_minutes: int = 20
    barge_in_enabled: bool = True


settings = Settings()
