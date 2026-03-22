from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""

    # Anthropic
    anthropic_api_key: str = ""

    # ElevenLabs
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_turbo_v2"

    # Deepgram
    deepgram_api_key: str = ""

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
