from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from app import config

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def required_api_key(key: str | None = Security(api_key_header)) -> None:

    # No key configured -> open local development
    if not config.API_KEY:
        return
    
    if key != config.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")