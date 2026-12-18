import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

cert = ROOT / os.getenv("SIGNLENS_CERT", "certs/cert.pem")
key = ROOT / os.getenv("SIGNLENS_KEY", "certs/key.pem")
https = cert.exists() and key.exists()
if not https:
    print("인증서가 없어 HTTP로 뜬다. 스마트폰 카메라는 열리지 않는다. README의 HTTPS 절을 본다.")

uvicorn.run(
    "server.main:app",
    host=os.getenv("SIGNLENS_HOST", "0.0.0.0"),
    port=int(os.getenv("SIGNLENS_PORT", "8443")),
    ssl_certfile=str(cert) if https else None,
    ssl_keyfile=str(key) if https else None,
)
