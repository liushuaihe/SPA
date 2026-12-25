import requests
import os


MEGALLM_API_KEY = os.environ["MEGALLM_API_KEY"]
response = requests.post(
    "https://ai.megallm.io/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {MEGALLM_API_KEY}",
        "Content-Type": "application/json"
    },
    json={
        "model": "claude-opus-4-1-20250805",
        "messages": [
            {
                "role": "user",
                "content": "理解代码"
            }
        ],
        "max_tokens": 100
    }
)

print(response.json())