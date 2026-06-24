import requests
import json
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1:8b"

def generate_reply(prompt):
    payload ={
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_ctx": 2048,
            "temperature": 0.7,
            "num_predict": 400
        }
    }

    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()

    output = ""
    for line in response.iter_lines():
        if line:
            data = json.loads(line.decode('utf-8'))
            token = data.get("response", "")
            print (token, end='', flush=True)
            output += token

    return response.json()["response"]