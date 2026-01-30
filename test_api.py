import requests
import base64
import json

def test_local_api():
    try:
        with open("test_audio.mp3", "rb") as f:
            audio_bytes = f.read()
        
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        url = "http://127.0.0.1:8000/api/voice-detection"
        headers = {"Content-Type": "application/json", "x-api-key": "my_secret_key_12345"}
        payload = {"language": "English", "audioFormat": "mp3", "audioBase64": audio_base64}
        
        print("Testing API...")
        response = requests.post(url, json=payload, headers=headers)
        
        print("\n=== RESPONSE ===")
        print(f"Status: {response.status_code}")
        print(json.dumps(response.json(), indent=2))
        
    except FileNotFoundError:
        print("ERROR: Put a file named 'test_audio.mp3' in your project folder")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    test_local_api()