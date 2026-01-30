from gtts import gTTS

print("Generating AI voice...")
text = "Hello, this is a test of AI generated voice for the hackathon project"
tts = gTTS(text=text, lang='en')
tts.save("test_audio.mp3")
print("AI voice saved as test_audio.mp3")