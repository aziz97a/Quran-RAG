import openai
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import os
import tempfile
import sys
from dotenv import load_dotenv
import time  

load_dotenv()

try:
    client = openai.OpenAI()
except openai.OpenAIError as e:
    print(f"OpenAI API istemcisi başlatılamadı. API anahtarınızın doğru ayarlandığından emin olun.")
    print(f"Hata: {e}")
    exit()

STT_SAMPLE_RATE = 16000
CHANNELS = 1
TTS_SAMPLE_RATE = 24000

conversation_history = [
    {"role": "system", "content": "You are a helpful voice assistant."}
]

is_recording_active = False
recorded_audio_frames = []

def audio_capture_callback(indata, frames, time, status):
    """Ses kartından gelen her blok için çağrılır."""
    global is_recording_active, recorded_audio_frames
    if status:
        print(status, file=sys.stderr)
    if is_recording_active:
        recorded_audio_frames.append(indata.copy())

def record_audio(filename="temp_user_input.wav", duration=15):
    """Belirli bir süre boyunca ses kaydeder."""
    global recorded_audio_frames

    print(f"{duration} saniye boyunca kayıt yapılıyor...")
    recorded_audio_frames = []
    try:
        with sd.InputStream(samplerate=STT_SAMPLE_RATE, channels=CHANNELS, dtype='float32', callback=audio_capture_callback):
            global is_recording_active
            is_recording_active = True
            time.sleep(duration)
            is_recording_active = False
        print("Kayıt tamamlandı.")
    except sd.PortAudioError as e:
        print(f"Ses kaydı sırasında PortAudio hatası: {e}")
        return None

    if not recorded_audio_frames:
        print("Hiçbir ses kaydedilmedi.")
        return None

    recording = np.concatenate(recorded_audio_frames, axis=0)
    wav.write(filename, STT_SAMPLE_RATE, recording)
    return filename

def transcribe_audio_openai(audio_filepath):
    """OpenAI Whisper API kullanarak ses dosyasını metne dönüştürür."""
    if not audio_filepath or not os.path.exists(audio_filepath):
        print("Geçerli bir ses dosyası yolu sağlanmadı.")
        return ""
    print("Ses metne dönüştürülüyor (Whisper)...")
    try:
        with open(audio_filepath, "rb") as audio_file:
            transcript_response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        transcribed_text = transcript_response.text
        print(f"Siz: {transcribed_text}")
        return transcribed_text
    except openai.APIError as e:
        print(f"Whisper API hatası: {e}")
        return ""
    except Exception as e:
        print(f"Transkripsiyon sırasında genel hata: {e}")
        return ""

def get_chatgpt_response(user_text):
    """Kullanıcı metnini ChatGPT'ye gönderir ve yanıtını alır."""
    global conversation_history
    if not user_text:
        return "Üzgünüm, ne dediğinizi anlayamadım."

    print("ChatGPT düşünüyor...")
    conversation_history.append({"role": "user", "content": user_text})

    try:
        response = client.chat.completions.create(
            messages=conversation_history,
            temperature=0.7
        )
        assistant_response = response.choices[0].message.content
        conversation_history.append({"role": "assistant", "content": assistant_response})
        return assistant_response
    except openai.APIError as e:
        print(f"ChatGPT API hatası: {e}")
        return "Üzgünüm, bir hata oluştu ve şu anda yanıt veremiyorum."
    except Exception as e:
        print(f"ChatGPT ile iletişimde genel hata: {e}")
        return "Beklenmedik bir sorun oluştu."

def speak_text_openai_streamed(text_to_speak):
    """OpenAI TTS API kullanarak metni PCM formatında akış halinde seslendirir."""
    if not text_to_speak:
        print("Seslendirilecek metin yok.")
        return

    print(f"Seslendiriliyor (akış): {text_to_speak[:60]}...")

    stream_active = False
    try:
        with client.audio.speech.with_streaming_response.create(
            model="tts-1",
            voice="coral",
            response_format="pcm",
            input=text_to_speak,
        ) as response:

            if response.status_code != 200:
                error_content = response.text if response.content else "No content"
                print(f"TTS API'sinden beklenmedik durum kodu: {response.status_code}. Hata: {error_content}")
                return

            with sd.OutputStream(
                samplerate=TTS_SAMPLE_RATE,
                channels=1,
                dtype='int16'
            ) as audio_stream:
                stream_active = True
                for chunk_bytes in response.iter_bytes(chunk_size=1024):
                    if chunk_bytes:
                        pcm_chunk_np = np.frombuffer(chunk_bytes, dtype=np.int16)
                        audio_stream.write(pcm_chunk_np)

        if stream_active:
            print("Seslendirme (akış) tamamlandı.")

    except openai.APIError as e:
        print(f"OpenAI TTS API hatası: {e}")
    except sd.PortAudioError as e:
        print(f"Sounddevice PortAudio hatası: {e}")
    except Exception as e:
        print(f"Seslendirme sırasında genel hata: {e}")

def main_loop():
    """Ana konuşma döngüsü."""
    print("\nOtomatik Sesli ChatGPT Asistanına Hoş Geldiniz!")
    print("Konuşmaya başlamak için Enter'a basın. Çıkmak için 'çıkış' yazıp Enter'a basın.")

    temp_dir = tempfile.gettempdir()
    temp_audio_filename = os.path.join(temp_dir, "user_voice_input.wav")
    recording_duration = 5  # Kayıt süresi (saniye)

    try:
        while True:
            user_command = input("\n> ").strip().lower()
            if user_command == 'çıkış':
                print("Görüşmek üzere!")
                break
            elif user_command == '':
                print("Dinleniyor...")
                recorded_file = record_audio(filename=temp_audio_filename, duration=recording_duration)

                if recorded_file:
                    transcribed_text = transcribe_audio_openai(recorded_file)

                    if transcribed_text:
                        assistant_response = get_chatgpt_response(transcribed_text)
                        speak_text_openai_streamed(assistant_response)
                    else:
                        no_understanding_message = "Ne dediğinizi tam olarak anlayamadım. Lütfen tekrar deneyin."
                        print(no_understanding_message)
                        speak_text_openai_streamed(no_understanding_message)
                else:
                    speak_text_openai_streamed("Ses kaydı alınamadı.")
            else:
                assistant_response = get_chatgpt_response(user_command)
                speak_text_openai_streamed(assistant_response)

    finally:
        if os.path.exists(temp_audio_filename):
            try:
                os.remove(temp_audio_filename)
            except Exception as e:
                print(f"Geçici dosya ({temp_audio_filename}) silinirken hata: {e}")

if _name_ == "_main_":
    main_loop()