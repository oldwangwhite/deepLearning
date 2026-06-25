import speech_recognition as sr

r = sr.Recognizer()
mic = sr.Microphone()

print("测试麦克风... 请对着麦克风说一句话（例如 '你好'）")

with mic as source:
    r.adjust_for_ambient_noise(source, duration=1)
    print("开始录音...")
    audio = r.listen(source, timeout=5, phrase_time_limit=5)

try:
    text = r.recognize_google(audio, language="zh-CN")
    print(f"识别结果: {text}")
except sr.UnknownValueError:
    print("无法识别语音")
except sr.RequestError:
    print("网络错误，请检查网络连接")
except Exception as e:
    print(f"其他错误: {e}")