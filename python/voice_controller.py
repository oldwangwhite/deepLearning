import pyaudio
import json
from vosk import Model, KaldiRecognizer
import time
import threading

class VoiceController:
    def __init__(self, model_path="vosk-model-cn-0.22"):
        self.model_path = model_path
        self.model = None
        self.recognizer = None
        self.is_listening = False
        self.command_callback = None
        self.listen_thread = None
        self._initialized = False

    def _init_model(self):
        if self._initialized:
            return
        try:
            print("⏳ 正在加载 Vosk 声学模型...")
            self.model = Model(self.model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self._initialized = True
            print("✅ 语音模型加载完成")
        except Exception as e:
            print(f"❌ 加载语音模型失败: {e}")
            self._initialized = False

    def set_callback(self, callback):
        self.command_callback = callback

    def listen_loop(self):
        self._init_model()
        if not self._initialized:
            print("❌ 语音模型未初始化，监听无法启动")
            return

        p = pyaudio.PyAudio()
        try:
            stream = p.open(format=pyaudio.paInt16,
                            channels=1,
                            rate=16000,
                            input=True,
                            frames_per_buffer=4000)
        except Exception as e:
            print(f"❌ 打开麦克风失败: {e}")
            return

        print("🎤 语音监听已启动（请清晰说出：抓取、放置、回家、停止）")
        self.is_listening = True

        while self.is_listening:
            try:
                data = stream.read(4000, exception_on_overflow=False)
                if not data:
                    continue
                # 使用最终识别结果（而非部分结果），避免误触发
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "")
                    if text:
                        print(f"📝 识别结果: {text}")
                        self._match_command(text)
                else:
                    # 也可获取部分结果用于实时反馈（可选）
                    partial = json.loads(self.recognizer.PartialResult())
                    partial_text = partial.get("partial", "")
                    if partial_text:
                        # 若想实时响应，可以取消下面注释
                        # self._match_command(partial_text)
                        pass
            except Exception as e:
                print(f"⚠️ 识别异常: {e}")
                time.sleep(0.1)

        stream.stop_stream()
        stream.close()
        p.terminate()
        print("🛑 语音监听已停止")

    def _match_command(self, text):
        mapping = {
            "抓取": "grasp",
            "抓": "grasp",
            "拿起": "grasp",
            "放置": "place",
            "放": "place",
            "放下": "place",
            "回家": "home",
            "回": "home",
            "停止": "stop",
            "停": "stop"
        }
        for key, cmd in mapping.items():
            if key in text:
                print(f"✅ 匹配指令: {cmd}")
                if self.command_callback:
                    self.command_callback(cmd)
                return
        print(f"⚠️ 未匹配到指令: {text}")

    def start_listening(self, callback=None):
        if callback:
            self.set_callback(callback)
        self.stop_listening()
        self.listen_thread = threading.Thread(target=self.listen_loop, daemon=True)
        self.listen_thread.start()
        print("🎤 语音监听线程已启动")
        return self.listen_thread

    def stop_listening(self):
        self.is_listening = False
        if self.listen_thread and self.listen_thread.is_alive():
            self.listen_thread.join(timeout=1.5)