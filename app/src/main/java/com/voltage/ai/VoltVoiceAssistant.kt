package com.voltage.ai

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.provider.Settings
import android.service.voice.VoiceInteractionService
import android.service.voice.VoiceInteractionSession
import android.service.voice.VoiceInteractionSessionService
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.Locale
import java.util.UUID

class VoltVoiceInteractionService : VoiceInteractionService()

class VoltVoiceInteractionSessionService : VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): VoiceInteractionSession {
        return VoltVoiceInteractionSession(this)
    }
}

class VoltVoiceInteractionSession(context: Context) : VoiceInteractionSession(context) {
    override fun onShow(args: Bundle?, showFlags: Int) {
        super.onShow(args, showFlags)
        val launchIntent = Intent(context, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra("volt_assist_launch", true)
        }
        context.startActivity(launchIntent)
        hide()
    }
}

class VoltVoiceAssistant(
    private val activity: Activity,
    private val webView: WebView
) : TextToSpeech.OnInitListener {

    private var tts: TextToSpeech? = null
    @Volatile private var ttsReady = false
    @Volatile private var speechRate = 1.05f
    @Volatile private var speechPitch = 1.0f
    @Volatile private var pendingAssistLaunch = false

    private var recognizer: SpeechRecognizer? = null
    @Volatile private var isListening = false

    init {
        tts = TextToSpeech(activity.applicationContext, this)
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val ru = Locale("ru", "RU")
            val res = tts?.setLanguage(ru)
            if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                tts?.setLanguage(Locale.getDefault())
            }
            tts?.setSpeechRate(speechRate)
            tts?.setPitch(speechPitch)
            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    emitJs("window.onVoltTtsState && window.onVoltTtsState(true);")
                }
                override fun onDone(utteranceId: String?) {
                    val still = tts?.isSpeaking == true
                    if (!still) emitJs("window.onVoltTtsState && window.onVoltTtsState(false);")
                }
                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    emitJs("window.onVoltTtsState && window.onVoltTtsState(false);")
                }
                override fun onError(utteranceId: String?, errorCode: Int) {
                    emitJs("window.onVoltTtsState && window.onVoltTtsState(false);")
                }
            })
            ttsReady = true
        }
    }

    fun handleAssistIntent(intent: Intent?) {
        if (intent == null) return
        val isAssist = intent.action == Intent.ACTION_ASSIST ||
            intent.getBooleanExtra("volt_assist_launch", false)
        if (isAssist) {
            pendingAssistLaunch = true
            emitJs("window.onVoltAssistLaunch && window.onVoltAssistLaunch();")
        }
    }

    private fun cleanForSpeech(raw: String): String {
        return raw
            .replace(Regex("<think>[\\s\\S]*?</think>", RegexOption.IGNORE_CASE), " ")
            .replace(Regex("```[\\s\\S]*?```"), " блок кода ")
            .replace(Regex("<[^>]+>"), " ")
            .replace(Regex("\\[([^\\]]+)]\\([^)]+\\)"), "$1")
            .replace(Regex("[*_`#~>|]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    @JavascriptInterface
    fun speak(text: String, queue: Boolean) {
        val clean = cleanForSpeech(text)
        if (clean.isEmpty() || !ttsReady) return
        val mode = if (queue) TextToSpeech.QUEUE_ADD else TextToSpeech.QUEUE_FLUSH
        tts?.speak(clean, mode, null, UUID.randomUUID().toString())
    }

    @JavascriptInterface
    fun stopSpeaking() {
        tts?.stop()
        emitJs("window.onVoltTtsState && window.onVoltTtsState(false);")
    }

    @JavascriptInterface
    fun isSpeaking(): Boolean = tts?.isSpeaking == true

    @JavascriptInterface
    fun setRate(rate: Float) {
        speechRate = rate.coerceIn(0.6f, 2.0f)
        tts?.setSpeechRate(speechRate)
    }

    @JavascriptInterface
    fun setPitch(pitch: Float) {
        speechPitch = pitch.coerceIn(0.6f, 1.6f)
        tts?.setPitch(speechPitch)
    }

    @JavascriptInterface
    fun consumePendingAssist(): Boolean {
        val was = pendingAssistLaunch
        pendingAssistLaunch = false
        return was
    }

    @JavascriptInterface
    fun openAssistantSettings() {
        activity.runOnUiThread {
            try {
                activity.startActivity(Intent(Settings.ACTION_VOICE_INPUT_SETTINGS))
            } catch (_: Exception) {
                try {
                    activity.startActivity(Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS))
                } catch (_: Exception) {}
            }
        }
    }

    @JavascriptInterface
    fun startListening() {
        activity.runOnUiThread {
            val granted = ContextCompat.checkSelfPermission(
                activity,
                Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED

            if (!granted) {
                ActivityCompat.requestPermissions(
                    activity,
                    arrayOf(Manifest.permission.RECORD_AUDIO),
                    7071
                )
                emitJs("window.onVoltSttError && window.onVoltSttError('Нужен доступ к микрофону — разреши и нажми снова');")
                return@runOnUiThread
            }

            if (!SpeechRecognizer.isRecognitionAvailable(activity)) {
                emitJs("window.onVoltSttError && window.onVoltSttError('На устройстве не найден системный сервис распознавания речи');")
                return@runOnUiThread
            }

            stopSpeaking()
            try {
                recognizer?.destroy()
                recognizer = SpeechRecognizer.createSpeechRecognizer(activity).apply {
                    setRecognitionListener(object : RecognitionListener {
                        override fun onReadyForSpeech(params: Bundle?) {
                            isListening = true
                            emitJs("window.onVoltSttState && window.onVoltSttState(true);")
                        }
                        override fun onBeginningOfSpeech() {}
                        override fun onRmsChanged(rmsdB: Float) {}
                        override fun onBufferReceived(buffer: ByteArray?) {}
                        override fun onEndOfSpeech() {
                            isListening = false
                            emitJs("window.onVoltSttState && window.onVoltSttState(false);")
                        }
                        override fun onError(error: Int) {
                            isListening = false
                            emitJs("window.onVoltSttState && window.onVoltSttState(false);")
                            if (error != SpeechRecognizer.ERROR_NO_MATCH && error != SpeechRecognizer.ERROR_CLIENT) {
                                emitJs("window.onVoltSttError && window.onVoltSttError('Ошибка микрофона: $error');")
                            }
                        }
                        override fun onResults(results: Bundle?) {
                            isListening = false
                            emitJs("window.onVoltSttState && window.onVoltSttState(false);")
                            val list = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                            val text = list?.firstOrNull().orEmpty().trim()
                            if (text.isNotEmpty()) {
                                emitJs("window.onVoltSttResult && window.onVoltSttResult(${JSONObject.quote(text)});")
                            }
                        }
                        override fun onPartialResults(partialResults: Bundle?) {
                            val list = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                            val text = list?.firstOrNull().orEmpty().trim()
                            if (text.isNotEmpty()) {
                                emitJs("window.onVoltSttPartial && window.onVoltSttPartial(${JSONObject.quote(text)});")
                            }
                        }
                        override fun onEvent(eventType: Int, params: Bundle?) {}
                    })
                }

                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ru-RU")
                    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                }
                recognizer?.startListening(intent)
            } catch (e: Exception) {
                isListening = false
                emitJs("window.onVoltSttError && window.onVoltSttError(${JSONObject.quote(e.message ?: "Ошибка STT")});")
            }
        }
    }

    @JavascriptInterface
    fun stopListening() {
        activity.runOnUiThread {
            isListening = false
            try {
                recognizer?.stopListening()
            } catch (_: Exception) {}
            emitJs("window.onVoltSttState && window.onVoltSttState(false);")
        }
    }

    fun shutdown() {
        try { tts?.stop(); tts?.shutdown() } catch (_: Exception) {}
        try { recognizer?.destroy() } catch (_: Exception) {}
        tts = null
        recognizer = null
    }

    private fun emitJs(script: String) {
        webView.post {
            webView.evaluateJavascript(script, null)
        }
    }
}
