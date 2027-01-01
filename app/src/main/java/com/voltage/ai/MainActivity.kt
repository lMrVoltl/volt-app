package com.voltage.ai

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.hardware.camera2.CameraManager
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.AlarmClock
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import okhttp3.Dns
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.net.UnknownHostException
import java.util.Locale
import java.util.concurrent.CountDownLatch
import androidx.core.content.FileProvider
import java.util.concurrent.TimeUnit
import java.util.zip.ZipFile
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {
    private var voltVoice: VoltVoiceAssistant? = null

    @Volatile
    private var pendingLaunchMode: String = ""

    private fun extractLaunchMode(intent: Intent?): String {
        if (intent == null) return ""
        val extra = intent.getStringExtra("volt_launch_mode")
        if (!extra.isNullOrBlank()) return extra
        if (intent.action == Intent.ACTION_ASSIST) return "chat"
        return ""
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        voltVoice?.handleAssistIntent(intent)
        val mode = extractLaunchMode(intent)
        if (mode.isNotEmpty()) {
            pendingLaunchMode = mode
            try {
                val qMode = JSONObject.quote(mode)
                webView.evaluateJavascript("if(window.onVoltLaunchMode)window.onVoltLaunchMode($qMode)", null)
            } catch (_: Exception) {}
        }
    }
    companion object {
        init { System.loadLibrary("volt_jni") }
        const val CATALOG_URL = "https://raw.githubusercontent.com/lMrVoltl/volt-models/main/models.json"
        const val UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        const val UPSCALER_FILE = "RealESRGAN_x4plus.pth"
        const val UPDATE_INFO_URL = "https://github.com/lMrVoltl/volt-app/releases/download/app-latest/version.json"
        const val UPDATE_APK_URL = "https://github.com/lMrVoltl/volt-app/releases/download/app-latest/VoltAI.apk"
    }

    private lateinit var webView: WebView
    private var fileUploadCallback: ValueCallback<Array<Uri>>? = null
    private var pendingAttachTargetId: String? = null
    @Volatile private var isModelLoaded = false
    @Volatile private var cloudCall: okhttp3.Call? = null

    private var localApiServer: ServerSocket? = null
    @Volatile private var isApiServerRunning = false
    private val nativeGenLock = Any()
    private val modelLifecycleLock = Any()
    private fun voltLogW(tag: String, msg: String, err: Throwable? = null) {
        if (err != null) android.util.Log.w("VoltAI/$tag", msg, err)
        else android.util.Log.w("VoltAI/$tag", msg)
        logSandboxEvent(tag, msg + (if (err != null) ": ${err.message}" else ""))
    }
    @Volatile private var isModelBLoaded = false
    @Volatile private var lastLoadErrorBKt: String = ""
    private val modelLifecycleLockB = Any()
    private val nativeGenLockB = Any()
    private val sandboxLogLock = Any()
    private val sandboxEventLog = ArrayDeque<String>(80)
    private fun logSandboxEvent(tag: String, msg: String) {
        synchronized(sandboxLogLock) {
            val ts = java.text.SimpleDateFormat("HH:mm:ss", Locale.US).format(java.util.Date())
            if (sandboxEventLog.size >= 80) sandboxEventLog.removeFirst()
            sandboxEventLog.addLast("[$ts][$tag] ${msg.take(240)}")
        }
    }
    @Volatile private var isActivityVisible = true
    @Volatile private var isActivityDestroyed = false
    private val uiHandler by lazy { android.os.Handler(android.os.Looper.getMainLooper()) }
    private val uiTokenLock = Any()
    private val uiTokenBuf = StringBuilder()
    @Volatile private var uiFlushScheduled = false
    private val uiFlushRunnable = Runnable { flushUiTokens() }
    private fun evalJs(script: String) {
        if (isActivityDestroyed || !::webView.isInitialized) return
        runOnUiThread {
            if (isActivityDestroyed || !::webView.isInitialized) return@runOnUiThread
            try { webView.evaluateJavascript(script, null) } catch (_: Throwable) {}
        }
    }
    private fun flushUiTokens() {
        val chunk: String
        synchronized(uiTokenLock) {
            uiFlushScheduled = false
            if (uiTokenBuf.isEmpty()) return
            chunk = uiTokenBuf.toString()
            uiTokenBuf.setLength(0)
        }
        val escaped = JSONObject.quote(chunk)
        evalJs("window.onVoltToken($escaped)")
    }
    @Volatile private var activeGenMode: String = "none"
    @Volatile private var apiStreamBuffer = StringBuilder()
    @Volatile private var activeSseOut: OutputStream? = null
    @Volatile private var activeSseId: String = ""
    @Volatile private var activeSseModel: String = "volt-local"
    @Volatile private var apiBindAll: Boolean = false
    @Volatile private var apiModelId: String = "volt-local"
    @Volatile private var apiRequiredKey: String = ""
    @Volatile private var activeSseCreated: Long = 0L
    private var ttsEngine: TextToSpeech? = null
    @Volatile private var promptStartTimeMs: Long = 0L
    @Volatile private var firstTokenTimeMs: Long = 0L

    @Volatile private var sdProcess: Process? = null
    @Volatile private var sdStoppedByUser = false
    private var pendingUpdateApk: File? = null

    private val attachTargetLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val targetId = pendingAttachTargetId
        pendingAttachTargetId = null
        val uri = result.data?.data ?: return@registerForActivityResult
        if (targetId.isNullOrEmpty()) return@registerForActivityResult
        thread {
            try {
                val dest = File(modelsDir(), "$targetId.gguf")
                if (dest.exists()) dest.delete()
                contentResolver.openInputStream(uri)?.use { inp ->
                    FileOutputStream(dest).use { out ->
                        val buf = ByteArray(262144)
                        while (true) {
                            val r = inp.read(buf)
                            if (r <= 0) break
                            out.write(buf, 0, r)
                        }
                    }
                }
                runOnUiThread {
                    val qId = JSONObject.quote(targetId)
                    webView.evaluateJavascript("window.onModelAttached($qId, true, '')", null)
                }
            } catch (e: Exception) {
                val qId = JSONObject.quote(targetId)
                val err = JSONObject.quote(e.message ?: "Ошибка чтения файла")
                runOnUiThread {
                    webView.evaluateJavascript("window.onModelAttached($qId, false, $err)", null)
                }
            }
        }
    }

    private val fileChooserLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val uris = WebChromeClient.FileChooserParams.parseResult(result.resultCode, result.data)
        fileUploadCallback?.onReceiveValue(uris)
        fileUploadCallback = null
    }

    private val customModelPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            thread {
                try {
                    val rawName = resolveDisplayNameFromUri(uri, "custom-model.gguf")
                    val cleanName = if (rawName.endsWith(".gguf", true)) rawName else "$rawName.gguf"
                    val baseName = cleanName.replace(Regex("\\.gguf$", RegexOption.IGNORE_CASE), "")
                    val id = "custom-" + baseName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
                    val target = File(modelsDir(), "$id.gguf")
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(target).use { output ->
                            input.copyTo(output, 65536)
                        }
                    }
                    val sizeMb = target.length() / (1024 * 1024)
                    val obj = JSONObject()
                        .put("id", id)
                        .put("name", baseName)
                        .put("tier", "Локальная модель (.gguf)")
                        .put("base_model", cleanName)
                        .put("params", "Custom GGUF")
                        .put("size_mb", sizeMb)
                        .put("min_free_ram_mb", 1500)
                        .put("vision", false)
                        .put("uncensored", true)
                        .put("description", "Импортировано вручную с устройства.")
                        .put("download_url", "")
                        .put("mmproj_url", "")
                        .put("downloaded", true)
                    val quoted = JSONObject.quote(obj.toString())
                    runOnUiThread { webView.evaluateJavascript("window.onCustomModelImported($quoted)", null) }
                } catch (e: Exception) {
                    val err = JSONObject.quote(e.message ?: "Ошибка импорта файла")
                    runOnUiThread { webView.evaluateJavascript("window.onCustomModelError($err)", null) }
                }
            }
        }
    }

    private val sdModelPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            thread {
                try {
                    val rawName = resolveDisplayNameFromUri(uri, "custom_sd.safetensors")
                    val ext = when {
                        rawName.endsWith(".gguf", true) -> ".gguf"
                        rawName.endsWith(".ckpt", true) -> ".ckpt"
                        else -> ".safetensors"
                    }
                    val base = rawName.substringBeforeLast('.').replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { "custom_sd" }
                    val target = File(sdModelsDir(), "$base$ext")
                    if (target.exists()) target.delete()
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(target).use { output ->
                            val buf = ByteArray(262144)
                            while (true) {
                                val r = input.read(buf)
                                if (r <= 0) break
                                output.write(buf, 0, r)
                            }
                        }
                    }
                    runOnUiThread { webView.evaluateJavascript("window.onSdModelsUpdated()", null) }
                } catch (e: Exception) {
                    val err = JSONObject.quote(e.message ?: "Ошибка импорта SD-модели")
                    runOnUiThread { webView.evaluateJavascript("window.onSdError($err)", null) }
                }
            }
        }
    }

    private val smartDns = object : Dns {
        override fun lookup(hostname: String): List<InetAddress> {
            return try {
                Dns.SYSTEM.lookup(hostname)
            } catch (e: UnknownHostException) {
                val res = URL("https://8.8.8.8/resolve?name=$hostname&type=A").readText()
                val answers = JSONObject(res).optJSONArray("Answer") ?: throw e
                val ips = mutableListOf<InetAddress>()
                for (i in 0 until answers.length()) {
                    val item = answers.getJSONObject(i)
                    if (item.optInt("type") == 1) ips.add(InetAddress.getByName(item.getString("data")))
                }
                if (ips.isEmpty()) throw e else ips
            }
        }
    }

    private val client = OkHttpClient.Builder()
        .dns(smartDns)
        .followRedirects(true)
        .followSslRedirects(true)
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .build()

    @Volatile private var useVulkanGpu: Boolean = false
    @Volatile private var computeBackendMode: String = "cpu"
    @Volatile private var gpuCrashRecovered: Boolean = false
    @Volatile private var ngramEnabled: Boolean = true
    @Volatile private var kvCacheMode: String = "auto"
    @Volatile private var draftModelMode: String = "off"
    @Volatile private var lastLoadErrorKt: String = ""

    external fun nativeLoadModel(path: String, mmprojPath: String, threads: Int, nCtx: Int, nGpuLayers: Int): Boolean
    external fun nativeGenerate(prompt: String, sysPrompt: String, rgbBytes: ByteArray?, imgW: Int, imgH: Int, temp: Float, topP: Float, maxTokens: Int)
    external fun nativeStop()
    external fun nativeUnloadModel()
    external fun nativeGetBackendInfo(): String
    external fun nativeGetLastLoadError(): String
    external fun nativeSetNgramEnabled(enabled: Boolean)
    external fun nativeSetKvCacheMode(mode: Int)
    external fun nativeSetDraftModelPath(path: String)
    external fun nativeGetLastNgramStats(): String
    external fun nativeLoadModelB(path: String, threads: Int, nCtx: Int): Boolean
    external fun nativeUnloadModelB()
    external fun nativeStopB()
    external fun nativeGenerateB(prompt: String, sysPrompt: String, temp: Float, topP: Float, maxTokens: Int)
    external fun nativeGetLastLoadErrorB(): String

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        pendingLaunchMode = extractLaunchMode(intent)
        val guardFile = java.io.File(filesDir, "gpu_crash_guard.flag")
        if (guardFile.exists()) {
            guardFile.delete()
            computeBackendMode = "cpu"
            useVulkanGpu = false
            gpuCrashRecovered = true
        }
        try { android.system.Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", cacheDir.absolutePath, true) } catch (_: Throwable) {}
        try { android.system.Os.setenv("VOLT_GPU_LOG_PATH", java.io.File(filesDir, "gpu_last.log").absolutePath, true) } catch (_: Throwable) {}
        workspaceDir()
        sdModelsDir()
        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            webViewClient = object : WebViewClient() {
                override fun onRenderProcessGone(view: WebView?, detail: RenderProcessGoneDetail?): Boolean {
                    voltLogW("WebView", "Renderer process gone (didCrash=${detail?.didCrash()})")
                    if (view === webView && !isActivityDestroyed) {
                        runOnUiThread {
                            try {
                                nativeStop()
                                if (!isActivityDestroyed) {
                                    android.widget.Toast.makeText(
                                        this@MainActivity,
                                        "WebView перезагружен после нехватки RAM",
                                        android.widget.Toast.LENGTH_SHORT
                                    ).show()
                                    recreate()
                                }
                            } catch (e: Throwable) {
                                voltLogW("WebView", "Failed to recover renderer", e)
                            }
                        }
                    }
                    return true
                }
            }
            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    view: WebView?,
                    filePathCallback: ValueCallback<Array<Uri>>?,
                    fileChooserParams: FileChooserParams?
                ): Boolean {
                    fileUploadCallback?.onReceiveValue(null)
                    fileUploadCallback = filePathCallback
                    val intent = fileChooserParams?.createIntent() ?: return false
                    fileChooserLauncher.launch(intent)
                    return true
                }
            }
            addJavascriptInterface(VoltBridge(), "VoltAndroid")
            voltVoice = VoltVoiceAssistant(this@MainActivity, this)
            addJavascriptInterface(voltVoice!!, "VoltVoice")
            voltVoice?.handleAssistIntent(this@MainActivity.intent)
            loadUrl("file:///android_asset/index.html")
        }
        setContentView(webView)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            startActivity(Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")))
        }
    }

    override fun onPause() {
        isActivityVisible = false
        uiHandler.removeCallbacks(uiFlushRunnable)
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        isActivityVisible = true
        flushUiTokens()
        val apk = pendingUpdateApk
        if (apk != null && apk.exists()) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O || packageManager.canRequestPackageInstalls()) {
                pendingUpdateApk = null
                launchApkInstaller(apk)
            }
        }
    }

    override fun onDestroy() {
        isActivityDestroyed = true
        isActivityVisible = false
        uiHandler.removeCallbacks(uiFlushRunnable)
        try { nativeStop() } catch (_: Throwable) {}
        try { nativeStopB() } catch (_: Throwable) {}
        voltVoice?.shutdown()
        isApiServerRunning = false
        try { localApiServer?.close() } catch (_: Exception) {}
        try { sdProcess?.destroyForcibly() } catch (_: Exception) {}
        ttsEngine?.shutdown()
        try {
            if (::webView.isInitialized) {
                (webView.parent as? android.view.ViewGroup)?.removeView(webView)
                webView.destroy()
            }
        } catch (_: Throwable) {}
        super.onDestroy()
    }

    private fun modelsDir(): File {
        val appDir = File(getExternalFilesDir(null) ?: filesDir, "VoltModels")
        if (!appDir.exists()) appDir.mkdirs()
        return appDir
    }

    private fun sdModelsDir(): File {
        val d = File(modelsDir(), "sd")
        if (!d.exists()) d.mkdirs()
        return d
    }

    private fun upscalerFile(): File = File(sdModelsDir(), UPSCALER_FILE)

    private fun studioOutputDir(): File {
        val pics = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES)
        val dir = File(pics, "VoltStudio")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    private fun workspaceDir(): File {
        val dl = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        val ws = File(dl, "VoltWorkspace")
        if (!ws.exists()) ws.mkdirs()
        return ws
    }

    private fun resolveWorkspaceFile(relOrAbs: String, cwd: String = ""): File {
        val wsCanon = workspaceDir().canonicalFile
        val rawCwd = cwd.trim()
        val base = if (rawCwd.isEmpty() || rawCwd == ".") {
            wsCanon
        } else {
            val cDir = File(rawCwd)
            val candBase = (if (cDir.isAbsolute) cDir else File(wsCanon, rawCwd)).canonicalFile
            if (candBase.path != wsCanon.path && !candBase.path.startsWith(wsCanon.path + File.separator)) {
                throw SecurityException("Доступ за пределы VoltWorkspace запрещён: $cwd")
            }
            candBase
        }
        if (!base.exists()) base.mkdirs()
        val clean = relOrAbs.trim()
        if (clean.isEmpty() || clean == ".") return base
        val direct = File(clean)
        val resolved = (if (direct.isAbsolute) direct else File(base, clean)).canonicalFile
        if (resolved.path != wsCanon.path && !resolved.path.startsWith(wsCanon.path + File.separator)) {
            throw SecurityException("Доступ за пределы VoltWorkspace запрещён: $relOrAbs")
        }
        return resolved
    }

    private fun buildWorkspaceTree(root: File, maxEntries: Int = 80): String {
        if (!root.exists() || !root.isDirectory) return "(папка не существует)"
        val lines = mutableListOf<String>()
        fun walk(dir: File, prefix: String, depth: Int) {
            if (depth > 4 || lines.size >= maxEntries) return
            val children = dir.listFiles()
                ?.filter { !it.name.startsWith(".") && it.name != "node_modules" && it.name != "build" && it.name != "__pycache__" }
                ?.sortedWith(compareBy<File> { !it.isDirectory }.thenBy { it.name.lowercase() })
                ?: return
            for (f in children) {
                if (lines.size >= maxEntries) {
                    lines.add("$prefix... (ещё файлы)")
                    return
                }
                if (f.isDirectory) {
                    lines.add("$prefix${f.name}/")
                    walk(f, "$prefix  ", depth + 1)
                } else {
                    lines.add("$prefix${f.name} (${f.length()} B)")
                }
            }
        }
        walk(root, "", 0)
        return if (lines.isEmpty()) "(папка пуста)" else lines.joinToString("\n")
    }

    private fun resolveModelFile(fileName: String): File {
        val appFile = File(modelsDir(), fileName)
        if (appFile.exists() && appFile.length() > 10_000_000L) return appFile
        val pubDir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "VoltModels")
        val pubFile = File(pubDir, fileName)
        if (pubFile.exists() && pubFile.length() > 10_000_000L) return pubFile
        return appFile
    }

    private fun resolveSdBinary(): File = File(applicationInfo.nativeLibraryDir, "libvolt_sd.so")

    private fun getLocalBuildInfo(): JSONObject {
        return try {
            val txt = assets.open("build_info.json").bufferedReader().use { it.readText() }
            JSONObject(txt)
        } catch (_: Exception) {
            JSONObject().put("build", 0).put("version", "dev").put("date", "")
        }
    }

    private fun launchApkInstaller(apkFile: File) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !packageManager.canRequestPackageInstalls()) {
                pendingUpdateApk = apkFile
                val permIntent = Intent(
                    Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                    Uri.parse("package:$packageName")
                ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                startActivity(permIntent)
                runOnUiThread {
                    webView.evaluateJavascript("window.onAppUpdateNeedPerm()", null)
                }
                return
            }
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", apkFile)
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
            runOnUiThread {
                webView.evaluateJavascript("window.onAppUpdateReady()", null)
            }
        } catch (e: Exception) {
            val qErr = JSONObject.quote(e.message ?: "Ошибка запуска установщика")
            runOnUiThread {
                webView.evaluateJavascript("window.onAppUpdateError($qErr)", null)
            }
        }
    }

    private fun configureSdEnv(pb: ProcessBuilder, useGpu: Boolean) {
        if (!useGpu) {
            pb.environment()["GGML_VK_VISIBLE_DEVICES"] = ""
        }
    }

    private fun runSdOnce(
        cmd: List<String>,
        useGpu: Boolean,
        maxGenPct: Int,
        quantType: String
    ): Triple<Boolean, Boolean, String> {
        val modeTag = if (useGpu) "Vulkan GPU" else "CPU"
        runOnUiThread {
            val msg = JSONObject.quote("Загрузка весов ($modeTag • $quantType)...")
            webView.evaluateJavascript("window.onSdProgress(4, $msg)", null)
        }
        val pb = ProcessBuilder(cmd).directory(cacheDir).redirectErrorStream(true)
        configureSdEnv(pb, useGpu)
        val proc = pb.start()
        sdProcess = proc

        val logTail = ArrayDeque<String>()
        val stepRegex = Regex("(\\d+)\\s*/\\s*(\\d+)")
        val lineBuf = ByteArrayOutputStream()
        val stream = proc.inputStream
        var detectedVulkan = false

        while (true) {
            val b = stream.read()
            if (b == -1) break
            if (b == '\n'.code || b == '\r'.code) {
                if (lineBuf.size() > 0) {
                    val line = lineBuf.toString("UTF-8").trim()
                    lineBuf.reset()
                    if (line.isNotEmpty()) {
                        if (logTail.size >= 14) logTail.removeFirst()
                        logTail.addLast(line)
                        if (line.contains("Vulkan0", true) || line.contains("ggml_vulkan", true) || line.contains("Adreno", true)) {
                            if (useGpu) detectedVulkan = true
                        }
                        val mStep = stepRegex.find(line)
                        when {
                            mStep != null && (line.contains("|") || line.contains("it/s", true) || line.contains("s/it", true)) -> {
                                val cur = mStep.groupValues[1].toIntOrNull() ?: 0
                                val tot = mStep.groupValues[2].toIntOrNull() ?: 0
                                if (tot > 45 && cur <= tot) {
                                    val pct = 5 + ((cur * 13) / tot)
                                    val msg = JSONObject.quote("Загрузка весов: $cur / $tot...")
                                    runOnUiThread { webView.evaluateJavascript("window.onSdProgress($pct, $msg)", null) }
                                } else if (tot in 1..45 && cur <= tot) {
                                    val pct = 20 + ((cur * (maxGenPct - 20)) / tot)
                                    val tag = if (detectedVulkan) "⚡ GPU" else "CPU"
                                    val msg = JSONObject.quote("$tag • Шаг $cur / $tot...")
                                    runOnUiThread { webView.evaluateJavascript("window.onSdProgress($pct, $msg)", null) }
                                }
                            }
                            line.contains("decoding", true) || line.contains("decode_first_stage", true) -> {
                                val vaePct = maxGenPct + 2
                                runOnUiThread { webView.evaluateJavascript("window.onSdProgress($vaePct, 'Декодирование VAE...')", null) }
                            }
                        }
                    }
                }
            } else {
                lineBuf.write(b)
            }
        }

        val exitCode = proc.waitFor()
        sdProcess = null
        val errTxt = logTail.takeLast(4).joinToString("\n").ifBlank { "Код выхода: $exitCode" }
        return Triple(exitCode == 0, detectedVulkan, errTxt)
    }

    private fun runUpscaleProcess(
        inputFile: File,
        outputFile: File,
        threads: Int,
        basePct: Int,
        useGpu: Boolean
    ): Triple<Boolean, Boolean, String> {
        val bin = resolveSdBinary()
        val upModel = upscalerFile()
        if (!bin.exists()) return Triple(false, false, "Движок libvolt_sd.so не найден")
        if (!upModel.exists() || upModel.length() < 10_000_000L) {
            return Triple(false, false, "Сначала скачай модель апскейлера Real-ESRGAN (64 МБ)")
        }

        val cmd = listOf(
            bin.absolutePath,
            "-M", "upscale",
            "--upscale-model", upModel.absolutePath,
            "-i", inputFile.absolutePath,
            "-o", outputFile.absolutePath,
            "-t", threads.toString()
        )
        val tag = if (useGpu) "Vulkan GPU" else "CPU"
        runOnUiThread {
            val msg = JSONObject.quote("Апскейл 4× ($tag)...")
            webView.evaluateJavascript("window.onSdProgress($basePct, $msg)", null)
        }
        val pb = ProcessBuilder(cmd).directory(cacheDir).redirectErrorStream(true)
        configureSdEnv(pb, useGpu)
        val proc = pb.start()
        sdProcess = proc
        val tail = ArrayDeque<String>()
        val buf = ByteArrayOutputStream()
        val stream = proc.inputStream
        val pctRegex = Regex("(\\d+)%")
        var detectedVk = false

        while (true) {
            val b = stream.read()
            if (b == -1) break
            if (b == '\n'.code || b == '\r'.code) {
                if (buf.size() > 0) {
                    val line = buf.toString("UTF-8").trim()
                    buf.reset()
                    if (line.isNotEmpty()) {
                        if (tail.size >= 10) tail.removeFirst()
                        tail.addLast(line)
                        if (useGpu && (line.contains("Vulkan0", true) || line.contains("Adreno", true))) {
                            detectedVk = true
                        }
                        val mp = pctRegex.find(line)
                        if (mp != null) {
                            val rawP = mp.groupValues[1].toIntOrNull() ?: 0
                            val mapped = (basePct + ((rawP * (99 - basePct)) / 100)).coerceIn(basePct, 99)
                            val msg = JSONObject.quote("Апскейл 4×: $rawP%...")
                            runOnUiThread { webView.evaluateJavascript("window.onSdProgress($mapped, $msg)", null) }
                        }
                    }
                }
            } else {
                buf.write(b)
            }
        }
        val code = proc.waitFor()
        sdProcess = null
        return if (code == 0 && outputFile.exists() && outputFile.length() > 1000L) {
            Triple(true, detectedVk, "")
        } else {
            Triple(false, detectedVk, tail.takeLast(4).joinToString("\n").ifBlank { "Ошибка апскейла (код $code)" })
        }
    }

    private fun translitRuToEn(input: String): String {
        val map = mapOf(
            'а' to "a", 'б' to "b", 'в' to "v", 'г' to "g", 'д' to "d",
            'е' to "e", 'ё' to "e", 'ж' to "zh", 'з' to "z", 'и' to "i",
            'й' to "y", 'к' to "k", 'л' to "l", 'м' to "m", 'н' to "n",
            'о' to "o", 'п' to "p", 'р' to "r", 'с' to "s", 'т' to "t",
            'у' to "u", 'ф' to "f", 'х' to "h", 'ц' to "ts", 'ч' to "ch",
            'ш' to "sh", 'щ' to "shch", 'ъ' to "", 'ы' to "y", 'ь' to "",
            'э' to "e", 'ю' to "yu", 'я' to "ya"
        )
        val sb = StringBuilder()
        for (ch in input.lowercase()) sb.append(map[ch] ?: ch)
        return sb.toString()
    }

    private fun levenshtein(a: String, b: String): Int {
        if (a == b) return 0
        if (a.isEmpty()) return b.length
        if (b.isEmpty()) return a.length
        var prev = IntArray(b.length + 1) { it }
        var curr = IntArray(b.length + 1)
        for (i in 1..a.length) {
            curr[0] = i
            for (j in 1..b.length) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                curr[j] = minOf(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
            }
            val tmp = prev; prev = curr; curr = tmp
        }
        return prev[b.length]
    }

    private fun getLaunchableApps(): List<Pair<String, String>> {
        val pm = packageManager
        val mainIntent = Intent(Intent.ACTION_MAIN, null).apply { addCategory(Intent.CATEGORY_LAUNCHER) }
        val resolved = pm.queryIntentActivities(mainIntent, 0)
        return resolved.mapNotNull { ri ->
            val pkg = ri.activityInfo?.packageName ?: return@mapNotNull null
            if (pkg == packageName) return@mapNotNull null
            val label = ri.loadLabel(pm)?.toString()?.trim().orEmpty()
            if (label.isEmpty()) null else Pair(label, pkg)
        }.distinctBy { it.second }.sortedBy { it.first.lowercase() }
    }

    private fun findBestMatchingApp(query: String): Pair<String, String>? {
        val q = query.trim().lowercase()
        if (q.isEmpty()) return null
        val qTrans = translitRuToEn(q).replace(Regex("[^a-z0-9]"), "")
        val apps = getLaunchableApps()

        apps.firstOrNull { it.first.lowercase() == q }?.let { return it }
        apps.firstOrNull { it.first.lowercase().contains(q) || it.second.lowercase().contains(q) }?.let { return it }
        if (qTrans.length >= 2) {
            apps.firstOrNull { (label, pkg) ->
                val lTrans = translitRuToEn(label).replace(Regex("[^a-z0-9]"), "")
                val pNorm = pkg.lowercase().replace(Regex("[^a-z0-9]"), "")
                lTrans.contains(qTrans) || (qTrans.contains(lTrans) && lTrans.length >= 3) || pNorm.contains(qTrans)
            }?.let { return it }

            var best: Pair<String, String>? = null
            var bestScore = Double.MAX_VALUE
            for (app in apps) {
                val lTrans = translitRuToEn(app.first).replace(Regex("[^a-z0-9]"), "")
                if (lTrans.isEmpty()) continue
                val dist = levenshtein(qTrans, lTrans)
                val ratio = dist.toDouble() / maxOf(qTrans.length, lTrans.length)
                if (ratio < bestScore && ratio <= 0.45) {
                    bestScore = ratio
                    best = app
                }
            }
            if (best != null) return best
        }
        return null
    }

    private fun downloadSingleFile(
        urlStr: String, target: File, progressStart: Int, progressSpan: Int,
        id: String, jsProgressFn: String = "window.onDownloadProgress"
    ) {
        val tmp = File(target.parentFile, target.name + ".part")
        var downloaded = if (tmp.exists()) tmp.length() else 0L
        var lastPct = -1
        var attempt = 0
        val maxAttempts = 12

        val dlClient = client.newBuilder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(45, TimeUnit.SECONDS)
            .writeTimeout(45, TimeUnit.SECONDS)
            .callTimeout(0, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .build()

        fun finalizePartFile(): Boolean {
            if (!tmp.exists()) return false
            if (target.exists() && !target.delete()) {
                throw Exception("Не удалось перезаписать ${target.name}")
            }
            if (tmp.renameTo(target)) return true
            val free = target.parentFile?.usableSpace ?: 0L
            if (free > 0L && free < tmp.length() + 16L * 1024L * 1024L) {
                throw Exception("Недостаточно места для сохранения ${target.name}")
            }
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
            return true
        }

        fun fetchExpectedSize(): Long {
            return try {
                val headReq = Request.Builder()
                    .url(urlStr)
                    .head()
                    .header("User-Agent", "Mozilla/5.0 (Linux; Android 14) VoltAI/3.0")
                    .build()
                dlClient.newCall(headReq).execute().use { hResp ->
                    if (hResp.isSuccessful) {
                        hResp.header("Content-Length")?.trim()?.toLongOrNull() ?: -1L
                    } else -1L
                }
            } catch (_: Exception) {
                -1L
            }
        }

        while (attempt < maxAttempts) {
            attempt++
            try {
                downloaded = if (tmp.exists()) tmp.length() else 0L
                val reqBuilder = Request.Builder()
                    .url(urlStr)
                    .header("User-Agent", "Mozilla/5.0 (Linux; Android 14) VoltAI/3.0")
                if (downloaded > 0L) reqBuilder.header("Range", "bytes=$downloaded-")

                dlClient.newCall(reqBuilder.build()).execute().use { resp ->
                    if (resp.code == 416) {
                        var rangeTotal = resp.header("Content-Range")
                            ?.substringAfter("/", "")
                            ?.trim()
                            ?.toLongOrNull() ?: -1L
                        // HuggingFace Xet/CDN returns HTTP 416 without Content-Range when file is already 100% downloaded.
                        if (rangeTotal <= 0L) {
                            rangeTotal = fetchExpectedSize()
                        }
                        if (rangeTotal > 0L && downloaded == rangeTotal) {
                            finalizePartFile()
                            val qId = JSONObject.quote(id)
                            val donePct = progressStart + progressSpan
                            runOnUiThread {
                                webView.evaluateJavascript("$jsProgressFn($qId, $donePct)", null)
                            }
                            return
                        }
                        if (tmp.exists()) tmp.delete()
                        downloaded = 0L
                        throw Exception("Некорректный диапазон HTTP 416, перезапуск загрузки")
                    }
                    if (!resp.isSuccessful && resp.code != 206) throw Exception("HTTP ${resp.code}")

                    var appendMode = (resp.code == 206 && downloaded > 0L)
                    if (appendMode) {
                        val cr = resp.header("Content-Range")?.trim()
                        if (cr != null && !cr.startsWith("bytes $downloaded-")) {
                            appendMode = false
                            downloaded = 0L
                        }
                    } else {
                        downloaded = 0L
                    }
                    val contentLen = resp.body?.contentLength() ?: -1L
                    val total = if (contentLen > 0L) downloaded + contentLen else -1L
                    val input = resp.body?.byteStream() ?: throw Exception("Пустой поток")

                    FileOutputStream(tmp, appendMode).use { output ->
                        val buf = ByteArray(131072)
                        while (true) {
                            val r = input.read(buf)
                            if (r <= 0) break
                            output.write(buf, 0, r)
                            downloaded += r
                            if (total > 0L) {
                                val pct = (progressStart + ((downloaded * progressSpan) / total).toInt())
                                    .coerceIn(progressStart, progressStart + progressSpan)
                                if (pct != lastPct) {
                                    lastPct = pct
                                    val qId = JSONObject.quote(id)
                                    runOnUiThread {
                                        webView.evaluateJavascript("$jsProgressFn($qId, $pct)", null)
                                    }
                                }
                            }
                        }
                        output.flush()
                    }
                    if (total > 0L && downloaded < total) throw Exception("Неполная загрузка: $downloaded / $total")
                    if (total > 0L && downloaded > total) {
                        val badLen = downloaded
                        if (tmp.exists()) tmp.delete()
                        downloaded = 0L
                        throw Exception("Размер файла превысил ожидаемый ($badLen > $total)")
                    }
                }

                finalizePartFile()
                return
            } catch (e: Exception) {
                val msg = e.message ?: ""
                if (msg.contains("HTTP 404") || msg.contains("HTTP 403") || msg.contains("Недостаточно места")) throw e
                if (attempt >= maxAttempts) throw e
                try { Thread.sleep(1500L) } catch (_: Exception) {}
            }
        }
    }

    fun onNativeToken(token: String) {
        if (firstTokenTimeMs == 0L) firstTokenTimeMs = System.currentTimeMillis()
        when (activeGenMode) {
            "api" -> {
                apiStreamBuffer.append(token)
                val sseOut = activeSseOut
                if (sseOut != null) {
                    try {
                        val chunk = JSONObject().apply {
                            put("id", activeSseId)
                            put("object", "chat.completion.chunk")
                            put("created", activeSseCreated)
                            put("model", activeSseModel)
                            put("choices", JSONArray().put(JSONObject().apply {
                                put("index", 0)
                                put("delta", JSONObject().put("content", token))
                                put("finish_reason", JSONObject.NULL)
                            }))
                        }.toString()
                        sseOut.write("data: $chunk\n\n".toByteArray(Charsets.UTF_8))
                        sseOut.flush()
                    } catch (_: Exception) {
                        activeSseOut = null
                        nativeStop()
                    }
                }
            }
            "ui" -> {
                synchronized(uiTokenLock) {
                    uiTokenBuf.append(token)
                    // When backgrounded, keep buffering so fast 0.8B models don't flood paused WebView IPC
                    if (isActivityVisible && !uiFlushScheduled) {
                        uiFlushScheduled = true
                        uiHandler.postDelayed(uiFlushRunnable, 32L)
                    } else if (!isActivityVisible && uiTokenBuf.length > 64_000 && !uiFlushScheduled) {
                        // Safety cap if model produces massive output in background
                        uiFlushScheduled = true
                        uiHandler.post(uiFlushRunnable)
                    } else {
                        Unit
                    }
                }
            }
        }
    }

    fun onNativeStats(tokens: Int, tps: Double, totalSec: Double, visionState: Int, visionErr: String) {
        if (activeGenMode != "ui") return
        uiHandler.removeCallbacks(uiFlushRunnable)
        flushUiTokens()
        val qErr = JSONObject.quote(visionErr)
        evalJs("window.onVoltStats($tokens, $tps, $totalSec, $visionState, $qErr)")
    }

    fun onNativeTokenB(token: String) {
        val qTok = JSONObject.quote(token)
        evalJs("window.onVoltTokenB && window.onVoltTokenB($qTok)")
    }

    fun onNativeStatsB(tokens: Int, tps: Double, totalSec: Double, stopReason: String) {
        val qReason = JSONObject.quote(stopReason)
        evalJs("window.onVoltStatsB && window.onVoltStatsB($tokens, $tps, $totalSec, $qReason)")
    }

    private fun initVoltTts() {
        if (ttsEngine == null) {
            ttsEngine = TextToSpeech(this) { status ->
                if (status == TextToSpeech.SUCCESS) ttsEngine?.language = Locale("ru", "RU")
            }
        }
    }

    private fun startOrStopLocalServer(enable: Boolean, port: Int): String {
        if (!enable) {
            isApiServerRunning = false
            try { localApiServer?.close() } catch (_: Exception) {}
            localApiServer = null
            return "STOPPED"
        }
        if (isApiServerRunning) return "RUNNING:http://127.0.0.1:$port/v1"
        isApiServerRunning = true
        thread(name = "VoltOpenAIServer") {
            try {
                val srv = ServerSocket()
                srv.reuseAddress = true
                srv.bind(InetSocketAddress(InetAddress.getByName(if (apiBindAll) "0.0.0.0" else "127.0.0.1"), port), 16)
                localApiServer = srv
                while (isApiServerRunning) {
                    val client = try { srv.accept() } catch (_: Exception) { break }
                    thread { handleOpenAiClient(client) }
                }
            } catch (_: Exception) {
                isApiServerRunning = false
            }
        }
        return "RUNNING:http://127.0.0.1:$port/v1"
    }

    private fun extractMessageText(contentAny: Any?): String {
        if (contentAny == null) return ""
        if (contentAny is String) return contentAny
        if (contentAny is JSONArray) {
            val sb = StringBuilder()
            for (i in 0 until contentAny.length()) {
                val item = contentAny.optJSONObject(i) ?: continue
                if (item.optString("type") == "text") {
                    if (sb.isNotEmpty()) sb.append("\n")
                    sb.append(item.optString("text", ""))
                }
            }
            return sb.toString()
        }
        return contentAny.toString()
    }

    private fun readHttpHeaderBytes(inp: InputStream): ByteArray {
        val baos = ByteArrayOutputStream()
        var state = 0
        while (true) {
            val b = inp.read()
            if (b == -1) break
            baos.write(b)
            state = when {
                state == 0 && b == '\r'.code -> 1
                state == 1 && b == '\n'.code -> 2
                state == 2 && b == '\r'.code -> 3
                state == 3 && b == '\n'.code -> return baos.toByteArray()
                b == '\r'.code -> 1
                else -> 0
            }
            if (baos.size() > 65536) break
        }
        return baos.toByteArray()
    }

    private fun readExactBytes(inp: InputStream, len: Int): ByteArray {
        val buf = ByteArray(len)
        var readTotal = 0
        while (readTotal < len) {
            val r = inp.read(buf, readTotal, len - readTotal)
            if (r <= 0) break
            readTotal += r
        }
        return if (readTotal == len) buf else buf.copyOf(readTotal)
    }

    private fun readChunkedBytes(inp: InputStream, maxBytes: Int): ByteArray? {
        val out = ByteArrayOutputStream()
        while (true) {
            val lineBaos = ByteArrayOutputStream()
            while (true) {
                val b = inp.read()
                if (b == -1 || b == '\n'.code) break
                if (b != '\r'.code) lineBaos.write(b)
                if (lineBaos.size() > 1024) return null
            }
            val sizeStr = lineBaos.toString("UTF-8").trim().substringBefore(";")
            if (sizeStr.isEmpty()) break
            val chunkSize = sizeStr.toIntOrNull(16) ?: return null
            if (chunkSize < 0 || chunkSize > maxBytes - out.size()) return null
            if (chunkSize == 0) break
            out.write(readExactBytes(inp, chunkSize))
            inp.read()
            inp.read()
        }
        return out.toByteArray()
    }

    private fun writeHttpJson(socket: Socket, status: String, json: String) {
        val bodyBytes = json.toByteArray(Charsets.UTF_8)
        val headers = "HTTP/1.1 $status\r\n" +
            "Content-Type: application/json; charset=utf-8\r\n" +
            "Access-Control-Allow-Origin: *\r\n" +
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
            "Access-Control-Allow-Headers: *\r\n" +
            "Connection: close\r\n" +
            "Content-Length: ${bodyBytes.size}\r\n\r\n"
        val out = socket.getOutputStream()
        out.write(headers.toByteArray(Charsets.UTF_8))
        out.write(bodyBytes)
        out.flush()
    }

    private fun handleOpenAiClient(socket: Socket) {
        try {
            socket.soTimeout = 180000
            val inp = socket.getInputStream()
            val headerBytes = readHttpHeaderBytes(inp)
            if (headerBytes.isEmpty()) return

            val headerLines = String(headerBytes, Charsets.UTF_8).split("\r\n")
            val requestLine = headerLines.firstOrNull()?.trim().orEmpty()
            if (requestLine.isEmpty()) return

            var contentLength = 0
            var hasInvalidLength = false
            var isChunked = false
            var authHeader = ""
            var apiKeyHeader = ""
            for (i in 1 until headerLines.size) {
                val h = headerLines[i]
                val hl = h.lowercase()
                when {
                    hl.startsWith("content-length:") -> {
                        val parsed = h.substringAfter(":").trim().toLongOrNull()
                        if (parsed == null || parsed < 0L || parsed > Int.MAX_VALUE) {
                            hasInvalidLength = true
                        } else {
                            contentLength = parsed.toInt()
                        }
                    }
                    hl.startsWith("transfer-encoding:") && hl.contains("chunked") -> {
                        isChunked = true
                    }
                    hl.startsWith("authorization:") -> {
                        authHeader = h.substringAfter(":").trim()
                    }
                    hl.startsWith("x-api-key:") -> {
                        apiKeyHeader = h.substringAfter(":").trim()
                    }
                }
            }

            if (requestLine.startsWith("OPTIONS ")) {
                val headers = "HTTP/1.1 204 No Content\r\n" +
                    "Access-Control-Allow-Origin: *\r\n" +
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
                    "Access-Control-Allow-Headers: *\r\n" +
                    "Connection: close\r\n\r\n"
                socket.getOutputStream().write(headers.toByteArray(Charsets.UTF_8))
                socket.getOutputStream().flush()
                return
            }

            val requiredKey = apiRequiredKey
            if (requiredKey.isNotEmpty()) {
                val providedKey = when {
                    authHeader.startsWith("Bearer ", ignoreCase = true) -> authHeader.substring(7).trim()
                    apiKeyHeader.isNotEmpty() -> apiKeyHeader
                    else -> ""
                }
                val match = providedKey.isNotEmpty() && java.security.MessageDigest.isEqual(
                    providedKey.toByteArray(Charsets.UTF_8),
                    requiredKey.toByteArray(Charsets.UTF_8)
                )
                if (!match) {
                    val err = JSONObject().put("error", JSONObject()
                        .put("message", "Invalid or missing API key")
                        .put("type", "authentication_error")).toString()
                    writeHttpJson(socket, "401 Unauthorized", err)
                    return
                }
            }

            val maxBodyBytes = 4 * 1024 * 1024
            if (hasInvalidLength || contentLength > maxBodyBytes) {
                val err = JSONObject().put("error", JSONObject()
                    .put("message", "Request body too large (max ${maxBodyBytes / (1024 * 1024)} MB)")
                    .put("type", "invalid_request_error")).toString()
                writeHttpJson(socket, "413 Payload Too Large", err)
                return
            }

            val bodyBytes = when {
                isChunked -> readChunkedBytes(inp, maxBodyBytes) ?: run {
                    val err = JSONObject().put("error", JSONObject()
                        .put("message", "Invalid or oversized chunked request body")
                        .put("type", "invalid_request_error")).toString()
                    writeHttpJson(socket, "413 Payload Too Large", err)
                    return
                }
                contentLength > 0 -> readExactBytes(inp, contentLength)
                else -> ByteArray(0)
            }
            val body = String(bodyBytes, Charsets.UTF_8)

            val path = requestLine.split(" ").getOrNull(1)?.substringBefore("?") ?: "/"

            if (requestLine.startsWith("GET ") && (path == "/" || path.endsWith("/models") || path == "/v1" || path == "/v1/")) {
                val modelsJson = JSONObject().apply {
                    put("object", "list")
                    put("data", JSONArray().put(JSONObject().apply {
                        put("id", apiModelId)
                        put("object", "model")
                        put("created", System.currentTimeMillis() / 1000)
                        put("owned_by", "VOLTAGE")
                    }))
                }.toString()
                writeHttpJson(socket, "200 OK", modelsJson)
                return
            }

            if (path.contains("chat/completions") && body.isNotEmpty()) {
                val reqObj = JSONObject(body)
                val msgs = reqObj.optJSONArray("messages") ?: JSONArray()
                val reqModel = reqObj.optString("model", "volt-local").ifBlank { "volt-local" }
                val isStream = reqObj.optBoolean("stream", false)
                val temp = reqObj.optDouble("temperature", 0.6).toFloat()
                val topP = reqObj.optDouble("top_p", 0.9).toFloat()
                val maxTok = reqObj.optInt("max_tokens", 4096).coerceIn(32, 32768)

                var sysPrompt = "Ты — локальный AI-ассистент Volt AI (VOLTAGE). Отвечай чётко и по делу."
                val chatSb = StringBuilder()
                for (i in 0 until msgs.length()) {
                    val m = msgs.getJSONObject(i)
                    val role = m.optString("role", "user")
                    val content = extractMessageText(m.opt("content"))
                    if (role == "system") sysPrompt = content
                    else chatSb.append("<|im_start|>").append(role).append("\n").append(content).append("<|im_end|>\n")
                }

                val nowSec = System.currentTimeMillis() / 1000
                val compId = "chatcmpl-volt-${System.currentTimeMillis()}"

                if (!isModelLoaded) {
                    val errText = "Volt AI подключён, но модель ещё не загружена в RAM. Открой Volt AI и выбери модель сверху."
                    if (isStream) {
                        val out = socket.getOutputStream()
                        val sseHeaders = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                        out.write(sseHeaders.toByteArray(Charsets.UTF_8))
                        val c1 = JSONObject().put("id", compId).put("object", "chat.completion.chunk").put("created", nowSec).put("model", reqModel)
                            .put("choices", JSONArray().put(JSONObject().put("index", 0).put("delta", JSONObject().put("role", "assistant").put("content", errText)).put("finish_reason", "stop"))).toString()
                        out.write("data: $c1\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                        out.flush()
                    } else {
                        val respStr = JSONObject().put("id", compId).put("object", "chat.completion").put("created", nowSec).put("model", reqModel)
                            .put("choices", JSONArray().put(JSONObject().put("index", 0).put("message", JSONObject().put("role", "assistant").put("content", errText)).put("finish_reason", "stop"))).toString()
                        writeHttpJson(socket, "200 OK", respStr)
                    }
                    return
                }

                if (isStream) {
                    val out = socket.getOutputStream()
                    val sseHeaders = "HTTP/1.1 200 OK\r\n" +
                        "Content-Type: text/event-stream; charset=utf-8\r\n" +
                        "Cache-Control: no-cache\r\n" +
                        "Access-Control-Allow-Origin: *\r\n" +
                        "Connection: close\r\n\r\n"
                    out.write(sseHeaders.toByteArray(Charsets.UTF_8))
                    val roleChunk = JSONObject().apply {
                        put("id", compId)
                        put("object", "chat.completion.chunk")
                        put("created", nowSec)
                        put("model", reqModel)
                        put("choices", JSONArray().put(JSONObject().apply {
                            put("index", 0)
                            put("delta", JSONObject().put("role", "assistant"))
                            put("finish_reason", JSONObject.NULL)
                        }))
                    }.toString()
                    out.write("data: $roleChunk\n\n".toByteArray(Charsets.UTF_8))
                    out.flush()

                    synchronized(nativeGenLock) {
                        apiStreamBuffer = StringBuilder()
                        activeSseId = compId
                        activeSseModel = reqModel
                        activeSseCreated = nowSec
                        activeSseOut = out
                        activeGenMode = "api"
                        promptStartTimeMs = System.currentTimeMillis()
                        firstTokenTimeMs = 0L
                        try {
                            nativeGenerate(chatSb.toString(), sysPrompt, null, 0, 0, temp, topP, maxTok)
                        } finally {
                            activeSseOut = null
                            activeGenMode = "none"
                        }
                    }

                    try {
                        val endChunk = JSONObject().apply {
                            put("id", compId)
                            put("object", "chat.completion.chunk")
                            put("created", nowSec)
                            put("model", reqModel)
                            put("choices", JSONArray().put(JSONObject().apply {
                                put("index", 0)
                                put("delta", JSONObject())
                                put("finish_reason", "stop")
                            }))
                        }.toString()
                        out.write("data: $endChunk\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                        out.flush()
                    } catch (_: Exception) {}
                } else {
                    val replyText = synchronized(nativeGenLock) {
                        apiStreamBuffer = StringBuilder()
                        activeSseOut = null
                        activeGenMode = "api"
                        promptStartTimeMs = System.currentTimeMillis()
                        firstTokenTimeMs = 0L
                        try {
                            nativeGenerate(chatSb.toString(), sysPrompt, null, 0, 0, temp, topP, maxTok)
                            apiStreamBuffer.toString().trim().ifEmpty { "Готово." }
                        } finally {
                            activeGenMode = "none"
                        }
                    }
                    val respStr = JSONObject().apply {
                        put("id", compId)
                        put("object", "chat.completion")
                        put("created", nowSec)
                        put("model", reqModel)
                        put("choices", JSONArray().put(JSONObject().apply {
                            put("index", 0)
                            put("message", JSONObject().apply {
                                put("role", "assistant")
                                put("content", replyText)
                            })
                            put("finish_reason", "stop")
                        }))
                        put("usage", JSONObject().apply {
                            put("prompt_tokens", chatSb.length / 4)
                            put("completion_tokens", replyText.length / 4)
                            put("total_tokens", (chatSb.length + replyText.length) / 4)
                        })
                    }.toString()
                    writeHttpJson(socket, "200 OK", respStr)
                }
            } else {
                writeHttpJson(socket, "404 Not Found", JSONObject().put("error", "Unsupported endpoint: $path").toString())
            }
        } catch (_: Exception) {
        } finally {
            try { socket.close() } catch (_: Exception) {}
        }
    }

    private fun saveBase64PngToFile(dataUrl: String, target: File): Boolean {
        return try {
            val clean = dataUrl.substringAfter(",")
            val bytes = Base64.decode(clean, Base64.DEFAULT)
            FileOutputStream(target).use { it.write(bytes) }
            true
        } catch (_: Exception) {
            false
        }
    }

    private fun resolveDisplayNameFromUri(uri: Uri, fallback: String): String {
        try {
            if (uri.scheme == "content") {
                contentResolver.query(
                    uri,
                    arrayOf(android.provider.OpenableColumns.DISPLAY_NAME),
                    null, null, null
                )?.use { cur ->
                    if (cur.moveToFirst()) {
                        val idx = cur.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) {
                            val name = cur.getString(idx)
                            if (!name.isNullOrBlank()) return name.substringAfterLast('/')
                        }
                    }
                }
            }
        } catch (_: Exception) {}
        return uri.lastPathSegment?.substringAfterLast('/')?.substringAfterLast(':') ?: fallback
    }

    inner class VoltBridge {
        @JavascriptInterface
        fun getAppVersionJson(): String = getLocalBuildInfo().toString()

        @JavascriptInterface
        fun checkAppUpdate() {
            thread(name = "VoltUpdateCheck") {
                val local = getLocalBuildInfo()
                val localBuild = local.optInt("build", 0)
                val localVer = local.optString("version", "dev")
                val localDate = local.optString("date", "")
                try {
                    val fastClient = client.newBuilder()
                        .connectTimeout(15, TimeUnit.SECONDS)
                        .readTimeout(20, TimeUnit.SECONDS)
                        .callTimeout(35, TimeUnit.SECONDS)
                        .followRedirects(true)
                        .followSslRedirects(true)
                        .build()
                    val req = Request.Builder()
                        .url(UPDATE_INFO_URL + "?t=" + System.currentTimeMillis())
                        .header("User-Agent", "Mozilla/5.0 (Linux; Android 14) VoltAI/3.0")
                        .header("Accept", "application/json, */*")
                        .header("Cache-Control", "no-cache")
                        .build()
                    val body = fastClient.newCall(req).execute().use { resp ->
                        if (!resp.isSuccessful) throw Exception("HTTP ${resp.code}")
                        resp.body?.string() ?: throw Exception("Пустой ответ")
                    }
                    val remote = JSONObject(body)
                    val remoteBuild = remote.optInt("build", 0)
                    val res = JSONObject()
                        .put("ok", true)
                        .put("hasUpdate", remoteBuild > localBuild)
                        .put("localBuild", localBuild)
                        .put("localVersion", localVer)
                        .put("localDate", localDate)
                        .put("remoteBuild", remoteBuild)
                        .put("remoteVersion", remote.optString("version", "v$remoteBuild"))
                        .put("date", remote.optString("date", ""))
                        .put("sizeMb", remote.optDouble("size_mb", 0.0))
                        .put("notes", remote.optString("notes", ""))
                        .put("apkUrl", remote.optString("apk_url", UPDATE_APK_URL))
                    val qRes = JSONObject.quote(res.toString())
                    runOnUiThread { webView.evaluateJavascript("window.onAppUpdateCheck($qRes)", null) }
                } catch (e: Exception) {
                    val res = JSONObject()
                        .put("ok", false)
                        .put("hasUpdate", false)
                        .put("localBuild", localBuild)
                        .put("localVersion", localVer)
                        .put("localDate", localDate)
                        .put("error", e.message ?: "Нет связи с сервером обновлений")
                    val qRes = JSONObject.quote(res.toString())
                    runOnUiThread { webView.evaluateJavascript("window.onAppUpdateCheck($qRes)", null) }
                }
            }
        }

        @JavascriptInterface
        fun downloadAndInstallUpdate(apkUrl: String) {
            thread(name = "VoltUpdateDownload") {
                try {
                    val url = apkUrl.ifBlank { UPDATE_APK_URL }
                    val target = File(cacheDir, "VoltAI_update.apk")
                    val part = File(cacheDir, "VoltAI_update.apk.part")
                    if (part.exists()) part.delete()
                    if (target.exists()) target.delete()

                    runOnUiThread { webView.evaluateJavascript("window.onAppUpdateProgress('app_update', 2)", null) }
                    downloadSingleFile(url, target, 0, 100, "app_update", "window.onAppUpdateProgress")

                    if (!target.exists() || target.length() < 3_000_000L) {
                        throw Exception("APK скачан не полностью")
                    }
                    val validZip = try {
                        ZipFile(target).use { z -> z.getEntry("AndroidManifest.xml") != null }
                    } catch (_: Exception) { false }
                    if (!validZip) {
                        target.delete()
                        throw Exception("Повреждённый APK-файл, попробуй ещё раз")
                    }
                    runOnUiThread { launchApkInstaller(target) }
                } catch (e: Exception) {
                    val qErr = JSONObject.quote(e.message ?: "Ошибка загрузки обновления")
                    runOnUiThread { webView.evaluateJavascript("window.onAppUpdateError($qErr)", null) }
                }
            }
        }

        @JavascriptInterface
        fun getDeviceRamJson(): String {
            val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            return JSONObject()
                .put("free_mb", mi.availMem / (1024 * 1024))
                .put("total_mb", mi.totalMem / (1024 * 1024))
                .toString()
        }

        @JavascriptInterface
        fun getDeviceHardwareJson(): String {
            val rawSoc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else Build.HARDWARE
            val socTitle = when {
                rawSoc.contains("7450", true) -> "Qualcomm Snapdragon 7 Gen 1"
                rawSoc.contains("7325", true) -> "Qualcomm Snapdragon 778G"
                rawSoc.contains("8475", true) -> "Qualcomm Snapdragon 8+ Gen 1"
                rawSoc.contains("8550", true) -> "Qualcomm Snapdragon 8 Gen 2"
                rawSoc.contains("8650", true) -> "Qualcomm Snapdragon 8 Gen 3"
                rawSoc.isNotBlank() && rawSoc != "unknown" -> rawSoc
                else -> Build.MODEL
            }

            val cpuInfo = try { File("/proc/cpuinfo").readText() } catch (_: Exception) { "" }
            val hasDotProd = cpuInfo.contains("asimddp", true)
            val hasFp16 = cpuInfo.contains("fphp", true) || cpuInfo.contains("asimdhp", true)
            val hasI8mm = cpuInfo.contains("i8mm", true)

            val simdList = mutableListOf("ARM64 NEON", "Vulkan GPU")
            if (hasDotProd) simdList.add("DotProd")
            if (hasFp16) simdList.add("FP16")
            if (hasI8mm) simdList.add("I8MM")

            val cores = Runtime.getRuntime().availableProcessors()
            val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            val totalGb = Math.round((mi.totalMem / (1024.0 * 1024.0 * 1024.0)) * 10.0) / 10.0

            val supported = JSONArray().apply {
                put(JSONObject().put("tier", "Volt Ion v2.5 • 1.5B Fast").put("quant", "Qwen 2.5 1.5B • Текст и файлы").put("status", "Максимальная скорость"))
                put(JSONObject().put("tier", "Volt Neutron v2.6 • 3B Vision").put("quant", "Qwen2.5-VL 3B • Фото + текст").put("status", "Оптимум"))
                put(JSONObject().put("tier", "Volt Studio • SD + Real-ESRGAN 4×").put("quant", "stable-diffusion.cpp (Vulkan GPU + KleidiAI)").put("status", "txt2img / img2img / inpaint / 4x"))
                if (totalGb >= 7.5) {
                    put(JSONObject().put("tier", "Volt Plasma v3.0 • 8B").put("quant", "Qwen 3 8B Q4_K_M").put("status", if (hasDotProd) "Флагман (DotProd)" else "Флагман"))
                }
            }

            return JSONObject()
                .put("device", "${Build.MANUFACTURER.uppercase()} ${Build.MODEL}")
                .put("soc", socTitle)
                .put("socCode", rawSoc)
                .put("cores", cores)
                .put("totalGb", totalGb)
                .put("simd", simdList.joinToString(" • "))
                .put("supported", supported)
                .toString()
        }

        @JavascriptInterface
        fun getInstalledAppsList(): String {
            return try {
                getLaunchableApps().take(70).joinToString(", ") { it.first }
            } catch (_: Exception) {
                ""
            }
        }

        // === VOLT STUDIO (STABLE DIFFUSION + VULKAN GPU + REAL-ESRGAN 4X) ===
        @JavascriptInterface
        fun getSdModelsJson(): String {
            val sdDir = sdModelsDir()
            val binOk = resolveSdBinary().exists()
            val upReady = upscalerFile().exists() && upscalerFile().length() > 10_000_000L

            val builtIns = listOf(
                mapOf(
                    "id" to "sd-turbo",
                    "file" to "sd-turbo.safetensors",
                    "name" to "SD-Turbo (Быстрая)",
                    "desc" to "4 шага, CFG 1.0 • Максимальная скорость на GPU/CPU + отлично с апскейлом 4×",
                    "size_mb" to 1710,
                    "steps" to 4,
                    "cfg" to 1.0,
                    "url" to "https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors"
                ),
                mapOf(
                    "id" to "dreamshaper-8",
                    "file" to "dreamshaper-8.safetensors",
                    "name" to "DreamShaper 8 (Без цензуры)",
                    "desc" to "10 шагов, CFG 7.0 • Реализм, арт, улучшение фото и маска (inpainting)",
                    "size_mb" to 2130,
                    "steps" to 10,
                    "cfg" to 7.0,
                    "url" to "https://huggingface.co/Lykon/DreamShaper/resolve/main/DreamShaper_8_pruned.safetensors"
                )
            )

            val arr = JSONArray()
            val knownFiles = HashSet<String>()
            knownFiles.add(UPSCALER_FILE)
            for (b in builtIns) {
                val fname = b["file"] as String
                knownFiles.add(fname)
                val f = File(sdDir, fname)
                val downloaded = f.exists() && f.length() > 100_000_000L
                arr.put(JSONObject()
                    .put("id", b["id"])
                    .put("name", b["name"])
                    .put("desc", b["desc"])
                    .put("size_mb", b["size_mb"])
                    .put("default_steps", b["steps"])
                    .put("default_cfg", b["cfg"])
                    .put("url", b["url"])
                    .put("path", f.absolutePath)
                    .put("downloaded", downloaded)
                    .put("custom", false))
            }

            sdDir.listFiles()?.filter {
                !knownFiles.contains(it.name) && it.length() > 50_000_000L &&
                    (it.name.endsWith(".safetensors", true) || it.name.endsWith(".ckpt", true) || it.name.endsWith(".gguf", true))
            }?.sortedBy { it.name }?.forEach { f ->
                arr.put(JSONObject()
                    .put("id", "custom-" + f.nameWithoutExtension)
                    .put("name", f.nameWithoutExtension)
                    .put("desc", "Локальный чекпоинт (${f.extension.uppercase()}) • ${f.length() / (1024 * 1024)} МБ")
                    .put("size_mb", f.length() / (1024 * 1024))
                    .put("default_steps", 10)
                    .put("default_cfg", 7.0)
                    .put("url", "")
                    .put("path", f.absolutePath)
                    .put("downloaded", true)
                    .put("custom", true))
            }

            return JSONObject()
                .put("engine_ready", binOk)
                .put("upscaler_ready", upReady)
                .put("models", arr)
                .toString()
        }

        @JavascriptInterface
        fun downloadUpscaler() {
            thread {
                try {
                    downloadSingleFile(UPSCALER_URL, upscalerFile(), 0, 100, "upscaler", "window.onUpscalerProgress")
                    runOnUiThread { webView.evaluateJavascript("window.onUpscalerDone()", null) }
                } catch (e: Exception) {
                    val err = JSONObject.quote(e.message ?: "Ошибка загрузки Real-ESRGAN")
                    runOnUiThread { webView.evaluateJavascript("window.onUpscalerError($err)", null) }
                }
            }
        }

        @JavascriptInterface
        fun downloadSdModel(id: String, urlStr: String) {
            thread {
                try {
                    val target = File(sdModelsDir(), "$id.safetensors")
                    downloadSingleFile(urlStr, target, 0, 100, id, "window.onSdDownloadProgress")
                    val qId = JSONObject.quote(id)
                    runOnUiThread { webView.evaluateJavascript("window.onSdDownloadDone($qId)", null) }
                } catch (e: Exception) {
                    val qId = JSONObject.quote(id)
                    val err = JSONObject.quote(e.message ?: "Ошибка загрузки SD-модели")
                    runOnUiThread { webView.evaluateJavascript("window.onSdDownloadError($qId, $err)", null) }
                }
            }
        }

        @JavascriptInterface
        fun deleteSdModel(path: String): Boolean {
            return try {
                val f = File(path)
                if (f.exists()) f.delete() else false
            } catch (_: Exception) {
                false
            }
        }

        @JavascriptInterface
        fun importSdModelFile() {
            runOnUiThread { sdModelPickerLauncher.launch(arrayOf("*/*")) }
        }

        @JavascriptInterface
        fun stopSdGeneration() {
            sdStoppedByUser = true
            try { sdProcess?.destroyForcibly() } catch (_: Exception) {}
            sdProcess = null
        }

        @JavascriptInterface
        fun upscaleImage(paramsJson: String) {
            thread(name = "VoltUpscaleWorker") {
                sdStoppedByUser = false
                val tStart = System.currentTimeMillis()
                try {
                    val p = JSONObject(paramsJson)
                    val imgB64 = p.optString("image", "")
                    val threads = p.optInt("threads", 4).coerceIn(1, 6)
                    val useGpu = p.optBoolean("useGpu", true)
                    if (imgB64.isEmpty()) {
                        runOnUiThread { webView.evaluateJavascript("window.onSdError('Выбери фото для апскейла')", null) }
                        return@thread
                    }
                    val inFile = File(cacheDir, "sd_up_in_${System.currentTimeMillis()}.png")
                    val outFile = File(cacheDir, "sd_up_out_${System.currentTimeMillis()}.png")
                    if (!saveBase64PngToFile(imgB64, inFile)) {
                        runOnUiThread { webView.evaluateJavascript("window.onSdError('Не удалось прочитать изображение')", null) }
                        return@thread
                    }

                    var (ok, usedVk, errMsg) = runUpscaleProcess(inFile, outFile, threads, 10, useGpu)
                    if (!ok && useGpu && !sdStoppedByUser) {
                        val retry = runUpscaleProcess(inFile, outFile, threads, 10, false)
                        ok = retry.first; usedVk = false; errMsg = retry.third
                    }
                    inFile.delete()

                    if (sdStoppedByUser) {
                        outFile.delete()
                        runOnUiThread { webView.evaluateJavascript("window.onSdError('Апскейл остановлен')", null) }
                        return@thread
                    }

                    if (ok) {
                        val savedFile = File(studioOutputDir(), "Volt_Up4x_${System.currentTimeMillis()}.png")
                        outFile.copyTo(savedFile, overwrite = true)
                        MediaScannerConnection.scanFile(this@MainActivity, arrayOf(savedFile.absolutePath), arrayOf("image/png"), null)
                        val dataUrl = "data:image/png;base64," + Base64.encodeToString(outFile.readBytes(), Base64.NO_WRAP)
                        outFile.delete()
                        val upSec = (System.currentTimeMillis() - tStart) / 1000.0
                        val backendLabel = if (usedVk) "⚡ Vulkan GPU" else "CPU"
                        val qUrl = JSONObject.quote(dataUrl)
                        val qPath = JSONObject.quote(savedFile.absolutePath)
                        val qBack = JSONObject.quote(backendLabel)
                        runOnUiThread { webView.evaluateJavascript("window.onSdDone($qUrl, $qPath, 0.0, $upSec, $qBack)", null) }
                    } else {
                        outFile.delete()
                        val qErr = JSONObject.quote(errMsg)
                        runOnUiThread { webView.evaluateJavascript("window.onSdError($qErr)", null) }
                    }
                } catch (e: Exception) {
                    val qErr = JSONObject.quote(e.message ?: "Ошибка апскейла")
                    runOnUiThread { webView.evaluateJavascript("window.onSdError($qErr)", null) }
                }
            }
        }

        @JavascriptInterface
        fun generateImage(paramsJson: String) {
            thread(name = "VoltSdWorker") {
                sdStoppedByUser = false
                val tGenStart = System.currentTimeMillis()
                try {
                    val bin = resolveSdBinary()
                    if (!bin.exists()) {
                        val err = JSONObject.quote("Движок libvolt_sd.so не найден в APK.")
                        runOnUiThread { webView.evaluateJavascript("window.onSdError($err)", null) }
                        return@thread
                    }

                    val p = JSONObject(paramsJson)
                    val modelPath = p.optString("modelPath", "")
                    val modelFile = File(modelPath)
                    if (!modelFile.exists()) {
                        val err = JSONObject.quote("Сначала скачай или импортируй SD-модель.")
                        runOnUiThread { webView.evaluateJavascript("window.onSdError($err)", null) }
                        return@thread
                    }

                    val mode = p.optString("mode", "txt2img")
                    val prompt = p.optString("prompt", "").trim()
                    val negPrompt = p.optString("negPrompt", "").trim()
                    val width = maxOf(256, (p.optInt("width", 320) / 64) * 64)
                    val height = maxOf(256, (p.optInt("height", 320) / 64) * 64)
                    val steps = p.optInt("steps", 8).coerceIn(1, 40)
                    val cfgScale = p.optDouble("cfgScale", 1.0).coerceIn(0.5, 15.0)
                    val strength = p.optDouble("strength", 0.55).coerceIn(0.1, 0.99)
                    val seed = p.optLong("seed", -1L)
                    val threads = p.optInt("threads", 4).coerceIn(1, 6)
                    val quantType = p.optString("quantType", "q8_0")
                    val useGpu = p.optBoolean("useGpu", true)
                    val autoUpscale = p.optBoolean("autoUpscale", false)
                    val initB64 = p.optString("initImage", "")
                    val maskB64 = p.optString("maskImage", "")

                    val outFile = File(cacheDir, "sd_out_${System.currentTimeMillis()}.png")
                    val cmd = mutableListOf(
                        bin.absolutePath,
                        "-m", modelFile.absolutePath,
                        "-p", prompt,
                        "-W", width.toString(),
                        "-H", height.toString(),
                        "--steps", steps.toString(),
                        "--cfg-scale", String.format(Locale.US, "%.2f", cfgScale),
                        "--sampling-method", "euler_a",
                        "-t", threads.toString(),
                        "-s", seed.toString(),
                        "--vae-tiling",
                        "--diffusion-fa",
                        "-o", outFile.absolutePath
                    )
                    if (quantType == "q8_0" || quantType == "q4_0" || quantType == "f16") {
                        cmd.add("--type")
                        cmd.add(quantType)
                    }
                    if (negPrompt.isNotEmpty()) {
                        cmd.add("-n")
                        cmd.add(negPrompt)
                    }

                    if ((mode == "img2img" || mode == "inpaint") && initB64.isNotEmpty()) {
                        val initFile = File(cacheDir, "sd_init.png")
                        if (saveBase64PngToFile(initB64, initFile)) {
                            cmd.add("-i")
                            cmd.add(initFile.absolutePath)
                            cmd.add("--strength")
                            cmd.add(String.format(Locale.US, "%.2f", strength))
                        }
                    }
                    if (mode == "inpaint" && maskB64.isNotEmpty()) {
                        val maskFile = File(cacheDir, "sd_mask.png")
                        if (saveBase64PngToFile(maskB64, maskFile)) {
                            cmd.add("--mask")
                            cmd.add(maskFile.absolutePath)
                        }
                    }

                    val maxGenPct = if (autoUpscale) 84 else 94
                    var (ok, usedVk, errTxt) = runSdOnce(cmd, useGpu, maxGenPct, quantType)

                    // Авто-откат на CPU, если Vulkan GPU драйвер упал
                    if (!ok && useGpu && !sdStoppedByUser) {
                        runOnUiThread {
                            webView.evaluateJavascript("window.onSdProgress(6, 'Vulkan недоступен — переключение на CPU...')", null)
                        }
                        val retry = runSdOnce(cmd, false, maxGenPct, quantType)
                        ok = retry.first; usedVk = false; errTxt = retry.third
                    }

                    if (sdStoppedByUser) {
                        outFile.delete()
                        runOnUiThread { webView.evaluateJavascript("window.onSdError('Генерация остановлена')", null) }
                        return@thread
                    }

                    val genSec = (System.currentTimeMillis() - tGenStart) / 1000.0

                    if (ok && outFile.exists() && outFile.length() > 1000L) {
                        var finalFile = outFile
                        var upSec = 0.0

                        if (autoUpscale && upscalerFile().exists() && upscalerFile().length() > 10_000_000L) {
                            val tUpStart = System.currentTimeMillis()
                            val upOut = File(cacheDir, "sd_up_${System.currentTimeMillis()}.png")
                            var (upOk, _, _) = runUpscaleProcess(outFile, upOut, threads, 88, usedVk)
                            if (!upOk && usedVk && !sdStoppedByUser) {
                                val upRetry = runUpscaleProcess(outFile, upOut, threads, 88, false)
                                upOk = upRetry.first
                            }
                            if (upOk) {
                                outFile.delete()
                                finalFile = upOut
                                upSec = (System.currentTimeMillis() - tUpStart) / 1000.0
                            } else {
                                upOut.delete()
                            }
                        }

                        if (sdStoppedByUser) {
                            finalFile.delete()
                            runOnUiThread { webView.evaluateJavascript("window.onSdError('Остановлено пользователем')", null) }
                            return@thread
                        }

                        val savedFile = File(studioOutputDir(), "Volt_${System.currentTimeMillis()}.png")
                        finalFile.copyTo(savedFile, overwrite = true)
                        MediaScannerConnection.scanFile(this@MainActivity, arrayOf(savedFile.absolutePath), arrayOf("image/png"), null)

                        val pngBytes = finalFile.readBytes()
                        val dataUrl = "data:image/png;base64," + Base64.encodeToString(pngBytes, Base64.NO_WRAP)
                        finalFile.delete()

                        val backendLabel = if (usedVk) "⚡ Vulkan GPU" else "CPU"
                        val qUrl = JSONObject.quote(dataUrl)
                        val qPath = JSONObject.quote(savedFile.absolutePath)
                        val qBack = JSONObject.quote(backendLabel)
                        runOnUiThread {
                            webView.evaluateJavascript("window.onSdDone($qUrl, $qPath, $genSec, $upSec, $qBack)", null)
                        }
                    } else {
                        val qErr = JSONObject.quote(errTxt)
                        runOnUiThread { webView.evaluateJavascript("window.onSdError($qErr)", null) }
                    }
                } catch (e: Exception) {
                    sdProcess = null
                    val qErr = JSONObject.quote(e.message ?: "Ошибка генерации изображения")
                    runOnUiThread { webView.evaluateJavascript("window.onSdError($qErr)", null) }
                }
            }
        }

        @JavascriptInterface
        fun speakText(text: String) {
            initVoltTts()
            val clean = text.replace(Regex("[*#`>]"), "").trim()
            ttsEngine?.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "volt_tts")
        }

        @JavascriptInterface
        fun stopSpeaking() { ttsEngine?.stop() }

        @JavascriptInterface
        fun getLastTtftMs(): Long {
            return if (firstTokenTimeMs > promptStartTimeMs && promptStartTimeMs > 0L) {
                firstTokenTimeMs - promptStartTimeMs
            } else 0L
        }

        @JavascriptInterface
        fun isLocalServerRunning(): Boolean = isApiServerRunning

        @JavascriptInterface
        fun configureLocalApiServer(bindAll: Boolean, apiKey: String, modelId: String) {
            apiBindAll = bindAll
            apiRequiredKey = apiKey.trim()
            apiModelId = modelId.trim().ifEmpty { "volt-local" }
            activeSseModel = apiModelId
        }

        @JavascriptInterface
        fun getLocalIpAddress(): String {
            return try {
                val ifaces = java.net.NetworkInterface.getNetworkInterfaces()
                while (ifaces.hasMoreElements()) {
                    val ni = ifaces.nextElement()
                    if (!ni.isUp || ni.isLoopback) continue
                    val addrs = ni.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val a = addrs.nextElement()
                        if (!a.isLoopbackAddress && a is java.net.Inet4Address) {
                            return a.hostAddress ?: "127.0.0.1"
                        }
                    }
                }
                "127.0.0.1"
            } catch (_: Exception) {
                "127.0.0.1"
            }
        }

        @JavascriptInterface
        fun toggleLocalApiServer(enable: Boolean, port: Int): String {
            return startOrStopLocalServer(enable, if (port > 0) port else 8080)
        }

        @JavascriptInterface
        fun recognizeImageOcr(base64Data: String) {
            try {
                val clean = base64Data.substringAfter(",")
                val bytes = Base64.decode(clean, Base64.DEFAULT)
                val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                if (bmp == null) {
                    runOnUiThread { webView.evaluateJavascript("window.onOcrDone('')", null) }
                    return
                }
                val image = InputImage.fromBitmap(bmp, 0)
                val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
                recognizer.process(image)
                    .addOnSuccessListener { visionText ->
                        val q = JSONObject.quote(visionText.text)
                        runOnUiThread { webView.evaluateJavascript("window.onOcrDone($q)", null) }
                    }
                    .addOnFailureListener {
                        runOnUiThread { webView.evaluateJavascript("window.onOcrDone('')", null) }
                    }
                    .addOnCompleteListener {
                        try { recognizer.close() } catch (_: Exception) {}
                        try { bmp.recycle() } catch (_: Exception) {}
                    }
            } catch (_: Exception) {
                runOnUiThread { webView.evaluateJavascript("window.onOcrDone('')", null) }
            }
        }

        private fun getFallbackCatalogJson(): String {
            return """{
              "models": [
                {
                  "id": "volt-quantum-3.6-core",
                  "name": "Volt Quantum 3.6 Core",
                  "family": "Volt Quantum",
                  "version": "3.6 Core (4B • без цензуры)",
                  "family_desc": "Фирменные дообученные модели VOLTAGE с поддержкой volt-viz, <write_file> и встроенного поиска.",
                  "params": "4B",
                  "tier": "Core 4B",
                  "base_model": "Volt Quantum 3.6 Core (4B)",
                  "size_mb": 2426,
                  "min_free_ram_mb": 3400,
                  "vision": false,
                  "thinking": true,
                  "uncensored": true,
                  "tags": ["code", "agent", "think", "volt"],
                  "description": "Новая основная модель VOLTAGE (4B, без цензуры): уверенный русский язык, код, краткие рассуждения и ролевые сценарии. Выбор квантизации: Q4_0 (быстрее) или Q4_K_M (точнее).",
                  "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.6-Core-4B-GGUF/resolve/main/Volt-Quantum-3.6-Core-4B-Q4_0.gguf",
                  "mmproj_url": "",
                  "quants": [
                    {
                      "id": "Q4_0",
                      "label": "Q4_0",
                      "badge": "Быстрая",
                      "size_mb": 2426,
                      "desc": "Максимальная скорость на ARM CPU (KleidiAI) и меньше расход RAM.",
                      "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.6-Core-4B-GGUF/resolve/main/Volt-Quantum-3.6-Core-4B-Q4_0.gguf"
                    },
                    {
                      "id": "Q4_K_M",
                      "label": "Q4_K_M",
                      "badge": "Качество",
                      "size_mb": 2614,
                      "desc": "Выше точность кода, логики и русских ответов.",
                      "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.6-Core-4B-GGUF/resolve/main/Volt-Quantum-3.6-Core-4B-Q4_K_M.gguf"
                    }
                  ]
                },
                {
                  "id": "volt-quantum-3.5-core",
                  "name": "Volt Quantum 3.5 Core",
                  "family": "Volt Quantum",
                  "version": "3.5 Core (4B)",
                  "family_desc": "Фирменные дообученные модели VOLTAGE с поддержкой volt-viz, <write_file> и встроенного поиска.",
                  "params": "4B",
                  "tier": "Core 4B",
                  "base_model": "Qwen3.5-4B",
                  "size_mb": 2450,
                  "min_free_ram_mb": 3400,
                  "vision": false,
                  "thinking": true,
                  "tags": ["code", "agent", "think", "volt"],
                  "description": "Флагманская локальная модель VOLTAGE (Qwen 3.5 4B): автономный агент, сложный код и интерактивная графика volt-viz. Выбор квантизации: Q4_0 (быстрее) или Q4_K_M (точнее).",
                  "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.5-Core-4B-GGUF/resolve/main/Volt-Quantum-3.5-Core-4B-Q4_0.gguf",
                  "mmproj_url": "",
                  "quants": [
                    {
                      "id": "Q4_0",
                      "label": "Q4_0",
                      "badge": "Быстрая",
                      "size_mb": 2450,
                      "desc": "Максимальная скорость на ARM CPU (KleidiAI) и меньше расход RAM.",
                      "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.5-Core-4B-GGUF/resolve/main/Volt-Quantum-3.5-Core-4B-Q4_0.gguf"
                    },
                    {
                      "id": "Q4_K_M",
                      "label": "Q4_K_M",
                      "badge": "Качество",
                      "size_mb": 2740,
                      "desc": "Выше точность кода, агентных шагов и векторной графики volt-viz.",
                      "download_url": "https://huggingface.co/MrVoltAI/Volt-Quantum-3.5-Core-4B-GGUF/resolve/main/Volt-Quantum-3.5-Core-4B-Q4_K_M.gguf"
                    }
                  ]
                },
                {
                  "id": "volt-quantum-3.5-flash",
                  "name": "Volt Quantum 3.5 Flash",
                  "family": "Volt Quantum",
                  "version": "3.5 Flash (2B)",
                  "family_desc": "Фирменные дообученные модели VOLTAGE с поддержкой volt-viz, <write_file> и встроенного поиска.",
                  "params": "2B",
                  "tier": "Flash 2B",
                  "base_model": "Qwen3.5-2B",
                  "size_mb": 1179,
                  "min_free_ram_mb": 1800,
                  "vision": false,
                  "thinking": true,
                  "tags": ["fast", "code", "think", "volt"],
                  "description": "Быстрая модель нового поколения от VOLTAGE (Qwen 3.5 2B, Gated DeltaNet): volt-viz, <search> и режим «Максимум». Выбор квантизации: Q4_0 или Q4_K_M.",
                  "download_url": "https://github.com/lMrVoltl/volt-models/releases/download/quantum-3.5-flash/Volt-Quantum-3.5-Flash-2B-Q4_0.gguf",
                  "mmproj_url": "",
                  "quants": [
                    {
                      "id": "Q4_0",
                      "label": "Q4_0",
                      "badge": "Быстрая",
                      "size_mb": 1179,
                      "desc": "Максимальная скорость генерации на ARM CPU (KleidiAI) и OpenCL.",
                      "download_url": "https://github.com/lMrVoltl/volt-models/releases/download/quantum-3.5-flash/Volt-Quantum-3.5-Flash-2B-Q4_0.gguf"
                    },
                    {
                      "id": "Q4_K_M",
                      "label": "Q4_K_M",
                      "badge": "Качество",
                      "size_mb": 1262,
                      "desc": "Выше точность кода, логики и volt-viz (+83 МБ).",
                      "download_url": "https://github.com/lMrVoltl/volt-models/releases/download/quantum-3.5-flash/Volt-Quantum-3.5-Flash-2B-Q4_K_M.gguf"
                    }
                  ]
                },
                {
                  "id": "qwen35-0.8b-draft",
                  "name": "Qwen3.5 0.8B (Draft)",
                  "family": "Draft-модели (Ускорители)",
                  "version": "Qwen3.5-0.8B (Q4_0)",
                  "family_desc": "Компактные модели-черновики для связки спекулятивного декодирования (ускоряют генерацию без потери качества).",
                  "params": "0.8B • Q4_0",
                  "base_model": "Qwen3.5-0.8B",
                  "size_mb": 484,
                  "min_free_ram_mb": 900,
                  "vision": false,
                  "is_draft": true,
                  "tags": ["fast", "draft"],
                  "description": "Draft-ускоритель для Volt Quantum 3.5 Core / Flash (Q4_0, 484 МБ). После скачивания появляется в «Быстром выборе» и связке.",
                  "download_url": "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "qwen3-0.6b-draft",
                  "name": "Qwen3 0.6B (Draft)",
                  "family": "Draft-модели (Ускорители)",
                  "version": "Qwen3-0.6B (Q4_0)",
                  "family_desc": "Компактные модели-черновики для связки спекулятивного декодирования (ускоряют генерацию без потери качества).",
                  "params": "0.6B • Q4_0",
                  "base_model": "Qwen3-0.6B",
                  "size_mb": 365,
                  "min_free_ram_mb": 700,
                  "vision": false,
                  "is_draft": true,
                  "tags": ["fast", "draft"],
                  "description": "Draft-ускоритель для семейства Qwen 3 (Q4_0, 365 МБ). После скачивания появляется в «Быстром выборе» и связке.",
                  "download_url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
                  "mmproj_url": ""
                },
                {"id":"qwen3-1.7b-q4_0","name":"Qwen3 1.7B (Q4_0)","base_model":"Qwen3-1.7B","family":"Qwen3","params":"1.7B • Q4_0","size_mb":1260,"min_free_ram_mb":1800,"coder":true,"description":"Квантизация Q4_0: быстрый ARM-репак, стабильная работа на Vulkan GPU и совместимость с Hexagon NPU.","download_url":"https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_0.gguf"},{"id":"qwen3-4b-q4_0","name":"Qwen3 4B (Q4_0)","base_model":"Qwen3-4B","family":"Qwen3","params":"4B • Q4_0","size_mb":2440,"min_free_ram_mb":3200,"coder":true,"description":"Умная модель в формате Q4_0 для чата и Volt Agent: совместима с ARM-репаком, GPU и Hexagon NPU.","download_url":"https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_0.gguf"},
                {
                  "id": "gemma-4-e2b-uncensored",
                  "family": "Gemma 4",
                  "version": "E2B Uncensored Aggressive",
                  "family_desc": "Компактная модель Google Gemma 4 без цензуры с поддержкой режима мышления",
                  "name": "Gemma 4 E2B Uncensored",
                  "base_model": "Gemma-4-E2B-Uncensored-Aggressive (Q4_K_M)",
                  "params": "2B (E2B)",
                  "size_mb": 2150,
                  "min_free_ram_mb": 2800,
                  "vision": false,
                  "description": "Агрессивная версия без цензуры и отказов, поддерживает включение/отключение режима мышления",
                  "download_url": "https://huggingface.co/HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive/resolve/main/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-photon-2.0",
                  "family": "Volt Photon",
                  "version": "v2.0 (Быстрая 1.5B)",
                  "family_desc": "Сверхлёгкая карманная модель для мгновенных ответов без нагрузки на батарею",
                  "name": "Volt Photon v2.0",
                  "base_model": "Qwen2.5-1.5B-Instruct (Q4_K_M)",
                  "params": "1.5B",
                  "size_mb": 1120,
                  "min_free_ram_mb": 1800,
                  "vision": false,
                  "description": "Молниеносный запуск и ответы в оффлайне с минимальным расходом RAM",
                  "download_url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-neutron-2.5",
                  "family": "Volt Neutron",
                  "version": "v2.5 (Qwen 2.5 • 3B)",
                  "family_desc": "Универсальный баланс скорости и интеллекта: фото, текст, учёба и спецверсия без цензуры",
                  "name": "Volt Neutron v2.5",
                  "base_model": "Qwen2.5-3B-Instruct (Q4_K_M)",
                  "params": "3B",
                  "size_mb": 2100,
                  "min_free_ram_mb": 2800,
                  "vision": false,
                  "description": "Классическая быстрая текстовая версия Qwen 2.5 3B",
                  "download_url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-neutron-2.6",
                  "family": "Volt Neutron",
                  "version": "v2.6 (Vision • 3B)",
                  "family_desc": "Универсальный баланс скорости и интеллекта: фото, текст, учёба и спецверсия без цензуры",
                  "name": "Volt Neutron v2.6",
                  "base_model": "Qwen2.5-VL-3B-Instruct (Q4_K_M)",
                  "params": "3B + Vision",
                  "size_mb": 2580,
                  "min_free_ram_mb": 3000,
                  "vision": true,
                  "description": "Мультимодальная Qwen 2.5-VL: точный анализ фотографий, конспектов и связный диалог",
                  "download_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
                  "mmproj_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"
                },
                {
                  "id": "volt-neutron-3.0",
                  "family": "Volt Neutron",
                  "version": "v3.0 (Qwen 3 • 4B)",
                  "family_desc": "Универсальный баланс скорости и интеллекта: фото, текст, учёба и спецверсия без цензуры",
                  "name": "Volt Neutron v3.0",
                  "base_model": "Qwen3-4B (Q4_K_M)",
                  "params": "4B (Qwen 3)",
                  "size_mb": 2500,
                  "min_free_ram_mb": 3000,
                  "vision": false,
                  "thinking": true,
                  "description": "Новое поколение 4B: ощутимо умнее 3B в коде, математике и агенте, работает быстро на смартфоне",
                  "download_url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-neutron-uncensored",
                  "family": "Volt Neutron",
                  "version": "Uncensored (Без цензуры • 4B)",
                  "family_desc": "Универсальный баланс скорости и интеллекта: фото, текст, учёба и спецверсия без цензуры",
                  "name": "Volt Neutron Uncensored",
                  "base_model": "Qwen3-4B-abliterated (Q4_K_M)",
                  "params": "4B • Uncensored",
                  "size_mb": 2500,
                  "min_free_ram_mb": 3000,
                  "vision": false,
                  "uncensored": true,
                  "thinking": true,
                  "description": "Специальная версия Neutron без цензуры и отказов (abliterated): свободные ответы на любые темы",
                  "download_url": "https://huggingface.co/bartowski/mlabonne_Qwen3-4B-abliterated-GGUF/resolve/main/mlabonne_Qwen3-4B-abliterated-Q4_K_M.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-plasma-2.5",
                  "family": "Volt Plasma",
                  "version": "v2.5 (Vision • 7B)",
                  "family_desc": "Тяжёлый класс 7B–8B: глубокий анализ, программирование, агентный режим и Vision",
                  "name": "Volt Plasma v2.5",
                  "base_model": "Qwen2.5-VL-7B-Instruct (Q4_K_M)",
                  "params": "7B + Vision",
                  "size_mb": 5450,
                  "min_free_ram_mb": 4600,
                  "vision": true,
                  "description": "Мультимодальный флагман 7B для сложного разбора фотографий и документов",
                  "download_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                  "mmproj_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
                },
                {
                  "id": "volt-plasma-coder",
                  "family": "Volt Plasma",
                  "version": "Coder (7B • Агент и код)",
                  "family_desc": "Тяжёлый класс 7B–8B: глубокий анализ, программирование, агентный режим и Vision",
                  "name": "Volt Plasma Coder",
                  "base_model": "Qwen2.5-Coder-7B-Instruct (Q4_K_M)",
                  "params": "7B • Code/Agent",
                  "size_mb": 4680,
                  "min_free_ram_mb": 4500,
                  "vision": false,
                  "coder": true,
                  "description": "Лучший выбор для ⚡ Volt Agent: чистый JSON без зацикливаний, точные патчи и код (Python/Kotlin/C++/JS)",
                  "download_url": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-plasma-3.0",
                  "family": "Volt Plasma",
                  "version": "v3.0 (Qwen 3 • 8B Q4)",
                  "family_desc": "Тяжёлый класс 7B–8B: глубокий анализ, программирование, агентный режим и Vision",
                  "name": "Volt Plasma v3.0",
                  "base_model": "Qwen3-8B (Q4_K_M)",
                  "params": "8B (Qwen 3)",
                  "size_mb": 5030,
                  "min_free_ram_mb": 4800,
                  "vision": false,
                  "thinking": true,
                  "description": "Старший универсал поколения Qwen 3 (8B): логика, математика, код и связные ответы",
                  "download_url": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
                  "mmproj_url": ""
                },
                {
                  "id": "volt-plasma-3.1-pro",
                  "family": "Volt Plasma",
                  "version": "v3.1 Pro (Qwen 3 • 8B Q5)",
                  "family_desc": "Тяжёлый класс 7B–8B: глубокий анализ, программирование, агентный режим и Vision",
                  "name": "Volt Plasma v3.1 Pro",
                  "base_model": "Qwen3-8B (Q5_K_M)",
                  "params": "8B Q5_K_M",
                  "size_mb": 5850,
                  "min_free_ram_mb": 5400,
                  "vision": false,
                  "thinking": true,
                  "description": "Повышенная точность Q5_K_M (5.85 ГБ): меньше галлюцинаций, стабильнее сложная логика и код",
                  "download_url": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q5_K_M.gguf",
                  "mmproj_url": ""
                }
              ]
            }"""
        }

        private fun isHiddenCatalogModel(m: JSONObject): Boolean {
            val id = m.optString("id", "").lowercase()
            if (id.startsWith("custom-")) return false
            val fam = m.optString("family", "").lowercase()
            val name = m.optString("name", "").lowercase()
            val key = "$id $fam $name"
            return id.contains("olmoe") || id.contains("volt-nova") || id.contains("volt-ion") ||
                fam.contains("olmoe") || fam.contains("volt nova") || fam.contains("volt ion") ||
                key.contains("ollama")
        }

        private fun mergeWithFallbackCatalog(rawStr: String): String {
            return try {
                val baseObj = JSONObject(rawStr)
                val arr = baseObj.getJSONArray("models")
                val fbArr = JSONObject(getFallbackCatalogJson()).getJSONArray("models")
                val existingIds = HashSet<String>()
                val filteredArr = org.json.JSONArray()
                for (i in 0 until arr.length()) {
                    val item = arr.getJSONObject(i)
                    if (isHiddenCatalogModel(item)) continue
                    existingIds.add(item.getString("id"))
                    filteredArr.put(item)
                }
                val mergedArr = org.json.JSONArray()
                for (i in 0 until fbArr.length()) {
                    val fbItem = fbArr.getJSONObject(i)
                    if (!existingIds.contains(fbItem.getString("id"))) mergedArr.put(fbItem)
                }
                for (i in 0 until filteredArr.length()) mergedArr.put(filteredArr.getJSONObject(i))
                baseObj.put("models", mergedArr)
                baseObj.toString()
            } catch (_: Exception) {
                getFallbackCatalogJson()
            }
        }

        private fun canonicalDraftFileName(id: String): String? = when (id) {
            "qwen35-0.8b-draft", "qwen35-0.8b" -> "Qwen3.5-0.8B-Q4_0.gguf"
            "qwen3-0.6b-draft", "qwen3-0.6b" -> "Qwen3-0.6B-Q4_0.gguf"
            else -> null
        }

        private fun collectModelFileNames(m: JSONObject): List<String> {
            val names = LinkedHashSet<String>()
            val dlUrl = m.optString("download_url", "")
            val origFileName = dlUrl.substringAfterLast("/").substringBefore("?")
            if (origFileName.endsWith(".gguf")) names.add(origFileName)
            canonicalDraftFileName(m.optString("id", ""))?.let { names.add(it) }
            val quants = m.optJSONArray("quants")
            if (quants != null) {
                for (qIdx in 0 until quants.length()) {
                    val qo = quants.optJSONObject(qIdx) ?: continue
                    val qfn = qo.optString("filename", "")
                    if (qfn.endsWith(".gguf")) names.add(qfn)
                    listOf("download_url", "url").forEach { key ->
                        val qu = qo.optString(key, "").substringAfterLast("/").substringBefore("?")
                        if (qu.endsWith(".gguf")) names.add(qu)
                    }
                }
            }
            return names.toList()
        }

        private fun findCatalogModelFile(m: JSONObject, scanDirs: List<File>): File {
            val id = m.optString("id", "")
            var file = resolveModelFile("$id.gguf")
            if (file.exists() && file.length() > 50_000_000L) return file
            for (name in collectModelFileNames(m)) {
                for (d in scanDirs) {
                    val cand = File(d, name)
                    if (cand.exists() && cand.length() > 50_000_000L) {
                        return cand
                    }
                }
            }
            return file
        }

        private fun buildCatalogPayload(rawJsonStr: String, isOnline: Boolean): String {
            val json = JSONObject(rawJsonStr)
            json.put("online", isOnline)
            val models = json.getJSONArray("models")
            val dlRoot = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val scanDirs = listOfNotNull(modelsDir(), File(dlRoot, "VoltModels"), dlRoot)

            for (i in 0 until models.length()) {
                val m = models.getJSONObject(i)
                val id = m.getString("id")
                val file = findCatalogModelFile(m, scanDirs)
                val hasMmproj = m.optString("mmproj_url", "").isNotEmpty()
                val origMmName = m.optString("mmproj_url", "").substringAfterLast("/").substringBefore("?")
                var mmFile = resolveModelFile("$id-mmproj.gguf")
                if (hasMmproj && !mmFile.exists() && origMmName.endsWith(".gguf")) {
                    for (d in scanDirs) {
                        val cand = File(d, origMmName)
                        if (cand.exists() && cand.length() > 10_000_000L) {
                            mmFile = cand
                            break
                        }
                    }
                }
                val ok = file.exists() && file.length() > 50_000_000L &&
                        (!hasMmproj || (mmFile.exists() && mmFile.length() > 10_000_000L))
                m.put("downloaded", ok)
                if (file.exists()) m.put("resolved_path", file.absolutePath)
                if (mmFile.exists()) m.put("resolved_mmproj_path", mmFile.absolutePath)
            }
            val dir = modelsDir()
            dir.listFiles()?.filter { it.name.startsWith("custom-") && it.name.endsWith(".gguf") }?.forEach { f ->
                val cid = f.nameWithoutExtension
                models.put(JSONObject()
                    .put("id", cid)
                    .put("family", f.nameWithoutExtension.removePrefix("custom-"))
                    .put("version", "Локальный GGUF")
                    .put("family_desc", "Импортированная пользователем модель")
                    .put("name", f.nameWithoutExtension.removePrefix("custom-"))
                    .put("base_model", "Custom GGUF")
                    .put("params", "${f.length() / (1024 * 1024)} МБ")
                    .put("size_mb", f.length() / (1024 * 1024))
                    .put("min_free_ram_mb", 1500)
                    .put("vision", false)
                    .put("description", "Локальный файл из памяти устройства")
                    .put("downloaded", true))
            }
            return json.toString()
        }

        @JavascriptInterface
        fun fetchCatalog() {
            thread {
                val cacheFile = File(filesDir, "models_cache.json")
                try {
                    val localRaw = if (cacheFile.exists()) mergeWithFallbackCatalog(cacheFile.readText()) else getFallbackCatalogJson()
                    val instantPayload = buildCatalogPayload(localRaw, false)
                    val qInstant = JSONObject.quote(instantPayload)
                    runOnUiThread { webView.evaluateJavascript("window.onCatalogLoaded($qInstant)", null) }
                } catch (_: Exception) {}

                try {
                    val fastClient = client.newBuilder()
                        .connectTimeout(4, TimeUnit.SECONDS)
                        .readTimeout(4, TimeUnit.SECONDS)
                        .callTimeout(5, TimeUnit.SECONDS)
                        .build()
                    val req = Request.Builder().url(CATALOG_URL).build()
                    val netRaw = fastClient.newCall(req).execute().use { resp ->
                        if (!resp.isSuccessful) throw Exception("HTTP ${resp.code}")
                        resp.body?.string() ?: throw Exception("Empty")
                    }
                    val mergedStr = mergeWithFallbackCatalog(netRaw)
                    cacheFile.writeText(mergedStr)
                    val onlinePayload = buildCatalogPayload(mergedStr, true)
                    val qOnline = JSONObject.quote(onlinePayload)
                    runOnUiThread { webView.evaluateJavascript("window.onCatalogLoaded($qOnline)", null) }
                } catch (_: Exception) {}
            }
        }

        @JavascriptInterface
        fun deleteModel(id: String): Boolean {
            return try {
                val f1 = resolveModelFile("$id.gguf")
                val f2 = resolveModelFile("$id-mmproj.gguf")
                val d1 = File(modelsDir(), "$id.gguf")
                val d2 = File(modelsDir(), "$id-mmproj.gguf")
                if (f1.exists()) f1.delete()
                if (f2.exists()) f2.delete()
                if (d1.exists()) d1.delete()
                if (d2.exists()) d2.delete()
                val p1 = File(modelsDir(), "$id.gguf.part")
                if (p1.exists()) p1.delete()
                canonicalDraftFileName(id)?.let { dfName ->
                    val df = File(modelsDir(), dfName)
                    val dp = File(modelsDir(), "$dfName.part")
                    if (df.exists()) df.delete()
                    if (dp.exists()) dp.delete()
                }
                try {
                    val fbArr = JSONObject(getFallbackCatalogJson()).getJSONArray("models")
                    for (i in 0 until fbArr.length()) {
                        val item = fbArr.getJSONObject(i)
                        if (item.getString("id") == id) {
                            collectModelFileNames(item).forEach { nm ->
                                val cf = File(modelsDir(), nm)
                                val cp = File(modelsDir(), "$nm.part")
                                if (cf.exists()) cf.delete()
                                if (cp.exists()) cp.delete()
                            }
                        }
                    }
                } catch (_: Exception) {}
                true
            } catch (_: Exception) {
                false
            }
        }

        @JavascriptInterface
        fun downloadModel(id: String, urlStr: String, mmprojUrl: String) {
            thread {
                try {
                    val dir = modelsDir()
                    val targetName = canonicalDraftFileName(id) ?: "$id.gguf"
                    val target = File(dir, targetName)
                    if (mmprojUrl.isNotEmpty()) {
                        downloadSingleFile(urlStr, target, 0, 65, id)
                        val mmTarget = File(dir, "$id-mmproj.gguf")
                        downloadSingleFile(mmprojUrl, mmTarget, 65, 35, id)
                    } else {
                        downloadSingleFile(urlStr, target, 0, 100, id)
                    }
                    val qId = JSONObject.quote(id)
                    runOnUiThread { webView.evaluateJavascript("window.onDownloadDone($qId)", null) }
                } catch (e: Exception) {
                    val qId = JSONObject.quote(id)
                    val err = JSONObject.quote(e.message ?: "Ошибка загрузки")
                    runOnUiThread { webView.evaluateJavascript("window.onDownloadError($qId, $err)", null) }
                }
            }
        }

        @JavascriptInterface
        fun setGpuOffload(enabled: Boolean) {
            useVulkanGpu = enabled
            computeBackendMode = if (enabled) "gpu" else "cpu"
        }

        @JavascriptInterface
        fun consumeGpuCrashRecovered(): Boolean {
            val v = gpuCrashRecovered
            gpuCrashRecovered = false
            return v
        }

        @JavascriptInterface
        fun setComputeBackend(mode: String) {
            val raw = mode.lowercase().trim()
            val normalized = when (raw) {
                "vulkan", "gpu" -> "vulkan"
                "opencl" -> "opencl"
                "auto" -> "auto"
                "cpu" -> "cpu"
                else -> "cpu"
            }
            computeBackendMode = normalized
            useVulkanGpu = (normalized == "vulkan" || normalized == "opencl" || normalized == "auto")
        }

        @JavascriptInterface
        fun getBackendInfo(): String {
            return try { nativeGetBackendInfo() } catch (_: Throwable) { "CPU" }
        }

        @JavascriptInterface
        fun setNgramEnabled(enabled: Boolean) {
            ngramEnabled = enabled
            try { nativeSetNgramEnabled(enabled) } catch (_: Throwable) {}
        }

        @JavascriptInterface
        fun isNgramEnabled(): Boolean = ngramEnabled

        @JavascriptInterface
        fun setKvCacheMode(mode: String) {
            val normalized = when (mode.lowercase()) {
                "f16" -> "f16"
                "q8_0", "q8" -> "q8_0"
                else -> "auto"
            }
            kvCacheMode = normalized
            val code = when (normalized) {
                "f16" -> 1
                "q8_0" -> 2
                else -> 0
            }
            try { nativeSetKvCacheMode(code) } catch (_: Throwable) {}
        }

        private fun draftSpec(draftId: String): Pair<String, String>? = when (draftId) {
            "qwen35-0.8b" -> "Qwen3.5-0.8B-Q4_0.gguf" to "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf"
            "qwen3-0.6b" -> "Qwen3-0.6B-Q4_0.gguf" to "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf"
            else -> null
        }

        private fun findDraftFile(fileName: String): File {
            val dlRoot = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val altNames = listOfNotNull(
                fileName,
                when (fileName) {
                    "Qwen3.5-0.8B-Q4_0.gguf" -> "qwen35-0.8b-draft.gguf"
                    "Qwen3-0.6B-Q4_0.gguf" -> "qwen3-0.6b-draft.gguf"
                    else -> null
                }
            )
            val dirs = listOfNotNull(modelsDir(), File(dlRoot, "VoltModels"), dlRoot)
            for (nm in altNames) {
                for (d in dirs) {
                    val f = File(d, nm)
                    if (f.exists() && f.length() > 50_000_000L) return f
                }
            }
            return File(modelsDir(), fileName)
        }

        @JavascriptInterface
        fun setDraftModelMode(mode: String) {
            val raw = mode.trim()
            val clean = raw.lowercase()
            draftModelMode = when {
                clean == "auto" || clean == "qwen35-0.8b" || clean == "qwen3-0.6b" || clean == "off" -> clean
                raw.startsWith("id:") && raw.length > 3 -> raw
                else -> "off"
            }
        }

        @JavascriptInterface
        fun getDraftModelsStatusJson(): String {
            return try {
                val am = getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager
                val mi = android.app.ActivityManager.MemoryInfo()
                am.getMemoryInfo(mi)
                val q35 = findDraftFile("Qwen3.5-0.8B-Q4_0.gguf")
                val q3 = findDraftFile("Qwen3-0.6B-Q4_0.gguf")
                JSONObject()
                    .put("mode", draftModelMode)
                    .put("totalRamMb", mi.totalMem / (1024L * 1024L))
                    .put("availRamMb", mi.availMem / (1024L * 1024L))
                    .put("qwen35", JSONObject()
                        .put("exists", q35.exists() && q35.length() > 50_000_000L)
                        .put("sizeMb", if (q35.exists()) q35.length() / (1024L * 1024L) else 0L))
                    .put("qwen3", JSONObject()
                        .put("exists", q3.exists() && q3.length() > 50_000_000L)
                        .put("sizeMb", if (q3.exists()) q3.length() / (1024L * 1024L) else 0L))
                    .toString()
            } catch (_: Throwable) {
                "{\"mode\":\"off\",\"totalRamMb\":0,\"availRamMb\":0,\"qwen35\":{\"exists\":false,\"sizeMb\":0},\"qwen3\":{\"exists\":false,\"sizeMb\":0}}"
            }
        }

        @JavascriptInterface
        fun downloadDraftModel(draftId: String) {
            val spec = draftSpec(draftId) ?: return
            thread(name = "VoltDraftDl") {
                val qId = JSONObject.quote(draftId)
                try {
                    val target = File(modelsDir(), spec.first)
                    downloadSingleFile(spec.second, target, 0, 100, draftId, "window.onDraftDownloadProgress")
                    runOnUiThread { webView.evaluateJavascript("window.onDraftDownloadDone && window.onDraftDownloadDone($qId)", null) }
                } catch (e: Exception) {
                    val err = JSONObject.quote(e.message ?: "Ошибка загрузки draft-модели")
                    runOnUiThread { webView.evaluateJavascript("window.onDraftDownloadError && window.onDraftDownloadError($qId, $err)", null) }
                }
            }
        }

        @JavascriptInterface
        fun deleteDraftModel(draftId: String): Boolean {
            val spec = draftSpec(draftId) ?: return false
            return try {
                val f = File(modelsDir(), spec.first)
                val p = File(modelsDir(), spec.first + ".part")
                if (p.exists()) p.delete()
                if (f.exists()) f.delete() else true
            } catch (_: Throwable) {
                false
            }
        }

        @JavascriptInterface
        fun getLastNgramStatsJson(): String {
            return try { nativeGetLastNgramStats() } catch (_: Throwable) { "{\"enabled\":false,\"state\":0,\"drafted\":0,\"accepted\":0,\"reason\":\"err\"}" }
        }

        @JavascriptInterface
        fun getLastGpuCrashLog(): String {
            return try {
                val f = java.io.File(filesDir, "gpu_last.log")
                if (!f.exists()) "Лог GPU пуст — выбери GPU и загрузи модель."
                else {
                    val all = f.readLines()
                    val head = all.filter { it.contains("[VOLT]") || it.contains("ggml_vulkan") || it.contains("ggml_opencl") || it.contains("Adreno") }.take(15)
                    val tail = all.takeLast(35)
                    (head + listOf("--- TAIL ---") + tail).joinToString("\n").ifBlank { "Лог GPU пуст." }
                }
            } catch (e: Exception) {
                "Ошибка чтения лога: ${e.message}"
            }
        }

        @JavascriptInterface
        fun getLiveTelemetryJson(): String {
            val backend = try { nativeGetBackendInfo() } catch (_: Throwable) { "CPU" }
            val bLow = backend.lowercase()
            val moduleLabel = when {
                                bLow.contains("opencl") -> "GPU OCL"
                bLow.contains("gpu") || bLow.contains("vulkan") -> "GPU VK"
                else -> "CPU"
            }

            // Температура именно активного вычислительного модуля (CPU / GPU / NPU), без батареи
            var tempC = -1.0
            try {
                val keys = when {
                    moduleLabel == "NPU" -> listOf("nsp", "cdsp", "npu", "dsp")
                    moduleLabel.startsWith("GPU") -> listOf("gpuss", "gpu", "adreno")
                    else -> listOf("cpu", "cpuss", "gold", "prime", "silver", "soc")
                }
                val zones = java.io.File("/sys/class/thermal").listFiles { f -> f.name.startsWith("thermal_zone") }
                if (zones != null) {
                    for (z in zones) {
                        val tName = try { java.io.File(z, "type").readText().trim().lowercase() } catch (_: Throwable) { "" }
                        if (tName.isEmpty() || tName.contains("batt") || tName.contains("bms") || tName.contains("chg")) continue
                        if (keys.any { tName.contains(it) }) {
                            val raw = try { java.io.File(z, "temp").readText().trim().toDoubleOrNull() } catch (_: Throwable) { null }
                            if (raw != null) {
                                val c = if (raw > 200.0) raw / 1000.0 else raw
                                if (c in 15.0..115.0 && c > tempC) tempC = c
                            }
                        }
                    }
                }
            } catch (_: Throwable) {}

            var thermalStatus = ""
            try {
                if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.Q) {
                    val pm = getSystemService(android.content.Context.POWER_SERVICE) as? android.os.PowerManager
                    thermalStatus = when (pm?.currentThermalStatus) {
                        android.os.PowerManager.THERMAL_STATUS_NONE -> "Норма"
                        android.os.PowerManager.THERMAL_STATUS_LIGHT -> "Тёплый"
                        android.os.PowerManager.THERMAL_STATUS_MODERATE -> "Нагрев"
                        android.os.PowerManager.THERMAL_STATUS_SEVERE -> "Троттлинг"
                        android.os.PowerManager.THERMAL_STATUS_CRITICAL,
                        android.os.PowerManager.THERMAL_STATUS_EMERGENCY,
                        android.os.PowerManager.THERMAL_STATUS_SHUTDOWN -> "Критично"
                        else -> ""
                    }
                }
            } catch (_: Throwable) {}

            // RAM процесса (VmRSS) и системы
            var appRamMb = 0
            try {
                val statusLines = java.io.File("/proc/self/status").readLines()
                val rssLine = statusLines.firstOrNull { it.startsWith("VmRSS:") }
                if (rssLine != null) {
                    val kb = rssLine.replace(Regex("[^0-9]"), "").toLongOrNull() ?: 0L
                    appRamMb = (kb / 1024L).toInt()
                }
            } catch (_: Throwable) {}

            var freeRamMb = 0
            var totalRamMb = 0
            try {
                val am = getSystemService(android.content.Context.ACTIVITY_SERVICE) as? android.app.ActivityManager
                val mi = android.app.ActivityManager.MemoryInfo()
                if (am != null) {
                    am.getMemoryInfo(mi)
                    freeRamMb = (mi.availMem / (1024L * 1024L)).toInt()
                    totalRamMb = (mi.totalMem / (1024L * 1024L)).toInt()
                }
            } catch (_: Throwable) {}

            val obj = JSONObject()
            obj.put("backend", backend)
            obj.put("module", moduleLabel)
            obj.put("tempC", if (tempC > 0) Math.round(tempC * 10.0) / 10.0 else -1.0)
            obj.put("thermalStatus", thermalStatus)
            obj.put("appRamMb", appRamMb)
            obj.put("freeRamMb", freeRamMb)
            obj.put("totalRamMb", totalRamMb)
            return obj.toString()
        }

        private fun emitMcpCallback(reqId: String, payloadJson: String) {
            val qId = JSONObject.quote(reqId)
            val qPay = JSONObject.quote(payloadJson)
            runOnUiThread {
                webView.evaluateJavascript("window.onVoltMcpCallback && window.onVoltMcpCallback($qId, $qPay)", null)
            }
        }

        private fun parseJsonOrSse(raw: String): JSONObject {
            val t = raw.trim()
            if (t.startsWith("{")) return JSONObject(t)
            for (line in t.lines()) {
                val l = line.trim()
                if (l.startsWith("data:")) {
                    val sub = l.removePrefix("data:").trim()
                    if (sub.startsWith("{")) return JSONObject(sub)
                }
            }
            return JSONObject().put("raw", t.take(2000))
        }

        @JavascriptInterface
        fun webSearchUncensored(reqId: String, engine: String, query: String, customUrl: String, apiKey: String) {
            thread(name = "VoltWebSearch") {
                try {
                    val enc = java.net.URLEncoder.encode(query, "UTF-8")
                    val results = JSONArray()
                    val http = client.newBuilder()
                        .connectTimeout(12, TimeUnit.SECONDS)
                        .readTimeout(15, TimeUnit.SECONDS)
                        .build()

                    when (engine.lowercase()) {
                        "searxng" -> {
                            val base = customUrl.trim().trimEnd('/')
                            if (base.isEmpty()) throw Exception("Укажи URL сервера SearXNG")
                            val req = Request.Builder()
                                .url("$base/search?q=$enc&format=json&safesearch=0")
                                .header("User-Agent", "Mozilla/5.0 (Android 15; Mobile) VoltAI/1.0")
                                .build()
                            val body = http.newCall(req).execute().use { r ->
                                if (!r.isSuccessful) throw Exception("SearXNG HTTP ${r.code}")
                                r.body?.string() ?: "{}"
                            }
                            val arr = JSONObject(body).optJSONArray("results") ?: JSONArray()
                            for (i in 0 until minOf(arr.length(), 6)) {
                                val it = arr.getJSONObject(i)
                                results.put(JSONObject()
                                    .put("title", it.optString("title"))
                                    .put("url", it.optString("url"))
                                    .put("snippet", it.optString("content").take(300)))
                            }
                        }
                        "brave" -> {
                            if (apiKey.trim().isEmpty()) throw Exception("Укажи API-ключ Brave Search")
                            val req = Request.Builder()
                                .url("https://api.search.brave.com/res/v1/web/search?q=$enc&safesearch=off&count=6")
                                .header("Accept", "application/json")
                                .header("X-Subscription-Token", apiKey.trim())
                                .build()
                            val body = http.newCall(req).execute().use { r ->
                                if (!r.isSuccessful) throw Exception("Brave HTTP ${r.code}")
                                r.body?.string() ?: "{}"
                            }
                            val arr = JSONObject(body).optJSONObject("web")?.optJSONArray("results") ?: JSONArray()
                            for (i in 0 until minOf(arr.length(), 6)) {
                                val it = arr.getJSONObject(i)
                                results.put(JSONObject()
                                    .put("title", it.optString("title"))
                                    .put("url", it.optString("url"))
                                    .put("snippet", it.optString("description").take(300)))
                            }
                        }
                        else -> {
                            // DuckDuckGo HTML с kp=-2 (SafeSearch полностью выключен)
                            val req = Request.Builder()
                                .url("https://html.duckduckgo.com/html/?q=$enc&kp=-2")
                                .header("User-Agent", "Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 Chrome/130.0 Mobile Safari/537.36")
                                .build()
                            val html = http.newCall(req).execute().use { r ->
                                if (!r.isSuccessful) throw Exception("DDG HTTP ${r.code}")
                                r.body?.string() ?: ""
                            }
                            val linkRx = Regex("""class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
                            val snipRx = Regex("""class="result__snippet"[^>]*>(.*?)</(?:a|div)>""", RegexOption.DOT_MATCHES_ALL)
                            val links = linkRx.findAll(html).toList()
                            val snips = snipRx.findAll(html).toList()
                            for (i in 0 until minOf(links.size, 6)) {
                                var href = links[i].groupValues[1]
                                val uddg = Regex("""uddg=([^&]+)""").find(href)
                                if (uddg != null) href = java.net.URLDecoder.decode(uddg.groupValues[1], "UTF-8")
                                val title = links[i].groupValues[2].replace(Regex("<[^>]+>"), "").trim()
                                val snip = if (i < snips.size) snips[i].groupValues[1].replace(Regex("<[^>]+>"), "").trim() else ""
                                results.put(JSONObject().put("title", title).put("url", href).put("snippet", snip.take(300)))
                            }
                        }
                    }
                    emitMcpCallback(reqId, JSONObject().put("ok", true).put("results", results).toString())
                } catch (e: Exception) {
                    emitMcpCallback(reqId, JSONObject().put("ok", false).put("error", e.message ?: "Search error").toString())
                }
            }
        }

        @JavascriptInterface
        fun webFetchPage(reqId: String, urlStr: String) {
            thread(name = "VoltWebFetch") {
                try {
                    val http = client.newBuilder()
                        .connectTimeout(12, TimeUnit.SECONDS)
                        .readTimeout(15, TimeUnit.SECONDS)
                        .build()
                    val req = Request.Builder()
                        .url(urlStr.trim())
                        .header("User-Agent", "Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 Chrome/130.0 Mobile Safari/537.36")
                        .build()
                    val raw = http.newCall(req).execute().use { r ->
                        if (!r.isSuccessful) throw Exception("HTTP ${r.code}")
                        r.body?.string() ?: ""
                    }
                    val clean = raw
                        .replace(Regex("(?is)<(script|style|noscript|svg)[^>]*>.*?</\\1>"), " ")
                        .replace(Regex("<[^>]+>"), " ")
                        .replace(Regex("\\s+"), " ")
                        .trim()
                        .take(3500)
                    emitMcpCallback(reqId, JSONObject().put("ok", true).put("text", clean).toString())
                } catch (e: Exception) {
                    emitMcpCallback(reqId, JSONObject().put("ok", false).put("error", e.message ?: "Fetch error").toString())
                }
            }
        }

        @JavascriptInterface
        fun mcpListTools(reqId: String, serverUrl: String, authToken: String) {
            thread(name = "VoltMcpList") {
                try {
                    val rpc = JSONObject()
                        .put("jsonrpc", "2.0")
                        .put("id", 1)
                        .put("method", "tools/list")
                        .put("params", JSONObject())
                    val rb = rpc.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
                    val b = Request.Builder()
                        .url(serverUrl.trim())
                        .post(rb)
                        .header("Accept", "application/json, text/event-stream")
                    if (authToken.trim().isNotEmpty()) b.header("Authorization", "Bearer ${authToken.trim()}")
                    val raw = client.newCall(b.build()).execute().use { r ->
                        if (!r.isSuccessful) throw Exception("MCP HTTP ${r.code}")
                        r.body?.string() ?: "{}"
                    }
                    val parsed = parseJsonOrSse(raw)
                    val tools = parsed.optJSONObject("result")?.optJSONArray("tools") ?: JSONArray()
                    emitMcpCallback(reqId, JSONObject().put("ok", true).put("tools", tools).toString())
                } catch (e: Exception) {
                    emitMcpCallback(reqId, JSONObject().put("ok", false).put("error", e.message ?: "MCP list error").toString())
                }
            }
        }

        @JavascriptInterface
        fun mcpCallTool(reqId: String, serverUrl: String, authToken: String, toolName: String, argsJson: String) {
            thread(name = "VoltMcpCall") {
                try {
                    val argsObj = try { JSONObject(argsJson) } catch (_: Exception) { JSONObject() }
                    val rpc = JSONObject()
                        .put("jsonrpc", "2.0")
                        .put("id", 2)
                        .put("method", "tools/call")
                        .put("params", JSONObject().put("name", toolName).put("arguments", argsObj))
                    val rb = rpc.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
                    val b = Request.Builder()
                        .url(serverUrl.trim())
                        .post(rb)
                        .header("Accept", "application/json, text/event-stream")
                    if (authToken.trim().isNotEmpty()) b.header("Authorization", "Bearer ${authToken.trim()}")
                    val raw = client.newCall(b.build()).execute().use { r ->
                        if (!r.isSuccessful) throw Exception("MCP HTTP ${r.code}")
                        r.body?.string() ?: "{}"
                    }
                    val parsed = parseJsonOrSse(raw)
                    val res = parsed.optJSONObject("result") ?: parsed
                    emitMcpCallback(reqId, JSONObject().put("ok", true).put("result", res).toString())
                } catch (e: Exception) {
                    emitMcpCallback(reqId, JSONObject().put("ok", false).put("error", e.message ?: "MCP call error").toString())
                }
            }
        }


        @JavascriptInterface
        fun loadModel(id: String, threads: Int, nCtx: Int) {
            thread {
                val dlRoot = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                val scanDirs = listOfNotNull(modelsDir(), File(dlRoot, "VoltModels"), dlRoot)
                var file = resolveModelFile("$id.gguf")
                var mmFile = resolveModelFile("$id-mmproj.gguf")

                try {
                    val fbArr = JSONObject(getFallbackCatalogJson()).getJSONArray("models")
                    for (i in 0 until fbArr.length()) {
                        val item = fbArr.getJSONObject(i)
                        if (item.getString("id") == id) {
                            if (!file.exists() || file.length() <= 50_000_000L) {
                                file = findCatalogModelFile(item, scanDirs)
                            }
                            val origMm = item.optString("mmproj_url", "").substringAfterLast("/").substringBefore("?")
                            if (!mmFile.exists() && origMm.endsWith(".gguf")) {
                                scanDirs.firstOrNull { File(it, origMm).exists() }?.let { mmFile = File(it, origMm) }
                            }
                        }
                    }
                } catch (_: Exception) {}

                val mmPath = if (mmFile.exists() && mmFile.length() > 10_000_000) mmFile.absolutePath else ""
                val offloadCode = when (computeBackendMode) {
                    "npu" -> 200
                    "opencl" -> 100
                    "vulkan", "gpu" -> 99
                    "auto" -> -1
                    "cpu" -> 0
                    else -> if (useVulkanGpu) 99 else 0
                }
                val guardFile = java.io.File(filesDir, "gpu_crash_guard.flag")
                if (offloadCode != 0) {
                    try { guardFile.writeText(computeBackendMode) } catch (_: Throwable) {}
                }
                val rawDraftPath = when {
                    draftModelMode == "qwen35-0.8b" -> findDraftFile("Qwen3.5-0.8B-Q4_0.gguf").let { if (it.exists() && it.length() > 50_000_000L) it.absolutePath else "" }
                    draftModelMode == "qwen3-0.6b" -> findDraftFile("Qwen3-0.6B-Q4_0.gguf").let { if (it.exists() && it.length() > 50_000_000L) it.absolutePath else "" }
                    draftModelMode.startsWith("id:") -> {
                        val dId = draftModelMode.removePrefix("id:").trim()
                        val canon = canonicalDraftFileName(dId)
                        var dFile = if (canon != null) findDraftFile(canon) else resolveModelFile("$dId.gguf")
                        if (!dFile.exists() || dFile.length() <= 50_000_000L) {
                            try {
                                val fbArr = JSONObject(getFallbackCatalogJson()).getJSONArray("models")
                                for (i in 0 until fbArr.length()) {
                                    val item = fbArr.getJSONObject(i)
                                    if (item.getString("id") == dId) {
                                        dFile = findCatalogModelFile(item, scanDirs)
                                    }
                                }
                            } catch (_: Exception) {}
                        }
                        if (dFile.exists() && dFile.length() > 50_000_000L) dFile.absolutePath else ""
                    }
                    draftModelMode == "auto" -> {
                        val lowId = (id + " " + file.name).lowercase()
                        val isTinyTarget = lowId.contains("0.8b") || lowId.contains("0.6b") ||
                            lowId.contains("neo") || lowId.contains("draft") ||
                            (file.exists() && file.length() < 1_100_000_000L)
                        val cand = when {
                            isTinyTarget -> null
                            lowId.contains("3.5") || lowId.contains("3.6") || lowId.contains("qwen35") || lowId.contains("qwen3.5") || lowId.contains("qwen3.6") -> findDraftFile("Qwen3.5-0.8B-Q4_0.gguf")
                            lowId.contains("qwen3") || lowId.contains("qwen-3") || lowId.contains("quantum-3") -> findDraftFile("Qwen3-0.6B-Q4_0.gguf")
                            else -> null
                        }
                        if (cand != null && cand.exists() && cand.length() > 50_000_000L) cand.absolutePath else ""
                    }
                    else -> ""
                }
                val lowTarget = (id + " " + file.name).lowercase()
                val isSmallOrDraftTarget = id == "qwen35-0.8b-draft" || id == "qwen3-0.6b-draft" ||
                    lowTarget.contains("0.8b") || lowTarget.contains("0.6b") ||
                    lowTarget.contains("neo") || lowTarget.contains("-draft") ||
                    (file.exists() && file.length() < 1_100_000_000L)
                val isSelfDraft = isSmallOrDraftTarget ||
                    (rawDraftPath.isNotEmpty() && runCatching {
                        File(rawDraftPath).canonicalPath == file.canonicalPath
                    }.getOrDefault(rawDraftPath == file.absolutePath))
                val draftPath = if (isSelfDraft) "" else rawDraftPath
                nativeStop()
                val ok = synchronized(modelLifecycleLock) {
                    try {
                        nativeSetDraftModelPath(draftPath)
                    } catch (e: Throwable) {
                        voltLogW("Draft", "nativeSetDraftModelPath failed", e)
                    }
                    val loadedOk = if (!file.exists()) {
                        lastLoadErrorKt = "файл модели не найден (${file.name})"
                        false
                    } else if (file.length() < 50_000_000L) {
                        lastLoadErrorKt = "файл модели повреждён или недокачан (${file.name})"
                        false
                    } else {
                        lastLoadErrorKt = ""
                        val loaded = nativeLoadModel(file.absolutePath, mmPath, threads, nCtx, offloadCode)
                        if (!loaded) {
                            lastLoadErrorKt = try { nativeGetLastLoadError() } catch (e: Throwable) {
                                voltLogW("Load", "nativeGetLastLoadError failed", e)
                                ""
                            }.ifBlank { "не удалось загрузить модель в RAM" }
                            voltLogW("Load", "Failed to load $id (draft=${draftPath.isNotEmpty()}): $lastLoadErrorKt")
                        }
                        loaded
                    }
                    try { if (guardFile.exists()) guardFile.delete() } catch (e: Throwable) {
                        voltLogW("Load", "guardFile delete failed", e)
                    }
                    isModelLoaded = loadedOk
                    loadedOk
                }
                val qId = JSONObject.quote(id)
                evalJs("window.onModelLoaded($qId, $ok)")
            }
        }

        @JavascriptInterface
        fun getLastLoadError(): String {
            return lastLoadErrorKt.ifBlank {
                try { nativeGetLastLoadError() } catch (_: Throwable) { "" }
            }
        }

        @JavascriptInterface
        fun openExternalUrl(url: String) {
            runOnUiThread {
                try { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) } catch (_: Exception) {}
            }
        }

        @JavascriptInterface
        fun attachModelFile(targetId: String) {
            pendingAttachTargetId = targetId
            runOnUiThread {
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }
                attachTargetLauncher.launch(intent)
            }
        }

        @JavascriptInterface
        fun sendPrompt(formattedHistory: String, sysPrompt: String, imgBase64: String, temp: Float, topP: Float, maxTokens: Int) {
            thread {
                var rgbBytes: ByteArray? = null
                var w = 0
                var h = 0
                if (imgBase64.isNotEmpty()) {
                    try {
                        val clean = imgBase64.substringAfter(",")
                        val bytes = Base64.decode(clean, Base64.DEFAULT)
                        val rawBmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                        if (rawBmp != null) {
                            val maxSide = 336
                            val scale = minOf(maxSide.toFloat() / rawBmp.width, maxSide.toFloat() / rawBmp.height, 1.0f)
                            val targetW = maxOf(28, (((rawBmp.width * scale).toInt() + 14) / 28) * 28)
                            val targetH = maxOf(28, (((rawBmp.height * scale).toInt() + 14) / 28) * 28)
                            val scaled = Bitmap.createScaledBitmap(rawBmp, targetW, targetH, true)
                            w = scaled.width
                            h = scaled.height
                            val pixels = IntArray(w * h)
                            scaled.getPixels(pixels, 0, w, 0, 0, w, h)
                            val rgb = ByteArray(w * h * 3)
                            for (i in pixels.indices) {
                                val px = pixels[i]
                                rgb[i * 3] = ((px shr 16) and 0xFF).toByte()
                                rgb[i * 3 + 1] = ((px shr 8) and 0xFF).toByte()
                                rgb[i * 3 + 2] = (px and 0xFF).toByte()
                            }
                            rgbBytes = rgb
                            if (scaled !== rawBmp) scaled.recycle()
                            rawBmp.recycle()
                        }
                    } catch (_: Exception) {}
                }
                synchronized(nativeGenLock) {
                    activeGenMode = "ui"
                    promptStartTimeMs = System.currentTimeMillis()
                    firstTokenTimeMs = 0L
                    try {
                        nativeGenerate(formattedHistory, sysPrompt, rgbBytes, w, h, temp, topP, maxTokens)
                    } finally {
                        activeGenMode = "none"
                    }
                }
                uiHandler.removeCallbacks(uiFlushRunnable)
                flushUiTokens()
                evalJs("window.onVoltDone()")
            }
        }

        @JavascriptInterface
        fun fetchCloudModels(reqId: String, baseUrl: String, apiKey: String) {
            thread {
                val startMs = System.currentTimeMillis()
                try {
                    val cleanBase = baseUrl.trim().trimEnd('/')
                    val endpoint = if (cleanBase.endsWith("/models")) cleanBase else "$cleanBase/models"
                    val conn = (java.net.URL(endpoint).openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "GET"
                        connectTimeout = 10000
                        readTimeout = 12000
                        setRequestProperty("Accept", "application/json")
                        if (apiKey.trim().isNotEmpty()) {
                            setRequestProperty("Authorization", "Bearer ${apiKey.trim()}")
                        }
                    }
                    val code = conn.responseCode
                    val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                    val body = stream?.bufferedReader()?.use { it.readText() } ?: ""
                    val pingMs = (System.currentTimeMillis() - startMs).coerceAtLeast(1L)
                    if (code !in 200..299) {
                        val errMsg = "HTTP $code: " + body.take(180).replace("\n", " ")
                        val js = "window.onCloudModelsFetched && window.onCloudModelsFetched(${JSONObject.quote(reqId)}, false, $pingMs, ${JSONObject.quote(errMsg)})"
                        runOnUiThread { webView.evaluateJavascript(js, null) }
                        return@thread
                    }
                    val root = JSONObject(body)
                    val arr = root.optJSONArray("data") ?: root.optJSONArray("models") ?: org.json.JSONArray()
                    val ids = mutableListOf<String>()
                    for (i in 0 until arr.length()) {
                        val item = arr.optJSONObject(i)
                        val id = item?.optString("id")?.ifBlank { item.optString("name") } ?: arr.optString(i)
                        if (id.isNotBlank()) ids.add(id)
                    }
                    ids.sort()
                    val outArr = org.json.JSONArray()
                    ids.take(250).forEach { outArr.put(it) }
                    val js = "window.onCloudModelsFetched && window.onCloudModelsFetched(${JSONObject.quote(reqId)}, true, $pingMs, ${JSONObject.quote(outArr.toString())})"
                    runOnUiThread { webView.evaluateJavascript(js, null) }
                } catch (e: Exception) {
                    val pingMs = (System.currentTimeMillis() - startMs).coerceAtLeast(1L)
                    val errMsg = e.message ?: "Ошибка подключения"
                    val js = "window.onCloudModelsFetched && window.onCloudModelsFetched(${JSONObject.quote(reqId)}, false, $pingMs, ${JSONObject.quote(errMsg)})"
                    runOnUiThread { webView.evaluateJavascript(js, null) }
                }
            }
        }

        @JavascriptInterface
        fun pickCustomModelFile() {
            runOnUiThread { customModelPickerLauncher.launch(arrayOf("*/*")) }
        }

        @JavascriptInterface
        fun isAgentAccessibilityEnabled(): Boolean = VoltAgentService.isEnabled()

        @JavascriptInterface
        fun getScreenUiState(): String = VoltAgentService.dumpScreenTree()

        @JavascriptInterface
        fun captureScreenForAgent(): String = VoltAgentService.captureScreenDataUrl()

        @JavascriptInterface
        fun consumeLaunchMode(): String {
            val m = pendingLaunchMode
            pendingLaunchMode = ""
            return m
        }

        @JavascriptInterface
        fun getWorkspacePath(): String = workspaceDir().absolutePath

        @JavascriptInterface
        fun openAccessibilitySettings() {
            runOnUiThread {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                })
            }
        }

        @JavascriptInterface
        fun getWorkspaceFilesJson(subDir: String): String {
            return try {
                val dir = resolveWorkspaceFile(".", subDir)
                val arr = JSONArray()
                dir.listFiles()
                    ?.filter { !it.name.startsWith(".") }
                    ?.sortedWith(compareBy<File> { !it.isDirectory }.thenBy { it.name.lowercase() })
                    ?.take(80)
                    ?.forEach { f ->
                        arr.put(JSONObject()
                            .put("name", f.name)
                            .put("isDir", f.isDirectory)
                            .put("size", if (f.isDirectory) 0L else f.length()))
                    }
                JSONObject()
                    .put("cwd", subDir.ifBlank { "." })
                    .put("absPath", dir.absolutePath)
                    .put("files", arr)
                    .toString()
            } catch (e: Exception) {
                JSONObject().put("error", e.message ?: "Ошибка чтения папки").put("files", JSONArray()).toString()
            }
        }

        @JavascriptInterface
        fun readWorkspaceFilePreview(relPath: String, subDir: String): String {
            return try {
                val f = resolveWorkspaceFile(relPath, subDir)
                if (!f.exists() || !f.isFile) "Файл не найден"
                else {
                    val txt = f.readText()
                    if (txt.length > 12000) txt.take(12000) + "\n...[обрезано, всего ${txt.length} симв.]" else txt
                }
            } catch (e: Exception) {
                "Ошибка чтения: ${e.message}"
            }
        }

        @JavascriptInterface
        fun executeAgentAction(jsonAction: String): String {
            return try {
                val obj = JSONObject(jsonAction)
                val action = obj.optString("action", obj.optString("cmd", "")).lowercase().trim()
                val target = obj.optString("target", obj.optString("path", ""))
                val value = obj.optString("value", obj.optString("content", ""))
                val oldText = obj.optString("old", obj.optString("find", ""))
                val cwd = obj.optString("cwd", "")

                when (action) {
                    "read_screen" -> VoltAgentService.dumpScreenTree()
                    "list_apps" -> getInstalledAppsList()
                    "click_id" -> {
                        val idx = target.filter { it.isDigit() }.toIntOrNull() ?: -1
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности для Volt AI"
                        else if (VoltAgentService.clickById(idx)) "Нажат элемент [$idx]"
                        else "Элемент [$idx] не найден"
                    }
                    "tap_xy" -> {
                        val coords = target.split(",")
                        val x = coords.getOrNull(0)?.trim()?.toFloatOrNull() ?: 0f
                        val y = coords.getOrNull(1)?.trim()?.toFloatOrNull() ?: 0f
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности"
                        else if (VoltAgentService.tapAt(x, y)) "Тап по ($x, $y)"
                        else "Не удалось выполнить тап"
                    }
                    "click" -> {
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности для Volt AI"
                        else if (VoltAgentService.clickByText(target)) "Нажато: «$target»"
                        else "Элемент «$target» не найден на экране"
                    }
                    "input_text" -> {
                        val idx = value.filter { it.isDigit() }.toIntOrNull() ?: -1
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности для Volt AI"
                        else if (VoltAgentService.inputText(target, idx)) "Введён текст: «$target»"
                        else "Поле ввода не найдено"
                    }
                    "scroll" -> {
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности"
                        else if (VoltAgentService.scrollDown()) "Экран прокручен вниз"
                        else "Не удалось прокрутить экран"
                    }
                    "scroll_up" -> {
                        if (!VoltAgentService.isEnabled()) "Нужно включить спец. возможности"
                        else if (VoltAgentService.scrollUp()) "Экран прокручен вверх"
                        else "Не удалось прокрутить вверх"
                    }
                    "back" -> { VoltAgentService.goBack(); "Выполнено: Назад" }
                    "home" -> { VoltAgentService.goHome(); "Переход на главный экран" }
                    "open_app" -> {
                        val match = findBestMatchingApp(target)
                        if (match != null) {
                            val launch = packageManager.getLaunchIntentForPackage(match.second)
                            if (launch != null) {
                                launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                startActivity(launch)
                                "Открыто приложение: ${match.first}"
                            } else "Не удалось запустить: ${match.first}"
                        } else "Приложение «$target» не найдено среди установленных"
                    }
                    "set_alarm" -> {
                        val parts = target.split(":")
                        val hour = parts.getOrNull(0)?.trim()?.toIntOrNull() ?: 8
                        val min = parts.getOrNull(1)?.trim()?.toIntOrNull() ?: 0
                        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                            putExtra(AlarmClock.EXTRA_HOUR, hour)
                            putExtra(AlarmClock.EXTRA_MINUTES, min)
                            putExtra(AlarmClock.EXTRA_MESSAGE, value.ifEmpty { "Volt AI" })
                            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        }
                        startActivity(intent)
                        "Будильник установлен на %02d:%02d".format(hour, min)
                    }
                    "set_timer" -> {
                        val sec = target.filter { it.isDigit() }.toIntOrNull() ?: 60
                        val intent = Intent(AlarmClock.ACTION_SET_TIMER).apply {
                            putExtra(AlarmClock.EXTRA_LENGTH, sec)
                            putExtra(AlarmClock.EXTRA_MESSAGE, value.ifEmpty { "Volt AI Таймер" })
                            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        }
                        startActivity(intent)
                        "Таймер запущен на $sec сек."
                    }
                    "flashlight" -> {
                        val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
                        val camId = cm.cameraIdList.firstOrNull() ?: return "Вспышка не найдена"
                        val turnOn = target.equals("on", true) || target.equals("вкл", true) || target == "1"
                        cm.setTorchMode(camId, turnOn)
                        if (turnOn) "Фонарик включён" else "Фонарик выключен"
                    }
                    "search_web" -> {
                        val uri = Uri.parse("https://www.google.com/search?q=" + Uri.encode(target))
                        startActivity(Intent(Intent.ACTION_VIEW, uri).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) })
                        "Открыт поиск: $target"
                    }
                    "open_settings" -> {
                        val key = target.trim().lowercase()
                        val act = when {
                            key == "wifi" || key.contains("wi-fi") || key.contains("вайфай") -> Settings.ACTION_WIFI_SETTINGS
                            key == "bluetooth" || key.contains("блютуз") -> Settings.ACTION_BLUETOOTH_SETTINGS
                            key == "battery" || key.contains("батар") || key.contains("аккум") -> Settings.ACTION_BATTERY_SAVER_SETTINGS
                            key == "storage" || key == "memory" || key == "cache" || key.contains("памя") || key.contains("кэш") || key.contains("хран") -> Settings.ACTION_INTERNAL_STORAGE_SETTINGS
                            key == "apps" || key == "applications" || key.contains("прилож") -> Settings.ACTION_APPLICATION_SETTINGS
                            key == "display" || key == "screen" || key.contains("экран") -> Settings.ACTION_DISPLAY_SETTINGS
                            key == "sound" || key == "audio" || key.contains("звук") -> Settings.ACTION_SOUND_SETTINGS
                            key == "about" || key == "device" || key.contains("телефон") -> Settings.ACTION_DEVICE_INFO_SETTINGS
                            key == "accessibility" || key.contains("спец") -> Settings.ACTION_ACCESSIBILITY_SETTINGS
                            key == "location" || key == "gps" || key.contains("гео") -> Settings.ACTION_LOCATION_SOURCE_SETTINGS
                            key == "network" || key == "data" || key.contains("интернет") -> Settings.ACTION_WIRELESS_SETTINGS
                            else -> Settings.ACTION_SETTINGS
                        }
                        try {
                            startActivity(Intent(act).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) })
                        } catch (_: Exception) {
                            startActivity(Intent(Settings.ACTION_SETTINGS).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) })
                        }
                        "Открыты настройки ($target)"
                    }
                    "tree_files" -> {
                        val dir = resolveWorkspaceFile(target, cwd)
                        "Дерево ${dir.name}/:\n" + buildWorkspaceTree(dir, 80)
                    }
                    "list_files" -> {
                        val dir = resolveWorkspaceFile(target, cwd)
                        if (!dir.exists() || !dir.isDirectory) "Папка не найдена: ${dir.absolutePath}"
                        else {
                            val list = dir.listFiles()?.sortedBy { it.name }?.take(60)?.joinToString("\n") { f ->
                                if (f.isDirectory) "[DIR] ${f.name}/" else "${f.name} (${f.length()} B)"
                            }.orEmpty()
                            "Папка ${dir.absolutePath}:\n${list.ifEmpty { "(пусто)" }}"
                        }
                    }
                    "mkdir" -> {
                        val dir = resolveWorkspaceFile(target, cwd)
                        if (dir.exists() || dir.mkdirs()) "Папка готова: ${dir.absolutePath}"
                        else "Не удалось создать папку: ${dir.absolutePath}"
                    }
                    "read_file" -> {
                        val f = resolveWorkspaceFile(target, cwd)
                        if (!f.exists() || !f.isFile) "Файл не найден: ${f.absolutePath}"
                        else {
                            val lines = f.readLines()
                            val numbered = lines.take(250).mapIndexed { i, l -> "${i + 1}: $l" }.joinToString("\n")
                            if (lines.size > 250) "$numbered\n...[обрезано, всего ${lines.size} строк]"
                            else if (numbered.length > 6000) numbered.take(6000) + "\n...[обрезано]"
                            else numbered
                        }
                    }
                    "write_file" -> {
                        val f = resolveWorkspaceFile(target, cwd)
                        f.parentFile?.mkdirs()
                        f.writeText(value)
                        "Файл сохранён: ${f.name} (${value.lines().size} строк, ${value.length} симв.)"
                    }
                    "edit_file" -> {
                        val f = resolveWorkspaceFile(target, cwd)
                        if (!f.exists() || !f.isFile) "Файл не найден: ${f.absolutePath}"
                        else if (oldText.isEmpty()) "Ошибка edit_file: не указан параметр old (что заменить)."
                        else {
                            val content = f.readText()
                            if (!content.contains(oldText)) {
                                "Фрагмент old не найден в ${f.name}. Сначала вызови read_file и скопируй точный текст."
                            } else {
                                val updated = content.replaceFirst(oldText, value)
                                f.writeText(updated)
                                "Патч применён к ${f.name} (-${oldText.lines().size} / +${value.lines().size} строк)"
                            }
                        }
                    }
                    "search_files" -> {
                        val q = target.trim()
                        if (q.isEmpty()) "Укажи строку для поиска в target"
                        else {
                            val root = resolveWorkspaceFile(value.ifBlank { "." }, cwd)
                            val hits = mutableListOf<String>()
                            fun scan(dir: File, depth: Int) {
                                if (depth > 5 || hits.size >= 40) return
                                dir.listFiles()?.forEach { f ->
                                    if (hits.size >= 40) return
                                    if (f.name.startsWith(".") || f.name == "node_modules" || f.name == "build") return@forEach
                                    if (f.isDirectory) scan(f, depth + 1)
                                    else if (f.length() in 1..512_000) {
                                        try {
                                            val rel = f.relativeTo(root).path
                                            f.readLines().forEachIndexed { idx, line ->
                                                if (hits.size < 40 && line.contains(q, ignoreCase = true)) {
                                                    hits.add("$rel:${idx + 1}: ${line.trim().take(120)}")
                                                }
                                            }
                                        } catch (_: Exception) {}
                                    }
                                }
                            }
                            scan(root, 0)
                            if (hits.isEmpty()) "Совпадений для «$q» не найдено."
                            else "Найдено (${hits.size}):\n" + hits.joinToString("\n")
                        }
                    }
                    "append_file" -> {
                        val f = resolveWorkspaceFile(target, cwd)
                        f.parentFile?.mkdirs()
                        f.appendText(value)
                        "Добавлено в файл: ${f.name}"
                    }
                    "delete_file" -> {
                        val f = resolveWorkspaceFile(target, cwd)
                        if (f.exists() && f.delete()) "Удалено: ${f.name}"
                        else "Не удалось удалить: ${f.name}"
                    }
                    "run_shell" -> {
                        val cmd = target.ifEmpty { value }
                        if (cmd.isBlank()) return "Пустая shell-команда"
                        val runDir = resolveWorkspaceFile(".", cwd)
                        val proc = ProcessBuilder("sh", "-c", cmd)
                            .directory(runDir)
                            .redirectErrorStream(true)
                            .start()
                        try { proc.outputStream.close() } catch (_: Exception) {}
                        val outBuf = StringBuilder()
                        val maxCapture = 4096
                        val reader = thread(name = "VoltShellReader") {
                            try {
                                proc.inputStream.bufferedReader(Charsets.UTF_8).use { br ->
                                    val chBuf = CharArray(1024)
                                    while (true) {
                                        val n = br.read(chBuf)
                                        if (n <= 0) break
                                        if (outBuf.length < maxCapture) {
                                            val keep = minOf(n, maxCapture - outBuf.length)
                                            outBuf.append(chBuf, 0, keep)
                                        }
                                    }
                                }
                            } catch (_: Exception) {}
                        }
                        val finished = proc.waitFor(15, TimeUnit.SECONDS)
                        if (!finished) {
                            proc.destroyForcibly()
                            try { reader.join(500) } catch (_: Exception) {}
                            "Таймаут команды (15 сек): $cmd"
                        } else {
                            try { reader.join(1000) } catch (_: Exception) {}
                            val out = outBuf.toString().trim()
                            val code = proc.exitValue()
                            val clipped = if (out.length > 3500) out.take(3500) + "\n...[обрезано]" else out
                            "Exit code: $code\n${clipped.ifEmpty { "(без вывода)" }}"
                        }
                    }
                    else -> "Неизвестная команда агента: $action"
                }
            } catch (e: Exception) {
                "Ошибка выполнения: ${e.message}"
            }
        }

        @JavascriptInterface
        fun stopGeneration() {
            try { cloudCall?.cancel() } catch (_: Exception) {}
            nativeStop(); stopCloudGeneration(); }

        @JavascriptInterface
        fun unloadModel() {
            thread(name = "VoltUnload") {
                try {
                    cloudCall?.cancel()
                    nativeStop()
                    synchronized(modelLifecycleLock) {
                        nativeUnloadModel()
                        isModelLoaded = false
                    }
                    System.gc()
                    runOnUiThread {
                        webView.evaluateJavascript("window.onModelUnloaded && window.onModelUnloaded()", null)
                    }
                } catch (e: Exception) {
                    voltLogW("Unload", "unloadModel failed", e)
                }
            }
        }

        @JavascriptInterface
        fun stopCloudGeneration() {
            try { cloudCall?.cancel() } catch (_: Exception) {}
        }

        @JavascriptInterface
        fun sendCloudPrompt(baseUrl: String, apiKey: String, modelId: String, messagesJson: String, temp: Float, topP: Float, maxTokens: Int) {
            thread(name = "VoltCloudGen") {
                try {
                    cloudCall?.cancel()
                    val cleanUrl = baseUrl.trim().trimEnd('/')
                    val endpoint = if (cleanUrl.endsWith("/chat/completions")) cleanUrl else "$cleanUrl/chat/completions"

                    val payload = JSONObject()
                        .put("model", modelId.trim())
                        .put("messages", org.json.JSONArray(messagesJson))
                        .put("temperature", temp.toDouble())
                        .put("top_p", topP.toDouble())
                        .put("max_tokens", maxTokens)
                        .put("stream", true)

                    val reqBuilder = Request.Builder()
                        .url(endpoint)
                        .header("Content-Type", "application/json")
                        .header("Accept", "text/event-stream")
                        .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))

                    if (apiKey.isNotBlank()) {
                        reqBuilder.header("Authorization", "Bearer ${apiKey.trim()}")
                    }

                    val cloudClient = client.newBuilder()
                        .connectTimeout(20, TimeUnit.SECONDS)
                        .readTimeout(60, TimeUnit.SECONDS)
                        .build()

                    val call = cloudClient.newCall(reqBuilder.build())
                    cloudCall = call

                    val tStart = System.currentTimeMillis()
                    var firstTokenMs = 0L
                    var tokenCount = 0

                    call.execute().use { resp ->
                        if (!resp.isSuccessful) {
                            val errBody = resp.body?.string()?.take(240) ?: "HTTP ${resp.code}"
                            throw Exception("API Error ${resp.code}: $errBody")
                        }
                        val source = resp.body?.source() ?: throw Exception("Пустой поток ответа")
                        while (!source.exhausted()) {
                            if (call.isCanceled()) break
                            val line = source.readUtf8Line() ?: break
                            if (!line.startsWith("data:")) continue
                            val data = line.removePrefix("data:").trim()
                            if (data == "[DONE]") break
                            if (data.isEmpty()) continue

                            try {
                                val obj = JSONObject(data)
                                val choices = obj.optJSONArray("choices") ?: continue
                                if (choices.length() == 0) continue
                                val delta = choices.getJSONObject(0).optJSONObject("delta") ?: continue
                                val chunk = if (delta.isNull("content")) "" else delta.optString("content", "")
                                if (chunk.isNotEmpty()) {
                                    if (firstTokenMs == 0L) firstTokenMs = System.currentTimeMillis()
                                    tokenCount++
                                    val qTok = JSONObject.quote(chunk)
                                    runOnUiThread {
                                        webView.evaluateJavascript("window.onNativeToken($qTok)", null)
                                    }
                                }
                            } catch (_: Exception) {}
                        }
                    }

                    val elapsedSec = maxOf(0.05, (System.currentTimeMillis() - tStart) / 1000.0)
                    val tps = tokenCount / elapsedSec
                    val ttft = if (firstTokenMs > tStart) (firstTokenMs - tStart) else 0L
                    runOnUiThread {
                        webView.evaluateJavascript("window.onNativeStats($tokenCount, $tps, ${elapsedSec}, 0, '')", null)
                        webView.evaluateJavascript("if(typeof window.onVoltDone==='function' && (typeof activeGenTarget==='undefined' || activeGenTarget!=='agent')) window.onVoltDone();", null)
                    }
                } catch (e: Exception) {
                    if (cloudCall?.isCanceled() != true) {
                        val qErr = JSONObject.quote("\n⚠️ " + (e.message ?: "Ошибка облачного API"))
                        runOnUiThread {
                            webView.evaluateJavascript("window.onNativeToken($qErr)", null)
                            webView.evaluateJavascript("window.onNativeStats(0, 0.0, 0.0, 0, '')", null)
                            webView.evaluateJavascript("if(typeof window.onVoltDone==='function' && (typeof activeGenTarget==='undefined' || activeGenTarget!=='agent')) window.onVoltDone();", null)
                        }
                    }
                } finally {
                    cloudCall = null
                }
            }
        }

        // === SANDBOX BRIDGE: Slot B, Jailed FS, External Benchmarks & Diagnostics ===
        private fun sandboxBaseDir(): File {
            val d = File(workspaceDir(), "sandbox")
            if (!d.exists()) d.mkdirs()
            return d
        }

        private fun sanitizeSessionId(session: String): String {
            val clean = session.trim().replace(Regex("[^a-zA-Z0-9_-]"), "_").take(48)
            return clean.ifBlank { "default" }
        }

        private fun sandboxSessionDir(session: String): File {
            val d = File(sandboxBaseDir(), sanitizeSessionId(session))
            if (!d.exists()) d.mkdirs()
            return d
        }

        private fun resolveSandboxFile(session: String, relPath: String): File {
            val root = sandboxSessionDir(session).canonicalFile
            val raw = relPath.trim().replace('\\', '/').trimStart('/')
            if (raw.isEmpty() || raw == ".") return root
            val target = File(root, raw).canonicalFile
            val rootPath = root.path
            if (target.path != rootPath && !target.path.startsWith(rootPath + File.separator)) {
                throw SecurityException("Путь выходит за пределы песочницы: $relPath")
            }
            return target
        }

        private fun dirSizeBytes(dir: File): Long {
            var total = 0L
            try {
                dir.walkTopDown().maxDepth(8).forEach { f ->
                    if (f.isFile) total += f.length()
                }
            } catch (_: Throwable) {}
            return total
        }

        @JavascriptInterface
        fun loadModelB(id: String, threads: Int, nCtx: Int) {
            thread(name = "VoltLoadB") {
                val dlRoot = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                val scanDirs = listOfNotNull(modelsDir(), File(dlRoot, "VoltModels"), dlRoot)
                var file = resolveModelFile("$id.gguf")
                try {
                    val fbArr = JSONObject(getFallbackCatalogJson()).getJSONArray("models")
                    for (i in 0 until fbArr.length()) {
                        val item = fbArr.getJSONObject(i)
                        if (item.getString("id") == id && (!file.exists() || file.length() <= 50_000_000L)) {
                            file = findCatalogModelFile(item, scanDirs)
                        }
                    }
                } catch (_: Exception) {}
                val ok = synchronized(modelLifecycleLockB) {
                    val safeCtx = nCtx.coerceIn(512, 8192)
                    val loaded = if (!file.exists() || file.length() < 50_000_000L) {
                        lastLoadErrorBKt = "файл модели B не найден (${file.name})"
                        false
                    } else {
                        lastLoadErrorBKt = ""
                        val r = nativeLoadModelB(file.absolutePath, threads.coerceIn(1, 6), safeCtx)
                        if (!r) {
                            lastLoadErrorBKt = try { nativeGetLastLoadErrorB() } catch (_: Throwable) { "" }
                                .ifBlank { "не удалось загрузить модель B в RAM" }
                            logSandboxEvent("LoadB", "Failed $id: $lastLoadErrorBKt")
                        } else {
                            logSandboxEvent("LoadB", "Loaded $id (ctx=$safeCtx)")
                        }
                        r
                    }
                    isModelBLoaded = loaded
                    loaded
                }
                val qId = JSONObject.quote(id)
                val qErr = JSONObject.quote(lastLoadErrorBKt)
                evalJs("window.onModelBLoaded && window.onModelBLoaded($qId, $ok, $qErr)")
            }
        }

        @JavascriptInterface
        fun unloadModelB() {
            thread(name = "VoltUnloadB") {
                try {
                    nativeStopB()
                    synchronized(modelLifecycleLockB) {
                        nativeUnloadModelB()
                        isModelBLoaded = false
                    }
                    logSandboxEvent("UnloadB", "Model B unloaded")
                    System.gc()
                } catch (e: Throwable) {
                    voltLogW("UnloadB", "unloadModelB failed", e)
                }
                evalJs("window.onModelBUnloaded && window.onModelBUnloaded()")
            }
        }

        @JavascriptInterface
        fun isModelBLoadedNow(): Boolean = isModelBLoaded

        @JavascriptInterface
        fun sendPromptB(formattedHistory: String, sysPrompt: String, temp: Float, topP: Float, maxTokens: Int) {
            thread(name = "VoltGenB") {
                synchronized(nativeGenLockB) {
                    try {
                        nativeGenerateB(formattedHistory, sysPrompt, temp, topP, maxTokens)
                    } catch (e: Throwable) {
                        voltLogW("GenB", "nativeGenerateB failed", e)
                        evalJs("window.onVoltStatsB && window.onVoltStatsB(0, 0.0, 0.0, 'exception')")
                    }
                }
                evalJs("window.onVoltDoneB && window.onVoltDoneB()")
            }
        }

        @JavascriptInterface
        fun stopSandboxAll() {
            try { nativeStop() } catch (_: Throwable) {}
            try { nativeStopB() } catch (_: Throwable) {}
            try { cloudCall?.cancel() } catch (_: Throwable) {}
        }

        @JavascriptInterface
        fun sandboxGetRootPath(session: String): String {
            return try { sandboxSessionDir(session).absolutePath } catch (_: Throwable) { "" }
        }

        @JavascriptInterface
        fun sandboxListFiles(session: String, relPath: String): String {
            return try {
                val root = sandboxSessionDir(session).canonicalFile
                val dir = resolveSandboxFile(session, relPath)
                if (!dir.exists() || !dir.isDirectory) {
                    return JSONObject().put("ok", false).put("error", "Папка не найдена").put("files", JSONArray()).toString()
                }
                val arr = JSONArray()
                dir.listFiles()
                    ?.sortedWith(compareBy<File> { !it.isDirectory }.thenBy { it.name.lowercase() })
                    ?.take(120)
                    ?.forEach { f ->
                        val rel = f.canonicalPath.removePrefix(root.path).trimStart(File.separatorChar).replace('\\', '/')
                        arr.put(JSONObject()
                            .put("name", f.name)
                            .put("path", rel)
                            .put("isDir", f.isDirectory)
                            .put("size", if (f.isDirectory) 0L else f.length()))
                    }
                JSONObject()
                    .put("ok", true)
                    .put("root", root.absolutePath)
                    .put("usedBytes", dirSizeBytes(root))
                    .put("files", arr)
                    .toString()
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка списка").put("files", JSONArray()).toString()
            }
        }

        @JavascriptInterface
        fun sandboxReadFile(session: String, relPath: String): String {
            return try {
                val f = resolveSandboxFile(session, relPath)
                if (!f.exists() || !f.isFile) {
                    JSONObject().put("ok", false).put("error", "Файл не найден").toString()
                } else {
                    val bytes = f.inputStream().use { inp ->
                        val maxRead = 16384
                        val buf = ByteArray(maxRead)
                        val r = inp.read(buf)
                        if (r > 0) buf.copyOf(r) else ByteArray(0)
                    }
                    val truncated = f.length() > 16384L
                    JSONObject()
                        .put("ok", true)
                        .put("path", relPath)
                        .put("size", f.length())
                        .put("truncated", truncated)
                        .put("content", String(bytes, Charsets.UTF_8))
                        .toString()
                }
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка чтения").toString()
            }
        }

        @JavascriptInterface
        fun sandboxWriteFile(session: String, relPath: String, content: String): String {
            return try {
                val root = sandboxSessionDir(session).canonicalFile
                val f = resolveSandboxFile(session, relPath)
                if (f.path == root.path) return JSONObject().put("ok", false).put("error", "Некорректный путь к файлу").toString()
                val data = content.toByteArray(Charsets.UTF_8)
                if (data.size > 2 * 1024 * 1024) {
                    return JSONObject().put("ok", false).put("error", "Файл слишком большой (> 2 МБ)").toString()
                }
                if (dirSizeBytes(root) + data.size > 64L * 1024L * 1024L) {
                    return JSONObject().put("ok", false).put("error", "Лимит песочницы 64 МБ заполнен").toString()
                }
                f.parentFile?.mkdirs()
                f.writeBytes(data)
                logSandboxEvent("FS", "write $relPath (${data.size} B)")
                JSONObject().put("ok", true).put("path", relPath).put("bytes", data.size).toString()
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка записи").toString()
            }
        }

        @JavascriptInterface
        fun sandboxMkdir(session: String, relPath: String): String {
            return try {
                val d = resolveSandboxFile(session, relPath)
                val ok = d.exists() || d.mkdirs()
                if (ok) logSandboxEvent("FS", "mkdir $relPath")
                JSONObject().put("ok", ok).put("path", relPath).toString()
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка mkdir").toString()
            }
        }

        @JavascriptInterface
        fun sandboxDeletePath(session: String, relPath: String): String {
            return try {
                val root = sandboxSessionDir(session).canonicalFile
                val f = resolveSandboxFile(session, relPath)
                if (f.path == root.path) {
                    return JSONObject().put("ok", false).put("error", "Нельзя удалить корень песочницы").toString()
                }
                if (!f.exists()) {
                    return JSONObject().put("ok", false).put("error", "Объект не найден").toString()
                }
                val ok = if (f.isDirectory) f.deleteRecursively() else f.delete()
                if (ok) logSandboxEvent("FS", "delete $relPath")
                JSONObject().put("ok", ok).put("path", relPath).toString()
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка удаления").toString()
            }
        }

        @JavascriptInterface
        fun sandboxClearSession(session: String): String {
            return try {
                val d = sandboxSessionDir(session)
                d.listFiles()?.forEach { if (it.isDirectory) it.deleteRecursively() else it.delete() }
                logSandboxEvent("FS", "cleared session ${sanitizeSessionId(session)}")
                JSONObject().put("ok", true).toString()
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", e.message ?: "Ошибка очистки").toString()
            }
        }

        @JavascriptInterface
        fun fetchBenchmarkUrl(reqId: String, rawUrl: String, maxLines: Int) {
            thread(name = "VoltBenchFetch") {
                try {
                    var url = rawUrl.trim()
                    if (url.startsWith("https://github.com/") && url.contains("/blob/")) {
                        url = url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
                    }
                    if (!url.startsWith("https://") && !url.startsWith("http://")) {
                        throw Exception("Нужна ссылка http(s)://")
                    }
                    val req = Request.Builder().url(url).header("User-Agent", "VoltAI-Sandbox").build()
                    val bodyBytes = client.newCall(req).execute().use { resp ->
                        if (!resp.isSuccessful) throw Exception("HTTP ${resp.code}")
                        val inp = resp.body?.byteStream() ?: throw Exception("Пустой ответ")
                        val out = ByteArrayOutputStream()
                        val buf = ByteArray(16384)
                        val cap = 10 * 1024 * 1024
                        while (true) {
                            val r = inp.read(buf)
                            if (r <= 0) break
                            if (out.size() + r > cap) throw Exception("Файл больше 10 МБ")
                            out.write(buf, 0, r)
                        }
                        out.toByteArray()
                    }
                    val text = if (url.lowercase().endsWith(".gz") ||
                        (bodyBytes.size >= 2 && bodyBytes[0] == 0x1f.toByte() && bodyBytes[1] == 0x8b.toByte())) {
                        java.util.zip.GZIPInputStream(bodyBytes.inputStream()).bufferedReader(Charsets.UTF_8).use { r ->
                            val sb = StringBuilder()
                            var count = 0
                            val lim = maxLines.coerceIn(1, 200)
                            while (count < lim) {
                                val line = r.readLine() ?: break
                                if (line.isNotBlank()) {
                                    sb.append(line).append('\n')
                                    count++
                                }
                            }
                            sb.toString()
                        }
                    } else {
                        String(bodyBytes, Charsets.UTF_8)
                    }
                    val payload = JSONObject()
                        .put("ok", true)
                        .put("sourceUrl", url)
                        .put("rawText", text.take(2_500_000))
                        .toString()
                    evalJs("window.onSandboxBenchFetched && window.onSandboxBenchFetched(${JSONObject.quote(reqId)}, ${JSONObject.quote(payload)})")
                } catch (e: Throwable) {
                    val payload = JSONObject()
                        .put("ok", false)
                        .put("error", e.message ?: "Ошибка загрузки бенчмарка")
                        .toString()
                    evalJs("window.onSandboxBenchFetched && window.onSandboxBenchFetched(${JSONObject.quote(reqId)}, ${JSONObject.quote(payload)})")
                }
            }
        }

        @JavascriptInterface
        fun getSandboxDiagnosticsJson(): String {
            return try {
                val base = JSONObject(getLiveTelemetryJson())
                val ng = try { JSONObject(nativeGetLastNgramStats()) } catch (_: Throwable) { JSONObject() }
                var batteryPct = -1
                var isCharging = false
                try {
                    val bi = registerReceiver(null, android.content.IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                    if (bi != null) {
                        val lvl = bi.getIntExtra(android.os.BatteryManager.EXTRA_LEVEL, -1)
                        val scale = bi.getIntExtra(android.os.BatteryManager.EXTRA_SCALE, -1)
                        if (lvl >= 0 && scale > 0) batteryPct = (lvl * 100) / scale
                        val st = bi.getIntExtra(android.os.BatteryManager.EXTRA_STATUS, -1)
                        isCharging = st == android.os.BatteryManager.BATTERY_STATUS_CHARGING ||
                            st == android.os.BatteryManager.BATTERY_STATUS_FULL
                    }
                } catch (_: Throwable) {}
                val logsArr = JSONArray()
                synchronized(sandboxLogLock) {
                    for (line in sandboxEventLog) logsArr.put(line)
                }
                base
                    .put("batteryPct", batteryPct)
                    .put("isCharging", isCharging)
                    .put("modelALoaded", isModelLoaded)
                    .put("modelBLoaded", isModelBLoaded)
                    .put("lastLoadErrorA", getLastLoadError())
                    .put("lastLoadErrorB", lastLoadErrorBKt)
                    .put("engineStats", ng)
                    .put("events", logsArr)
                    .put("sandboxRoot", sandboxBaseDir().absolutePath)
                    .toString()
            } catch (e: Throwable) {
                JSONObject().put("error", e.message ?: "diag error").toString()
            }
        }

    }
}
