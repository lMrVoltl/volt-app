#include <exception>
#include <cstdlib>
#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <algorithm>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static mtmd_context* g_mtmd = nullptr;
static std::atomic<bool> g_stop{false};
static std::vector<llama_token> g_cached_tokens;
static bool volt_abort_cb(void*) { return g_stop.load(std::memory_order_relaxed); }
static std::mutex g_llama_mtx;
static std::string g_active_backend = "CPU";
static bool g_backend_inited = false;
static std::string g_lastMtmdErr;
static int g_active_ctx = 2048;

static void volt_mtmd_log_cb(enum ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        g_lastMtmdErr = text;
        while (!g_lastMtmdErr.empty() && (g_lastMtmdErr.back() == '\n' || g_lastMtmdErr.back() == '\r')) {
            g_lastMtmdErr.pop_back();
        }
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_voltage_ai_MainActivity_nativeLoadModel(
    JNIEnv* env, jobject, jstring jpath, jstring jmmproj, jint threads, jint nCtx, jint nGpuLayers
) {
    g_stop = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx);

    if (g_mtmd) { mtmd_free(g_mtmd); g_mtmd = nullptr; }
    if (g_ctx) {
        g_cached_tokens.clear();
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_lastMtmdErr.clear();

    const char* path = env->GetStringUTFChars(jpath, nullptr);
    bool usedGpu = false;
    g_active_backend = "CPU";

    try {
        unsetenv("GGML_VK_VISIBLE_DEVICES");
        setenv("GGML_VK_DISABLE_F16", "1", 1);

        if (!g_backend_inited) {
            llama_backend_init();
            g_backend_inited = true;
        }
        mtmd_log_set(volt_mtmd_log_cb, nullptr);

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t opencl_dev = nullptr;
        ggml_backend_dev_t vulkan_dev = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            const char* nm = ggml_backend_dev_name(d);
            const char* ds = ggml_backend_dev_description(d);
            std::string nms = nm ? std::string(nm) : "";
            std::string dss = ds ? std::string(ds) : "";

            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (!opencl_dev && (nms.find("OpenCL") != std::string::npos || dss.find("OpenCL") != std::string::npos || nms.find("GPUOpenCL") != std::string::npos)) {
                    opencl_dev = d;
                } else if (!vulkan_dev) {
                    vulkan_dev = d;
                }
            }
        }

        auto mparams = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { nullptr, nullptr, nullptr };
        bool wantGpu = (nGpuLayers > 0) || (nGpuLayers == -1);

        if (!g_model && wantGpu && opencl_dev != nullptr) {
            mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            devs[0] = opencl_dev; devs[1] = cpu_dev; devs[2] = nullptr;
            mparams.devices = devs;
            g_model = llama_model_load_from_file(path, mparams);
            if (g_model) {
                usedGpu = true;
                const char* desc = ggml_backend_dev_description(opencl_dev);
                g_active_backend = std::string("GPU OpenCL (") + (desc ? desc : "Adreno") + ")";
            }
        }

        if (!g_model && wantGpu && vulkan_dev != nullptr) {
            mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            devs[0] = vulkan_dev; devs[1] = cpu_dev; devs[2] = nullptr;
            mparams.devices = devs;
            g_model = llama_model_load_from_file(path, mparams);
            if (g_model) {
                usedGpu = true;
                const char* desc = ggml_backend_dev_description(vulkan_dev);
                g_active_backend = std::string("GPU Vulkan (") + (desc ? desc : "Vulkan") + ")";
            }
        }

        if (!g_model) {
            mparams = llama_model_default_params();
            mparams.n_gpu_layers = 0;
            if (cpu_dev) {
                devs[0] = cpu_dev;
                mparams.devices = devs;
            }
            g_model = llama_model_load_from_file(path, mparams);
            usedGpu = false;
            g_active_backend = "CPU";
        }
    } catch (...) {
        g_model = nullptr;
        usedGpu = false;
        g_active_backend = "CPU";
    }
    env->ReleaseStringUTFChars(jpath, path);
    if (!g_model) return JNI_FALSE;

    int safeCtx = (nCtx >= 512 && nCtx <= 8192) ? nCtx : 2048;
    int safeThreads = std::max(1, std::min((int)threads, 6));
    g_active_ctx = safeCtx;

    auto cparams = llama_context_default_params();
    cparams.n_ctx = safeCtx;
    bool usedOpenCl = (g_active_backend.find("OpenCL") != std::string::npos);
    cparams.n_batch = 512;
    cparams.n_ubatch = usedOpenCl ? 256 : (usedGpu ? 128 : 512);
    cparams.n_threads = std::min(safeThreads, 4);
    cparams.n_threads_batch = std::min(std::max(safeThreads, 4), 6);
    cparams.type_k = usedGpu ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    cparams.type_v = usedGpu ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    cparams.offload_kqv = usedOpenCl;
    cparams.flash_attn_type = usedOpenCl ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.no_perf = true;
    cparams.abort_callback = volt_abort_cb;
    cparams.abort_callback_data = nullptr;

    try {
        g_ctx = llama_init_from_model(g_model, cparams);
    } catch (...) {
        g_ctx = nullptr;
    }

    if (!g_ctx && usedGpu) {
        llama_model_free(g_model);
        g_model = nullptr;
        usedGpu = false;
        const char* p2 = env->GetStringUTFChars(jpath, nullptr);
        auto mp2 = llama_model_default_params();
        mp2.n_gpu_layers = 0;
        ggml_backend_dev_t cpu_only[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        if (cpu_only[0]) mp2.devices = cpu_only;
        g_model = llama_model_load_from_file(p2, mp2);
        env->ReleaseStringUTFChars(jpath, p2);
        if (g_model) {
            cparams.n_ubatch = 512;
            cparams.type_k = GGML_TYPE_Q8_0;
            cparams.type_v = GGML_TYPE_Q8_0;
            cparams.offload_kqv = false;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            g_ctx = llama_init_from_model(g_model, cparams);
            g_active_backend = "CPU (GPU fallback)";
        }
    }
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        return JNI_FALSE;
    }

    if (jmmproj != nullptr) {
        const char* mmpath = env->GetStringUTFChars(jmmproj, nullptr);
        if (mmpath && mmpath[0] != '\0') {
            auto mctx_params = mtmd_context_params_default();
            mctx_params.use_gpu = false;
            mctx_params.n_threads = safeThreads;
            g_mtmd = mtmd_init_from_file(mmpath, g_model, mctx_params);
        }
        env->ReleaseStringUTFChars(jmmproj, mmpath);
    }
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeUnloadModel(JNIEnv*, jobject) {
    g_stop = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx);
    if (g_mtmd) { mtmd_free(g_mtmd); g_mtmd = nullptr; }
    if (g_ctx) {
        g_cached_tokens.clear();
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_lastMtmdErr.clear();
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeStop(JNIEnv*, jobject) {
    g_stop = true;
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeGenerate(
    JNIEnv* env, jobject thiz, jstring jprompt, jstring jsysPrompt,
    jbyteArray jrgbBytes, jint imgW, jint imgH,
    jfloat temp, jfloat topP, jint maxTokens
) {
    g_stop = false;
    std::lock_guard<std::mutex> lock(g_llama_mtx);
    if (!g_model || !g_ctx) return;

    jclass cls = env->GetObjectClass(thiz);
    jmethodID onToken = env->GetMethodID(cls, "onNativeToken", "(Ljava/lang/String;)V");
    jmethodID onStats = env->GetMethodID(cls, "onNativeStats", "(IDDILjava/lang/String;)V");
    if (env->ExceptionCheck()) { env->ExceptionClear(); return; }

    const char* raw = env->GetStringUTFChars(jprompt, nullptr);
    const char* sysRaw = env->GetStringUTFChars(jsysPrompt, nullptr);

    std::string sysStr = (sysRaw && sysRaw[0] != '\0')
        ? std::string(sysRaw)
        : "Ты локальный ассистент Volt AI.";
    std::string userHistory(raw ? raw : "");

    if (raw) env->ReleaseStringUTFChars(jprompt, raw);
    if (sysRaw) env->ReleaseStringUTFChars(jsysPrompt, sysRaw);

    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    auto t_start = std::chrono::steady_clock::now();
    int visionState = 0;

    if (jrgbBytes != nullptr && imgW > 0 && imgH > 0) {
        llama_memory_clear(llama_get_memory(g_ctx), true);
        g_cached_tokens.clear();
        if (g_mtmd == nullptr) {
            visionState = -1;
            if (g_lastMtmdErr.empty()) g_lastMtmdErr = "mmproj не инициализирован";
        } else {
            jbyte* rgbPtr = env->GetByteArrayElements(jrgbBytes, nullptr);
            if (rgbPtr == nullptr) {
                visionState = -2;
            } else {
                mtmd_bitmap* bmp = mtmd_bitmap_init((uint32_t)imgW, (uint32_t)imgH, (const unsigned char*)rgbPtr);
                env->ReleaseByteArrayElements(jrgbBytes, rgbPtr, JNI_ABORT);

                if (bmp == nullptr) {
                    visionState = -3;
                } else {
                    g_lastMtmdErr.clear();
                    std::string prefix = "<|im_start|>system\n" + sysStr + "<|im_end|>\n";
                    std::string suffix = userHistory + "<|im_start|>assistant\n";

                    size_t pos = userHistory.rfind("<|im_start|>user\n");
                    if (pos != std::string::npos) {
                        prefix += userHistory.substr(0, pos + 17);
                        suffix = "\n" + userHistory.substr(pos + 17) + "<|im_start|>assistant\n";
                    }

                    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
                    mtmd_input_text t0 = { prefix.c_str(), true, true };
                    mtmd_input_text t2 = { suffix.c_str(), false, true };
                    mtmd_input_part p0 = { &t0, nullptr };
                    mtmd_input_part p1 = { nullptr, bmp };
                    mtmd_input_part p2 = { &t2, nullptr };
                    const mtmd_input_part* partsArr[3] = { &p0, &p1, &p2 };

                    int tokRes = mtmd_tokenize_from_parts(g_mtmd, chunks, partsArr, 3, true);
                    if (tokRes != 0) {
                        visionState = -10 - tokRes;
                    } else {
                        llama_pos new_n_past = 0;
                        int evalRes = mtmd_helper_eval_chunks(g_mtmd, g_ctx, chunks, 0, 0, 512, true, &new_n_past);
                        if (evalRes != 0) {
                            visionState = -20 - evalRes;
                        } else {
                            visionState = 1;
                        }
                    }
                    mtmd_input_chunks_free(chunks);
                    mtmd_bitmap_free(bmp);
                }
            }
        }
    }

    if (visionState != 1) {
        std::string sysPart = "<|im_start|>system\n" + sysStr + "<|im_end|>\n";
        std::string histPart = userHistory + "<|im_start|>assistant\n";

        std::vector<llama_token> sysTokens(sysPart.size() + 32);
        int n_sys = llama_tokenize(vocab, sysPart.c_str(), sysPart.size(), sysTokens.data(), sysTokens.size(), true, true);
        if (n_sys < 0) n_sys = 0;
        sysTokens.resize(n_sys);

        std::vector<llama_token> histTokens(histPart.size() + 32);
        int n_hist = llama_tokenize(vocab, histPart.c_str(), histPart.size(), histTokens.data(), histTokens.size(), false, true);
        if (n_hist < 0) n_hist = 0;
        histTokens.resize(n_hist);

        // Сохраняем системный промпт в KV-кэше и подрезаем только старую историю
        int maxPromptTokens = std::max(128, g_active_ctx - 128);
        if ((int)(sysTokens.size() + histTokens.size()) > maxPromptTokens) {
            int keepSys = std::min((int)sysTokens.size(), maxPromptTokens / 2);
            sysTokens.resize(keepSys);
            int keepHist = std::max(32, maxPromptTokens - keepSys);
            if ((int)histTokens.size() > keepHist) {
                histTokens.erase(histTokens.begin(), histTokens.end() - keepHist);
            }
        }

        std::vector<llama_token> tokens;
        tokens.reserve(sysTokens.size() + histTokens.size());
        tokens.insert(tokens.end(), sysTokens.begin(), sysTokens.end());
        tokens.insert(tokens.end(), histTokens.begin(), histTokens.end());
        if (tokens.empty()) return;

        // Prefix Caching: сохраняем совпавшую часть (включая system prompt) в KV-кэше
        size_t common = 0;
        while (common < g_cached_tokens.size() && common < tokens.size() && g_cached_tokens[common] == tokens[common]) {
            common++;
        }
        if (common == tokens.size() && common > 0) common--;

        auto* mem = llama_get_memory(g_ctx);
        if (common == 0) {
            llama_memory_clear(mem, true);
            g_cached_tokens.clear();
        } else if (common < g_cached_tokens.size()) {
            if (!llama_memory_seq_rm(mem, 0, (llama_pos)common, -1)) {
                llama_memory_clear(mem, true);
                g_cached_tokens.clear();
                common = 0;
            } else {
                g_cached_tokens.resize(common);
            }
        }

        const int chunkSize = 512;
        for (int offset = (int)common; offset < (int)tokens.size(); offset += chunkSize) {
            if (g_stop) {
                llama_memory_seq_rm(mem, 0, (llama_pos)g_cached_tokens.size(), -1);
                return;
            }
            int cur = std::min(chunkSize, (int)tokens.size() - offset);
            if (llama_decode(g_ctx, llama_batch_get_one(tokens.data() + offset, cur)) != 0) {
                llama_memory_clear(mem, true);
                g_cached_tokens.clear();
                return;
            }
            g_cached_tokens.insert(g_cached_tokens.end(), tokens.begin() + offset, tokens.begin() + offset + cur);
        }
    }

    auto t_gen_start = std::chrono::steady_clock::now();
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(g_ctx))), 64, 1.12f, 0.05f, 0.45f));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));

    int generated = 0;
    int limit = maxTokens > 0 ? maxTokens : 1024;
    llama_token prev_id = -1;
    int same_tok_count = 0;
    bool inBoxTag = false;

    for (int i = 0; i < limit && !g_stop; i++) {
        llama_token id = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        if (id == prev_id) {
            same_tok_count++;
            if (same_tok_count >= 4) break;
        } else {
            same_tok_count = 0;
            prev_id = id;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n > 0) {
            std::string piece(buf, n);
            if (piece.find("<|im_") != std::string::npos || piece.find("<|endoftext|>") != std::string::npos) {
                if (generated > 0) break;
                continue;
            }
            if (piece.find("<|box_start|>") != std::string::npos) { inBoxTag = true; continue; }
            if (piece.find("<|box_end|>") != std::string::npos) { inBoxTag = false; continue; }
            if (piece.find("<|object_ref_") != std::string::npos) { continue; }

            if (!inBoxTag && piece.find("<|") == std::string::npos) {
                generated++;
                jstring jpiece = env->NewStringUTF(piece.c_str());
                env->CallVoidMethod(thiz, onToken, jpiece);
                env->DeleteLocalRef(jpiece);
            }
        }
        if (llama_decode(g_ctx, llama_batch_get_one(&id, 1)) != 0) break;
        g_cached_tokens.push_back(id);
    }

    auto t_end = std::chrono::steady_clock::now();
    double gen_sec = std::chrono::duration<double>(t_end - t_gen_start).count();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double tps = gen_sec > 0.01 ? (generated / gen_sec) : 0.0;

    jstring jerr = env->NewStringUTF(g_lastMtmdErr.c_str());
    env->CallVoidMethod(thiz, onStats, generated, tps, total_sec, visionState, jerr);
    env->DeleteLocalRef(jerr);
    llama_sampler_free(smpl);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_voltage_ai_MainActivity_nativeGetBackendInfo(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_active_backend.c_str());
}
