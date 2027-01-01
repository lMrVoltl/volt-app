#include <exception>
#include <cstdlib>
#include <cstdio>
#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <algorithm>
#include <random>
#include <type_traits>
#include <utility>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static llama_model* g_draft_model = nullptr;
static llama_context* g_draft_ctx = nullptr;
static mtmd_context* g_mtmd = nullptr;
static std::atomic<bool> g_stop{false};
static std::vector<llama_token> g_cached_tokens;
static std::vector<llama_token> g_draft_cached_tokens;
static bool volt_abort_cb(void*) { return g_stop.load(std::memory_order_relaxed); }
static std::mutex g_llama_mtx;
static std::mutex g_backend_mtx;
static std::mutex g_log_mtx;
static std::mutex g_draft_path_mtx;
static std::atomic<bool> g_logging_load{false};
static std::string g_active_backend = "CPU";
static bool g_backend_inited = false;
static std::string g_lastMtmdErr;
static int g_active_ctx = 4096;
static std::atomic<bool> g_ngram_enabled{true};
static std::atomic<int> g_last_ngram_drafted{0};
static std::atomic<int> g_last_ngram_accepted{0};
static std::atomic<int> g_last_ngram_state{-1}; // -1=ready, 0=off, 1=active, 2=skip-hybrid, 3=skip-vision, 4=skip-seqrm, 5=skip-pos, 6=skip-draft
static std::atomic<int> g_kv_cache_mode{0};     // 0=auto, 1=f16, 2=q8_0
static std::atomic<int> g_last_prompt_toks{0};
static std::atomic<int> g_last_cached_toks{0};
static std::atomic<int> g_last_prefill_ms{0};
static std::atomic<int> g_last_cache_reset{0};  // 0=hit, 1=cold, 2=seqrm_fail
static std::string g_draft_requested_path;
static std::string g_draft_loaded_path;
static std::string g_draft_diag;
static std::atomic<int> g_draft_state{0};       // 0=off, 1=active, 2=vocab_mismatch, 3=load_fail, 4=hybrid_no_rs, 5=skip_vision, 6=disabled_runtime
static std::atomic<int> g_draft_drafted{0};
static std::atomic<int> g_draft_accepted{0};
static std::atomic<int> g_last_draft_prefill_ms{0};
static std::string g_last_load_error;

static void volt_set_draft_diag(const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_draft_path_mtx);
    g_draft_diag = msg;
}

static std::string volt_get_draft_diag() {
    std::lock_guard<std::mutex> lk(g_draft_path_mtx);
    return g_draft_diag;
}

static void volt_set_last_load_error(const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_backend_mtx);
    g_last_load_error = msg;
}

static std::string volt_get_last_load_error() {
    std::lock_guard<std::mutex> lk(g_backend_mtx);
    return g_last_load_error;
}

template <typename T, typename = void>
struct volt_has_n_rs_seq : std::false_type {};
template <typename T>
struct volt_has_n_rs_seq<T, std::void_t<decltype(std::declval<T&>().n_rs_seq)>> : std::true_type {};

static bool volt_try_enable_n_rs_seq(llama_context_params& cp, uint32_t val) {
    if constexpr (volt_has_n_rs_seq<llama_context_params>::value) {
        cp.n_rs_seq = val;
        return true;
    } else {
        (void)cp;
        (void)val;
        return false;
    }
}

static std::string volt_get_draft_requested_path() {
    std::lock_guard<std::mutex> lk(g_draft_path_mtx);
    return g_draft_requested_path;
}

static void volt_free_draft_locked() {
    g_draft_cached_tokens.clear();
    if (g_draft_ctx) { llama_free(g_draft_ctx); g_draft_ctx = nullptr; }
    if (g_draft_model) { llama_model_free(g_draft_model); g_draft_model = nullptr; }
    g_draft_loaded_path.clear();
}

static bool volt_check_draft_vocab_compat(const llama_model* tgt, const llama_model* dft) {
    if (!tgt || !dft) return false;
    const llama_vocab* vt = llama_model_get_vocab(tgt);
    const llama_vocab* vd = llama_model_get_vocab(dft);
    if (!vt || !vd) return false;
    const int32_t nt = llama_vocab_n_tokens(vt);
    const int32_t nd = llama_vocab_n_tokens(vd);
    if (nt <= 0 || nt != nd) return false;
    if (llama_vocab_bos(vt) != llama_vocab_bos(vd)) return false;
    if (llama_vocab_eos(vt) != llama_vocab_eos(vd)) return false;
    if (llama_vocab_eot(vt) != llama_vocab_eot(vd)) return false;

    const int probes = 16;
    char bt[256];
    char bd[256];
    for (int i = 0; i < probes; ++i) {
        llama_token tid = (llama_token)(((int64_t)i * (nt - 1)) / (probes - 1));
        int lt = llama_token_to_piece(vt, tid, bt, sizeof(bt), 0, true);
        int ld = llama_token_to_piece(vd, tid, bd, sizeof(bd), 0, true);
        if (lt != ld) return false;
        if (lt > 0 && std::memcmp(bt, bd, (size_t)lt) != 0) return false;
    }
    return true;
}

static llama_token volt_argmax_logits(const float* logits, int n_vocab) {
    if (!logits || n_vocab <= 0) return 0;
    int best = 0;
    float bestVal = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > bestVal) {
            bestVal = logits[i];
            best = i;
        }
    }
    return (llama_token)best;
}

static void volt_set_active_backend(const std::string& val) {
    std::lock_guard<std::mutex> lk(g_backend_mtx);
    g_active_backend = val;
}

static std::string volt_get_active_backend() {
    std::lock_guard<std::mutex> lk(g_backend_mtx);
    return g_active_backend;
}

static uint32_t volt_next_seed() {
    static std::mutex seed_mtx;
    std::lock_guard<std::mutex> lk(seed_mtx);
    std::random_device rd;
    uint32_t time_mix = static_cast<uint32_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    return rd() ^ time_mix;
}

// Matches only whole special tags like <|vision_start|> or <|tool_call|>,
// so normal source code containing "<|" is preserved intact.
static bool volt_is_special_tag_token(const std::string& p) {
    if (p.size() < 5) return false;
    if (p[0] != '<' || p[1] != '|') return false;
    if (p[p.size() - 2] != '|' || p[p.size() - 1] != '>') return false;
    for (size_t i = 2; i < p.size() - 2; ++i) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

// Returns the longest prefix length ending on a complete UTF-8 codepoint boundary.
// Leaves incomplete trailing multi-byte sequences buffered until the next BPE token.
static size_t volt_utf8_complete_len(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    size_t back = 0;
    while (i > 0 && back < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) {
        --i;
        ++back;
    }
    if (i == 0) return n; // stray continuation bytes only: let decoder replace them
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t need = 1;
    if ((lead & 0x80u) == 0) need = 1;
    else if ((lead & 0xE0u) == 0xC0u) need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return n; // invalid lead byte: let decoder emit U+FFFD
    size_t have = n - (i - 1);
    return (have < need) ? (i - 1) : n;
}

// Converts arbitrary UTF-8 (including 4-byte emojis and invalid bytes) to Java UTF-16
// via env->NewString, avoiding ART CheckJNI SIGABRT on invalid Modified UTF-8.
static jstring volt_new_jstring_utf8(JNIEnv* env, const char* data, size_t len) {
    std::vector<jchar> u16;
    u16.reserve(len);
    size_t i = 0;
    while (i < len) {
        unsigned char c = static_cast<unsigned char>(data[i]);
        uint32_t cp = 0xFFFDu;
        if (c < 0x80u) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < len) {
            unsigned char c1 = static_cast<unsigned char>(data[i + 1]);
            if ((c1 & 0xC0u) == 0x80u) {
                cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
                if (cp < 0x80u) cp = 0xFFFDu;
                i += 2;
            } else {
                i += 1;
            }
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < len) {
            unsigned char c1 = static_cast<unsigned char>(data[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(data[i + 2]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
                cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
                i += 3;
            } else {
                i += 1;
            }
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < len) {
            unsigned char c1 = static_cast<unsigned char>(data[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(data[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(data[i + 3]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
                cp = ((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) cp = 0xFFFDu;
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
        if (cp <= 0xFFFFu) {
            u16.push_back(static_cast<jchar>(cp));
        } else {
            cp -= 0x10000u;
            u16.push_back(static_cast<jchar>(0xD800u + (cp >> 10)));
            u16.push_back(static_cast<jchar>(0xDC00u + (cp & 0x3FFu)));
        }
    }
    return env->NewString(u16.data(), static_cast<jsize>(u16.size()));
}

static jstring volt_new_jstring_utf8(JNIEnv* env, const std::string& s) {
    return volt_new_jstring_utf8(env, s.data(), s.size());
}

// Detects the number of big/prime cores (>= 85% of peak max freq) so token decode
// avoids stalling on slow little cores (e.g., 2+6 SoCs use 2 decode threads instead of 4).
static int volt_recommended_decode_threads(int safeThreads) {
    int fallback = std::max(1, std::min(safeThreads, 4));
    long freqs[16];
    int count = 0;
    long maxFreq = 0;
    for (int i = 0; i < 16; ++i) {
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE* f = std::fopen(path, "r");
        if (!f) break;
        long khz = 0;
        if (std::fscanf(f, "%ld", &khz) == 1 && khz > 0) {
            freqs[count++] = khz;
            if (khz > maxFreq) maxFreq = khz;
        }
        std::fclose(f);
    }
    if (count < 2 || maxFreq <= 0) return fallback;
    long threshold = (maxFreq * 85L) / 100L;
    int bigCores = 0;
    for (int i = 0; i < count; ++i) {
        if (freqs[i] >= threshold) bigCores++;
    }
    if (bigCores >= 2 && bigCores <= 4) {
        return std::min(safeThreads, bigCores);
    }
    return fallback;
}

// Lightweight draftless Prompt Lookup (N-gram) speculative decoding.
// Scans up to the last 4096 tokens (plus pendingTok) for a matching 4-gram
// (preferred) or 3-gram and proposes up to maxDraft following tokens.
static void volt_ngram_draft(
    const std::vector<llama_token>& history,
    llama_token pendingTok,
    const llama_vocab* vocab,
    int maxDraft,
    std::vector<llama_token>& outDraft
) {
    outDraft.clear();
    if (maxDraft <= 0) return;
    const size_t total = history.size() + 1;
    if (total < 4) return;

    auto at = [&](size_t idx) -> llama_token {
        return (idx < history.size()) ? history[idx] : pendingTok;
    };

    const size_t searchStart = (total > 4096) ? (total - 4096) : 0;
    for (int ngram = 4; ngram >= 3; --ngram) {
        if (total <= (size_t)ngram) continue;
        const size_t tailStart = total - (size_t)ngram;
        size_t i = tailStart;
        while (i > searchStart) {
            --i;
            bool match = true;
            for (int m = 0; m < ngram; ++m) {
                if (at(i + (size_t)m) != at(tailStart + (size_t)m)) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;
            const size_t copyStart = i + (size_t)ngram;
            if (copyStart >= total) continue;
            for (int d = 0; d < maxDraft; ++d) {
                const size_t src = copyStart + (size_t)d;
                if (src >= total) break;
                llama_token tok = at(src);
                if (llama_vocab_is_eog(vocab, tok)) break;
                outDraft.push_back(tok);
            }
            if (!outDraft.empty()) return;
        }
    }
}

static void volt_write_gpu_log(const std::string& msg, bool truncate = false) {
    if (!truncate && !g_logging_load.load(std::memory_order_relaxed)) return;
    const char* logPath = getenv("VOLT_GPU_LOG_PATH");
    if (!logPath || logPath[0] == '\0') return;
    std::lock_guard<std::mutex> lk(g_log_mtx);
    FILE* f = fopen(logPath, truncate ? "w" : "a");
    if (!f) return;
    fwrite(msg.data(), 1, msg.size(), f);
    if (msg.empty() || msg.back() != '\n') fputc('\n', f);
    fflush(f);
    fclose(f);
}

static void volt_ggml_log_cb(enum ggml_log_level level, const char* text, void*) {
    if (!g_logging_load.load(std::memory_order_relaxed) || !text) return;
    if (level == GGML_LOG_LEVEL_DEBUG) return;
    std::string s(text);
    if (s == "." || s == "\n") return;
    volt_write_gpu_log(s, false);
}

static void volt_mtmd_log_cb(enum ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        g_lastMtmdErr = text;
        while (!g_lastMtmdErr.empty() && (g_lastMtmdErr.back() == '\n' || g_lastMtmdErr.back() == '\r')) {
            g_lastMtmdErr.pop_back();
        }
    }
}

struct ChatTurn {
    std::string role;
    std::string content;
};

static std::vector<ChatTurn> parseIncomingHistory(const std::string& raw) {
    std::vector<ChatTurn> turns;
    const std::string tagStart = "<|im_start|>";
    const std::string tagEnd = "<|im_end|>";
    size_t pos = 0;

    while (true) {
        size_t s = raw.find(tagStart, pos);
        if (s == std::string::npos) break;
        s += tagStart.size();
        size_t nl = raw.find('\n', s);
        if (nl == std::string::npos) break;
        std::string role = raw.substr(s, nl - s);
        while (!role.empty() && (role.back() == '\r' || role.back() == ' ')) role.pop_back();
        size_t contentStart = nl + 1;
        size_t e = raw.find(tagEnd, contentStart);
        std::string content = (e == std::string::npos)
            ? raw.substr(contentStart)
            : raw.substr(contentStart, e - contentStart);
        if (role == "user" || role == "assistant" || role == "system") {
            turns.push_back({role, content});
        }
        if (e == std::string::npos) break;
        pos = e + tagEnd.size();
    }

    if (turns.empty() && !raw.empty()) {
        turns.push_back({"user", raw});
    }
    return turns;
}

static std::string formatFallbackByTemplate(const std::string& tmplStr, const std::vector<ChatTurn>& all) {
    std::string out;
    if (tmplStr.find("<|role_sep|>") != std::string::npos && tmplStr.find("<|message_sep|>") != std::string::npos) {
        // GigaChat 3 / 3.1 native format (custom Jinja template is not handled by built-in llama_chat_apply_template)
        bool hasSys = false;
        out += "<s>";
        for (const auto& t : all) {
            if (t.role == "system") hasSys = true;
            out += t.role + "<|role_sep|>\n" + t.content + "<|message_sep|>\n\n";
        }
        if (!hasSys) {
            out = "<s>system<|role_sep|>\n<|message_sep|>\n\n" + out.substr(3);
        }
        out += "assistant<|role_sep|>\n";
        return out;
    }
    if (tmplStr.find("<|turn>") != std::string::npos) {
        for (const auto& t : all) {
            std::string r = (t.role == "assistant") ? "model" : t.role;
            out += "<|turn>" + r + "\n" + t.content + "<turn|>\n";
        }
        out += "<|turn>model\n";
        return out;
    }
    if (tmplStr.find("<start_of_turn>") != std::string::npos) {
        std::string sysBuf;
        for (const auto& t : all) {
            if (t.role == "system") {
                if (!sysBuf.empty()) sysBuf += "\n";
                sysBuf += t.content;
                continue;
            }
            std::string r = (t.role == "assistant") ? "model" : "user";
            std::string body = t.content;
            if (r == "user" && !sysBuf.empty()) {
                body = sysBuf + "\n\n" + body;
                sysBuf.clear();
            }
            out += "<start_of_turn>" + r + "\n" + body + "<end_of_turn>\n";
        }
        out += "<start_of_turn>model\n";
        return out;
    }
    if (tmplStr.find("<|start_header_id|>") != std::string::npos) {
        for (const auto& t : all) {
            out += "<|start_header_id|>" + t.role + "<|end_header_id|>\n\n" + t.content + "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }
    for (const auto& t : all) {
        out += "<|im_start|>" + t.role + "\n" + t.content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

static bool volt_prompt_starts_with_bos(const llama_vocab* vocab, const std::string& prompt) {
    if (prompt.empty()) return false;
    if (vocab) {
        const llama_token bos = llama_vocab_bos(vocab);
        if (bos != LLAMA_TOKEN_NULL && bos >= 0) {
            const char* bosTxt = llama_vocab_get_text(vocab, bos);
            if (bosTxt && bosTxt[0] != '\0') {
                const std::string bs(bosTxt);
                if (prompt.size() >= bs.size() && prompt.compare(0, bs.size(), bs) == 0) {
                    return true;
                }
            }
        }
    }
    static const char* kKnownBos[] = { "<s>", "<|startoftext|>", "<|begin_of_text|>", "<bos>" };
    for (const char* b : kKnownBos) {
        const size_t n = strlen(b);
        if (prompt.size() >= n && prompt.compare(0, n, b) == 0) return true;
    }
    return false;
}

static std::string applyNativeChatTemplate(const llama_model* model, const std::string& sysStr, const std::string& userHistory) {
    const char* tmpl = llama_model_chat_template(model, nullptr);
    std::string tmplStr = tmpl ? std::string(tmpl) : "";

    auto turns = parseIncomingHistory(userHistory);
    std::vector<ChatTurn> all;
    if (!sysStr.empty()) {
        all.push_back({"system", sysStr});
    }
    for (auto& t : turns) {
        if (t.role != "system") all.push_back(std::move(t));
    }

    std::string outStr;
    if (!tmplStr.empty()) {
        std::vector<llama_chat_message> msgs;
        msgs.reserve(all.size());
        for (const auto& t : all) {
            msgs.push_back({t.role.c_str(), t.content.c_str()});
        }
        int32_t needed = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, nullptr, 0);
        if (needed > 0) {
            std::string out(needed + 1, '\0');
            int32_t res = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, out.data(), out.size());
            if (res > 0) {
                out.resize(res);
                outStr = std::move(out);
            }
        }
    }
    if (outStr.empty()) {
        outStr = formatFallbackByTemplate(tmplStr, all);
    }
    const bool supportsThinkTags = (tmplStr.find("<think>") != std::string::npos) ||
                                   (tmplStr.find("enable_thinking") != std::string::npos);
    if (supportsThinkTags && sysStr.find("/no_think") != std::string::npos) {
        // Hard-skip thinking only on models whose template supports <think> (Qwen3 / Qwen3.5)
        const bool isChatMl = outStr.find("<|im_start|>assistant\n") != std::string::npos;
        const bool endsWithThink = outStr.size() >= 7 && outStr.compare(outStr.size() - 7, 7, "<think>") == 0;
        const bool endsWithThinkNl = outStr.size() >= 8 && outStr.compare(outStr.size() - 8, 8, "<think>\n") == 0;
        if (endsWithThink || endsWithThinkNl) {
            outStr += "\n</think>\n\n";
        } else if (isChatMl && outStr.size() >= 22 && outStr.compare(outStr.size() - 22, 22, "<|im_start|>assistant\n") == 0) {
            outStr += "<think>\n\n</think>\n\n";
        }
    }
    return outStr;
}

static bool tryInitOnGpuDevice(
    const char* path,
    ggml_backend_dev_t gpuDev,
    ggml_backend_dev_t cpuDev,
    bool isVulkan,
    int gpuLayers,
    int safeCtx,
    int safeThreads,
    std::string& failLog
) {
    if (!gpuDev) {
        volt_write_gpu_log(isVulkan ? "[VOLT] Vulkan dev is null" : "[VOLT] OpenCL dev is null");
        return false;
    }
    const char* desc = ggml_backend_dev_description(gpuDev);
    std::string label = std::string(isVulkan ? "GPU Vulkan (" : "GPU OpenCL (") + (desc ? desc : "Adreno") + ")";
    volt_write_gpu_log("[VOLT] Trying " + label + ", layers=" + std::to_string(gpuLayers));

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = gpuLayers;
    ggml_backend_dev_t devs[3] = { gpuDev, cpuDev, nullptr };
    mparams.devices = devs;

    llama_model* mdl = nullptr;
    try {
        mdl = llama_model_load_from_file(path, mparams);
    } catch (...) {
        mdl = nullptr;
    }
    if (!mdl) {
        volt_write_gpu_log("[VOLT] Model load FAILED on " + label);
        if (!failLog.empty()) failLog += "; ";
        failLog += (isVulkan ? "VK load fail" : "CL load fail");
        return false;
    }

    volt_write_gpu_log("[VOLT] Model loaded on " + label + ", creating context...");

    auto makeCtxParams = [&](bool offloadKqv, ggml_type tk, ggml_type tv, enum llama_flash_attn_type fa) {
        auto cp = llama_context_default_params();
        cp.n_ctx = safeCtx;
        cp.n_batch = isVulkan ? 32 : 512;
        cp.n_ubatch = isVulkan ? 32 : 256;
        cp.n_threads = std::min(safeThreads, 4);
        cp.n_threads_batch = std::min(safeThreads, 4);
        cp.type_k = tk;
        cp.type_v = tv;
        cp.offload_kqv = offloadKqv;
        cp.flash_attn_type = fa;
        cp.no_perf = true;
        cp.abort_callback = volt_abort_cb;
        cp.abort_callback_data = nullptr;
        if (!volt_get_draft_requested_path().empty()) {
            volt_try_enable_n_rs_seq(cp, 12);
        }
        return cp;
    };

    llama_context* ctx = nullptr;
    bool kqvOnGpu = true;
    std::string kvTag = "F16";
    // Keep GPU KQV on F16 + FA disabled to avoid known Adreno OpenCL/Vulkan Q8_0 FA driver crashes.
    try {
        auto cp = makeCtxParams(true, GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
        ctx = llama_init_from_model(mdl, cp);
    } catch (...) {
        ctx = nullptr;
    }

    if (!ctx) {
        volt_write_gpu_log("[VOLT] Retrying context with offload_kqv=false (Q8_0 + FA)...");
        kqvOnGpu = false;
        try {
            auto cp = makeCtxParams(false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_ENABLED);
            ctx = llama_init_from_model(mdl, cp);
            if (ctx) kvTag = "Q8_0 FA";
        } catch (...) {
            ctx = nullptr;
        }
    }

    if (!ctx) {
        volt_write_gpu_log("[VOLT] Retrying context with offload_kqv=false (F16)...");
        kqvOnGpu = false;
        try {
            auto cp = makeCtxParams(false, GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
            ctx = llama_init_from_model(mdl, cp);
            if (ctx) kvTag = "F16";
        } catch (...) {
            ctx = nullptr;
        }
    }

    if (!ctx) {
        volt_write_gpu_log("[VOLT] Context init FAILED on " + label);
        llama_model_free(mdl);
        if (!failLog.empty()) failLog += "; ";
        failLog += (isVulkan ? "VK ctx fail" : "CL ctx fail");
        return false;
    }

    volt_write_gpu_log("[VOLT] SUCCESS on " + label + (kqvOnGpu ? " [KQV:GPU F16]" : (" [KQV:CPU " + kvTag + "]")));
    g_model = mdl;
    g_ctx = ctx;
    volt_set_active_backend(kqvOnGpu ? label : (label + " [KV:" + kvTag + "]"));
    return true;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_voltage_ai_MainActivity_nativeLoadModel(
    JNIEnv* env, jobject, jstring jpath, jstring jmmproj, jint threads, jint nCtx, jint nGpuLayers
) {
    g_stop = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx);

    if (g_mtmd) { mtmd_free(g_mtmd); g_mtmd = nullptr; }
    volt_free_draft_locked();
    if (g_ctx) {
        g_cached_tokens.clear();
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_lastMtmdErr.clear();
    g_draft_state.store(0, std::memory_order_relaxed);
    g_draft_drafted.store(0, std::memory_order_relaxed);
    g_draft_accepted.store(0, std::memory_order_relaxed);
    const std::string draftReqPath = volt_get_draft_requested_path();

    const char* path = env->GetStringUTFChars(jpath, nullptr);
    int safeCtx = (nCtx >= 512 && nCtx <= 32768) ? nCtx : 4096;
    int safeThreads = std::max(1, std::min((int)threads, 6));
    g_active_ctx = safeCtx;
    volt_set_active_backend("CPU");

    bool logThisLoad = (nGpuLayers != 0);
    if (logThisLoad) {
        volt_write_gpu_log("[VOLT] === GPU Load start: nGpuLayers=" + std::to_string(nGpuLayers) + " ctx=" + std::to_string(safeCtx) + " ===", true);
    }
    g_logging_load.store(logThisLoad, std::memory_order_relaxed);
    ggml_log_set(volt_ggml_log_cb, nullptr);
    llama_log_set(volt_ggml_log_cb, nullptr);

    std::string foundDevs;
    std::string failLog;

    try {
        unsetenv("GGML_VK_VISIBLE_DEVICES");
        setenv("GGML_VK_DISABLE_F16", "1", 1);
        setenv("GGML_VK_DISABLE_COOPMAT", "1", 1);
        setenv("GGML_VK_DISABLE_COOPMAT2", "1", 1);
        setenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "1", 1);

        if (!g_backend_inited) {
            volt_write_gpu_log("[VOLT] Calling llama_backend_init()...");
            llama_backend_init();
            g_backend_inited = true;
            volt_write_gpu_log("[VOLT] llama_backend_init() OK");
        }
        mtmd_log_set(volt_mtmd_log_cb, nullptr);

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t opencl_dev = nullptr;
        ggml_backend_dev_t vulkan_dev = nullptr;
        ggml_backend_dev_t npu_dev = nullptr;

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            const char* nm = ggml_backend_dev_name(d);
            const char* ds = ggml_backend_dev_description(d);
            std::string nms = nm ? std::string(nm) : "";
            std::string dss = ds ? std::string(ds) : "";
            if (!foundDevs.empty()) foundDevs += ", ";
            foundDevs += nms + "(" + dss + ")";

            if (!npu_dev && (nms.find("HTP") != std::string::npos || nms.find("Hexagon") != std::string::npos ||
                             nms.find("NPU") != std::string::npos || dss.find("Hexagon") != std::string::npos ||
                             dss.find("HTP") != std::string::npos || dss.find("NPU") != std::string::npos)) {
                npu_dev = d;
            }
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (!opencl_dev && (nms.find("OpenCL") != std::string::npos || dss.find("OpenCL") != std::string::npos || nms.find("GPUOpenCL") != std::string::npos)) {
                    opencl_dev = d;
                } else if (!vulkan_dev) {
                    vulkan_dev = d;
                }
            }
        }
        volt_write_gpu_log("[VOLT] Devices: " + foundDevs);

        // Коды: 0 = CPU, 200 = NPU, 100 = OpenCL, 99 = Vulkan, -1 = Авто (OpenCL -> Vulkan -> CPU)
        bool wantGpu = (nGpuLayers != 0);
        if (wantGpu) {
            if (nGpuLayers == 200) {
                if (npu_dev) {
                    tryInitOnGpuDevice(path, npu_dev, cpu_dev, false, 99, safeCtx, safeThreads, failLog);
                } else {
                    volt_write_gpu_log("[VOLT] NPU device not available in this build, falling back to CPU");
                    if (!failLog.empty()) failLog += "; ";
                    failLog += "NPU unavailable";
                }
            } else if (nGpuLayers == 100) {
                tryInitOnGpuDevice(path, opencl_dev, cpu_dev, false, 99, safeCtx, safeThreads, failLog);
            } else if (nGpuLayers == -1) {
                if (!tryInitOnGpuDevice(path, opencl_dev, cpu_dev, false, 99, safeCtx, safeThreads, failLog)) {
                    tryInitOnGpuDevice(path, vulkan_dev, cpu_dev, true, 20, safeCtx, safeThreads, failLog);
                }
            } else {
                int targetLayers = (nGpuLayers > 0 && nGpuLayers < 100) ? (int)nGpuLayers : 99;
                if (!tryInitOnGpuDevice(path, vulkan_dev, cpu_dev, true, targetLayers, safeCtx, safeThreads, failLog)) {
                    if (targetLayers > 16) {
                        volt_write_gpu_log("[VOLT] Retrying Vulkan with 16 layers...");
                        tryInitOnGpuDevice(path, vulkan_dev, cpu_dev, true, 16, safeCtx, safeThreads, failLog);
                    }
                }
            }
        }

        if (!g_model || !g_ctx) {
            volt_write_gpu_log("[VOLT] Falling back to CPU (stopping GPU log capture)");
            g_logging_load.store(false, std::memory_order_relaxed);

            auto mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            ggml_backend_dev_t cpu_only[2] = { cpu_dev, nullptr };
            if (cpu_dev) mp.devices = cpu_only;
            g_model = llama_model_load_from_file(path, mp);
            if (g_model) {
                const bool isHybridTarget = llama_model_is_recurrent(g_model) || llama_model_is_hybrid(g_model);
                const int decodeThreads = volt_recommended_decode_threads(safeThreads);
                auto makeCpuCtxParams = [&](ggml_type tk, ggml_type tv, enum llama_flash_attn_type fa, uint32_t rsSeq = 16) {
                    auto cp = llama_context_default_params();
                    cp.n_ctx = safeCtx;
                    cp.n_batch = isHybridTarget ? 256 : 512;
                    cp.n_ubatch = (safeCtx >= 16384 || isHybridTarget) ? 128 : 256;
                    // Run decode on detected big/prime cores only; use up to safeThreads for compute-bound prefill
                    cp.n_threads = decodeThreads;
                    cp.n_threads_batch = safeThreads;
                    cp.type_k = tk;
                    cp.type_v = tv;
                    cp.offload_kqv = false;
                    cp.flash_attn_type = fa;
                    cp.no_perf = true;
                    cp.abort_callback = volt_abort_cb;
                    cp.abort_callback_data = nullptr;
                    if (!draftReqPath.empty()) {
                        volt_try_enable_n_rs_seq(cp, rsSeq);
                    }
                    return cp;
                };

                const int kvMode = g_kv_cache_mode.load(std::memory_order_relaxed);
                std::string kvLabel = "Q8_0";
                if (kvMode == 1) {
                    // Explicit F16: zero KV dequantization overhead for max short-context tok/s
                    auto cp = makeCpuCtxParams(GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
                    g_ctx = llama_init_from_model(g_model, cp);
                    if (g_ctx) kvLabel = "F16";
                    if (!g_ctx) {
                        auto cp2 = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO);
                        g_ctx = llama_init_from_model(g_model, cp2);
                        if (g_ctx) kvLabel = "Q8_0";
                    }
                } else if (kvMode == 2) {
                    // Explicit Q8_0: prioritize KV RAM savings with Flash Attention
                    if (safeCtx >= 16384) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, LLAMA_FLASH_ATTN_TYPE_ENABLED);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "Q8_0/Q4_0 FA";
                    }
                    if (!g_ctx) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_ENABLED);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "Q8_0 FA";
                    }
                    if (!g_ctx) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "Q8_0";
                    }
                    if (!g_ctx) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "F16";
                    }
                } else {
                    // Auto: avoid forcing FA:ENABLED on short contexts (<16K); save max RAM on 16K-32K
                    if (safeCtx >= 16384) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, LLAMA_FLASH_ATTN_TYPE_ENABLED);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "Q8_0/Q4_0 FA";
                        if (!g_ctx) {
                            auto cp2 = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_ENABLED);
                            g_ctx = llama_init_from_model(g_model, cp2);
                            if (g_ctx) kvLabel = "Q8_0 FA";
                        }
                    }
                    if (!g_ctx) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "Q8_0";
                    }
                    if (!g_ctx) {
                        auto cp = makeCpuCtxParams(GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
                        g_ctx = llama_init_from_model(g_model, cp);
                        if (g_ctx) kvLabel = "F16";
                    }
                }
                if (!g_ctx && !draftReqPath.empty()) {
                    const uint32_t rsTiers[] = {12u, 8u, 0u};
                    for (uint32_t tier : rsTiers) {
                        auto cpT = makeCpuCtxParams(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO, tier);
                        g_ctx = llama_init_from_model(g_model, cpT);
                        if (g_ctx) { kvLabel = "Q8_0"; break; }
                    }
                }
                if (g_ctx) {
                    const std::string cpuTag = "CPU " + std::to_string(decodeThreads) + "/" + std::to_string(safeThreads) + "t [KV:" + kvLabel + "]";
                    volt_set_active_backend(wantGpu
                        ? (failLog.empty() ? (cpuTag + " (no GPU dev)") : (cpuTag + " (fallback: " + failLog + ")"))
                        : cpuTag);
                }
            }
            if (!g_ctx) {
                if (!g_model) volt_set_last_load_error("файл модели не открылся (битый .gguf или мало RAM)");
                else volt_set_last_load_error("не удалось создать контекст (уменьши окно контекста или выключи Draft)");
                if (wantGpu) {
                    if (!failLog.empty()) volt_set_active_backend("CPU (fallback: " + failLog + ")");
                    else volt_set_active_backend("CPU (no GPU dev)");
                } else {
                    volt_set_active_backend("CPU");
                }
            }
        }
    } catch (...) {
        volt_write_gpu_log("[VOLT] C++ exception during load!");
        if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
        if (g_model) { llama_model_free(g_model); g_model = nullptr; }
        volt_set_active_backend("CPU (exception)");
        volt_set_last_load_error("внутренняя ошибка при загрузке модели");
    }

    g_logging_load.store(false, std::memory_order_relaxed);
    env->ReleaseStringUTFChars(jpath, path);
    if (!g_model || !g_ctx) {
        if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
        if (g_model) { llama_model_free(g_model); g_model = nullptr; }
        if (volt_get_last_load_error().empty()) {
            volt_set_last_load_error("модель не загрузилась в RAM");
        }
        return JNI_FALSE;
    }
    volt_set_last_load_error("");
    volt_set_draft_diag("");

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
    g_last_ngram_drafted.store(0, std::memory_order_relaxed);
    g_last_ngram_accepted.store(0, std::memory_order_relaxed);
    const bool isHybridOrRec = llama_model_is_recurrent(g_model) || llama_model_is_hybrid(g_model);
    g_last_ngram_state.store(isHybridOrRec ? 2 : -1, std::memory_order_relaxed);

    if (!draftReqPath.empty()) {
        if (isHybridOrRec && !volt_has_n_rs_seq<llama_context_params>::value) {
            g_draft_state.store(4, std::memory_order_relaxed);
            volt_set_draft_diag("target_no_n_rs_seq");
        } else {
            try {
                auto dmp = llama_model_default_params();
                dmp.n_gpu_layers = 0;
                ggml_backend_dev_t cpu_only_d[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
                if (cpu_only_d[0]) dmp.devices = cpu_only_d;
                g_draft_model = llama_model_load_from_file(draftReqPath.c_str(), dmp);
                if (!g_draft_model) {
                    g_draft_state.store(3, std::memory_order_relaxed);
                    volt_set_draft_diag("model_load_fail");
                } else if (!volt_check_draft_vocab_compat(g_model, g_draft_model)) {
                    volt_free_draft_locked();
                    g_draft_state.store(2, std::memory_order_relaxed);
                    volt_set_draft_diag("vocab_mismatch");
                } else if (llama_model_n_params(g_draft_model) * 2 > llama_model_n_params(g_model)) {
                    volt_free_draft_locked();
                    g_draft_state.store(6, std::memory_order_relaxed);
                    volt_set_draft_diag("dft_too_large");
                } else {
                    const int dDecodeThreads = volt_recommended_decode_threads(safeThreads);
                    const int dCtxSize = std::min(safeCtx, 8192);
                    auto makeDraftCtx = [&](ggml_type tk, ggml_type tv, enum llama_flash_attn_type fa, uint32_t rsSeq) {
                        auto cp = llama_context_default_params();
                        cp.n_ctx = dCtxSize;
                        cp.n_batch = 256;
                        cp.n_ubatch = 128;
                        cp.n_threads = dDecodeThreads;
                        cp.n_threads_batch = safeThreads;
                        cp.type_k = tk;
                        cp.type_v = tv;
                        cp.offload_kqv = false;
                        cp.flash_attn_type = fa;
                        cp.no_perf = true;
                        cp.abort_callback = volt_abort_cb;
                        cp.abort_callback_data = nullptr;
                        volt_try_enable_n_rs_seq(cp, rsSeq);
                        return cp;
                    };
                    const uint32_t rsTiers[] = {16u, 12u, 8u, 0u};
                    for (uint32_t tier : rsTiers) {
                        auto dcp = makeDraftCtx(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO, tier);
                        g_draft_ctx = llama_init_from_model(g_draft_model, dcp);
                        if (g_draft_ctx) break;
                    }
                    if (!g_draft_ctx) {
                        auto dcp2 = makeDraftCtx(GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED, 8u);
                        g_draft_ctx = llama_init_from_model(g_draft_model, dcp2);
                    }
                    if (!g_draft_ctx) {
                        volt_free_draft_locked();
                        g_draft_state.store(3, std::memory_order_relaxed);
                        volt_set_draft_diag("ctx_init_fail");
                    } else {
                        g_draft_loaded_path = draftReqPath;
                        g_draft_state.store(1, std::memory_order_relaxed);
                        volt_set_draft_diag("");
                    }
                }
            } catch (...) {
                volt_free_draft_locked();
                g_draft_state.store(3, std::memory_order_relaxed);
            }
        }
    } else {
        g_draft_state.store(0, std::memory_order_relaxed);
    }

    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeUnloadModel(JNIEnv*, jobject) {
    g_stop = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx);
    if (g_mtmd) { mtmd_free(g_mtmd); g_mtmd = nullptr; }
    volt_free_draft_locked();
    if (g_ctx) {
        g_cached_tokens.clear();
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_lastMtmdErr.clear();
    g_last_ngram_drafted.store(0, std::memory_order_relaxed);
    g_last_ngram_accepted.store(0, std::memory_order_relaxed);
    g_last_ngram_state.store(-1, std::memory_order_relaxed);
    g_draft_state.store(0, std::memory_order_relaxed);
    g_draft_drafted.store(0, std::memory_order_relaxed);
    g_draft_accepted.store(0, std::memory_order_relaxed);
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
    if (!g_model || !g_ctx) {
        jclass eCls = env->GetObjectClass(thiz);
        jmethodID eOnTok = env->GetMethodID(eCls, "onNativeToken", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(eCls);
        if (!env->ExceptionCheck() && eOnTok) {
            std::string why = volt_get_last_load_error();
            std::string msg = why.empty()
                ? "[Модель не загружена в RAM — выбери её сверху]"
                : ("[Модель не загружена: " + why + "]");
            jstring jm = env->NewStringUTF(msg.c_str());
            if (jm) {
                env->CallVoidMethod(thiz, eOnTok, jm);
                env->DeleteLocalRef(jm);
                if (env->ExceptionCheck()) env->ExceptionClear();
            }
        } else if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        return;
    }

    jclass cls = env->GetObjectClass(thiz);
    jmethodID onToken = env->GetMethodID(cls, "onNativeToken", "(Ljava/lang/String;)V");
    jmethodID onStats = env->GetMethodID(cls, "onNativeStats", "(IDDILjava/lang/String;)V");
    env->DeleteLocalRef(cls);
    if (env->ExceptionCheck() || !onToken || !onStats) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return;
    }

    std::string utf8Pending;
    auto emitRawUtf8 = [&](const std::string& txt) -> bool {
        if (txt.empty()) return true;
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        jstring jp = volt_new_jstring_utf8(env, txt);
        if (!jp) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return false;
        }
        env->CallVoidMethod(thiz, onToken, jp);
        env->DeleteLocalRef(jp);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        return true;
    };
    auto emitText = [&](const std::string& txt) -> bool {
        if (txt.empty()) return true;
        utf8Pending += txt;
        const size_t ready = volt_utf8_complete_len(utf8Pending);
        if (ready == 0) return true;
        std::string chunk = utf8Pending.substr(0, ready);
        utf8Pending.erase(0, ready);
        return emitRawUtf8(chunk);
    };
    auto flushUtf8Pending = [&]() {
        if (!utf8Pending.empty()) {
            std::string tail = std::move(utf8Pending);
            utf8Pending.clear();
            emitRawUtf8(tail);
        }
    };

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
                if (g_lastMtmdErr.empty()) g_lastMtmdErr = "не удалось прочитать буфер изображения";
            } else {
                mtmd_bitmap* bmp = mtmd_bitmap_init((uint32_t)imgW, (uint32_t)imgH, (const unsigned char*)rgbPtr);
                env->ReleaseByteArrayElements(jrgbBytes, rgbPtr, JNI_ABORT);

                if (bmp == nullptr) {
                    visionState = -3;
                    if (g_lastMtmdErr.empty()) g_lastMtmdErr = "не удалось создать mtmd_bitmap";
                } else {
                    g_lastMtmdErr.clear();
                    const std::string imgMarker = "\x01VOLT_IMG_SLOT\x01";
                    std::string markedHistory = userHistory;
                    size_t pos = markedHistory.rfind("<|im_start|>user\n");
                    if (pos != std::string::npos) {
                        markedHistory.insert(pos + std::strlen("<|im_start|>user\n"), imgMarker + "\n");
                    } else {
                        markedHistory = imgMarker + "\n" + markedHistory;
                    }
                    std::string fullVisionPrompt = applyNativeChatTemplate(g_model, sysStr, markedHistory);
                    size_t mPos = fullVisionPrompt.find(imgMarker);
                    std::string prefix;
                    std::string suffix;
                    if (mPos != std::string::npos) {
                        prefix = fullVisionPrompt.substr(0, mPos);
                        suffix = fullVisionPrompt.substr(mPos + imgMarker.size());
                    } else {
                        prefix = fullVisionPrompt;
                        suffix = "";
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
                        if (g_lastMtmdErr.empty()) g_lastMtmdErr = "mtmd_tokenize failed (" + std::to_string(tokRes) + ")";
                    } else {
                        llama_pos new_n_past = 0;
                        int evalRes = mtmd_helper_eval_chunks(g_mtmd, g_ctx, chunks, 0, 0, 256, true, &new_n_past);
                        if (evalRes != 0) {
                            visionState = -20 - evalRes;
                            if (g_lastMtmdErr.empty()) g_lastMtmdErr = "mtmd_eval failed (" + std::to_string(evalRes) + ")";
                        } else {
                            visionState = 1;
                        }
                    }
                    mtmd_input_chunks_free(chunks);
                    mtmd_bitmap_free(bmp);
                }
            }
        }

        if (visionState < 0) {
            auto t_err = std::chrono::steady_clock::now();
            double total_sec = std::chrono::duration<double>(t_err - t_start).count();
            std::string errMsg = g_lastMtmdErr.empty() ? "ошибка обработки изображения" : g_lastMtmdErr;
            emitText("[Ошибка Vision: " + errMsg + "]");
            jstring jerr = env->NewStringUTF(errMsg.c_str());
            if (jerr) {
                env->CallVoidMethod(thiz, onStats, 0, 0.0, total_sec, visionState, jerr);
                env->DeleteLocalRef(jerr);
                if (env->ExceptionCheck()) env->ExceptionClear();
            }
            return;
        }
    }

    const bool isVisionTurn = (visionState == 1);
    if (!isVisionTurn) {
        std::string fullPrompt = applyNativeChatTemplate(g_model, sysStr, userHistory);
        std::vector<llama_token> tokens(fullPrompt.size() + 64);
        const bool addSpecial = !volt_prompt_starts_with_bos(vocab, fullPrompt);
        int n_tok = llama_tokenize(vocab, fullPrompt.c_str(), fullPrompt.size(), tokens.data(), tokens.size(), addSpecial, true);
        if (n_tok <= 0) {
            emitText("[Ошибка токенизации промпта]");
            jstring jerr = env->NewStringUTF("tokenize failed");
            env->CallVoidMethod(thiz, onStats, 0, 0.0, 0.0, visionState, jerr);
            env->DeleteLocalRef(jerr);
            return;
        }
        tokens.resize(n_tok);

        int maxPromptTokens = std::max(128, g_active_ctx - 128);
        if ((int)tokens.size() > maxPromptTokens) {
            tokens.erase(tokens.begin(), tokens.end() - maxPromptTokens);
        }

        size_t common = 0;
        while (common < g_cached_tokens.size() && common < tokens.size() && g_cached_tokens[common] == tokens[common]) {
            common++;
        }
        if (common == tokens.size() && common > 0) common--;

        int cacheResetCode = 0; // 0=hit, 1=cold, 2=seqrm_fail
        auto* mem = llama_get_memory(g_ctx);
        if (common == 0) {
            cacheResetCode = 1;
            llama_memory_clear(mem, true);
            g_cached_tokens.clear();
        } else if (common < g_cached_tokens.size()) {
            if (!llama_memory_seq_rm(mem, 0, (llama_pos)common, -1)) {
                cacheResetCode = 2;
                llama_memory_clear(mem, true);
                g_cached_tokens.clear();
                common = 0;
            } else {
                g_cached_tokens.resize(common);
            }
        }

        const auto t_prefill_start = std::chrono::steady_clock::now();
        const std::string activeBackend = volt_get_active_backend();
        const bool isHybridTgtPf = llama_model_is_recurrent(g_model) || llama_model_is_hybrid(g_model);
        const int chunkSize = (activeBackend.find("Vulkan") != std::string::npos) ? 32 : (isHybridTgtPf ? 256 : 512);
        for (int offset = (int)common; offset < (int)tokens.size(); offset += chunkSize) {
            if (g_stop) {
                llama_memory_seq_rm(mem, 0, (llama_pos)g_cached_tokens.size(), -1);
                return;
            }
            int cur = std::min(chunkSize, (int)tokens.size() - offset);
            int decRes = llama_decode(g_ctx, llama_batch_get_one(tokens.data() + offset, cur));
            if (decRes != 0 && !g_stop && cur > 64) {
                // Retry transient alloc/slot failures (code 1/2) in smaller 64-token micro-chunks
                int subDone = 0;
                int subRes = 0;
                while (subDone < cur && !g_stop) {
                    int sc = std::min(64, cur - subDone);
                    subRes = llama_decode(g_ctx, llama_batch_get_one(tokens.data() + offset + subDone, sc));
                    if (subRes != 0) break;
                    g_cached_tokens.insert(g_cached_tokens.end(),
                                           tokens.begin() + offset + subDone,
                                           tokens.begin() + offset + subDone + sc);
                    subDone += sc;
                }
                if (subRes == 0 && !g_stop) {
                    continue;
                }
                decRes = subRes;
            }
            if (decRes != 0) {
                const bool wasStopped = g_stop.load(std::memory_order_relaxed);
                llama_memory_clear(mem, true);
                g_cached_tokens.clear();
                emitText("[Ошибка prefill на " + activeBackend + ", код " + std::to_string(decRes) + (wasStopped ? " (stop)" : "") + "]");
                jstring jerr = env->NewStringUTF(wasStopped ? "prefill stopped" : "prefill decode failed");
                if (jerr) {
                    env->CallVoidMethod(thiz, onStats, 0, 0.0, 0.0, visionState, jerr);
                    env->DeleteLocalRef(jerr);
                    if (env->ExceptionCheck()) env->ExceptionClear();
                }
                return;
            }
            g_cached_tokens.insert(g_cached_tokens.end(), tokens.begin() + offset, tokens.begin() + offset + cur);
        }
        const int prefillMs = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_prefill_start).count();
        g_last_prompt_toks.store((int)tokens.size(), std::memory_order_relaxed);
        g_last_cached_toks.store((int)common, std::memory_order_relaxed);
        g_last_prefill_ms.store(prefillMs, std::memory_order_relaxed);
        g_last_cache_reset.store(cacheResetCode, std::memory_order_relaxed);
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(64));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(g_ctx))), 64, 1.10f, 0.05f, 0.35f));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(volt_next_seed()));

    int generated = 0;
    int sampled_total = 0;
    int limit = maxTokens > 0 ? maxTokens : 8192;
    llama_token prev_id = -1;
    int same_tok_count = 0;
    int hidden_tok_count = 0;
    bool inBoxTag = false;
    std::string tail_buf;

    auto* mem = llama_get_memory(g_ctx);
    const int nVocab = llama_vocab_n_tokens(vocab);
    const bool isHybridOrRec = llama_model_is_recurrent(g_model) || llama_model_is_hybrid(g_model);

    bool useDraft = false;
    auto* dftMem = (decltype(mem))nullptr;
    int dCtxLimit = 0;
    int draftPrefillMs = 0;
    if (g_draft_model && g_draft_ctx) {
        if (isVisionTurn) {
            g_draft_state.store(5, std::memory_order_relaxed);
            volt_set_draft_diag("vision");
        } else {
            llama_pos tgtMaxPos = llama_memory_seq_pos_max(mem, 0);
            dftMem = llama_get_memory(g_draft_ctx);
            dCtxLimit = (int)llama_n_ctx(g_draft_ctx);
            if (tgtMaxPos + 1 == (llama_pos)g_cached_tokens.size() &&
                (int)g_cached_tokens.size() + 12 <= dCtxLimit) {
                const auto t_dpf_start = std::chrono::steady_clock::now();
                size_t dCommon = 0;
                while (dCommon < g_draft_cached_tokens.size() && dCommon < g_cached_tokens.size() &&
                       g_draft_cached_tokens[dCommon] == g_cached_tokens[dCommon]) {
                    dCommon++;
                }
                bool dOk = true;
                int dFailRc = 0;
                if (dCommon == 0) {
                    llama_memory_clear(dftMem, true);
                    g_draft_cached_tokens.clear();
                } else if (dCommon < g_draft_cached_tokens.size()) {
                    if (!llama_memory_seq_rm(dftMem, 0, (llama_pos)dCommon, -1)) {
                        llama_memory_clear(dftMem, true);
                        g_draft_cached_tokens.clear();
                        dCommon = 0;
                    } else {
                        g_draft_cached_tokens.resize(dCommon);
                    }
                }
                const int dChunk = 256;
                for (int off = (int)dCommon; off < (int)g_cached_tokens.size(); off += dChunk) {
                    if (g_stop) { dOk = false; dFailRc = 2; break; }
                    int cur = std::min(dChunk, (int)g_cached_tokens.size() - off);
                    int drc = llama_decode(g_draft_ctx, llama_batch_get_one(g_cached_tokens.data() + off, cur));
                    if (drc != 0 && !g_stop && cur > 64) {
                        int sd = 0;
                        while (sd < cur && !g_stop) {
                            int sc = std::min(64, cur - sd);
                            drc = llama_decode(g_draft_ctx, llama_batch_get_one(g_cached_tokens.data() + off + sd, sc));
                            if (drc != 0) break;
                            g_draft_cached_tokens.insert(g_draft_cached_tokens.end(),
                                                         g_cached_tokens.begin() + off + sd,
                                                         g_cached_tokens.begin() + off + sd + sc);
                            sd += sc;
                        }
                        if (drc == 0 && !g_stop) continue;
                    }
                    if (drc != 0) {
                        dOk = false;
                        dFailRc = drc;
                        break;
                    }
                    g_draft_cached_tokens.insert(g_draft_cached_tokens.end(),
                                                 g_cached_tokens.begin() + off,
                                                 g_cached_tokens.begin() + off + cur);
                }
                draftPrefillMs = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_dpf_start).count();
                if (dOk) {
                    useDraft = true;
                    g_draft_state.store(1, std::memory_order_relaxed);
                    volt_set_draft_diag("");
                } else {
                    llama_memory_clear(dftMem, true);
                    g_draft_cached_tokens.clear();
                    g_draft_state.store(6, std::memory_order_relaxed);
                    volt_set_draft_diag("prefill_rc=" + std::to_string(dFailRc));
                }
            } else if (tgtMaxPos + 1 != (llama_pos)g_cached_tokens.size()) {
                g_draft_state.store(6, std::memory_order_relaxed);
                volt_set_draft_diag("pos_mismatch(" + std::to_string((int)tgtMaxPos + 1) + "!=" + std::to_string((int)g_cached_tokens.size()) + ")");
            } else {
                g_draft_state.store(6, std::memory_order_relaxed);
                volt_set_draft_diag("ctx_full(" + std::to_string((int)g_cached_tokens.size()) + "/" + std::to_string(dCtxLimit) + ")");
            }
        }
    }
    g_last_draft_prefill_ms.store(draftPrefillMs, std::memory_order_relaxed);
    // Start decode timer AFTER both target & draft prompt prefills complete.
    auto t_gen_start = std::chrono::steady_clock::now();

    const bool wantNgram = g_ngram_enabled.load(std::memory_order_relaxed);
    bool useNgram = false;
    if (useDraft) {
        // Draft model takes priority over N-gram on this turn
        g_last_ngram_state.store(6, std::memory_order_relaxed);
    } else if (!wantNgram) {
        g_last_ngram_state.store(0, std::memory_order_relaxed);
    } else if (isVisionTurn) {
        g_last_ngram_state.store(3, std::memory_order_relaxed);
    } else if (isHybridOrRec) {
        g_last_ngram_state.store(2, std::memory_order_relaxed);
    } else {
        llama_pos maxPos = llama_memory_seq_pos_max(mem, 0);
        if (maxPos + 1 == (llama_pos)g_cached_tokens.size()) {
            useNgram = true;
            g_last_ngram_state.store(1, std::memory_order_relaxed);
        } else {
            g_last_ngram_state.store(5, std::memory_order_relaxed);
        }
    }

    auto processToken = [&](llama_token id, int stepIdx) -> int {
        if (llama_vocab_is_eog(vocab, id)) return 1;

        if (id == prev_id) {
            same_tok_count++;
            if (same_tok_count >= 16) return 1;
        } else {
            same_tok_count = 0;
            prev_id = id;
        }

        char buf[256];
        std::string piece;
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            std::vector<char> bigBuf(-n);
            n = llama_token_to_piece(vocab, id, bigBuf.data(), (int)bigBuf.size(), 0, true);
            if (n > 0) piece.assign(bigBuf.data(), n);
        } else if (n > 0) {
            piece.assign(buf, n);
        }
        bool stopAfterDecode = false;

        if (n > 0) {
            const bool hasLt = (piece.find('<') != std::string::npos);
            if (hasLt && piece.find("<|thought>") != std::string::npos) {
                emitText("<think>");
                hidden_tok_count = 0;
            } else if (hasLt && piece.find("<thought|>") != std::string::npos) {
                emitText("</think>");
                hidden_tok_count = 0;
            } else if (hasLt && (
                       piece.find("<|im_") != std::string::npos ||
                       piece.find("<|endoftext|>") != std::string::npos ||
                       piece.find("<end_of_turn>") != std::string::npos ||
                       piece.find("<turn|>") != std::string::npos ||
                       piece.find("<|eot_id|>") != std::string::npos ||
                       piece.find("<|message_sep|>") != std::string::npos ||
                       piece.find("<|end|>") != std::string::npos ||
                       piece.find("</s>") != std::string::npos)) {
                if (generated > 0 || stepIdx >= 4) return 1;
                hidden_tok_count++;
            } else if (hasLt && piece.find("<|box_start|>") != std::string::npos) {
                inBoxTag = true;
                hidden_tok_count++;
            } else if (hasLt && piece.find("<|box_end|>") != std::string::npos) {
                inBoxTag = false;
                hidden_tok_count++;
            } else if (inBoxTag || (hasLt && (
                       piece.find("<|object_ref_") != std::string::npos ||
                       volt_is_special_tag_token(piece)))) {
                hidden_tok_count++;
            } else {
                hidden_tok_count = 0;
                generated++;
                if (!emitText(piece)) return 1;
                tail_buf += piece;
                if (tail_buf.size() > 64) tail_buf.erase(0, tail_buf.size() - 64);
                if (tail_buf.find("</search>") != std::string::npos) {
                    stopAfterDecode = true;
                }
            }
        } else {
            hidden_tok_count++;
        }

        if (hidden_tok_count >= 24 && (generated > 0 || stepIdx >= 24)) return 1;
        return stopAfterDecode ? 2 : 0;
    };

    constexpr int MAX_DRAFT = 5; // sweet spot for mobile CPU: 1 pending + up to 5 draft (max 6/pass)
    std::vector<llama_token> draft;
    draft.reserve(MAX_DRAFT);
    std::vector<llama_token> syncBuf;
    syncBuf.reserve(32);
    const bool isHybridDraft = g_draft_model && (llama_model_is_recurrent(g_draft_model) || llama_model_is_hybrid(g_draft_model));
    std::vector<uint8_t> draftSnapBuf;
    std::vector<llama_token> draftSnapTokens;
    bool hasDraftSnap = false;
    llama_pos n_past = (llama_pos)g_cached_tokens.size();
    int uncommitted_drafts = 0;
    int draftSource = 0; // 0=none, 1=ngram, 2=draft_model
    int curDraftMax = 3;
    int zeroStreak = 0;
    int ngram_drafted = 0;
    int ngram_accepted = 0;
    int dm_drafted = 0;
    int dm_accepted = 0;

    while (sampled_total < limit && !g_stop) {
        llama_token pending_tok = 0;
        bool has_pending = false;
        bool stopNow = false;
        int step_drafted = (int)draft.size();
        int step_accepted = 0;

        for (int i_dft = 0; i_dft <= (int)draft.size() && sampled_total < limit && !g_stop; ++i_dft) {
            llama_token id = llama_sampler_sample(smpl, g_ctx, draft.empty() ? -1 : i_dft);
            int rc = processToken(id, sampled_total);
            sampled_total++;
            if (rc == 1) {
                stopNow = true;
                break;
            }
            if (i_dft < (int)draft.size() && id == draft[i_dft]) {
                if (!isVisionTurn) {
                    g_cached_tokens.push_back(id);
                    n_past++;
                }
                uncommitted_drafts--;
                step_accepted++;
                if (draftSource == 2) dm_accepted++;
                else if (draftSource == 1) ngram_accepted++;
                if (rc == 2) {
                    stopNow = true;
                    break;
                }
                continue;
            }
            pending_tok = id;
            has_pending = true;
            if (rc == 2) {
                stopNow = true;
            }
            break;
        }

        if (draftSource == 2 && step_drafted > 0) {
            if (step_accepted == step_drafted) {
                zeroStreak = 0;
                curDraftMax = std::min(MAX_DRAFT, curDraftMax + 1);
            } else if (step_accepted == 0) {
                zeroStreak++;
                if (zeroStreak >= 2) {
                    curDraftMax = std::max(2, curDraftMax - 1);
                    zeroStreak = 0;
                }
            } else {
                zeroStreak = 0;
            }
        }

        if (stopNow || sampled_total >= limit || g_stop || !has_pending) {
            break;
        }

        if (!isVisionTurn && uncommitted_drafts > 0) {
            if (!llama_memory_seq_rm(mem, 0, n_past, -1)) {
                if (useDraft) {
                    useDraft = false;
                    g_draft_state.store(6, std::memory_order_relaxed);
                    volt_set_draft_diag("tgt_seqrm@" + std::to_string((int)n_past));
                }
                if (useNgram) {
                    useNgram = false;
                    g_last_ngram_state.store(4, std::memory_order_relaxed);
                }
                llama_memory_clear(mem, true);
                g_cached_tokens.clear();
                uncommitted_drafts = 0;
                emitText("\n\n*(⏹ Остановка: ошибка отката кэша — n_past=" + std::to_string((int)n_past) + ")*");
                break;
            }
            uncommitted_drafts = 0;
        }

        draft.clear();
        draftSource = 0;
        if (useDraft) {
            size_t dCommon = 0;
            while (dCommon < g_draft_cached_tokens.size() && dCommon < g_cached_tokens.size() &&
                   g_draft_cached_tokens[dCommon] == g_cached_tokens[dCommon]) {
                dCommon++;
            }
            bool dOk = true;
            std::string dFailWhy;
            if (dCommon < g_draft_cached_tokens.size()) {
                if (!llama_memory_seq_rm(dftMem, 0, (llama_pos)dCommon, -1)) {
                    // Hybrid SSM/DeltaNet fallback: restore exact committed snapshot saved before draft steps
                    bool prefixOk = hasDraftSnap && !draftSnapBuf.empty() && draftSnapTokens.size() <= g_cached_tokens.size();
                    if (prefixOk) {
                        for (size_t pi = 0; pi < draftSnapTokens.size(); ++pi) {
                            if (draftSnapTokens[pi] != g_cached_tokens[pi]) { prefixOk = false; break; }
                        }
                    }
                    if (prefixOk && llama_state_seq_set_data(g_draft_ctx, draftSnapBuf.data(), draftSnapBuf.size(), 0) > 0) {
                        g_draft_cached_tokens = draftSnapTokens;
                        dCommon = draftSnapTokens.size();
                    } else {
                        dOk = false;
                        dFailWhy = "dft_seqrm@" + std::to_string((int)dCommon) + "/" + std::to_string((int)g_draft_cached_tokens.size());
                    }
                } else {
                    g_draft_cached_tokens.resize(dCommon);
                }
            }
            if (dOk) {
                syncBuf.clear();
                for (size_t s = dCommon; s < g_cached_tokens.size(); ++s) syncBuf.push_back(g_cached_tokens[s]);
                syncBuf.push_back(pending_tok);
                if ((int)g_draft_cached_tokens.size() + (int)syncBuf.size() + MAX_DRAFT + 4 > dCtxLimit) {
                    dOk = false;
                    dFailWhy = "ctx_full(" + std::to_string((int)g_draft_cached_tokens.size()) + "/" + std::to_string(dCtxLimit) + ")";
                } else {
                    const int dChunk = 256;
                    for (int off = 0; off < (int)syncBuf.size(); off += dChunk) {
                        int cur = std::min(dChunk, (int)syncBuf.size() - off);
                        int src = llama_decode(g_draft_ctx, llama_batch_get_one(syncBuf.data() + off, cur));
                        if (src != 0) {
                            dOk = false;
                            dFailWhy = "sync_rc=" + std::to_string(src);
                            break;
                        }
                        g_draft_cached_tokens.insert(g_draft_cached_tokens.end(),
                                                     syncBuf.begin() + off,
                                                     syncBuf.begin() + off + cur);
                    }
                }
            }
            if (dOk) {
                if (isHybridDraft) {
                    try {
                        const size_t snapSz = llama_state_seq_get_size(g_draft_ctx, 0);
                        if (snapSz > 0 && snapSz <= 32u * 1024u * 1024u) {
                            draftSnapBuf.resize(snapSz);
                            const size_t got = llama_state_seq_get_data(g_draft_ctx, draftSnapBuf.data(), snapSz, 0);
                            if (got > 0) {
                                draftSnapBuf.resize(got);
                                draftSnapTokens = g_draft_cached_tokens;
                                hasDraftSnap = true;
                            } else {
                                hasDraftSnap = false;
                            }
                        } else {
                            hasDraftSnap = false;
                        }
                    } catch (...) {
                        draftSnapBuf.clear();
                        draftSnapBuf.shrink_to_fit();
                        hasDraftSnap = false;
                    }
                }
                int maxDraft = std::min(curDraftMax, std::min(
                    std::max(0, g_active_ctx - (int)n_past - 4),
                    std::max(0, dCtxLimit - (int)g_draft_cached_tokens.size() - 4)));
                for (int k = 0; k < maxDraft && !g_stop; ++k) {
                    const float* dLogits = llama_get_logits_ith(g_draft_ctx, -1);
                    if (!dLogits) break;
                    llama_token dTok = volt_argmax_logits(dLogits, nVocab);
                    if (llama_vocab_is_eog(vocab, dTok)) break;
                    draft.push_back(dTok);
                    if (k + 1 < maxDraft) {
                        int krc = llama_decode(g_draft_ctx, llama_batch_get_one(&dTok, 1));
                        if (krc != 0) {
                            dOk = false;
                            dFailWhy = "step_rc=" + std::to_string(krc) + "@k" + std::to_string(k);
                            break;
                        }
                        g_draft_cached_tokens.push_back(dTok);
                    }
                }
                if (dOk && !draft.empty()) {
                    draftSource = 2;
                }
            }
            if (!dOk) {
                useDraft = false;
                draft.clear();
                draftSource = 0;
                g_draft_state.store(6, std::memory_order_relaxed);
                volt_set_draft_diag(dFailWhy.empty() ? "runtime_err" : dFailWhy);
                llama_memory_clear(dftMem, true);
                g_draft_cached_tokens.clear();
            }
        } else if (useNgram) {
            int maxDraft = std::min(4, std::max(0, g_active_ctx - (int)n_past - 4));
            volt_ngram_draft(g_cached_tokens, pending_tok, vocab, maxDraft, draft);
            if (!draft.empty()) draftSource = 1;
        }

        int n_draft = (int)draft.size();
        int decRes = 0;
        if (n_draft == 0) {
            decRes = llama_decode(g_ctx, llama_batch_get_one(&pending_tok, 1));
        } else {
            const int n_tok_batch = 1 + n_draft;
            llama_token b_tok[1 + MAX_DRAFT];
            llama_pos b_pos[1 + MAX_DRAFT];
            int32_t b_nseq[1 + MAX_DRAFT];
            llama_seq_id b_seq_val[1 + MAX_DRAFT];
            llama_seq_id* b_seq_ptr[1 + MAX_DRAFT];
            int8_t b_logits[1 + MAX_DRAFT];
            for (int j = 0; j < n_tok_batch; ++j) {
                b_tok[j] = (j == 0) ? pending_tok : draft[j - 1];
                b_pos[j] = n_past + j;
                b_nseq[j] = 1;
                b_seq_val[j] = 0;
                b_seq_ptr[j] = &b_seq_val[j];
                b_logits[j] = 1;
            }
            llama_batch batch = {};
            batch.n_tokens = n_tok_batch;
            batch.token = b_tok;
            batch.embd = nullptr;
            batch.pos = b_pos;
            batch.n_seq_id = b_nseq;
            batch.seq_id = b_seq_ptr;
            batch.logits = b_logits;
            decRes = llama_decode(g_ctx, batch);
            if (decRes != 0 && !g_stop) {
                // Retry single pending token solo so speculative verify error doesn't truncate answer
                if (!isVisionTurn && llama_memory_seq_rm(mem, 0, n_past, -1)) {
                    if (useDraft) {
                        useDraft = false;
                        g_draft_state.store(6, std::memory_order_relaxed);
                        volt_set_draft_diag("verify_rc=" + std::to_string(decRes));
                    }
                    draft.clear();
                    n_draft = 0;
                    draftSource = 0;
                    decRes = llama_decode(g_ctx, llama_batch_get_one(&pending_tok, 1));
                }
            }
        }

        if (decRes != 0) {
            const bool wasStopped = g_stop.load(std::memory_order_relaxed);
            if (!isVisionTurn && n_draft > 0) {
                if (!llama_memory_seq_rm(mem, 0, n_past, -1)) {
                    llama_memory_clear(mem, true);
                    g_cached_tokens.clear();
                }
            }
            if (!wasStopped) {
                const bool ctxFull = ((int)n_past + 16 >= g_active_ctx);
                emitText("\n\n*(⏹ Остановка: " +
                    std::string(ctxFull ? "контекст заполнен" : "decode rc=" + std::to_string(decRes)) +
                    " [" + std::to_string((int)n_past) + "/" + std::to_string(g_active_ctx) + "])*");
            }
            draft.clear();
            uncommitted_drafts = 0;
            break;
        }

        if (!isVisionTurn) {
            g_cached_tokens.push_back(pending_tok);
            n_past++;
        }
        uncommitted_drafts = n_draft;
        if (draftSource == 2) dm_drafted += n_draft;
        else if (draftSource == 1) ngram_drafted += n_draft;
    }

    if (!isVisionTurn && uncommitted_drafts > 0) {
        if (!llama_memory_seq_rm(mem, 0, n_past, -1)) {
            llama_memory_clear(mem, true);
            g_cached_tokens.clear();
        }
    }

    g_last_ngram_drafted.store(ngram_drafted, std::memory_order_relaxed);
    g_last_ngram_accepted.store(ngram_accepted, std::memory_order_relaxed);
    g_draft_drafted.store(dm_drafted, std::memory_order_relaxed);
    g_draft_accepted.store(dm_accepted, std::memory_order_relaxed);

    auto t_end = std::chrono::steady_clock::now();
    double gen_sec = std::chrono::duration<double>(t_end - t_gen_start).count();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double tps = gen_sec > 0.01 ? (generated / gen_sec) : 0.0;

    flushUtf8Pending();
    jstring jerr = volt_new_jstring_utf8(env, g_lastMtmdErr);
    if (jerr) {
        env->CallVoidMethod(thiz, onStats, generated, tps, total_sec, visionState, jerr);
        env->DeleteLocalRef(jerr);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }
    llama_sampler_free(smpl);
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeSetNgramEnabled(JNIEnv*, jobject, jboolean enabled) {
    g_ngram_enabled.store(enabled == JNI_TRUE, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeSetKvCacheMode(JNIEnv*, jobject, jint mode) {
    int safe = (mode >= 0 && mode <= 2) ? (int)mode : 0;
    g_kv_cache_mode.store(safe, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeSetDraftModelPath(JNIEnv* env, jobject, jstring jpath) {
    std::string p;
    if (jpath != nullptr) {
        const char* raw = env->GetStringUTFChars(jpath, nullptr);
        if (raw) {
            p.assign(raw);
            env->ReleaseStringUTFChars(jpath, raw);
        }
    }
    std::lock_guard<std::mutex> lk(g_draft_path_mtx);
    g_draft_requested_path = p;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_voltage_ai_MainActivity_nativeGetLastNgramStats(JNIEnv* env, jobject) {
    const bool enabled = g_ngram_enabled.load(std::memory_order_relaxed);
    int st = g_last_ngram_state.load(std::memory_order_relaxed);
    int d = g_last_ngram_drafted.load(std::memory_order_relaxed);
    int a = g_last_ngram_accepted.load(std::memory_order_relaxed);
    int pTok = g_last_prompt_toks.load(std::memory_order_relaxed);
    int cTok = g_last_cached_toks.load(std::memory_order_relaxed);
    int pfMs = g_last_prefill_ms.load(std::memory_order_relaxed);
    int cReset = g_last_cache_reset.load(std::memory_order_relaxed);
    int dst = g_draft_state.load(std::memory_order_relaxed);
    int dd = g_draft_drafted.load(std::memory_order_relaxed);
    int da = g_draft_accepted.load(std::memory_order_relaxed);
    int dpfMs = g_last_draft_prefill_ms.load(std::memory_order_relaxed);
    const char* reason = "";
    if (!enabled) reason = "off";
    else if (st == 6) reason = "draft_active";
    else if (st == 2) reason = "hybrid";
    else if (st == 3) reason = "vision";
    else if (st == 4) reason = "seqrm";
    else if (st == 5) reason = "pos";
    else if (st <= 0) reason = "ready";
    const char* dReason = "";
    if (dst == 0) dReason = "off";
    else if (dst == 1) dReason = "active";
    else if (dst == 2) dReason = "vocab";
    else if (dst == 3) dReason = "load";
    else if (dst == 4) dReason = "hybrid_no_rs";
    else if (dst == 5) dReason = "vision";
    else if (dst == 6) dReason = "runtime";
    std::string dDiag = volt_get_draft_diag();
    for (char& ch : dDiag) {
        if (ch == '"' || ch == '\\' || ch == '\n' || ch == '\r') ch = '_';
    }
    if (dDiag.size() > 64) dDiag.resize(64);
    char buf[544];
    std::snprintf(buf, sizeof(buf),
                  "{\"enabled\":%s,\"state\":%d,\"drafted\":%d,\"accepted\":%d,\"reason\":\"%s\","
                  "\"promptToks\":%d,\"cachedToks\":%d,\"prefillMs\":%d,\"cacheReset\":%d,"
                  "\"draftState\":%d,\"draftDrafted\":%d,\"draftAccepted\":%d,\"draftReason\":\"%s\",\"draftPrefillMs\":%d,\"draftDiag\":\"%s\"}",
                  enabled ? "true" : "false", st, d, a, reason, pTok, cTok, pfMs, cReset, dst, dd, da, dReason, dpfMs, dDiag.c_str());
    return env->NewStringUTF(buf);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_voltage_ai_MainActivity_nativeGetBackendInfo(JNIEnv* env, jobject) {
    std::string backend = volt_get_active_backend();
    return env->NewStringUTF(backend.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_voltage_ai_MainActivity_nativeGetLastLoadError(JNIEnv* env, jobject) {
    std::string err = volt_get_last_load_error();
    return env->NewStringUTF(err.c_str());
}

// === SANDBOX SLOT B (Secondary CPU model for true 2-AI conversations) ===
static llama_model* g_model_b = nullptr;
static llama_context* g_ctx_b = nullptr;
static std::vector<llama_token> g_cached_tokens_b;
static std::atomic<bool> g_stop_b{false};
static std::mutex g_llama_mtx_b;
static std::mutex g_err_mtx_b;
static std::string g_last_load_error_b;
static int g_active_ctx_b = 2048;

static bool volt_abort_cb_b(void*) { return g_stop_b.load(std::memory_order_relaxed); }

static void volt_set_last_load_error_b(const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_err_mtx_b);
    g_last_load_error_b = msg;
}

static std::string volt_get_last_load_error_b() {
    std::lock_guard<std::mutex> lk(g_err_mtx_b);
    return g_last_load_error_b;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_voltage_ai_MainActivity_nativeLoadModelB(
    JNIEnv* env, jobject, jstring jpath, jint threads, jint nCtx
) {
    g_stop_b = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx_b);

    if (g_ctx_b) {
        g_cached_tokens_b.clear();
        llama_free(g_ctx_b);
        g_ctx_b = nullptr;
    }
    if (g_model_b) {
        llama_model_free(g_model_b);
        g_model_b = nullptr;
    }
    if (!jpath) {
        volt_set_last_load_error_b("пустой путь к модели B");
        return JNI_FALSE;
    }
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    if (!path) {
        volt_set_last_load_error_b("ошибка чтения пути к модели B");
        return JNI_FALSE;
    }

    int safeCtx = (nCtx >= 512 && nCtx <= 8192) ? (int)nCtx : 2048;
    int safeThreads = std::max(1, std::min((int)threads, 6));
    g_active_ctx_b = safeCtx;

    try {
        if (!g_backend_inited) {
            llama_backend_init();
            g_backend_inited = true;
        }
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        ggml_backend_dev_t cpu_only[2] = { cpu_dev, nullptr };
        if (cpu_dev) mp.devices = cpu_only;
        g_model_b = llama_model_load_from_file(path, mp);
        if (g_model_b) {
            const bool isHybrid = llama_model_is_recurrent(g_model_b) || llama_model_is_hybrid(g_model_b);
            const int decodeThreads = volt_recommended_decode_threads(safeThreads);
            auto makeCp = [&](ggml_type tk, ggml_type tv, enum llama_flash_attn_type fa) {
                auto cp = llama_context_default_params();
                cp.n_ctx = safeCtx;
                cp.n_batch = isHybrid ? 256 : 512;
                cp.n_ubatch = isHybrid ? 128 : 256;
                cp.n_threads = decodeThreads;
                cp.n_threads_batch = safeThreads;
                cp.type_k = tk;
                cp.type_v = tv;
                cp.offload_kqv = false;
                cp.flash_attn_type = fa;
                cp.no_perf = true;
                cp.abort_callback = volt_abort_cb_b;
                cp.abort_callback_data = nullptr;
                return cp;
            };
            auto cpQ = makeCp(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_AUTO);
            g_ctx_b = llama_init_from_model(g_model_b, cpQ);
            if (!g_ctx_b) {
                auto cpF = makeCp(GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_DISABLED);
                g_ctx_b = llama_init_from_model(g_model_b, cpF);
            }
        }
    } catch (...) {
        if (g_ctx_b) { llama_free(g_ctx_b); g_ctx_b = nullptr; }
        if (g_model_b) { llama_model_free(g_model_b); g_model_b = nullptr; }
        volt_set_last_load_error_b("C++ исключение при загрузке модели B");
    }

    env->ReleaseStringUTFChars(jpath, path);
    if (!g_model_b || !g_ctx_b) {
        if (g_ctx_b) { llama_free(g_ctx_b); g_ctx_b = nullptr; }
        if (g_model_b) { llama_model_free(g_model_b); g_model_b = nullptr; }
        if (volt_get_last_load_error_b().empty()) {
            volt_set_last_load_error_b("не удалось загрузить модель B (мало RAM или битый файл)");
        }
        return JNI_FALSE;
    }
    volt_set_last_load_error_b("");
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeUnloadModelB(JNIEnv*, jobject) {
    g_stop_b = true;
    std::lock_guard<std::mutex> lock(g_llama_mtx_b);
    if (g_ctx_b) {
        g_cached_tokens_b.clear();
        llama_free(g_ctx_b);
        g_ctx_b = nullptr;
    }
    if (g_model_b) {
        llama_model_free(g_model_b);
        g_model_b = nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeStopB(JNIEnv*, jobject) {
    g_stop_b = true;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_voltage_ai_MainActivity_nativeGetLastLoadErrorB(JNIEnv* env, jobject) {
    std::string err = volt_get_last_load_error_b();
    return volt_new_jstring_utf8(env, err);
}

extern "C" JNIEXPORT void JNICALL
Java_com_voltage_ai_MainActivity_nativeGenerateB(
    JNIEnv* env, jobject thiz, jstring jprompt, jstring jsysPrompt,
    jfloat temp, jfloat topP, jint maxTokens
) {
    g_stop_b = false;
    std::lock_guard<std::mutex> lock(g_llama_mtx_b);

    jclass cls = env->GetObjectClass(thiz);
    jmethodID onTokenB = env->GetMethodID(cls, "onNativeTokenB", "(Ljava/lang/String;)V");
    jmethodID onStatsB = env->GetMethodID(cls, "onNativeStatsB", "(IDDLjava/lang/String;)V");
    env->DeleteLocalRef(cls);
    if (env->ExceptionCheck() || !onTokenB || !onStatsB) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return;
    }

    auto emitStatsB = [&](int toks, double tps, double totalSec, const std::string& reason) {
        jstring jr = volt_new_jstring_utf8(env, reason);
        if (jr) {
            env->CallVoidMethod(thiz, onStatsB, toks, tps, totalSec, jr);
            env->DeleteLocalRef(jr);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
    };

    if (!g_model_b || !g_ctx_b) {
        emitStatsB(0, 0.0, 0.0, "no_model_b");
        return;
    }

    std::string utf8Pending;
    auto emitRaw = [&](const std::string& txt) -> bool {
        if (txt.empty()) return true;
        if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
        jstring jp = volt_new_jstring_utf8(env, txt);
        if (!jp) { if (env->ExceptionCheck()) env->ExceptionClear(); return false; }
        env->CallVoidMethod(thiz, onTokenB, jp);
        env->DeleteLocalRef(jp);
        if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
        return true;
    };
    auto emitText = [&](const std::string& txt) -> bool {
        if (txt.empty()) return true;
        utf8Pending += txt;
        size_t ready = volt_utf8_complete_len(utf8Pending);
        if (ready == 0) return true;
        std::string chunk = utf8Pending.substr(0, ready);
        utf8Pending.erase(0, ready);
        return emitRaw(chunk);
    };

    const char* raw = jprompt ? env->GetStringUTFChars(jprompt, nullptr) : nullptr;
    const char* sysRaw = jsysPrompt ? env->GetStringUTFChars(jsysPrompt, nullptr) : nullptr;
    std::string sysStr = (sysRaw && sysRaw[0] != '\0') ? std::string(sysRaw) : "Ты ассистент Volt AI (Модель B).";
    std::string userHistory(raw ? raw : "");
    if (raw) env->ReleaseStringUTFChars(jprompt, raw);
    if (sysRaw) env->ReleaseStringUTFChars(jsysPrompt, sysRaw);

    const auto t_start = std::chrono::steady_clock::now();
    const llama_vocab* vocab = llama_model_get_vocab(g_model_b);
    std::string fullPrompt = applyNativeChatTemplate(g_model_b, sysStr, userHistory);
    std::vector<llama_token> tokens(fullPrompt.size() + 64);
    const bool addSpecial = !volt_prompt_starts_with_bos(vocab, fullPrompt);
    int n_tok = llama_tokenize(vocab, fullPrompt.c_str(), fullPrompt.size(), tokens.data(), tokens.size(), addSpecial, true);
    if (n_tok <= 0) {
        emitStatsB(0, 0.0, 0.0, "tokenize_fail");
        return;
    }
    tokens.resize(n_tok);

    int maxPromptTokens = std::max(128, g_active_ctx_b - 128);
    if ((int)tokens.size() > maxPromptTokens) {
        tokens.erase(tokens.begin(), tokens.end() - maxPromptTokens);
    }

    size_t common = 0;
    while (common < g_cached_tokens_b.size() && common < tokens.size() && g_cached_tokens_b[common] == tokens[common]) {
        common++;
    }
    if (common == tokens.size() && common > 0) common--;

    auto* mem = llama_get_memory(g_ctx_b);
    if (common == 0) {
        llama_memory_clear(mem, true);
        g_cached_tokens_b.clear();
    } else if (common < g_cached_tokens_b.size()) {
        if (!llama_memory_seq_rm(mem, 0, (llama_pos)common, -1)) {
            llama_memory_clear(mem, true);
            g_cached_tokens_b.clear();
            common = 0;
        } else {
            g_cached_tokens_b.resize(common);
        }
    }

    const bool isHybrid = llama_model_is_recurrent(g_model_b) || llama_model_is_hybrid(g_model_b);
    const int chunkSize = isHybrid ? 256 : 512;
    for (int off = (int)common; off < (int)tokens.size(); off += chunkSize) {
        if (g_stop_b) {
            llama_memory_seq_rm(mem, 0, (llama_pos)g_cached_tokens_b.size(), -1);
            emitStatsB(0, 0.0, 0.0, "stopped");
            return;
        }
        int cur = std::min(chunkSize, (int)tokens.size() - off);
        int rc = llama_decode(g_ctx_b, llama_batch_get_one(tokens.data() + off, cur));
        if (rc != 0) {
            llama_memory_clear(mem, true);
            g_cached_tokens_b.clear();
            emitStatsB(0, 0.0, 0.0, "prefill_rc=" + std::to_string(rc));
            return;
        }
        g_cached_tokens_b.insert(g_cached_tokens_b.end(), tokens.begin() + off, tokens.begin() + off + cur);
    }

    auto t_gen_start = std::chrono::steady_clock::now();
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(64));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.10f, 0.05f, 0.35f));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(volt_next_seed()));

    int generated = 0;
    int limit = maxTokens > 0 ? (int)maxTokens : 1024;
    llama_token prev_id = -1;
    int same_tok_count = 0;
    int hidden_tok_count = 0;
    std::string stopReason = "max_tok";

    for (int step = 0; step < limit; ++step) {
        if (g_stop_b) { stopReason = "stopped"; break; }
        llama_token id = llama_sampler_sample(smpl, g_ctx_b, -1);
        if (llama_vocab_is_eog(vocab, id)) { stopReason = "eos"; break; }
        if (id == prev_id) {
            same_tok_count++;
            if (same_tok_count >= 16) { stopReason = "same_tok"; break; }
        } else {
            same_tok_count = 0;
            prev_id = id;
        }
        char buf[256];
        std::string piece;
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            std::vector<char> big(-n);
            n = llama_token_to_piece(vocab, id, big.data(), (int)big.size(), 0, true);
            if (n > 0) piece.assign(big.data(), n);
        } else if (n > 0) {
            piece.assign(buf, n);
        }
        if (n > 0) {
            const bool hasLt = (piece.find('<') != std::string::npos);
            if (hasLt && (
                piece.find("<|im_") != std::string::npos ||
                piece.find("<|endoftext|>") != std::string::npos ||
                piece.find("<end_of_turn>") != std::string::npos ||
                piece.find("<turn|>") != std::string::npos ||
                piece.find("<|eot_id|>") != std::string::npos ||
                piece.find("<|message_sep|>") != std::string::npos ||
                piece.find("<|end|>") != std::string::npos ||
                piece.find("</s>") != std::string::npos)) {
                if (generated > 0 || step >= 4) { stopReason = "special_tag"; break; }
                hidden_tok_count++;
            } else if (hasLt && volt_is_special_tag_token(piece)) {
                hidden_tok_count++;
            } else {
                hidden_tok_count = 0;
                generated++;
                if (!emitText(piece)) { stopReason = "emit_err"; break; }
            }
        } else {
            hidden_tok_count++;
        }
        if (hidden_tok_count >= 24 && (generated > 0 || step >= 24)) { stopReason = "hidden_tok"; break; }

        int drc = llama_decode(g_ctx_b, llama_batch_get_one(&id, 1));
        if (drc != 0) {
            stopReason = ((int)g_cached_tokens_b.size() + 8 >= g_active_ctx_b) ? "ctx_full" : ("decode_rc=" + std::to_string(drc));
            break;
        }
        g_cached_tokens_b.push_back(id);
    }

    if (!utf8Pending.empty()) {
        std::string tail = std::move(utf8Pending);
        utf8Pending.clear();
        emitRaw(tail);
    }
    auto t_end = std::chrono::steady_clock::now();
    double gen_sec = std::chrono::duration<double>(t_end - t_gen_start).count();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double tps = gen_sec > 0.01 ? (generated / gen_sec) : 0.0;
    llama_sampler_free(smpl);
    emitStatsB(generated, tps, total_sec, stopReason);
}

