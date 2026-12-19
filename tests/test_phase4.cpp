#include "metal_lm/c_api.h"
#include "metal_lm/engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

void test_kv_prefix_reuse_equivalence(metal_lm::Engine& engine) {
    // Turn 1 + Turn 2 on persistent Session (should reuse KV prefix)
    auto sess_cached = engine.create_session(512);

    std::vector<metal_lm::ChatMessage> hist = {
        {"system", "You are a concise assistant."},
        {"user", "Remember the secret code word: ALBATROSS. Reply OK."},
    };
    const std::string p1 = engine.format_chat(hist, true);

    metal_lm::GenerationOptions opts;
    opts.max_tokens = 24;
    opts.sampling.temperature = 0.0f;

    std::string r1;
    auto st1 = sess_cached->generate(p1, opts, [&](std::string_view s, uint32_t) {
        r1.append(s);
        return true;
    });
    CHECK(st1.cached_prefix_tokens == 0);
    CHECK(st1.prefill_tokens == st1.prompt_tokens);
    CHECK(st1.generated_tokens > 0);

    // Turn 2: append assistant reply + follow-up question
    hist.push_back({"assistant", r1});
    hist.push_back({"user", "What was the secret code word?"});
    const std::string p2 = engine.format_chat(hist, true);

    std::string r2_cached;
    auto st2_cached = sess_cached->generate(p2, opts, [&](std::string_view s, uint32_t) {
        r2_cached.append(s);
        return true;
    });

    // Must reuse all Turn 1 prompt + generated tokens!
    CHECK(st2_cached.cached_prefix_tokens == st1.prompt_tokens + st1.generated_tokens);
    CHECK(st2_cached.prefill_tokens == st2_cached.prompt_tokens - st2_cached.cached_prefix_tokens);
    CHECK(r2_cached.find("ALBATROSS") != std::string::npos);

    // Compare first-token logits after split-prefix prefill vs fresh single-shot prefill
    // (must match to > 0.9999 cosine similarity and identical top-1 token!)
    auto ids_p2 = engine.tokenizer().encode(p2, /*parse_special=*/true);
    auto kv_split = engine.model().create_kv_cache(512);
    const size_t split_at = st2_cached.cached_prefix_tokens;
    engine.model().forward(std::span<const uint32_t>(ids_p2.data(), split_at), kv_split);
    engine.model().forward(
        std::span<const uint32_t>(ids_p2.data() + split_at, ids_p2.size() - split_at), kv_split);
    std::vector<float> logits_split(engine.model().logits().begin(), engine.model().logits().end());

    auto kv_full = engine.model().create_kv_cache(512);
    engine.model().forward(ids_p2, kv_full);
    std::vector<float> logits_full(engine.model().logits().begin(), engine.model().logits().end());

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < logits_split.size(); ++i) {
        dot += double(logits_split[i]) * double(logits_full[i]);
        n1 += double(logits_split[i]) * double(logits_split[i]);
        n2 += double(logits_full[i]) * double(logits_full[i]);
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    metal_lm::Sampler greedy;
    CHECK(greedy.sample(logits_split) == greedy.sample(logits_full));
    CHECK(cos_sim > 0.9999);

    std::printf("[PASS] test_kv_prefix_reuse_equivalence (reused %u/%u tok, logits cos=%.7f, reply=\"%s\")\n",
                st2_cached.cached_prefix_tokens, st2_cached.prompt_tokens, cos_sim, r2_cached.c_str());
}

void test_stop_sequences_and_cancel(metal_lm::Engine& engine) {
    auto sess = engine.create_session(512);
    const std::string prompt = engine.format_chat(
        {
            {"system", "You are a helpful assistant."},
            {"user", "Count from 1 to 5 as a numbered list: 1. one, 2. two, etc."},
        },
        true);

    // Stop sequence test: stop before "3."
    metal_lm::GenerationOptions opts;
    opts.max_tokens = 64;
    opts.sampling.temperature = 0.0f;
    opts.stop_sequences = {"3."};

    std::string out;
    auto st = sess->generate(prompt, opts, [&](std::string_view s, uint32_t) {
        out.append(s);
        return true;
    });
    CHECK(st.stop_reason == metal_lm::StopReason::StopSequence);
    CHECK(out.find("3.") == std::string::npos);
    CHECK(out.find("1.") != std::string::npos);
    std::printf("[PASS] test_stop_sequences (stopped cleanly before '3.', %u tok)\n",
                st.generated_tokens);

    // Cancellation test: stop after 5 tokens via callback returning false
    sess->reset();
    CHECK(sess->cached_token_count() == 0);

    opts.stop_sequences.clear();
    uint32_t count = 0;
    auto st_cancel = sess->generate(prompt, opts, [&](std::string_view, uint32_t) {
        ++count;
        return count < 5;
    });
    CHECK(st_cancel.stop_reason == metal_lm::StopReason::Cancelled);
    CHECK(st_cancel.generated_tokens == 5);
    std::printf("[PASS] test_cancellation (cancelled cleanly at %u tokens)\n",
                st_cancel.generated_tokens);
}

void test_c_abi(const std::string& model_dir) {
    MetalLMEngine* eng = metal_lm_engine_load(model_dir.c_str());
    CHECK(eng != nullptr);

    MetalLMEngineInfo info{};
    CHECK(metal_lm_engine_get_info(eng, &info) == 0);
    CHECK(std::string(info.model_type) == "qwen2");
    CHECK(std::string(info.chat_template) == "chatml");
    CHECK(info.num_hidden_layers == 24);

    MetalLMChatMessage msgs[2] = {
        {"system", "Be concise."},
        {"user", "Say hello in one word."},
    };
    int64_t need = metal_lm_engine_format_chat(eng, msgs, 2, 1, nullptr, 0);
    CHECK(need > 0);
    std::string formatted(static_cast<size_t>(need), '\0');
    CHECK(metal_lm_engine_format_chat(eng, msgs, 2, 1, formatted.data(), formatted.size() + 1) == need);

    MetalLMSession* sess = metal_lm_session_create(eng, 512);
    CHECK(sess != nullptr);
    CHECK(metal_lm_session_kv_bytes(sess) > 0);

    MetalLMGenOptions opts{};
    metal_lm_gen_options_default(&opts);
    opts.max_tokens = 16;

    struct CallbackCtx {
        std::string out;
        uint32_t tel_events = 0;
        MetalLMTelemetry last_tel{};
    } ctx;

    auto cb = [](const char* text, size_t len, uint32_t, void* ud) -> int {
        static_cast<CallbackCtx*>(ud)->out.append(text, len);
        return 1;
    };
    auto tel_cb = [](const MetalLMTelemetry* tel, void* ud) {
        auto* c = static_cast<CallbackCtx*>(ud);
        c->tel_events++;
        c->last_tel = *tel;
    };

    MetalLMGenStats stats{};
    CHECK(metal_lm_session_generate_ex(sess, formatted.c_str(), &opts, cb, tel_cb, &ctx, &stats) == 0);
    CHECK(stats.generated_tokens > 0);
    CHECK(!ctx.out.empty());
    CHECK(metal_lm_session_cached_tokens(sess) >= stats.prompt_tokens);
    CHECK(ctx.tel_events >= 2);
    CHECK(ctx.last_tel.metal_allocated_bytes > 0);
    CHECK(ctx.last_tel.metal_max_working_set_bytes > 0);
    CHECK(ctx.last_tel.process_footprint_bytes > 0);
    CHECK(ctx.last_tel.ttft_ms > 0.0);

    MetalLMTelemetry idle_tel{};
    CHECK(metal_lm_session_get_telemetry(sess, &idle_tel) == 0);
    CHECK(idle_tel.kv_used_tokens == metal_lm_session_cached_tokens(sess));
    CHECK(idle_tel.metal_allocated_bytes > 0);

    metal_lm_session_reset(sess);
    CHECK(metal_lm_session_cached_tokens(sess) == 0);

    metal_lm_session_free(sess);
    metal_lm_engine_free(eng);
    std::printf("[PASS] test_c_abi (output: \"%s\", %u tok, %u tel_events, metal=%.1f MB, rss=%.1f MB, stop=%s)\n",
                ctx.out.c_str(), stats.generated_tokens, ctx.tel_events,
                static_cast<double>(ctx.last_tel.metal_allocated_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ctx.last_tel.process_footprint_bytes) / (1024.0 * 1024.0),
                stats.stop_reason);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string model_dir =
            (argc >= 2) ? argv[1] : "models/Qwen2.5-0.5B-Instruct";
        if (!std::filesystem::exists(model_dir + "/config.json")) {
            std::printf("[SKIP] Phase 4 tests (model dir not found: %s)\n", model_dir.c_str());
            return 0;
        }

        auto engine = metal_lm::Engine::load(model_dir);
        CHECK(engine->info().chat_template == metal_lm::ChatTemplate::ChatML);

        test_kv_prefix_reuse_equivalence(*engine);
        test_stop_sequences_and_cancel(*engine);
        engine.reset();

        test_c_abi(model_dir);

        std::printf("All Phase 4 C++ & C-ABI tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
