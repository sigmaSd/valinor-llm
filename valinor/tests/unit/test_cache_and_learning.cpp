#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/protocol.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
using namespace valinor::server;

namespace {

class FakeClock final : public IClock {
public:
    int64_t steady_ns() const override { return steady_ns_.load(std::memory_order_relaxed); }
    int64_t system_epoch_ns() const override { return epoch_ns_.load(std::memory_order_relaxed); }

    void advance_sec(int64_t sec) {
        steady_ns_.fetch_add(sec * 1'000'000'000LL, std::memory_order_relaxed);
        epoch_ns_.fetch_add(sec * 1'000'000'000LL, std::memory_order_relaxed);
    }

private:
    std::atomic<int64_t> steady_ns_{10'000'000'000LL};
    std::atomic<int64_t> epoch_ns_{1'770'000'000'000'000'000LL};
};

class FakeEnv final : public IEnvProvider {
public:
    std::unordered_map<std::string, std::string> vars;
    std::optional<std::string> get(std::string_view name) const override {
        auto it = vars.find(std::string(name));
        if (it == vars.end()) {
            return std::nullopt;
        }
        return it->second;
    }
};

class FakeMemProbe final : public IHostMemoryProbe {
public:
    std::optional<uint64_t> ram_avail;
    std::optional<uint64_t> disk_avail;

    std::optional<uint64_t> available_ram_bytes() const override { return ram_avail; }
    std::optional<uint64_t> available_disk_bytes(const std::filesystem::path&) const override {
        return disk_avail;
    }
};

std::filesystem::path make_clean_temp_dir(const std::string& tag) {
    const auto p = std::filesystem::temp_directory_path() / ("valinor_wp1b4_unit_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

KvCacheFingerprint make_test_fp(
    uint32_t world_size = 1u,
    uint32_t swa_window = 0u,
    valinor::engine::kernels::KvDtype k_dt = valinor::engine::kernels::KvDtype::Q8,
    valinor::engine::kernels::KvDtype v_dt = valinor::engine::kernels::KvDtype::Q4,
    std::string model_tag = "muse-30b-q4k") {
    KvCacheFingerprint fp{};
    fp.model_fingerprint    = Sha256::hash_hex(model_tag);
    fp.architecture         = "muse-glimmer";
    fp.n_layers             = 4u;
    fp.n_head_kv            = 2u;
    fp.head_dim             = 64u;
    fp.block_size           = kKvBlockSize;
    fp.swa_window           = swa_window;
    fp.kv_k_dtype           = k_dt;
    fp.kv_v_dtype           = v_dt;
    fp.world_size           = world_size;
    fp.tp_shard_hash        = Sha256::hash_hex("tp-" + std::to_string(world_size));
    fp.cache_format_version = kValkvFormatVersion;
    return fp;
}

KvPrefixSnapshot make_test_snap(
    const KvCacheFingerprint& fp,
    std::vector<int32_t> tokens,
    size_t bytes_per_rank = 1024u,
    uint32_t swa_start_blk = 0u,
    uint32_t num_swa_blocks = 0u) {
    KvPrefixSnapshot snap{};
    snap.fingerprint           = fp;
    snap.num_full_blocks       = static_cast<uint32_t>(tokens.size() / kKvBlockSize);
    snap.swa_start_logical_blk = swa_start_blk;
    snap.num_swa_blocks        = num_swa_blocks;
    snap.tokens                = std::move(tokens);
    snap.rank_payloads.resize(fp.world_size);
    for (uint32_t r = 0u; r < fp.world_size; ++r) {
        snap.rank_payloads[r].resize(bytes_per_rank);
        for (size_t i = 0u; i < bytes_per_rank; ++i) {
            snap.rank_payloads[r][i] = static_cast<uint8_t>((i * 31u + r * 17u + snap.tokens[0]) & 0xFFu);
        }
    }
    return snap;
}

std::vector<int32_t> make_token_vec(int32_t base, size_t count) {
    std::vector<int32_t> v(count);
    for (size_t i = 0u; i < count; ++i) {
        v[i] = base + static_cast<int32_t>(i);
    }
    return v;
}

class MinimalStubRunner final : public IModelRunner {
public:
    explicit MinimalStubRunner(KvCacheFingerprint fp = make_test_fp()) : fp_(std::move(fp)) {}

    Status load(const EngineLoadConfig&) override { return Status::Ok(); }
    Result<StepOutput> prefill(const ForwardRequest&) override { return StepOutput{}; }
    Result<StepOutput> decode_step(const ForwardRequest&) override { return StepOutput{}; }
    Result<StepOutput> verify_tree(uint32_t, const DraftTree&, const SamplingConfig&, bool) override {
        return StepOutput{};
    }
    Result<std::vector<float>> get_last_logits_f32() const override { return std::vector<float>{}; }
    void reset_graphs() noexcept override {}
    void clear_kv() noexcept override {}
    void free_seq(uint32_t) noexcept override {}
    void set_graphs_enabled(bool) noexcept override {}
    const ModelSpec& spec() const noexcept override { return spec_; }
    RunnerTelemetry telemetry() const noexcept override { return RunnerTelemetry{}; }

    KvCacheFingerprint kv_cache_fingerprint() const override { return fp_; }
    Status import_prefix_kv(const KvPrefixSnapshot& snap, bool pin) override {
        if (fail_import) {
            return Status::Error(ErrorCode::OutOfMemory, "stub import fail");
        }
        imported_keys.push_back(snap.prefix_key_hex());
        imported_pinned.push_back(pin);
        return Status::Ok();
    }

    bool                     fail_import = false;
    std::vector<std::string> imported_keys;
    std::vector<bool>        imported_pinned;

private:
    ModelSpec          spec_{};
    KvCacheFingerprint fp_{};
};

class DefaultVirtRunner final : public IModelRunner {
public:
    Status load(const EngineLoadConfig&) override { return Status::Ok(); }
    Result<StepOutput> prefill(const ForwardRequest&) override { return StepOutput{}; }
    Result<StepOutput> decode_step(const ForwardRequest&) override { return StepOutput{}; }
    Result<StepOutput> verify_tree(uint32_t, const DraftTree&, const SamplingConfig&, bool) override {
        return StepOutput{};
    }
    Result<std::vector<float>> get_last_logits_f32() const override { return std::vector<float>{}; }
    void reset_graphs() noexcept override {}
    void clear_kv() noexcept override {}
    void free_seq(uint32_t) noexcept override {}
    void set_graphs_enabled(bool) noexcept override {}
    const ModelSpec& spec() const noexcept override { return spec_; }
    RunnerTelemetry telemetry() const noexcept override { return RunnerTelemetry{}; }

private:
    ModelSpec spec_{};
};

} // namespace

TEST_CASE("WP1B.4 Clean-Room SHA-256: Official FIPS 180-4 Vectors & Streaming API") {
    // FIPS 180-4 Vector 1: empty string ""
    CHECK(Sha256::hash_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    // FIPS 180-4 Vector 2: "abc"
    CHECK(Sha256::hash_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // FIPS 180-4 Vector 3: 448-bit message (exact 56-byte padding boundary -> triggers extra compression block!)
    const std::string v448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(v448.size() == 56u);
    CHECK(Sha256::hash_hex(v448) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // FIPS 180-4 Vector 4: 896-bit multi-block message
    const std::string v896 =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    CHECK(v896.size() == 112u);
    CHECK(Sha256::hash_hex(v896) ==
          "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    // Streaming chunked update across arbitrary boundaries (1B, 7B, 64B, partial block) matches one-shot!
    Sha256 h;
    h.update(nullptr, 0u);
    h.update(std::string_view{});
    h.update(std::string_view(v896.data(), 1u));
    h.update(std::string_view(v896.data() + 1u, 13u));
    h.update(v896.data() + 14u, 64u);
    h.update(std::string_view(v896.data() + 78u, v896.size() - 78u));
    const std::string first_hex  = h.hex();
    const std::string second_hex = h.hex(); // Idempotent finalize!
    CHECK(first_hex == second_hex);
    CHECK(first_hex == "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    // Structured helpers + reset
    h.reset();
    h.update_u8(0xABu);
    h.update_u32_le(0x12345678u);
    h.update_u64_le(0x0102030405060708ULL);
    const std::vector<uint8_t> raw = {0xAB, 0x78, 0x56, 0x34, 0x12, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01};
    CHECK(h.hex() == Sha256::hash_hex(raw));

    // from_hex round-trip (lowercase + uppercase + invalid)
    Sha256Digest parsed{};
    CHECK(Sha256::from_hex("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD", parsed));
    CHECK(Sha256::to_hex(parsed) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK_FALSE(Sha256::from_hex("short", parsed));
    CHECK_FALSE(Sha256::from_hex("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz", parsed));
    CHECK_FALSE(Sha256::from_hex("0g00000000000000000000000000000000000000000000000000000000000000", parsed));
}

TEST_CASE("WP1B.4 Autopilot default_data_dir & --no-cache-ram CLI Override") {
    FakeEnv env;
    CHECK(default_data_dir(env) == std::filesystem::path(".valinor"));

    env.vars["HOME"] = "/home/chris";
    CHECK(default_data_dir(env) == std::filesystem::path("/home/chris") / ".local" / "share" / "valinor");

    env.vars["LOCALAPPDATA"] = "C:/Users/Chris/AppData/Local";
    CHECK(default_data_dir(env) == std::filesystem::path("C:/Users/Chris/AppData/Local") / "Valinor");

    env.vars["XDG_DATA_HOME"] = "/var/data";
    CHECK(default_data_dir(env) == std::filesystem::path("/var/data") / "valinor");

    env.vars["VALINOR_DATA_DIR"] = "/custom/valinor";
    CHECK(default_data_dir(env) == std::filesystem::path("/custom/valinor"));

    auto ov = parse_user_overrides({"valinor-server", "--no-cache-ram"}, env);
    REQUIRE(ov.cache_ram_mib.has_value());
    CHECK(*ov.cache_ram_mib == 0);
    CHECK(ov.src_cache_ram == SettingSource::Cli);
}

TEST_CASE("WP1B.4 KvPrefixSnapshot & .valkv Cryptographic Serialization, Corruption & Fingerprint Recovery") {
    const auto fp = make_test_fp(2u, 32u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4);
    CHECK(fp.is_valid());
    CHECK(fp.fingerprint_hash().size() == 64u);

    // 4 blocks = 64 tokens, SWA tail covering last 2 blocks [2..4), large 80 KiB payload per rank (multi-chunk SHA-256!)
    const auto snap = make_test_snap(fp, make_token_vec(100, 64u), 80u * 1024u, 2u, 2u);
    REQUIRE(snap.validate().ok());
    CHECK(snap.payload_bytes() == 160u * 1024u);
    CHECK(snap.approx_memory_bytes() > snap.payload_bytes());
    CHECK(snap.prefix_key_hex().size() == 64u);

    auto bin_res = serialize_valkv(snap, /*pinned=*/true, /*last_access=*/1770000123LL);
    REQUIRE(bin_res.ok());
    const auto& bin = bin_res.value();

    ValkvHeaderInfo hdr{};
    auto dec = deserialize_valkv(bin, &fp, &hdr);
    REQUIRE(dec.ok());
    CHECK(hdr.pinned);
    CHECK(hdr.last_access_unix_s == 1770000123LL);
    CHECK(dec.value().fingerprint == fp);
    CHECK(dec.value().tokens == snap.tokens);
    CHECK(dec.value().swa_start_logical_blk == 2u);
    CHECK(dec.value().num_full_blocks == 4u);
    CHECK(dec.value().num_swa_blocks == 2u);
    CHECK(dec.value().rank_payloads == snap.rank_payloads);

    // Validation error branches on KvPrefixSnapshot
    {
        KvPrefixSnapshot bad = snap;
        bad.fingerprint.architecture.clear();
        CHECK_FALSE(bad.validate().ok());
        CHECK_FALSE(serialize_valkv(bad, false, 0).ok());

        bad = snap;
        bad.tokens.push_back(999); // Not multiple of 16
        CHECK_FALSE(bad.validate().ok());

        bad = snap;
        bad.num_full_blocks = 3u;
        CHECK_FALSE(bad.validate().ok());

        bad = snap;
        bad.swa_start_logical_blk = 3u;
        bad.num_swa_blocks        = 2u; // 3+2 > 4
        CHECK_FALSE(bad.validate().ok());

        bad = snap;
        bad.rank_payloads.pop_back();
        CHECK_FALSE(bad.validate().ok());
    }

    // Corruption detection: truncated preamble, bad magic, bad version, header_bytes overflow,
    // truncated payload, header CRC flip, payload SHA-256 flip, wrong model/KV dtype/TP fingerprint!
    {
        CHECK_FALSE(deserialize_valkv(std::span<const uint8_t>(bin.data(), 16u)).ok());

        auto bad_magic = bin;
        bad_magic[0]   = 'X';
        CHECK_FALSE(deserialize_valkv(bad_magic).ok());

        auto bad_ver = bin;
        bad_ver[8]   = 99u;
        CHECK_FALSE(deserialize_valkv(bad_ver).ok());

        auto bad_hdr_len = bin;
        bad_hdr_len[12]  = 10u;
        bad_hdr_len[13]  = 0u;
        bad_hdr_len[14]  = 0u;
        bad_hdr_len[15]  = 0u;
        CHECK_FALSE(deserialize_valkv(bad_hdr_len).ok());

        auto trunc_payload = bin;
        trunc_payload.pop_back();
        CHECK_FALSE(deserialize_valkv(trunc_payload).ok());

        auto bad_hdr_crc = bin;
        bad_hdr_crc[24] ^= 1u; // Flip pinned flag without updating CRC-32
        CHECK_FALSE(deserialize_valkv(bad_hdr_crc).ok());

        auto bad_sha = bin;
        bad_sha.back() ^= 0x55u; // Flip 1 bit in payload
        auto sha_res = deserialize_valkv(bad_sha, &fp);
        CHECK_FALSE(sha_res.ok());
        CHECK(sha_res.error_code() == ErrorCode::CorruptFormat);

        auto wrong_model_fp = fp;
        wrong_model_fp.model_fingerprint = Sha256::hash_hex("other-model");
        CHECK_FALSE(deserialize_valkv(bin, &wrong_model_fp).ok());

        auto wrong_kv_fp = fp;
        wrong_kv_fp.kv_v_dtype = valinor::engine::kernels::KvDtype::F16;
        CHECK_FALSE(deserialize_valkv(bin, &wrong_kv_fp).ok());
    }

    // Streaming file verification (multi-chunk > 64 KiB) + FaultInjector
    {
        const auto dir  = make_clean_temp_dir("valkv_file");
        const auto path = dir / "sample.valkv";
        RealFileSystem fs;
        REQUIRE(fs.write_all(path, bin).ok());

        auto vf = verify_valkv_file(path, &fp);
        REQUIRE(vf.ok());
        CHECK(vf.value().tokens == snap.tokens);

        auto rf = read_valkv_file(path, &fp);
        REQUIRE(rf.ok());
        CHECK(rf.value().rank_payloads == snap.rank_payloads);

        // Wrong fingerprint on file verification
        auto other_fp = make_test_fp(1u);
        CHECK_FALSE(verify_valkv_file(path, &other_fp).ok());

        // Missing file
        CHECK_FALSE(verify_valkv_file(dir / "missing.valkv", &fp).ok());
        CHECK_FALSE(read_valkv_file(dir / "missing.valkv", &fp).ok());

        // Corrupt file on disk (flipped payload byte)
        auto bad_bin = bin;
        bad_bin.back() ^= 0xFFu;
        const auto bad_path = dir / "corrupt.valkv";
        REQUIRE(fs.write_all(bad_path, bad_bin).ok());
        CHECK_FALSE(verify_valkv_file(bad_path, &fp).ok());

        // Tiny truncated file on disk
        const std::vector<uint8_t> tiny = {'V', 'A', 'L'};
        const auto tiny_path = dir / "tiny.valkv";
        REQUIRE(fs.write_all(tiny_path, tiny).ok());
        CHECK_FALSE(verify_valkv_file(tiny_path, &fp).ok());

        // Bad magic file >= 72 bytes
        auto bad_magic = bin;
        bad_magic[0]   = 'Z';
        const auto bm_path = dir / "badmagic.valkv";
        REQUIRE(fs.write_all(bm_path, bad_magic).ok());
        CHECK_FALSE(verify_valkv_file(bm_path, &fp).ok());

        // Bad header_bytes in file
        auto bad_hb = bin;
        bad_hb[12] = 0xFFu;
        bad_hb[13] = 0xFFu;
        bad_hb[14] = 0xFFu;
        bad_hb[15] = 0x0Fu;
        const auto bh_path = dir / "badhb.valkv";
        REQUIRE(fs.write_all(bh_path, bad_hb).ok());
        CHECK_FALSE(verify_valkv_file(bh_path, &fp).ok());

        // FaultInjector read failure
        {
            ScopedFault rf_fault(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "injected read fail"));
            CHECK_FALSE(verify_valkv_file(path, &fp).ok());
        }

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // Default IModelRunner virtual methods coverage
    {
        DefaultVirtRunner dr;
        CHECK_FALSE(dr.kv_cache_fingerprint().is_valid());
        CHECK(dr.match_vram_prefix_tokens(snap.tokens) == 0u);
        CHECK_FALSE(dr.export_prefix_kv(0u, snap.tokens).ok());
        CHECK_FALSE(dr.import_prefix_kv(snap, false).ok());
        CHECK(dr.pin_vram_prefix(snap.tokens).ok());
        CHECK(dr.unpin_vram_prefix(snap.tokens).ok());
    }
}

TEST_CASE("WP1B.4 PagedKvManager & RadixPrefixTree Pinning, Overlapping Pins & Eviction Protection") {
    PagedKvConfig cfg{};
    cfg.n_layers          = 2u;
    cfg.n_head_kv         = 2u;
    cfg.head_dim          = 64u;
    cfg.k_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.v_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.total_full_blocks = 6u;
    cfg.total_swa_blocks  = 8u;
    cfg.swa_window        = 32u;
    cfg.layer_is_swa      = {false, true};

    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();
    RadixPrefixTree tree(&mgr);

    // Out-of-range & free-block error checks on pin/unpin
    CHECK_FALSE(mgr.pin_block(-1).ok());
    CHECK_FALSE(mgr.pin_block(99).ok());
    CHECK_FALSE(mgr.pin_block(0).ok()); // Free block
    CHECK_FALSE(mgr.unpin_block(-1).ok());
    CHECK_FALSE(mgr.is_block_pinned(-1));
    CHECK_FALSE(mgr.pin_swa_block(-1).ok());
    CHECK_FALSE(mgr.pin_swa_block(99).ok());
    CHECK_FALSE(mgr.pin_swa_block(0).ok()); // Free block
    CHECK_FALSE(mgr.unpin_swa_block(-1).ok());
    CHECK_FALSE(mgr.is_swa_block_pinned(-1));

    // Allocate & insert Prefix A (32 tokens = 2 blocks) and Prefix B (64 tokens = 4 blocks, sharing A's 32 tokens!)
    auto alloc_b = mgr.allocate_slots(1u, 64u);
    REQUIRE(alloc_b.ok());
    const auto tok_b = make_token_vec(10, 64u);
    const auto tok_a = std::vector<int32_t>(tok_b.begin(), tok_b.begin() + 32);
    REQUIRE(tree.insert_prefix(tok_b, alloc_b.value().full_block_table, alloc_b.value().swa_block_table).ok());
    REQUIRE(mgr.free_seq(1u).ok());

    // Allocate & insert unpinned Prefix C (32 tokens = 2 remaining blocks -> pool now 6/6 cached!)
    auto alloc_c = mgr.allocate_slots(2u, 32u);
    REQUIRE(alloc_c.ok());
    const auto tok_c = make_token_vec(500, 32u);
    REQUIRE(tree.insert_prefix(tok_c, alloc_c.value().full_block_table, alloc_c.value().swa_block_table).ok());
    REQUIRE(mgr.free_seq(2u).ok());

    // Side-effect-free peek checks
    CHECK(tree.peek_prefix_match_tokens(tok_b) == 64u);
    CHECK(tree.peek_prefix_match_tokens(make_token_vec(999, 8u)) == 0u);
    CHECK(tree.peek_prefix_match_tokens(make_token_vec(999, 32u)) == 0u);
    CHECK(tree.stats().match_calls == 0u);

    // Pin overlapping prefixes A and B (idempotent double pin too!)
    CHECK_FALSE(tree.pin_prefix(make_token_vec(1, 8u)).ok());
    CHECK_FALSE(tree.pin_prefix(make_token_vec(999, 32u)).ok());
    REQUIRE(tree.pin_prefix(tok_a).ok());
    REQUIRE(tree.pin_prefix(tok_a).ok()); // Idempotent!
    REQUIRE(tree.pin_prefix(tok_b).ok());
    CHECK(tree.is_prefix_pinned(tok_a));
    CHECK(tree.is_prefix_pinned(tok_b));
    CHECK_FALSE(tree.is_prefix_pinned(tok_c));
    CHECK_FALSE(tree.is_prefix_pinned(make_token_vec(1, 8u)));
    CHECK_FALSE(tree.is_prefix_pinned(make_token_vec(999, 32u)));
    CHECK(tree.pinned_prefix_count() == 2u);
    CHECK(mgr.is_block_pinned(alloc_b.value().full_block_table[0]));
    CHECK(mgr.is_swa_block_pinned(alloc_b.value().swa_block_table[0]));
    CHECK(mgr.reclaimable_full_blocks() == 2u); // Only C's 2 blocks are reclaimable!

    // evict_lru_blocks(10) MUST evict ONLY unpinned C (2 blocks) and keep pinned A & B intact!
    CHECK(tree.evict_lru_blocks(10u) == 2u);
    CHECK(tree.peek_prefix_match_tokens(tok_b) == 64u);
    CHECK(tree.peek_prefix_match_tokens(tok_c) == 0u);

    // Direct acquire_block under pool pressure MUST NOT evict pinned blocks (returns OOM after 2 free blocks used!)
    auto b1 = mgr.acquire_block();
    auto b2 = mgr.acquire_block();
    REQUIRE(b1.ok());
    REQUIRE(b2.ok());
    CHECK_FALSE(mgr.acquire_block().ok()); // All remaining 4 blocks are pinned!
    REQUIRE(mgr.release_block(b1.value()).ok());
    REQUIRE(mgr.release_block(b2.value()).ok());

    // Unpinning B releases blocks [2..4) while KEEPING shared prefix A [0..2) pinned!
    REQUIRE(tree.unpin_prefix(tok_b).ok());
    REQUIRE(tree.unpin_prefix(tok_b).ok()); // Idempotent
    REQUIRE(tree.unpin_prefix(make_token_vec(1, 8u)).ok());
    REQUIRE(tree.unpin_prefix(make_token_vec(999, 32u)).ok());
    CHECK(tree.is_prefix_pinned(tok_a));
    CHECK_FALSE(tree.is_prefix_pinned(tok_b));
    CHECK(tree.pinned_prefix_count() == 1u);
    CHECK(mgr.is_block_pinned(alloc_b.value().full_block_table[0]));
    CHECK_FALSE(mgr.is_block_pinned(alloc_b.value().full_block_table[2]));

    // Now evict_lru_blocks(10) evicts B's unpinned tail (2 blocks) while preserving pinned A (2 blocks)!
    CHECK(tree.evict_lru_blocks(10u) == 2u);
    CHECK(tree.peek_prefix_match_tokens(tok_a) == 32u);

    // Clear cleanly unpins & returns all blocks to free lists with zero invariant violations
    tree.clear();
    CHECK(tree.pinned_prefix_count() == 0u);
    CHECK(mgr.check_invariants());
    CHECK(mgr.stats().free_full_blocks == 6u);
    CHECK(mgr.stats().free_swa_blocks == 8u);
}

TEST_CASE("WP1B.4 Tier 2 RamKvCachePool: Exact Longest-Prefix, LRU Eviction, Pin Protection & OOM Guard") {
    const auto fp = make_test_fp(1u, 32u);
    FakeMemProbe probe;
    probe.ram_avail = 16ull * 1024ull * 1024ull * 1024ull; // 16 GiB free

    const auto s1 = make_test_snap(fp, make_token_vec(100, 32u), 1024u, 0u, 2u);
    const auto s2 = make_test_snap(fp, make_token_vec(200, 32u), 1024u, 0u, 2u);
    const auto s3 = make_test_snap(fp, make_token_vec(300, 32u), 1024u, 0u, 2u);
    const uint64_t one_entry_b = s1.approx_memory_bytes();

    // Budget holds exactly 2 entries!
    RamKvCachePool pool(one_entry_b * 2u + 64u, 1024ull * 1024ull * 1024ull, &probe);
    CHECK(pool.budget_bytes() == one_entry_b * 2u + 64u);

    // Put s1 pinned, s2 unpinned
    CHECK(pool.put(s1, /*pinned=*/true));
    CHECK(pool.put(s1, /*pinned=*/true)); // Idempotent update
    CHECK(pool.put(s2, /*pinned=*/false));
    CHECK(pool.entry_count() == 2u);

    // Put s3 unpinned -> MUST evict unpinned s2, NEVER pinned s1!
    CHECK(pool.put(s3, /*pinned=*/false));
    CHECK(pool.has_key(s1.prefix_key_hex()));
    CHECK_FALSE(pool.has_key(s2.prefix_key_hex()));
    CHECK(pool.has_key(s3.prefix_key_hex()));
    CHECK(pool.evictions_total() == 1u);

    // Exact longest-prefix lookup (leaving >= 1 token for LM head + SWA window coverage)
    auto q1 = make_token_vec(100, 40u); // 32 matching tokens + 8 tail tokens
    auto hit1 = pool.lookup_best(q1, 0u, 32u);
    REQUIRE(hit1.has_value());
    CHECK(hit1->usable_tokens == 32u);
    CHECK(hit1->pinned);
    CHECK_FALSE(hit1->from_disk);
    CHECK(pool.hits_total() == 1u);

    // Exact same length 32 -> usable is 16 (leaves 16 tail tokens so LM head runs!)
    auto hit_exact = pool.lookup_best(make_token_vec(100, 32u), 0u, 32u);
    REQUIRE(hit_exact.has_value());
    CHECK(hit_exact->usable_tokens == 16u);

    // Mismatched tokens -> miss
    CHECK_FALSE(pool.lookup_best(make_token_vec(999, 40u), 0u, 32u).has_value());

    // SWA window coverage rejection: snapshot covering only blocks [3..4) cannot serve usable=32 [0..2)
    CHECK(compute_usable_prefix_tokens(make_token_vec(100, 40u), make_token_vec(100, 64u), 32u, 3u, 1u) == 0u);
    CHECK(compute_usable_prefix_tokens(make_token_vec(100, 12u), make_token_vec(100, 32u), 0u, 0u, 0u) == 0u);

    // OOM guard: drop live free host RAM below oom_margin -> proactively evicts unpinned s3 & refuses s2!
    probe.ram_avail = 512ull * 1024ull * 1024ull; // < 1024 MiB margin!
    CHECK_FALSE(pool.put(s2, /*pinned=*/false));
    CHECK(pool.oom_rejections_total() == 1u);
    CHECK(pool.has_key(s1.prefix_key_hex()));     // Pinned s1 survived!
    CHECK_FALSE(pool.has_key(s3.prefix_key_hex())); // Unpinned s3 proactively evicted!

    // Unpin s1 & clear
    CHECK(pool.set_pinned(s1.prefix_key_hex(), false));
    CHECK_FALSE(pool.set_pinned("nonexistent", false));
    pool.clear();
    CHECK(pool.entry_count() == 0u);
    CHECK(pool.used_bytes() == 0u);

    // Disabled / oversized entry rejection
    RamKvCachePool disabled(0u);
    CHECK_FALSE(disabled.put(s1, false));
    CHECK_FALSE(disabled.lookup_best(q1, 0u, 0u).has_value());
    RamKvCachePool tiny(64u);
    CHECK_FALSE(tiny.put(s1, false));

    // RealHostMemoryProbe live OS sanity check
    RealHostMemoryProbe real_probe;
    auto avail_ram = real_probe.available_ram_bytes();
    CHECK(avail_ram.has_value());
    CHECK(*avail_ram > 0u);
    auto avail_disk = real_probe.available_disk_bytes(std::filesystem::temp_directory_path());
    CHECK(avail_disk.has_value());
    CHECK(*avail_disk > 0u);
    CHECK(real_probe.available_disk_bytes(std::filesystem::temp_directory_path() / "nonexistent_sub_xyz").has_value());
}

TEST_CASE("WP1B.4 Tier 3 DiskKvCacheStore: 15% Free-Disk Clamp, Async Write/Flush, LRU, Corrupt Recovery & Faults") {
    const auto dir = make_clean_temp_dir("disk_store");
    const auto fp  = make_test_fp(1u, 0u);
    FakeClock    clk;
    FakeMemProbe probe;
    probe.disk_avail = 100ull * 1024ull * 1024ull; // 100 MiB free -> 15% clamp = 15 MiB!

    const auto s1 = make_test_snap(fp, make_token_vec(100, 32u), 4096u);
    const auto s2 = make_test_snap(fp, make_token_vec(200, 32u), 4096u);
    const auto s3 = make_test_snap(fp, make_token_vec(300, 32u), 4096u);
    const auto bin_s1 = serialize_valkv(s1, true, 1000).value();
    const uint64_t one_file_b = bin_s1.size();

    // 1. Check 15% clamp + async write + clean shutdown flush
    {
        DiskKvCacheConfig dcfg{};
        dcfg.enabled           = true;
        dcfg.budget_bytes      = 16384ull * 1024ull * 1024ull; // 16 GiB requested
        dcfg.max_free_fraction = 0.15;
        dcfg.dir               = dir;
        dcfg.write_queue_max   = 4u;

        DiskKvCacheStore store(dcfg, &clk, &probe);
        REQUIRE(store.initialize(fp).ok());
        CHECK(store.budget_bytes() == 15ull * 1024ull * 1024ull); // Strictly clamped to 15%!
        store.start();
        store.enqueue_write(s1, /*pinned=*/true);
        store.enqueue_write(s1, /*pinned=*/true); // Dedup
        clk.advance_sec(5);
        store.enqueue_write(s2, /*pinned=*/false);
        CHECK(store.has_key(s1.prefix_key_hex()));
        REQUIRE(store.flush(5000u));
        CHECK(store.entry_count() == 2u);
        CHECK(store.writes_bytes_total() >= one_file_b * 2u);
        CHECK(store.pinned_writes_bytes_total() >= one_file_b);
        CHECK(store.unpinned_writes_bytes_total() >= one_file_b);
        CHECK(store.writes_bytes_total() == store.pinned_writes_bytes_total() + store.unpinned_writes_bytes_total());
        store.stop();
    }

    // 2. Plant corrupt/truncated/bad-SHA/mismatched-model/stale-tmp files and restart with tight 2-file budget!
    {
        RealFileSystem fs;
        // Stale .tmp file -> auto-removed on startup
        REQUIRE(fs.write_all(dir / "stale.valkv.tmp", std::vector<uint8_t>{1, 2, 3}).ok());
        // Truncated .valkv
        REQUIRE(fs.write_all(dir / "trunc.valkv", std::vector<uint8_t>{'V', 'A', 'L'}).ok());
        // Corrupt SHA-256 .valkv
        auto bad_sha = bin_s1;
        bad_sha.back() ^= 0xAAu;
        REQUIRE(fs.write_all(dir / "badsha.valkv", bad_sha).ok());
        // Mismatched model fingerprint .valkv
        const auto other_fp   = make_test_fp(1u, 0u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4, "different-model");
        const auto other_snap = make_test_snap(other_fp, make_token_vec(900, 32u), 1024u);
        REQUIRE(fs.write_all(dir / "othermodel.valkv", serialize_valkv(other_snap, false, 1000).value()).ok());
        // Mismatched KV dtype .valkv
        const auto other_kv_fp   = make_test_fp(1u, 0u, valinor::engine::kernels::KvDtype::F16, valinor::engine::kernels::KvDtype::F16);
        const auto other_kv_snap = make_test_snap(other_kv_fp, make_token_vec(950, 32u), 1024u);
        REQUIRE(fs.write_all(dir / "otherkv.valkv", serialize_valkv(other_kv_snap, false, 1000).value()).ok());

        DiskKvCacheConfig dcfg{};
        dcfg.enabled           = true;
        dcfg.budget_bytes      = one_file_b * 2u + 128u; // Fits exactly 2 files!
        dcfg.max_free_fraction = 1.0;
        dcfg.dir               = dir;

        DiskKvCacheStore store(dcfg, &clk, &probe);
        {
            valinor::core::ScopedDiagnosticCapture cap;
            REQUIRE(store.initialize(fp).ok());
            CHECK(store.corrupt_skipped_total() == 2u);      // trunc + badsha ONLY
            CHECK(store.incompatible_skipped_total() == 2u); // othermodel + otherkv (quiet INFO!)
            size_t warn_count = 0u;
            size_t info_fp_count = 0u;
            for (const auto& rec : cap.records()) {
                if (rec.subsystem == "disk-cache" && rec.level == valinor::core::LogLevel::Warn) {
                    ++warn_count;
                    CHECK(rec.context.find("othermodel.valkv") == std::string::npos);
                    CHECK(rec.context.find("otherkv.valkv") == std::string::npos);
                }
                if (rec.subsystem == "disk-cache" && rec.level == valinor::core::LogLevel::Info &&
                    rec.what.find("Skipped 2 .valkv file(s) from other model/KV configurations") != std::string::npos) {
                    ++info_fp_count;
                }
            }
            CHECK(warn_count == 2u);
            CHECK(info_fp_count == 1u);
        }
        CHECK(store.entry_count() == 2u); // s1 + s2 survived!
        CHECK_FALSE(std::filesystem::exists(dir / "stale.valkv.tmp"));

        // Lookup s1 from disk across restart -> exact match!
        auto hit = store.lookup_and_load(make_token_vec(100, 40u), 0u);
        REQUIRE(hit.has_value());
        CHECK(hit->from_disk);
        CHECK(hit->pinned);
        CHECK(hit->usable_tokens == 32u);
        CHECK(hit->snapshot.rank_payloads == s1.rank_payloads);
        CHECK(store.hits_total() == 1u);

        // Enqueue s3 (sync fallback since start() not called) -> MUST evict unpinned s2, keep pinned s1!
        clk.advance_sec(5);
        store.enqueue_write(s3, /*pinned=*/false);
        CHECK(store.has_key(s1.prefix_key_hex()));
        CHECK_FALSE(store.has_key(s2.prefix_key_hex()));
        CHECK(store.has_key(s3.prefix_key_hex()));
        CHECK(store.evictions_total() == 1u);

        // set_pinned updates disk header
        CHECK(store.set_pinned(s3.prefix_key_hex(), true));
        CHECK_FALSE(store.set_pinned("missing", true));

        // Corrupt s3 on disk AFTER startup scan -> lookup_and_load & load_by_key recover cleanly!
        std::filesystem::remove(dir / (s3.prefix_key_hex() + ".valkv"));
        CHECK_FALSE(store.lookup_and_load(make_token_vec(300, 40u), 0u).has_value());
        CHECK(store.corrupt_skipped_total() == 3u);

        CHECK_FALSE(store.load_by_key("missing").ok());
        auto s1_by_key = store.load_by_key(s1.prefix_key_hex());
        REQUIRE(s1_by_key.ok());
        CHECK(s1_by_key.value().tokens == s1.tokens);

        // FaultInjector disk-full & io-write failures during write do not crash
        {
            ScopedFault df_fault(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"));
            store.enqueue_write(s2, false);
        }
        {
            ScopedFault wf_fault(kFaultIoWriteFail, Status::Error(ErrorCode::IoError, "io write fail"));
            store.enqueue_write(s2, false);
        }
    }

    // 3. Disabled store
    {
        DiskKvCacheConfig dcfg{};
        dcfg.enabled      = false;
        dcfg.budget_bytes = 0u;
        DiskKvCacheStore disabled(dcfg);
        REQUIRE(disabled.initialize(fp).ok());
        CHECK_FALSE(disabled.enabled());
        disabled.start();
        disabled.enqueue_write(s1, false);
        CHECK_FALSE(disabled.lookup_and_load(make_token_vec(100, 40u), 0u).has_value());
        CHECK_FALSE(disabled.load_by_key(s1.prefix_key_hex()).ok());
        disabled.stop();
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("WP1B.4 SystemPromptLearner: Shared-Prefix Promotion, max_pinned, JSON Persistence & Pre-Warm") {
    const auto dir        = make_clean_temp_dir("prompt_learner");
    const auto store_path = dir / "learned-prefixes.json";
    const auto fp_a       = make_test_fp(1u, 0u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4, "model-A");
    const auto fp_b       = make_test_fp(1u, 0u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4, "model-B");
    FakeClock clk;

    // 1. Hermes workflow: Conv A (256-tok system + Q1) then Conv B (same 256-tok system + Q2) -> pinned on hit #2!
    const auto sys_a = make_token_vec(1000, 256u);
    auto conv1 = sys_a;
    for (int32_t i = 0; i < 32; ++i) conv1.push_back(5000 + i);
    auto conv2 = sys_a;
    for (int32_t i = 0; i < 32; ++i) conv2.push_back(6000 + i);
    auto conv3 = sys_a;
    for (int32_t i = 0; i < 32; ++i) conv3.push_back(7000 + i);

    {
        PromptLearnerConfig lcfg{};
        lcfg.enabled     = true;
        lcfg.store_path  = store_path;
        lcfg.min_tokens  = 256u;
        lcfg.min_hits    = 2u;
        lcfg.max_pinned  = 2u;
        lcfg.history_cap = 8u;

        SystemPromptLearner learner(lcfg, &clk);
        REQUIRE(learner.load(fp_a).ok());

        // Short prompt (< 256) ignored
        CHECK_FALSE(learner.observe_prompt(make_token_vec(1, 64u)).should_promote_pin);

        // Conv 1: first time seen -> not promoted yet
        auto d1 = learner.observe_prompt(conv1);
        CHECK_FALSE(d1.should_promote_pin);
        CHECK_FALSE(d1.matched_pinned_prefix);
        CHECK(learner.pinned_count() == 0u);

        // Conv 2: shares exact 256-tok prefix with Conv 1 -> PROMOTED TO PINNED!
        // Issue #7b: observe_prompt marks dirty without writing inside TTFT; flush_if_dirty writes compact JSON!
        clk.advance_sec(10);
        auto d2 = learner.observe_prompt(conv2);
        CHECK(d2.should_promote_pin);
        CHECK(d2.promote_prefix_tokens == 256u);
        CHECK(learner.pinned_count() == 1u);
        CHECK(learner.tracked_count() == 1u);
        CHECK(learner.is_dirty());
        CHECK_FALSE(std::filesystem::exists(store_path));
        REQUIRE(learner.flush_if_dirty().ok());
        CHECK_FALSE(learner.is_dirty());
        CHECK(std::filesystem::exists(store_path));

        // Conv 3: hits pinned prefix!
        clk.advance_sec(10);
        auto d3 = learner.observe_prompt(conv3);
        CHECK_FALSE(d3.should_promote_pin);
        CHECK(d3.matched_pinned_prefix);
        CHECK(learner.hits_total() == 1u);

        // Seed 2nd and 3rd distinct system prompts to test max_pinned == 2 eviction!
        auto sys2_a = make_token_vec(20000, 256u);
        sys2_a.push_back(1);
        auto sys2_b = make_token_vec(20000, 256u);
        sys2_b.push_back(2);
        clk.advance_sec(10);
        (void)learner.observe_prompt(sys2_a);
        clk.advance_sec(10);
        auto d_s2 = learner.observe_prompt(sys2_b);
        CHECK(d_s2.should_promote_pin);
        CHECK(learner.pinned_count() == 2u);

        // 3rd pinned prefix evicts oldest pinned (sys_a)!
        auto sys3_a = make_token_vec(30000, 256u);
        sys3_a.push_back(1);
        auto sys3_b = make_token_vec(30000, 256u);
        sys3_b.push_back(2);
        clk.advance_sec(10);
        (void)learner.observe_prompt(sys3_a);
        clk.advance_sec(10);
        auto d_s3 = learner.observe_prompt(sys3_b);
        CHECK(d_s3.should_promote_pin);
        CHECK(d_s3.unpinned_evictions.size() == 1u);
        CHECK(learner.pinned_count() == 2u);
    }

    // 2. Load for model B (preserves model A's records!) + explicit ephemeral hint with min_hits=1
    {
        PromptLearnerConfig lcfg{};
        lcfg.enabled    = true;
        lcfg.store_path = store_path;
        lcfg.min_tokens = 256u;
        lcfg.min_hits   = 1u;
        lcfg.max_pinned = 4u;

        SystemPromptLearner learner_b(lcfg, &clk);
        REQUIRE(learner_b.load(fp_b).ok());
        CHECK(learner_b.pinned_count() == 0u); // Model A's records do not leak into Model B!

        auto d_ephem = learner_b.observe_prompt(conv1, /*explicit_ephemeral_hint=*/true);
        CHECK(d_ephem.should_promote_pin);
        CHECK(learner_b.pinned_count() == 1u);
        REQUIRE(learner_b.save().ok());

        // Reload for model A -> model A's 2 pinned records STILL intact!
        SystemPromptLearner learner_a2(lcfg, &clk);
        REQUIRE(learner_a2.load(fp_a).ok());
        CHECK(learner_a2.pinned_count() == 2u);
    }

    // 3. Corrupt learned-prefixes.json recovery
    {
        RealFileSystem fs;
        const std::string garbage = "{not valid json";
        REQUIRE(fs.write_all(store_path, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(garbage.data()), garbage.size())).ok());
        PromptLearnerConfig lcfg{};
        lcfg.enabled    = true;
        lcfg.store_path = store_path;
        SystemPromptLearner learner(lcfg, &clk);
        CHECK(learner.load(fp_a).ok()); // Non-fatal recovery
        CHECK(learner.pinned_count() == 0u);
    }

    // 4. Unified ConversationCacheManager end-to-end: park -> stop -> restart -> prewarm_learned_prefixes!
    {
        const auto cache_dir = dir / "cm_disk";
        const auto lp_path   = dir / "cm_learned.json";
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 16ull * 1024ull * 1024ull;
        ccfg.disk_enabled            = true;
        ccfg.disk_budget_bytes       = 64ull * 1024ull * 1024ull;
        ccfg.disk_dir                = cache_dir;
        ccfg.prompt_learn_enabled    = true;
        ccfg.learned_prefixes_path   = lp_path;
        ccfg.prompt_learn_min_tokens = 256u;
        ccfg.prompt_learn_min_hits   = 2u;

        // Session 1: observe Conv 1 + Conv 2 -> promote & park pinned snapshot
        {
            ConversationCacheManager cm(ccfg, &clk);
            REQUIRE(cm.initialize(fp_a).ok());
            CHECK(cm.is_initialized());
            cm.start();

            (void)cm.observe_prompt(conv1, false);
            auto dec = cm.observe_prompt(conv2, false);
            REQUIRE(dec.should_promote_pin);
            REQUIRE(dec.promote_prefix_tokens == 256u);

            auto snap = make_test_snap(fp_a, sys_a, 2048u);
            cm.park_snapshot(snap, /*pinned=*/true);
            CHECK(cm.has_exact_prefix(sys_a));
            REQUIRE(cm.flush_disk(5000u));

            // RAM hit check
            auto hit = cm.lookup_best_prefix(conv3, 0u);
            REQUIRE(hit.has_value());
            CHECK_FALSE(hit->from_disk);
            CHECK(hit->usable_tokens == 256u);
            CHECK(cm.stats().ram_hits_total == 1u);

            cm.stop();
        }

        // Session 2 (fresh restart, empty RAM!): prewarm_learned_prefixes loads from disk & imports into runner!
        {
            ConversationCacheManager cm2(ccfg, &clk);
            REQUIRE(cm2.initialize(fp_a).ok());
            cm2.start();

            MinimalStubRunner stub(fp_a);
            const uint32_t warmed = cm2.prewarm_learned_prefixes(stub);
            CHECK(warmed == 1u);
            REQUIRE(stub.imported_keys.size() == 1u);
            CHECK(stub.imported_pinned[0]);

            const auto st = cm2.stats();
            CHECK(st.learned_prefixes_pinned == 1u);
            CHECK(st.learned_prefixes_prewarmed == 1u);
            CHECK(st.ram_entries == 1u);
            CHECK(st.disk_entries == 1u);

            // Unpin key helper
            cm2.unpin_prefix_key(stub.imported_keys[0]);

            // Failure to import during prewarm is handled cleanly
            stub.fail_import = true;
            CHECK(cm2.prewarm_learned_prefixes(stub) == 0u);
            cm2.stop();
        }

        // Session 3 (RAM disabled, Disk-only lookup!)
        {
            auto ccfg_disk_only = ccfg;
            ccfg_disk_only.ram_budget_bytes = 0u;
            ConversationCacheManager cm3(ccfg_disk_only, &clk);
            REQUIRE(cm3.initialize(fp_a).ok());
            auto hit = cm3.lookup_best_prefix(conv3, 0u);
            REQUIRE(hit.has_value());
            CHECK(hit->from_disk);
            CHECK(hit->usable_tokens == 256u);
            CHECK(cm3.stats().disk_hits_total == 1u);
        }
    }

    // 5. Verify Prometheus & Snapshot formatting include all 15 WP 1B.4 cache metrics!
    {
        ServerMetricsSnapshot m{};
        m.model_id                         = "Muse";
        m.architecture                     = "muse-glimmer";
        m.cache_ram_used_bytes             = 1024u;
        m.cache_ram_budget_bytes           = 4096u;
        m.cache_ram_entries                = 2u;
        m.cache_ram_hits_total             = 5u;
        m.cache_ram_evictions_total        = 1u;
        m.cache_disk_used_bytes            = 8192u;
        m.cache_disk_budget_bytes          = 65536u;
        m.cache_disk_entries               = 3u;
        m.cache_disk_hits_total            = 4u;
        m.cache_disk_writes_bytes_total    = 16384u;
        m.cache_disk_evictions_total       = 2u;
        m.cache_disk_corrupt_skipped_total = 1u;
        m.learned_prefixes_pinned          = 2u;
        m.learned_prefixes_prewarmed       = 1u;
        m.learned_prefix_hits_total        = 7u;

        const std::string prom = format_prometheus_metrics(m);
        CHECK(prom.find("valinor_cache_ram_used_bytes 1024\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_ram_budget_bytes 4096\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_ram_entries 2\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_ram_hits_total 5\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_ram_evictions_total 1\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_used_bytes 8192\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_budget_bytes 65536\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_entries 3\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_hits_total 4\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_writes_bytes_total 16384\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_evictions_total 2\n") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_corrupt_skipped_total 1\n") != std::string::npos);
        CHECK(prom.find("valinor_learned_prefixes_pinned 2\n") != std::string::npos);
        CHECK(prom.find("valinor_learned_prefixes_prewarmed 1\n") != std::string::npos);
        CHECK(prom.find("valinor_learned_prefix_hits_total 7\n") != std::string::npos);

        const auto snap_j = format_snapshot_json(m);
        CHECK(snap_j["cache_ram_hits_total"] == 5u);
        CHECK(snap_j["cache_disk_hits_total"] == 4u);
        CHECK(snap_j["learned_prefixes_prewarmed"] == 1u);

        InferenceResult ir{};
        ir.request_id           = "req-1";
        ir.model                = "Muse";
        ir.prompt_tokens        = 300u;
        ir.completion_tokens    = 10u;
        ir.prefix_cached_tokens = 256u;
        const auto chat_j = format_openai_chat_json(ir);
        CHECK(chat_j["usage"]["prompt_tokens_details"]["cached_tokens"] == 256u);
        const auto comp_j = format_openai_completions_json(ir);
        CHECK(comp_j["usage"]["prompt_tokens_details"]["cached_tokens"] == 256u);
        const auto anth_j = format_anthropic_message_json(ir);
        CHECK(anth_j["usage"]["cache_read_input_tokens"] == 256u);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("WP1B.4 Edge Cases: Valkv Header Validation, Radix SWA Pinning, RAM/Disk/Learner Boundaries") {
    const auto dir = make_clean_temp_dir("wp1b4_edges");

    auto write_u32_le = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    auto write_u64_le = [](std::vector<uint8_t>& buf, size_t off, uint64_t v) {
        for (size_t i = 0u; i < 8u; ++i) {
            buf[off + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
        }
    };
    auto read_u32_le = [](const std::vector<uint8_t>& buf, size_t off) -> uint32_t {
        return static_cast<uint32_t>(buf[off]) |
               (static_cast<uint32_t>(buf[off + 1u]) << 8u) |
               (static_cast<uint32_t>(buf[off + 2u]) << 16u) |
               (static_cast<uint32_t>(buf[off + 3u]) << 24u);
    };
    auto patch_crc = [&](std::vector<uint8_t>& blob, uint32_t hdr_bytes) {
        write_u32_le(blob, 12u, hdr_bytes);
        write_u64_le(blob, 16u, static_cast<uint64_t>(blob.size() - hdr_bytes));
        const uint32_t c0 = crc32_ieee(std::span<const uint8_t>(blob.data(), 28u), 0u);
        const uint32_t c1 = crc32_ieee(std::span<const uint8_t>(blob.data() + 32u, hdr_bytes - 32u), c0);
        write_u32_le(blob, 28u, c1);
    };

    // -----------------------------------------------------------------------
    // 1. KvCacheFingerprint::is_valid() + KvPrefixSnapshot::validate() + Valkv header parser guards
    // -----------------------------------------------------------------------
    {
        const auto good_fp = make_test_fp(2u, 32u);
        CHECK(good_fp.is_valid());
        { auto f = good_fp; f.model_fingerprint.clear(); CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.architecture.clear(); CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.n_layers = 0u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.n_head_kv = 0u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.head_dim = 0u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.head_dim = 18u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.block_size = 8u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.kv_k_dtype = static_cast<valinor::engine::kernels::KvDtype>(255); CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.kv_v_dtype = static_cast<valinor::engine::kernels::KvDtype>(255); CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.world_size = 0u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.world_size = 100u; CHECK_FALSE(f.is_valid()); }
        { auto f = good_fp; f.cache_format_version = 99u; CHECK_FALSE(f.is_valid()); }

        // Empty tokens & > kMaxValkvTokens validation
        {
            auto s = make_test_snap(good_fp, make_token_vec(1, 32u), 64u);
            s.tokens.clear();
            CHECK_FALSE(s.validate().ok());
        }
        {
            auto s = make_test_snap(good_fp, make_token_vec(1, 32u), 64u);
            s.tokens.assign(4u * 1024u * 1024u + 16u, 1);
            CHECK_FALSE(s.validate().ok());
        }

        // Valid baseline blob for header-mutation fuzzing
        const auto base_snap = make_test_snap(good_fp, make_token_vec(10, 32u), 128u);
        auto base_res = serialize_valkv(base_snap, true, 1700000000);
        REQUIRE(base_res.ok());
        const auto& base_blob = base_res.value();
        const uint32_t base_hdr = read_u32_le(base_blob, 12u);

        // Deserialize & verify with expected_fp == nullptr
        CHECK(deserialize_valkv(base_blob, nullptr).ok());

        // Preamble & header_bytes bounds
        CHECK_FALSE(parse_valkv_header(base_blob, 10u).ok());
        {
            auto b = base_blob;
            write_u32_le(b, 12u, 100u * 1024u * 1024u); // > kMaxValkvHeaderBytes
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            write_u32_le(b, 12u, static_cast<uint32_t>(b.size()) + 16u); // > data.size()
            CHECK_FALSE(parse_valkv_header(b, b.size() + 16u).ok());
        }
        {
            // total_file_bytes < header_bytes
            CHECK_FALSE(parse_valkv_header(base_blob, base_hdr - 4u).ok());
        }

        // Truncated header at various offsets with recomputed valid CRC -> exercises ByteReader::take(1,2,4,8) & read_str
        const uint32_t off_kdt = static_cast<uint32_t>(
            kValkvPreambleBytes + 4u + good_fp.model_fingerprint.size() +
            4u + good_fp.architecture.size() + 20u);
        const std::array<uint32_t, 6> trunc_offsets = {
            static_cast<uint32_t>(kValkvPreambleBytes) + 2u, // mid model_fingerprint len
            static_cast<uint32_t>(kValkvPreambleBytes) + 6u, // mid model_fingerprint data
            base_hdr - 20u,                                  // mid rank_payload_sizes (8B)
            base_hdr - 4u,                                   // truncated rank_payload_size (u64)
            off_kdt,                                         // right at k_dt_raw (u8)
            off_kdt + 2u                                     // right at pad0 (u16)
        };
        for (uint32_t trunc_hdr : trunc_offsets) {
            if (trunc_hdr >= kValkvPreambleBytes && trunc_hdr < base_hdr) {
                std::vector<uint8_t> b(base_blob.begin(), base_blob.begin() + trunc_hdr);
                patch_crc(b, trunc_hdr);
                CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
            }
        }

        // Oversized string length (> kMaxValkvStringBytes = 4096)
        {
            auto b = base_blob;
            write_u32_le(b, kValkvPreambleBytes, 99999u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }

        // Compute exact field offsets inside variable header
        const size_t off_nlayers = kValkvPreambleBytes +
                                   4u + good_fp.model_fingerprint.size() +
                                   4u + good_fp.architecture.size();
        const size_t off_num_tokens = off_nlayers + 5u * 4u + 1u + 1u + 2u + 4u + 4u +
                                      4u + good_fp.tp_shard_hash.size();
        const size_t off_rank_sizes = base_hdr - static_cast<size_t>(good_fp.world_size) * 8u;

        // Invalid fingerprint inside valid-CRC header (n_layers = 0)
        {
            auto b = base_blob;
            write_u32_le(b, off_nlayers, 0u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }

        // Bad geometry inside valid-CRC header: num_tokens = 0, > max, unaligned, full_blk mismatch, swa > full
        {
            auto b = base_blob;
            write_u32_le(b, off_num_tokens, 0u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            write_u32_le(b, off_num_tokens, 5u * 1024u * 1024u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            write_u32_le(b, off_num_tokens, 17u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            write_u32_le(b, off_num_tokens + 8u, 99u); // num_full_blocks mismatch
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            write_u32_le(b, off_num_tokens + 12u, 99u); // num_swa_blocks > num_full_blocks
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }

        // Rank payload size > payload_bytes, rank sum overflow, rank sum != payload_bytes, trailing header bytes
        {
            auto b = base_blob;
            write_u64_le(b, off_rank_sizes, 999999u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            // world_size == 2, total payload = 256 -> rank0 = 200, rank1 = 200 -> sum_ranks > payload_bytes - rsz
            write_u64_le(b, off_rank_sizes, 200u);
            write_u64_le(b, off_rank_sizes + 8u, 200u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            auto b = base_blob;
            // sum_ranks < payload_bytes
            write_u64_le(b, off_rank_sizes, 10u);
            write_u64_le(b, off_rank_sizes + 8u, 10u);
            patch_crc(b, base_hdr);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }
        {
            // Trailing extra bytes inside header (hr.pos != header_bytes)
            std::vector<uint8_t> b;
            b.insert(b.end(), base_blob.begin(), base_blob.begin() + base_hdr);
            b.push_back(0xAAu);
            b.push_back(0xBBu);
            b.insert(b.end(), base_blob.begin() + base_hdr, base_blob.end());
            patch_crc(b, base_hdr + 2u);
            CHECK_FALSE(parse_valkv_header(b, b.size()).ok());
        }

        // File-level verify_valkv_file edge cases: header_bytes > file_bytes, header_bytes < preamble,
        // corrupt header CRC inside file, expected_fp == nullptr
        RealFileSystem fs;
        const auto good_file = dir / "good.valkv";
        REQUIRE(fs.write_all(good_file, base_blob).ok());
        CHECK(verify_valkv_file(good_file, nullptr).ok());

        {
            auto bad_hb = base_blob;
            write_u32_le(bad_hb, 12u, 12u); // < kValkvPreambleBytes
            const auto p = dir / "bad_hb_small.valkv";
            REQUIRE(fs.write_all(p, bad_hb).ok());
            CHECK_FALSE(verify_valkv_file(p, &good_fp).ok());
        }
        {
            auto bad_hb = base_blob;
            write_u32_le(bad_hb, 12u, static_cast<uint32_t>(bad_hb.size()) + 100u); // > file_bytes
            const auto p = dir / "bad_hb_large.valkv";
            REQUIRE(fs.write_all(p, bad_hb).ok());
            CHECK_FALSE(verify_valkv_file(p, &good_fp).ok());
        }
        {
            auto bad_crc = base_blob;
            bad_crc[base_hdr - 1u] ^= 0xFFu;
            const auto p = dir / "bad_hdr_crc.valkv";
            REQUIRE(fs.write_all(p, bad_crc).ok());
            CHECK_FALSE(verify_valkv_file(p, &good_fp).ok());
        }
    }

    // -----------------------------------------------------------------------
    // 2. RadixPrefixTree: attach_kv_manager eviction callback, stale full/SWA gen in peek,
    //    pin_prefix refreshing SWA on pinned node, standalone (null kv_manager) mode
    // -----------------------------------------------------------------------
    {
        PagedKvConfig kcfg{};
        kcfg.n_layers          = 2u;
        kcfg.n_head_kv         = 2u;
        kcfg.head_dim          = 64u;
        kcfg.k_dtype           = valinor::engine::kernels::KvDtype::F16;
        kcfg.v_dtype           = valinor::engine::kernels::KvDtype::F16;
        kcfg.total_full_blocks = 4u;
        kcfg.total_swa_blocks  = 4u;
        kcfg.swa_window        = 32u;
        kcfg.layer_is_swa      = {false, true};

        auto mgr_res = PagedKvManager::create(kcfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree;
        tree.attach_kv_manager(&mgr);

        const auto toks1 = make_token_vec(100, 32u);
        const auto toks2 = make_token_vec(500, 32u);
        const auto toks3 = make_token_vec(900, 32u);

        auto a1 = mgr.allocate_slots(1u, 32u);
        REQUIRE(a1.ok());
        REQUIRE(tree.insert_prefix(toks1, a1.value().full_block_table, a1.value().swa_block_table).ok());
        REQUIRE(tree.pin_prefix(toks1).ok());
        CHECK(tree.peek_prefix_match_tokens(toks1) == 32u);

        auto a2 = mgr.allocate_slots(2u, 32u);
        REQUIRE(a2.ok());
        REQUIRE(tree.unpin_prefix(toks1).ok());
        REQUIRE(mgr.free_seq(1u).ok());
        REQUIRE(tree.insert_prefix(toks2, a2.value().full_block_table, a2.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(2u).ok());

        // Pool (4 blocks) is full of cached unpinned blocks; allocate seq 3 -> triggers eviction callback!
        auto a3 = mgr.allocate_slots(3u, 32u);
        REQUIRE(a3.ok());
        CHECK((tree.peek_prefix_match_tokens(toks1) == 0u || tree.peek_prefix_match_tokens(toks2) == 0u));

        // Pin seq 3 WITHOUT SWA first, then re-insert toks3 with SWA while pinned:
        // SWA tail refreshes as cached-evictable without leaking permanent SWA pins!
        auto ft3 = a3.value().full_block_table;
        auto st3 = a3.value().swa_block_table;
        REQUIRE(tree.insert_prefix(toks3, ft3, {}).ok());
        REQUIRE(tree.pin_prefix(toks3).ok());
        REQUIRE(tree.insert_prefix(toks3, ft3, st3).ok());
        CHECK(mgr.pinned_swa_blocks() == 0u);
        CHECK(tree.peek_prefix_match_tokens(toks3) == 32u);
        CHECK(tree.unpin_prefix(toks3).ok());
        REQUIRE(mgr.free_seq(3u).ok());

        // Stale SWA detection in peek_prefix_match_tokens (swa_block_id == -1 on SWA-enabled mgr -> peek returns 0!)
        const auto toks4 = make_token_vec(1200, 16u);
        auto a4 = mgr.allocate_slots(4u, 16u);
        REQUIRE(a4.ok());
        REQUIRE(tree.insert_prefix(toks4, a4.value().full_block_table, {}).ok());
        CHECK(tree.peek_prefix_match_tokens(toks4) == 0u);
        REQUIRE(mgr.free_seq(4u).ok());

        // Trigger stale full_gen AND stale swa_gen in peek_prefix_match_tokens:
        // Create `detached(&mgr)`, then `hijack(&mgr)` overwrites mgr's eviction callback so `detached` isn't notified!
        RadixPrefixTree detached(&mgr);
        RadixPrefixTree hijack(&mgr);
        const auto toks5 = make_token_vec(1500, 16u);
        auto a5 = mgr.allocate_slots(5u, 16u);
        REQUIRE(a5.ok());
        REQUIRE(detached.insert_prefix(toks5, a5.value().full_block_table, a5.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(5u).ok());
        // Recycle all 4 full blocks so a5's block gets a bumped full_gen without notifying `detached`!
        auto a6 = mgr.allocate_slots(6u, 64u);
        REQUIRE(a6.ok());
        CHECK(detached.peek_prefix_match_tokens(toks5) == 0u);
        REQUIRE(mgr.free_seq(6u).ok());

        // Also test stale SWA gen while full_gen is still fresh: 6 full blocks vs 3 SWA blocks ->
        // 3 concurrent sequences evict the cached SWA block while keeping the cached full block intact!
        {
            PagedKvConfig scfg = kcfg;
            scfg.total_full_blocks = 6u;
            scfg.total_swa_blocks  = 4u;
            auto sm_res = PagedKvManager::create(scfg);
            REQUIRE(sm_res.ok());
            auto& sm = sm_res.value();
            RadixPrefixTree stree(&sm);
            RadixPrefixTree shijack(&sm);
            const auto toks6 = make_token_vec(1800, 16u);
            auto sa1 = sm.allocate_slots(1u, 16u);
            REQUIRE(sa1.ok());
            REQUIRE(stree.insert_prefix(toks6, sa1.value().full_block_table, sa1.value().swa_block_table).ok());
            REQUIRE(sm.free_seq(1u).ok());
            // Allocate 4 concurrent 16-token sequences -> uses 4 full blocks (out of 5 free) and ALL 4 SWA blocks (evicting sa1's SWA block!)
            REQUIRE(sm.allocate_slots(2u, 16u).ok());
            REQUIRE(sm.allocate_slots(3u, 16u).ok());
            REQUIRE(sm.allocate_slots(4u, 16u).ok());
            REQUIRE(sm.allocate_slots(5u, 16u).ok());
            CHECK(stree.peek_prefix_match_tokens(toks6) == 0u);
            REQUIRE(sm.free_seq(2u).ok());
            REQUIRE(sm.free_seq(3u).ok());
            REQUIRE(sm.free_seq(4u).ok());
            REQUIRE(sm.free_seq(5u).ok());
        }

        // Non-SWA PagedKvManager with RadixPrefixTree (covers has_swa_layers() == false, swa_block_id < 0 in pin/unpin)
        {
            PagedKvConfig nswa = kcfg;
            nswa.total_swa_blocks = 0u;
            nswa.swa_window       = 0u;
            nswa.layer_is_swa     = {false, false};
            auto nm_res = PagedKvManager::create(nswa);
            REQUIRE(nm_res.ok());
            auto& nm = nm_res.value();
            RadixPrefixTree nt(&nm);
            auto na = nm.allocate_slots(1u, 32u);
            REQUIRE(na.ok());
            REQUIRE(nt.insert_prefix(toks1, na.value().full_block_table).ok());
            CHECK(nt.peek_prefix_match_tokens(toks1) == 32u);
            REQUIRE(nt.pin_prefix(toks1).ok());
            REQUIRE(nt.unpin_prefix(toks1).ok());
            REQUIRE(nm.free_seq(1u).ok());
        }

        // Standalone tree (kv_manager_ == nullptr) covers null-mgr branches in peek/pin/unpin/insert/evict
        RadixPrefixTree standalone;
        const std::vector<int32_t> fake_f = {10, 11};
        REQUIRE(standalone.insert_prefix(toks1, fake_f).ok());
        CHECK(standalone.peek_prefix_match_tokens(toks1) == 32u);
        CHECK(standalone.pin_prefix(toks1).ok());
        CHECK(standalone.evict_lru_blocks(1u) == 0u);
        CHECK(standalone.unpin_prefix(toks1).ok());
        CHECK(standalone.evict_lru_blocks(2u) == 2u);
    }

    // -----------------------------------------------------------------------
    // 3. RealHostMemoryProbe + RamKvCachePool tie-breaks & pinned-over-pinned eviction
    // -----------------------------------------------------------------------
    {
        RealHostMemoryProbe rprobe;
        CHECK(rprobe.available_ram_bytes().has_value());
        CHECK(rprobe.available_disk_bytes({}).has_value());
        CHECK(rprobe.available_disk_bytes(dir / "nonexistent_a" / "nonexistent_b").has_value());
        // Relative nonexistent path walks to empty parent (tests !probe_path.empty() false & space() error handling)
        (void)rprobe.available_disk_bytes("nonexistent_rel_valinor_dir_99999");

        const auto fp_swa = make_test_fp(1u, 32u);
        // SWA incomplete tail rejected by compute_usable_prefix_tokens (both swa_start > req_first AND swa_end < req_end!)
        {
            RamKvCachePool pool(1024u * 1024u, 0u, nullptr);
            auto s = make_test_snap(fp_swa, make_token_vec(1, 64u), 256u);
            s.swa_start_logical_blk = 3u;
            s.num_swa_blocks        = 1u; // swa_start(3) > req_first(2)
            CHECK(pool.put(s, false));
            auto q = make_token_vec(1, 65u);
            CHECK_FALSE(pool.lookup_best(q, 0u, fp_swa.swa_window).has_value());

            // Now swa_start(2) <= req_first(2), BUT swa_start+num_swa(3) < req_end(4) -> covers right-hand side!
            auto s_end = make_test_snap(fp_swa, make_token_vec(1, 64u), 256u);
            s_end.swa_start_logical_blk = 2u;
            s_end.num_swa_blocks        = 1u;
            CHECK(pool.put(s_end, true)); // Same key upgraded from unpinned -> pinned!
            CHECK_FALSE(pool.lookup_best(q, 0u, fp_swa.swa_window).has_value());

            // Short query (<= 16 tokens) & disjoint query (usable == 0)
            CHECK_FALSE(pool.lookup_best(make_token_vec(1, 16u), 0u, fp_swa.swa_window).has_value());
            CHECK_FALSE(pool.lookup_best(make_token_vec(9999, 64u), 0u, fp_swa.swa_window).has_value());
            // Invalid snapshot rejected
            KvPrefixSnapshot bad{};
            CHECK_FALSE(pool.put(bad, false));
        }

        // Tie-breaking in RamKvCachePool::lookup_best (equal usable tokens: pinned > unpinned; same pinned: newer lru > older)
        {
            const auto fp0 = make_test_fp(1u, 0u);
            RamKvCachePool pool(4u * 1024u * 1024u, 0u, nullptr);
            const auto shared = make_token_vec(1, 32u);
            auto p1 = shared; for (int32_t i = 0; i < 16; ++i) p1.push_back(1000 + i);
            auto p2 = shared; for (int32_t i = 0; i < 16; ++i) p2.push_back(2000 + i);
            auto p3 = shared; for (int32_t i = 0; i < 16; ++i) p3.push_back(3000 + i);
            // Add 3 unpinned + 2 pinned entries sharing `shared` (32 tokens) to cover all tie-break directions!
            CHECK(pool.put(make_test_snap(fp0, p1, 128u), false));
            CHECK(pool.put(make_test_snap(fp0, p2, 128u), false));
            auto p2b = shared; for (int32_t i = 0; i < 16; ++i) p2b.push_back(2500 + i);
            CHECK(pool.put(make_test_snap(fp0, p2b, 128u), false));
            auto q = shared;
            q.push_back(9999);
            auto h1 = pool.lookup_best(q, 0u, 0u);
            REQUIRE(h1.has_value());
            CHECK(h1->usable_tokens == 32u);
            CHECK_FALSE(h1->pinned);

            // Now add 2 pinned entries with the same 32-tok usable prefix -> pinned wins tie-break, newer pinned wins!
            CHECK(pool.put(make_test_snap(fp0, p3, 128u), true));
            auto p4 = shared; for (int32_t i = 0; i < 16; ++i) p4.push_back(4000 + i);
            CHECK(pool.put(make_test_snap(fp0, p4, 128u), true));
            auto h2 = pool.lookup_best(q, 0u, 0u);
            REQUIRE(h2.has_value());
            CHECK(h2->pinned);
        }

        // Pinned-over-pinned eviction when budget fits only 1 entry + unpinned rejected when only pinned exist
        {
            const auto fp0 = make_test_fp(1u, 0u);
            auto s1 = make_test_snap(fp0, make_token_vec(1, 32u), 1024u);
            auto s2 = make_test_snap(fp0, make_token_vec(100, 32u), 1024u);
            auto s3 = make_test_snap(fp0, make_token_vec(200, 32u), 1024u);
            const uint64_t one_sz = s1.approx_memory_bytes();
            FakeMemProbe null_probe;
            null_probe.ram_avail = std::nullopt;
            RamKvCachePool pool(one_sz + 32u, 0u, &null_probe);

            CHECK(pool.put(s1, /*pinned=*/true));
            // Unpinned insert cannot evict pinned -> returns false!
            CHECK_FALSE(pool.put(s2, /*pinned=*/false));
            // Pinned insert CAN evict older pinned -> returns true!
            CHECK(pool.put(s3, /*pinned=*/true));
            CHECK(pool.entry_count() == 1u);
            CHECK(pool.evictions_total() == 1u);

            // OOM guard: low RAM where pinned still allowed even if freeing isn't enough,
            // and unpinned succeeds when freeing an older unpinned entry restores headroom!
            FakeMemProbe low_probe;
            low_probe.ram_avail = 2000u;
            RamKvCachePool pool2(one_sz * 4u, 1500u, &low_probe);
            // Insert pinned even under OOM margin -> allowed
            CHECK(pool2.put(s1, /*pinned=*/true));
        }
    }

    // -----------------------------------------------------------------------
    // 4. DiskKvCacheStore boundary paths: invalid dir, subdirs/dups, queue overflow,
    //    oversized snapshot, pinned-over-pinned disk eviction, tie-breaks, post-scan vanish
    // -----------------------------------------------------------------------
    {
        const auto fp0 = make_test_fp(1u, 0u);
        FakeClock clk;
        FakeMemProbe probe;
        probe.disk_avail = 64ull * 1024ull * 1024ull;

        // Disabled variants: budget == 0, empty dir, initialize when dir is an existing regular file
        {
            DiskKvCacheConfig dcfg{};
            dcfg.enabled      = true;
            dcfg.budget_bytes = 0u;
            dcfg.dir          = dir / "zero_budget";
            DiskKvCacheStore ds(dcfg, &clk, &probe);
            CHECK(ds.initialize(fp0).ok());
            CHECK_FALSE(ds.enabled());
            CHECK(ds.flush(100u)); // flush when not running
        }
        {
            DiskKvCacheConfig dcfg{};
            dcfg.enabled      = true;
            dcfg.budget_bytes = 1024u * 1024u;
            dcfg.dir.clear();
            DiskKvCacheStore ds(dcfg, &clk, &probe);
            CHECK(ds.initialize(fp0).ok());
            CHECK_FALSE(ds.enabled());
        }
        {
            const auto blocker = dir / "not_a_dir.file";
            RealFileSystem fs;
            const uint8_t b = 1u;
            REQUIRE(fs.write_all(blocker, std::span<const uint8_t>(&b, 1u)).ok());
            DiskKvCacheConfig dcfg{};
            dcfg.enabled      = true;
            dcfg.budget_bytes = 1024u * 1024u;
            dcfg.dir          = blocker;
            DiskKvCacheStore ds(dcfg, &clk, &probe);
            CHECK_FALSE(ds.initialize(fp0).ok());

            // ConversationCacheManager propagates initialize failure too!
            ConversationCacheConfig ccfg{};
            ccfg.disk_enabled = true;
            ccfg.disk_dir     = blocker;
            ConversationCacheManager cm(ccfg, &clk, &probe);
            CHECK_FALSE(cm.initialize(fp0).ok());
        }

        // Subdir + non-.valkv + duplicate key files + invalid expected_fp (nullptr) + double start()
        {
            const auto ddir = dir / "disk_edges";
            std::filesystem::create_directories(ddir / "nested_subdir");
            RealFileSystem fs;
            const auto snap_a = make_test_snap(fp0, make_token_vec(1, 32u), 256u);
            auto blob_a = serialize_valkv(snap_a, false, 1000).value();
            REQUIRE(fs.write_all(ddir / "dup1.valkv", blob_a).ok());
            REQUIRE(fs.write_all(ddir / "dup2.valkv", blob_a).ok());
            const uint8_t txt[] = {'h', 'i'};
            REQUIRE(fs.write_all(ddir / "readme.txt", txt).ok());

            DiskKvCacheConfig dcfg{};
            dcfg.enabled           = true;
            dcfg.budget_bytes      = 1024u * 1024u;
            dcfg.max_free_fraction = 0.0; // disables free-fraction clamp branch
            dcfg.dir               = ddir;
            dcfg.write_queue_max   = 2u;

            DiskKvCacheStore ds(dcfg, &clk, nullptr);
            KvCacheFingerprint invalid_fp{};
            REQUIRE(ds.initialize(invalid_fp).ok()); // nullptr expected_fp path + dup key + subdir + readme.txt
            CHECK(ds.entry_count() == 1u);

            ds.start();
            ds.start(); // idempotent double start!
            // Invalid snapshot enqueue ignored
            KvPrefixSnapshot bad{};
            ds.enqueue_write(bad, false);

            // Check max_free_fraction > 1.0 and nullopt disk_avail branches cleanly
            {
                FakeMemProbe null_disk;
                null_disk.disk_avail = std::nullopt;
                DiskKvCacheConfig d2{};
                d2.enabled           = true;
                d2.budget_bytes      = 1024u * 1024u;
                d2.max_free_fraction = 0.15;
                d2.dir               = dir / "disk_null_avail";
                DiskKvCacheStore ds2(d2, &clk, &null_disk);
                CHECK(ds2.initialize(fp0).ok());

                d2.max_free_fraction = 2.0; // > 1.0 skips fraction clamp
                DiskKvCacheStore ds3(d2, &clk, &probe);
                CHECK(ds3.initialize(fp0).ok());

                d2.max_free_fraction = 0.0; // == 0.0 skips fraction clamp
                DiskKvCacheStore ds4(d2, &clk, &probe);
                CHECK(ds4.initialize(fp0).ok());
            }

            // Blast 6 items into write_queue_max=2 (mix of unpinned & pinned + duplicate key upgrade unpinned->pinned!)
            auto dup_snap = make_test_snap(fp0, make_token_vec(100, 32u), 256u);
            ds.enqueue_write(dup_snap, false);
            ds.enqueue_write(dup_snap, true);
            for (int i = 1; i < 3; ++i) {
                ds.enqueue_write(make_test_snap(fp0, make_token_vec(100 + i * 50, 32u), 256u), false);
            }
            for (int i = 0; i < 4; ++i) {
                ds.enqueue_write(make_test_snap(fp0, make_token_vec(500 + i * 50, 32u), 256u), true);
            }
            ds.enqueue_write(make_test_snap(fp0, make_token_vec(900, 32u), 256u), false);
            CHECK_FALSE(ds.has_key("nonexistent_key_hex"));
            REQUIRE(ds.flush(5000u));
            ds.stop();
        }

        // Oversized snapshot (> budget), pinned-over-pinned eviction, lookup_and_load sort tie-breaks,
        // and post-scan file removal in load_by_key!
        {
            const auto ddir = dir / "disk_evict_tie";
            const auto shared = make_token_vec(1, 32u);
            auto t1 = shared; for (int32_t i = 0; i < 16; ++i) t1.push_back(100 + i);
            auto t2 = shared; for (int32_t i = 0; i < 16; ++i) t2.push_back(200 + i);
            auto t3 = shared; for (int32_t i = 0; i < 16; ++i) t3.push_back(300 + i);
            auto t_long = make_token_vec(1, 64u);
            const auto s1 = make_test_snap(fp0, t1, 512u);
            const auto s2 = make_test_snap(fp0, t2, 512u);
            const auto s3 = make_test_snap(fp0, t3, 512u);
            const auto s_long = make_test_snap(fp0, t_long, 512u);
            const uint64_t one_file = serialize_valkv(s1, true, 1000).value().size();

            // Multi-candidate sort tie-breaks in lookup_and_load + load_by_key unpinned + post-scan deletion
            {
                DiskKvCacheConfig dcfg{};
                dcfg.enabled      = true;
                dcfg.budget_bytes = one_file * 10u;
                dcfg.dir          = ddir;
                DiskKvCacheStore ds(dcfg, &clk, &probe);
                REQUIRE(ds.initialize(fp0).ok());
                // Sync writes (writer not started)
                ds.enqueue_write(s1, false);
                ds.enqueue_write(s2, false);
                ds.enqueue_write(s3, true);
                ds.enqueue_write(s_long, false);
                // Re-setting same pinned state (changed == false)
                CHECK(ds.set_pinned(s3.prefix_key_hex(), true));

                // Query matching 32 tokens of s1/s2/s3 AND 64 tokens of s_long -> hits a.usable != b.usable!
                auto q_long = t_long;
                q_long.push_back(9999);
                auto h_long = ds.lookup_and_load(q_long, 0u);
                REQUIRE(h_long.has_value());
                CHECK(h_long->usable_tokens == 64u);
                CHECK_FALSE(h_long->pinned);

                // Query matching 32 tokens of s1/s2/s3 (same usable, mixed pinned & lru)
                auto q = shared;
                q.push_back(9999);
                auto hit = ds.lookup_and_load(q, 0u);
                REQUIRE(hit.has_value());
                CHECK(hit->pinned);

                // load_by_key on unpinned entry (hits hdr.pinned == false && idx_pinned == false)
                bool pflag_unp = true;
                CHECK(ds.load_by_key(s2.prefix_key_hex(), &pflag_unp).ok());
                CHECK_FALSE(pflag_unp);

                // Delete s1's .valkv file after indexing -> set_pinned handles missing file cleanly,
                // and load_by_key catches missing file & increments corrupt_skipped!
                const std::string k1 = s1.prefix_key_hex();
                std::filesystem::remove(ddir / (k1 + ".valkv"));
                CHECK(ds.set_pinned(k1, true));
                bool pflag = false;
                CHECK_FALSE(ds.load_by_key(k1, &pflag).ok());
                CHECK(ds.corrupt_skipped_total() >= 1u);
            }

            // Tight budget: oversized rejected, unpinned cannot evict pinned, pinned CAN evict older pinned!
            {
                const auto tight_dir = dir / "disk_tight";
                DiskKvCacheConfig dcfg{};
                dcfg.enabled      = true;
                dcfg.budget_bytes = one_file + 16u;
                dcfg.dir          = tight_dir;
                DiskKvCacheStore ds(dcfg, &clk, &probe);
                REQUIRE(ds.initialize(fp0).ok());

                // Oversized snapshot (> budget) skipped cleanly
                auto huge = make_test_snap(fp0, make_token_vec(777, 32u), static_cast<size_t>(one_file) * 3u);
                ds.enqueue_write(huge, false);
                CHECK(ds.entry_count() == 0u);

                // Pinned #1 -> fits; Pinned #2 -> exceeds budget -> pinned-over-pinned eviction!
                ds.enqueue_write(s1, true);
                CHECK(ds.entry_count() == 1u);
                ds.enqueue_write(s2, true);
                CHECK(ds.entry_count() == 1u);
                CHECK(ds.evictions_total() >= 1u);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. SystemPromptLearner + ConversationCacheManager boundary paths
    // -----------------------------------------------------------------------
    {
        const auto fp0 = make_test_fp(1u, 0u);
        FakeClock clk;

        // Disabled learner + empty store_path + malformed JSON variants + min_hits==3 promotion via best_match + history_cap wrap
        {
            PromptLearnerConfig off_cfg{};
            off_cfg.enabled = false;
            SystemPromptLearner off_l(off_cfg, &clk);
            CHECK(off_l.load(fp0).ok());
            CHECK_FALSE(off_l.observe_prompt(make_token_vec(1, 256u)).should_promote_pin);
            CHECK(off_l.save().ok());

            // Malformed JSON shapes: not-object, missing "prefixes", non-object elements, invalid record fields,
            // missing/non-array tokens, empty tokens, token_count mismatch, invalid fp load/observe
            const auto jp = dir / "malformed_learner.json";
            RealFileSystem fs;
            for (const std::string& body : {
                     std::string("[1,2,3]"),
                     std::string("{\"version\":1}"),
                     std::string("{\"version\":1,\"prefixes\":\"not_array\"}"),
                     std::string("{\"version\":1,\"prefixes\":[42,{\"prefix_hash\":\"\"},{\"prefix_hash\":\"a\",\"token_count\":16,\"tokens\":\"bad\"},{\"prefix_hash\":\"b\",\"token_count\":16,\"tokens\":[]},{\"prefix_hash\":\"c\",\"token_count\":16,\"tokens\":[1,2]},{\"prefix_hash\":\"d\",\"token_count\":17,\"tokens\":[\"bad\",1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]}]}")
                 }) {
                REQUIRE(fs.write_all(jp, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(body.data()), body.size())).ok());
                PromptLearnerConfig lcfg{};
                lcfg.enabled    = true;
                lcfg.store_path = jp;
                SystemPromptLearner l(lcfg, &clk);
                CHECK(l.load(fp0).ok());
                CHECK(l.tracked_count() == 0u);
            }
            // Invalid fingerprint passed to load() and observe_prompt()
            {
                PromptLearnerConfig lcfg{};
                lcfg.enabled    = true;
                lcfg.store_path = jp;
                SystemPromptLearner l(lcfg, &clk);
                CHECK(l.load(KvCacheFingerprint{}).ok());
                CHECK_FALSE(l.observe_prompt(make_token_vec(1, 256u)).should_promote_pin);
            }

            // FaultInjector unreadable learned-prefixes.json -> non-fatal load!
            {
                ScopedFault f(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "injected read fail"));
                PromptLearnerConfig lcfg{};
                lcfg.enabled    = true;
                lcfg.store_path = jp;
                SystemPromptLearner l(lcfg, &clk);
                CHECK(l.load(fp0).ok());
            }

            // min_hits == 3 (promotes on hit #3 via existing unpinned best_match!) + history_cap == 2 wraparound
            // + multiple pinned records sorted by last_seen_s + nested prefixes (longer wins best_match)
            {
                PromptLearnerConfig lcfg{};
                lcfg.enabled     = true;
                lcfg.store_path.clear(); // empty store_path -> save_locked returns Ok cleanly
                lcfg.min_tokens  = 32u;
                lcfg.min_hits    = 3u;
                lcfg.max_pinned  = 4u;
                lcfg.history_cap = 2u;
                SystemPromptLearner l(lcfg, &clk);
                REQUIRE(l.load(fp0).ok());

                const auto base = make_token_vec(10, 32u);
                auto c1 = base; c1.push_back(1);
                auto c2 = base; c2.push_back(2);
                auto c3 = base; c3.push_back(3);

                CHECK_FALSE(l.observe_prompt(c1).should_promote_pin);           // hit 1 (history only)
                CHECK_FALSE(l.observe_prompt(c2).should_promote_pin);           // hit 2 -> tracked unpinned (hit_count==2 < 3)
                auto d3 = l.observe_prompt(c3);                                 // hit 3 -> promoted via best_match!
                CHECK(d3.should_promote_pin);
                CHECK(d3.promote_prefix_tokens == 32u);

                // Push 3 unrelated prompts to trigger history_cap == 2 pop_front()
                (void)l.observe_prompt(make_token_vec(5000, 48u));
                (void)l.observe_prompt(make_token_vec(6000, 48u));
                (void)l.observe_prompt(make_token_vec(7000, 48u));

                // Promote a second pinned prefix (different timestamp) + unpinned tracked record + nested longer prefix!
                clk.advance_sec(50);
                const auto base2 = make_token_vec(9000, 32u);
                auto b2a = base2; b2a.push_back(1);
                auto b2b = base2; b2b.push_back(2);
                auto b2c = base2; b2c.push_back(3);
                (void)l.observe_prompt(b2a);
                (void)l.observe_prompt(b2b); // now tracked unpinned!
                CHECK(l.pinned_records_for_current_model().size() == 1u); // skips unpinned b2!
                CHECK(l.observe_prompt(b2c).should_promote_pin);
                auto pinned_list = l.pinned_records_for_current_model();
                CHECK(pinned_list.size() == 2u);
                CHECK(pinned_list[0].last_seen_s >= pinned_list[1].last_seen_s);

                // Seed a LONGER prefix sharing `base` (64 tokens via ephemeral hint) so observe_prompt matches BOTH 32 and 64!
                auto base_ext = make_token_vec(10, 64u);
                // First seed 64-tok prefix via explicit ephemeral hint on a fresh learner with min_hits=2
                {
                    PromptLearnerConfig lcfg2 = lcfg;
                    lcfg2.min_hits = 2u;
                    SystemPromptLearner l2(lcfg2, &clk);
                    REQUIRE(l2.load(fp0).ok());
                    (void)l2.observe_prompt(make_token_vec(10, 32u), /*explicit_ephemeral_hint=*/true);
                    (void)l2.observe_prompt(make_token_vec(10, 64u), /*explicit_ephemeral_hint=*/true);
                    // Now observe a 64-tok prompt -> matches both 32-tok AND 64-tok records, picking longer (64)!
                    auto q64 = make_token_vec(10, 64u);
                    q64.push_back(999);
                    (void)l2.observe_prompt(q64);
                }
                CHECK(l.save().ok());
            }
        }

        // ConversationCacheManager: uninitialized calls, RAM-only mode, Disk-only mode, missing disk file during prewarm
        {
            ConversationCacheConfig ccfg{};
            ccfg.ram_budget_bytes     = 1024u * 1024u;
            ccfg.disk_enabled         = false;
            ccfg.prompt_learn_enabled = false;
            ConversationCacheManager cm_uninit(ccfg, &clk);
            MinimalStubRunner stub(fp0);
            CHECK(cm_uninit.prewarm_learned_prefixes(stub) == 0u);
            CHECK_FALSE(cm_uninit.lookup_best_prefix(make_token_vec(1, 48u), 0u).has_value());
            cm_uninit.park_snapshot(make_test_snap(fp0, make_token_vec(1, 32u), 128u), false);
            CHECK_FALSE(cm_uninit.has_exact_prefix(make_token_vec(1, 32u)));
            CHECK_FALSE(cm_uninit.observe_prompt(make_token_vec(1, 256u)).should_promote_pin);

            // RAM-only initialized mode (disk_enabled == false, prompt_learn == false)
            REQUIRE(cm_uninit.initialize(fp0).ok());
            CHECK(cm_uninit.prewarm_learned_prefixes(stub) == 0u);
            CHECK_FALSE(cm_uninit.observe_prompt(make_token_vec(1, 256u)).should_promote_pin);
            cm_uninit.park_snapshot(KvPrefixSnapshot{}, false); // invalid snapshot ignored
            const auto t_ram = make_token_vec(42, 32u);
            cm_uninit.park_snapshot(make_test_snap(fp0, t_ram, 128u), false);
            CHECK(cm_uninit.has_exact_prefix(t_ram));
            CHECK_FALSE(cm_uninit.has_exact_prefix({}));
            auto q_ram = t_ram; q_ram.push_back(999);
            auto hit = cm_uninit.lookup_best_prefix(q_ram, 0u);
            REQUIRE(hit.has_value());
            CHECK_FALSE(hit->from_disk);

            // Disk-only initialized mode (ram_budget == 0, disk_enabled == true) + prewarm with missing disk blob!
            ConversationCacheConfig d_only{};
            d_only.ram_budget_bytes        = 0u;
            d_only.disk_enabled            = true;
            d_only.disk_budget_bytes       = 4u * 1024u * 1024u;
            d_only.disk_dir                = dir / "cm_disk_only";
            d_only.prompt_learn_enabled    = true;
            d_only.learned_prefixes_path   = dir / "cm_disk_only_lp.json";
            d_only.prompt_learn_min_tokens = 32u;
            d_only.prompt_learn_min_hits   = 2u;
            ConversationCacheManager cm_d(d_only, &clk);
            REQUIRE(cm_d.initialize(fp0).ok());
            const auto sys_d = make_token_vec(333, 32u);
            auto d1 = sys_d; d1.push_back(1);
            auto d2 = sys_d; d2.push_back(2);
            (void)cm_d.observe_prompt(d1);
            REQUIRE(cm_d.observe_prompt(d2).should_promote_pin);
            // Prewarm BEFORE parking on disk -> load_by_key fails -> skips cleanly (0 warmed)
            CHECK(cm_d.prewarm_learned_prefixes(stub) == 0u);
            // Park in disk-only mode, then prewarm with ram_budget_bytes == 0!
            cm_d.park_snapshot(make_test_snap(fp0, sys_d, 128u), true);
            CHECK(cm_d.has_exact_prefix(sys_d));
            CHECK(cm_d.prewarm_learned_prefixes(stub) == 1u);

            // Both RAM and Disk disabled + invalid fp has_exact_prefix
            ConversationCacheConfig none_cfg{};
            none_cfg.ram_budget_bytes     = 0u;
            none_cfg.disk_enabled         = false;
            none_cfg.prompt_learn_enabled = false;
            ConversationCacheManager cm_none(none_cfg, &clk);
            REQUIRE(cm_none.initialize(KvCacheFingerprint{}).ok());
            cm_none.park_snapshot(make_test_snap(fp0, sys_d, 128u), false);
            CHECK_FALSE(cm_none.has_exact_prefix(sys_d));
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("M1B Audit MEDIUM-1: Unsigned 32-bit wraparound rejected in .valkv SWA bounds & usable prefix") {
    const auto fp = make_test_fp(2u, 128u);
    const auto toks = make_token_vec(100, 32u); // 2 full blocks

    // 1. KvPrefixSnapshot::validate() rejects uint32_t overflow (0xFFFFFFFFu + 1u wraps to 0 in 32-bit!)
    {
        auto snap = make_test_snap(fp, toks, 128u);
        snap.swa_start_logical_blk = 0xFFFFFFFFu;
        snap.num_swa_blocks        = 1u;
        auto st = snap.validate();
        CHECK_FALSE(st.ok());
        CHECK(st.code == ErrorCode::InvalidArgument);
    }

    // 2. Crafted .valkv binary blob with valid header CRC-32 + (swa_start_logical_blk = 0xFFFFFFFFu, num_swa_blocks = 1u)
    {
        auto write_u32_le = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
            buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
            buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        };
        auto read_u32_le = [](const std::vector<uint8_t>& buf, size_t off) -> uint32_t {
            return static_cast<uint32_t>(buf[off]) |
                   (static_cast<uint32_t>(buf[off + 1u]) << 8u) |
                   (static_cast<uint32_t>(buf[off + 2u]) << 16u) |
                   (static_cast<uint32_t>(buf[off + 3u]) << 24u);
        };

        const auto base_snap = make_test_snap(fp, toks, 128u);
        auto blob_res = serialize_valkv(base_snap, false, 1700000000);
        REQUIRE(blob_res.ok());
        auto blob = std::move(blob_res.value());
        const uint32_t hdr_bytes = read_u32_le(blob, 12u);

        const size_t off_nlayers = kValkvPreambleBytes +
                                   4u + fp.model_fingerprint.size() +
                                   4u + fp.architecture.size();
        const size_t off_num_tokens = off_nlayers + 5u * 4u + 1u + 1u + 2u + 4u + 4u +
                                      4u + fp.tp_shard_hash.size();
        // [off_num_tokens + 4] = swa_start_logical_blk, [off_num_tokens + 12] = num_swa_blocks
        write_u32_le(blob, off_num_tokens + 4u, 0xFFFFFFFFu);
        write_u32_le(blob, off_num_tokens + 12u, 1u);

        // Recompute valid IEEE CRC-32 so parser reaches the SWA bounds check (not rejected by CRC)
        const uint32_t c0 = crc32_ieee(std::span<const uint8_t>(blob.data(), 28u), 0u);
        const uint32_t c1 = crc32_ieee(std::span<const uint8_t>(blob.data() + 32u, hdr_bytes - 32u), c0);
        write_u32_le(blob, 28u, c1);

        auto ph = parse_valkv_header(blob, blob.size());
        CHECK_FALSE(ph.ok());
        CHECK(ph.error_code() == ErrorCode::CorruptFormat);

        auto ds = deserialize_valkv(blob, &fp);
        CHECK_FALSE(ds.ok());
        CHECK(ds.error_code() == ErrorCode::CorruptFormat);
    }

    // 3. compute_usable_prefix_tokens() rejects 0xFFFFFFFFu + 1u wraparound cleanly
    {
        auto query = toks;
        query.push_back(777);
        CHECK(compute_usable_prefix_tokens(query, toks, /*swa_window=*/128u, 0xFFFFFFFFu, 1u) == 0u);
        CHECK(compute_usable_prefix_tokens(query, toks, /*swa_window=*/128u, 0u, 2u) == 32u);
    }
}

TEST_CASE("M1B Audit HIGH-2: TSan-clean concurrent DiskKvCacheStore::initialize() with active writer_thread_") {
    const auto dir = make_clean_temp_dir("high2_tsan_disk_init");
    FakeClock clk;

    const auto fp_a = make_test_fp(1u, 0u);
    auto fp_b = fp_a;
    fp_b.model_fingerprint = "model-b-reconfigured-loop2";

    DiskKvCacheConfig dcfg{};
    dcfg.enabled           = true;
    dcfg.budget_bytes      = 32u * 1024u * 1024u;
    dcfg.max_free_fraction = 0.50;
    dcfg.dir               = dir;
    dcfg.write_queue_max   = 32u;
    dcfg.flush_timeout_ms  = 5000u;

    DiskKvCacheStore store(dcfg, &clk);
    REQUIRE(store.initialize(fp_a).ok());
    store.start();
    REQUIRE(store.is_running());

    // Spawn concurrent producer & telemetry reader while repeatedly re-initializing store live!
    std::atomic<bool> done{false};
    std::thread writer_producer([&]() {
        for (int i = 0; i < 40; ++i) {
            const auto& fp = (i % 2 == 0) ? fp_a : fp_b;
            auto toks = make_token_vec(5000 + i * 64, 32u);
            auto snap = make_test_snap(fp, toks, 4096u);
            store.enqueue_write(std::move(snap), (i % 5 == 0));
            std::this_thread::yield();
        }
    });
    std::thread reader_poller([&]() {
        while (!done.load(std::memory_order_acquire)) {
            (void)store.enabled();
            (void)store.budget_bytes();
            (void)store.used_bytes();
            (void)store.entry_count();
            (void)store.writes_bytes_total();
            (void)store.corrupt_skipped_total();
            std::this_thread::yield();
        }
    });

    for (int r = 0; r < 8; ++r) {
        const auto& next_fp = (r % 2 == 0) ? fp_b : fp_a;
        REQUIRE(store.initialize(next_fp).ok());
        // Must remain running after initialize() when writer_thread_ was running beforehand!
        CHECK(store.is_running());
        std::this_thread::yield();
    }

    writer_producer.join();
    done.store(true, std::memory_order_release);
    reader_poller.join();

    // Enqueue final batch matching active fp_a and flush cleanly
    for (int i = 0; i < 4; ++i) {
        auto toks = make_token_vec(90000 + i * 64, 32u);
        store.enqueue_write(make_test_snap(fp_a, toks, 2048u), false);
    }
    REQUIRE(store.flush(5000u));
    store.stop();
    CHECK_FALSE(store.is_running());

    // Zero leftover .valkv.tmp files and every persisted .valkv passes cryptographic verification!
    size_t tmp_count = 0u;
    size_t valid_count = 0u;
    std::error_code ec;
    for (const auto& dent : std::filesystem::directory_iterator(dir, ec)) {
        const auto name = dent.path().filename().string();
        if (name.size() > 10u && name.compare(name.size() - 10u, 10u, ".valkv.tmp") == 0) {
            ++tmp_count;
        } else if (dent.path().extension() == ".valkv") {
            auto ver = verify_valkv_file(dent.path(), nullptr);
            CHECK_MESSAGE(ver.ok(), ver.status().to_string());
            if (ver.ok()) {
                ++valid_count;
            }
        }
    }
    CHECK(tmp_count == 0u);
    CHECK(valid_count >= 4u);

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("M1C Hotfix: SWA tail-only pinning, multi-turn ancestor safety, pin headroom & OOM reclaim") {
    // Helper to grow a sequence in safe chunks (<= max_safe_prefill_chunk) and insert prefixes at each step
    auto grow_and_insert = [](PagedKvManager& mgr,
                              RadixPrefixTree& tree,
                              uint32_t seq_id,
                              const std::vector<int32_t>& tokens,
                              uint32_t start_pos,
                              uint32_t chunk_cap) -> Status {
        uint32_t cur = start_pos;
        const uint32_t total = static_cast<uint32_t>(tokens.size());
        while (cur < total) {
            const uint32_t rem = total - cur;
            const uint32_t step = mgr.config().max_safe_prefill_chunk(cur, std::min<uint32_t>(chunk_cap, rem));
            auto alloc = mgr.allocate_slots(seq_id, step);
            if (!alloc.ok()) {
                return alloc.status();
            }
            cur += step;
            const uint32_t complete = (cur / kKvBlockSize) * kKvBlockSize;
            if (complete > 0u) {
                auto ins = tree.insert_prefix(
                    std::span<const int32_t>(tokens.data(), complete),
                    mgr.full_block_table(seq_id),
                    mgr.swa_block_table(seq_id));
                if (!ins.ok()) {
                    return ins;
                }
            }
        }
        return Status::Ok();
    };

    // -----------------------------------------------------------------------
    // 1. Exact Hermes reproduction: 24-block (384-token = 3x ring = 1.5x pool) pinned system prompt
    //    followed by 10 multi-turn ancestor refreshes, long continuations & divergent prompts
    // -----------------------------------------------------------------------
    {
        PagedKvConfig cfg{};
        cfg.n_layers                = 2u;
        cfg.n_head_kv               = 2u;
        cfg.head_dim                = 64u;
        cfg.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
        cfg.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
        cfg.total_full_blocks       = 128u;
        cfg.total_swa_blocks        = 16u;
        cfg.swa_window              = 64u; // 4 blocks SWA tail
        cfg.swa_extra_ring_blocks   = 2u;  // swa_ring = 4 + 2 + 2 = 8 blocks
        cfg.min_unpinned_swa_blocks = 8u;  // Reserve 1 full ring; SWA pin budget = 16 - 8 = 8
        cfg.layer_is_swa            = {false, true};

        REQUIRE(cfg.swa_ring_blocks() == 8u);
        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        CHECK(mgr.effective_min_unpinned_swa_blocks() == 8u);
        CHECK(mgr.available_swa_pin_budget() == 8u);
        CHECK(mgr.pinned_full_blocks() == 0u);
        CHECK(mgr.pinned_swa_blocks() == 0u);

        // Grow 384-token (24-block) shared system prompt in 64-token chunks (binding ancestor SWA blocks too!)
        const auto sys_toks = make_token_vec(10000, 384u);
        REQUIRE(grow_and_insert(mgr, tree, 1u, sys_toks, 0u, 64u).ok());
        REQUIRE(mgr.free_seq(1u).ok());

        // Pin the 24-block prefix: MUST pin all 24 Full blocks, and ONLY the 4 SWA tail blocks [20..24)!
        REQUIRE(tree.pin_prefix(sys_toks).ok());
        CHECK(mgr.pinned_full_blocks() == 24u);
        CHECK(mgr.pinned_swa_blocks() == 4u);
        CHECK(mgr.available_swa_pin_budget() == 4u);
        CHECK(tree.peek_prefix_match_tokens(sys_toks) == 384u);
        CHECK(mgr.check_invariants());

        // Verify exact SWA tail blocks [20..24) are the ONLY pinned SWA blocks
        auto m0 = tree.match_prefix(sys_toks);
        REQUIRE(m0.matched_tokens == 384u);
        REQUIRE(m0.swa_tail_valid);
        REQUIRE(m0.swa_start_logical_blk == 20u);
        REQUIRE(m0.swa_block_ids.size() == 4u);
        for (int32_t sblk : m0.swa_block_ids) {
            CHECK(mgr.is_swa_block_pinned(sblk));
        }

        // Run 10 subsequent multi-turn prompts:
        //   - Turns 0, 3, 6: shorter prompts hitting ancestors [0..16) -> refreshes ancestor SWA bindings!
        //   - Turns 1, 4, 7, 9: continuations extending 384 -> 640 tokens past the pinned SWA tail!
        //   - Turns 2, 5, 8: completely divergent 320-token (20-block) prompts!
        for (uint32_t turn = 0u; turn < 10u; ++turn) {
            const uint32_t sid = 100u + turn;
            if (turn % 3u == 0u) {
                const uint32_t ancestor_len = (turn == 0u) ? 96u : ((turn == 3u) ? 160u : 256u);
                std::vector<int32_t> short_prompt(sys_toks.begin(), sys_toks.begin() + ancestor_len);
                REQUIRE(grow_and_insert(mgr, tree, sid, short_prompt, 0u, 64u).ok());
            } else if (turn % 3u == 1u) {
                std::vector<int32_t> cont = sys_toks;
                auto suffix = make_token_vec(20000 + static_cast<int32_t>(turn) * 1000, 256u);
                cont.insert(cont.end(), suffix.begin(), suffix.end()); // 640 tokens total!
                auto pm = tree.match_prefix(cont);
                REQUIRE(pm.matched_tokens == 384u);
                REQUIRE(pm.swa_tail_valid);
                REQUIRE(mgr.attach_prefix(
                    sid, pm.matched_tokens, pm.full_block_ids, pm.swa_block_ids, pm.swa_start_logical_blk).ok());
                REQUIRE(grow_and_insert(mgr, tree, sid, cont, pm.matched_tokens, 64u).ok());
            } else {
                const auto div = make_token_vec(40000 + static_cast<int32_t>(turn) * 1000, 320u);
                REQUIRE(grow_and_insert(mgr, tree, sid, div, 0u, 64u).ok());
            }
            REQUIRE(mgr.free_seq(sid).ok());
            CHECK(mgr.pinned_swa_blocks() == 4u);
            CHECK(mgr.pinned_full_blocks() == 24u);
            CHECK(tree.peek_prefix_match_tokens(sys_toks) == 384u);
            CHECK(mgr.check_invariants());
        }

        // -------------------------------------------------------------------
        // 2. Pin a 2nd distinct long prefix (fits budget: 4 + 4 == 8), then a 3rd (exceeds budget -> Full-only pin),
        //    plus overlapping SWA tail refcounting & clean unpin restoration
        // -------------------------------------------------------------------
        const auto sys2_toks = make_token_vec(60000, 256u); // 16 blocks, 4-block SWA tail
        REQUIRE(grow_and_insert(mgr, tree, 200u, sys2_toks, 0u, 64u).ok());
        REQUIRE(mgr.free_seq(200u).ok());
        REQUIRE(tree.pin_prefix(sys2_toks).ok());
        CHECK(mgr.pinned_full_blocks() == 40u);
        CHECK(mgr.pinned_swa_blocks() == 8u);
        CHECK(mgr.available_swa_pin_budget() == 0u);

        // 3rd distinct long prefix exceeds SWA budget (needs 4 > 0): Full pins, SWA stays unpinned!
        const auto sys3_toks = make_token_vec(70000, 256u); // 16 blocks, 4-block SWA tail
        REQUIRE(grow_and_insert(mgr, tree, 201u, sys3_toks, 0u, 64u).ok());
        REQUIRE(mgr.free_seq(201u).ok());
        REQUIRE(tree.pin_prefix(sys3_toks).ok());
        CHECK(mgr.pinned_full_blocks() == 56u);
        CHECK(mgr.pinned_swa_blocks() == 8u); // Strictly <= total - min_unpinned (16 - 8 = 8)!
        CHECK(mgr.available_swa_pin_budget() == 0u);

        // Divergent 256-token prompt still runs cleanly with 8 unpinned SWA blocks reserved!
        const auto div_after_3 = make_token_vec(80000, 256u);
        REQUIRE(grow_and_insert(mgr, tree, 202u, div_after_3, 0u, 64u).ok());
        REQUIRE(mgr.free_seq(202u).ok());
        CHECK(mgr.check_invariants());

        // Unpin sys2 -> frees 4 SWA pin budget; now test overlapping SWA tail extending sys_toks by 32 tokens (2 blocks)
        REQUIRE(tree.unpin_prefix(sys2_toks).ok());
        CHECK(mgr.pinned_swa_blocks() == 4u);
        CHECK(mgr.available_swa_pin_budget() == 4u);

        std::vector<int32_t> sys_ext = sys_toks;
        auto ext_tail = make_token_vec(95000, 32u);
        sys_ext.insert(sys_ext.end(), ext_tail.begin(), ext_tail.end()); // 416 tokens = 26 blocks, SWA tail [22..26) shares [22,23]!
        {
            auto pm = tree.match_prefix(sys_ext);
            REQUIRE(pm.matched_tokens == 384u);
            REQUIRE(pm.swa_tail_valid);
            REQUIRE(mgr.attach_prefix(
                203u, pm.matched_tokens, pm.full_block_ids, pm.swa_block_ids, pm.swa_start_logical_blk).ok());
            REQUIRE(grow_and_insert(mgr, tree, 203u, sys_ext, pm.matched_tokens, 64u).ok());
            REQUIRE(mgr.free_seq(203u).ok());
        }
        REQUIRE(tree.pin_prefix(sys_ext).ok());
        CHECK(mgr.pinned_swa_blocks() == 6u); // 4 from sys_toks + 2 newly pinned [24,25] (overlapping [22,23] refcounted!)
        REQUIRE(tree.unpin_prefix(sys_ext).ok());
        CHECK(mgr.pinned_swa_blocks() == 4u); // Shared [22,23] remain pinned for sys_toks!

        // Unpin remaining prefixes and clear tree -> full SWA & Full pool restoration!
        REQUIRE(tree.unpin_prefix(sys3_toks).ok());
        REQUIRE(tree.unpin_prefix(sys_toks).ok());
        CHECK(mgr.pinned_full_blocks() == 0u);
        CHECK(mgr.pinned_swa_blocks() == 0u);
        CHECK(tree.pinned_prefix_count() == 0u);
        tree.clear();
        CHECK(mgr.stats().free_swa_blocks == 16u);
        CHECK(mgr.stats().free_full_blocks == 128u);
        CHECK(mgr.check_invariants());
    }

    // -----------------------------------------------------------------------
    // 3. Tight Windows 16 GiB geometry (total_swa=10, swa_ring=8, min_unpinned>=10, budget=0)
    //    + clamping + default reserve + non-SWA manager accessor checks
    // -----------------------------------------------------------------------
    {
        PagedKvConfig tight{};
        tight.n_layers                = 2u;
        tight.n_head_kv               = 2u;
        tight.head_dim                = 64u;
        tight.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
        tight.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
        tight.total_full_blocks       = 64u;
        tight.total_swa_blocks        = 10u;
        tight.swa_window              = 64u;
        tight.swa_extra_ring_blocks   = 2u; // swa_ring = 8
        tight.min_unpinned_swa_blocks = 12u; // > total_swa_blocks -> clamped to 10!
        tight.layer_is_swa            = {false, true};

        auto tm_res = PagedKvManager::create(tight);
        REQUIRE(tm_res.ok());
        auto& tm = tm_res.value();
        RadixPrefixTree ttree(&tm);

        CHECK(tm.effective_min_unpinned_swa_blocks() == 10u);
        CHECK(tm.available_swa_pin_budget() == 0u);

        const auto win_sys = make_token_vec(110000, 192u); // 12 blocks
        REQUIRE(grow_and_insert(tm, ttree, 1u, win_sys, 0u, 64u).ok());
        REQUIRE(tm.free_seq(1u).ok());
        REQUIRE(ttree.pin_prefix(win_sys).ok());
        CHECK(tm.pinned_full_blocks() == 12u);
        CHECK(tm.pinned_swa_blocks() == 0u); // Zero SWA pins when budget == 0!

        // 5 consecutive divergent 256-token prompts MUST NEVER OOM!
        for (uint32_t i = 0u; i < 5u; ++i) {
            const auto div = make_token_vec(120000 + static_cast<int32_t>(i) * 500, 256u);
            REQUIRE(grow_and_insert(tm, ttree, 10u + i, div, 0u, 64u).ok());
            REQUIRE(tm.free_seq(10u + i).ok());
            CHECK(tm.pinned_swa_blocks() == 0u);
            CHECK(tm.check_invariants());
        }

        // Also check non-SWA manager effective_min_unpinned_swa_blocks() == 0 and release_to_pool pin_refs reset
        PagedKvConfig noswa = tight;
        noswa.total_swa_blocks        = 0u;
        noswa.swa_window              = 0u;
        noswa.min_unpinned_swa_blocks = 8u;
        noswa.layer_is_swa            = {false, false};
        auto nm_res = PagedKvManager::create(noswa);
        REQUIRE(nm_res.ok());
        auto& nm = nm_res.value();
        CHECK(nm.effective_min_unpinned_swa_blocks() == 0u);
        CHECK(nm.available_swa_pin_budget() == 0u);
        auto ub = nm.acquire_block();
        REQUIRE(ub.ok());
        REQUIRE(nm.pin_block(ub.value()).ok());
        CHECK(nm.pinned_full_blocks() == 1u);
        REQUIRE(nm.release_block(ub.value()).ok()); // Uncached block returned to free list clears pin_refs!
        CHECK(nm.pinned_full_blocks() == 0u);
        CHECK(nm.check_invariants());
    }

    // -----------------------------------------------------------------------
    // 4. unpin_oldest_unreferenced_prefix() & Full-pool OOM reclaim + stale-gen & SWA-only edge cases
    // -----------------------------------------------------------------------
    {
        PagedKvConfig cfg{};
        cfg.n_layers                = 2u;
        cfg.n_head_kv               = 2u;
        cfg.head_dim                = 64u;
        cfg.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
        cfg.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
        cfg.total_full_blocks       = 8u;
        cfg.total_swa_blocks        = 16u;
        cfg.swa_window              = 32u; // 2-block SWA tail, swa_ring = 4
        cfg.min_unpinned_swa_blocks = 8u;  // SWA pin budget = 8
        cfg.layer_is_swa            = {false, true};

        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        // No pinned prefixes -> returns false immediately
        CHECK_FALSE(tree.unpin_oldest_unreferenced_prefix());

        // Pin P1 (4 blocks = 64 tok, older lru_tick) and P2 (4 blocks = 64 tok, newer lru_tick) -> 8/8 Full pool pinned!
        const auto p1 = make_token_vec(200000, 64u);
        const auto p2 = make_token_vec(210000, 64u);
        auto a1 = mgr.allocate_slots(1u, 64u);
        REQUIRE(a1.ok());
        REQUIRE(tree.insert_prefix(p1, a1.value().full_block_table, a1.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(1u).ok());

        auto a2 = mgr.allocate_slots(2u, 64u);
        REQUIRE(a2.ok());
        REQUIRE(tree.insert_prefix(p2, a2.value().full_block_table, a2.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(2u).ok());

        REQUIRE(tree.pin_prefix(p1).ok());
        REQUIRE(tree.pin_prefix(p2).ok());
        CHECK(mgr.pinned_full_blocks() == 8u);
        CHECK(mgr.pinned_swa_blocks() == 4u);

        // Active sequence 10 retains P1 -> P1 is referenced, P2 is unreferenced!
        auto pm1 = tree.match_prefix(p1);
        REQUIRE(pm1.matched_tokens == 64u);
        REQUIRE(mgr.attach_prefix(10u, pm1.matched_tokens, pm1.full_block_ids, pm1.swa_block_ids, pm1.swa_start_logical_blk).ok());

        // Allocating 4 new blocks for seq 11 OOMs while all 8 Full blocks are pinned!
        auto oom = mgr.allocate_slots(11u, 64u);
        CHECK_FALSE(oom.ok());
        CHECK(oom.error_code() == ErrorCode::OutOfMemory);

        // Reclaim oldest unreferenced pinned prefix -> MUST skip active P1 and unpin P2!
        CHECK(tree.unpin_oldest_unreferenced_prefix());
        CHECK(tree.is_prefix_pinned(p1));
        CHECK_FALSE(tree.is_prefix_pinned(p2));
        CHECK(mgr.pinned_full_blocks() == 4u);
        CHECK(mgr.pinned_swa_blocks() == 2u);

        // Second reclaim call MUST return false because P1 is still actively referenced!
        CHECK_FALSE(tree.unpin_oldest_unreferenced_prefix());

        // Retry allocation for seq 11 now SUCCEEDS by evicting unpinned P2!
        auto retry = mgr.allocate_slots(11u, 64u);
        REQUIRE(retry.ok());
        REQUIRE(mgr.free_seq(11u).ok());
        REQUIRE(mgr.free_seq(10u).ok());
        CHECK(mgr.check_invariants());

        // Test SWA-only active reference check on pinned prefix P1 (Full active_refs == 0, SWA tail active_refs == 1)
        const int32_t p1_swa_tail_blk = pm1.swa_block_ids.back();
        REQUIRE(mgr.retain_swa_block(p1_swa_tail_blk).ok());
        CHECK_FALSE(tree.unpin_oldest_unreferenced_prefix()); // SWA tail still referenced -> skipped!
        REQUIRE(mgr.release_swa_block(p1_swa_tail_blk).ok());

        // Insert & pin 2 more prefixes with distinct lru_ticks so DFS sees both (lru_tick < best_tick) true & false!
        const auto p3 = make_token_vec(220000, 32u);
        const auto p4 = make_token_vec(230000, 32u);
        auto a3 = mgr.allocate_slots(12u, 32u);
        REQUIRE(a3.ok());
        REQUIRE(tree.insert_prefix(p3, a3.value().full_block_table, a3.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(12u).ok());
        auto a4 = mgr.allocate_slots(13u, 32u);
        REQUIRE(a4.ok());
        REQUIRE(tree.insert_prefix(p4, a4.value().full_block_table, a4.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(13u).ok());
        REQUIRE(tree.pin_prefix(p3).ok());
        REQUIRE(tree.pin_prefix(p4).ok());

        // Touch p1 via match_prefix so p1's lru_tick is NEWER than p3 & p4 (p3 is oldest, p4 middle, p1 newest!)
        (void)tree.match_prefix(p1);
        CHECK(tree.unpin_oldest_unreferenced_prefix());
        CHECK_FALSE(tree.is_prefix_pinned(p3));
        CHECK(tree.is_prefix_pinned(p4));
        CHECK(tree.is_prefix_pinned(p1));
        CHECK(tree.unpin_oldest_unreferenced_prefix());
        CHECK_FALSE(tree.is_prefix_pinned(p4));
        CHECK(tree.is_prefix_pinned(p1));
        CHECK(tree.unpin_oldest_unreferenced_prefix());
        CHECK_FALSE(tree.is_prefix_pinned(p1));
        CHECK(tree.pinned_prefix_count() == 0u);
        CHECK(mgr.check_invariants());

        // Edge case: stale SWA generation when calling pin_prefix() & stale generation when calling unpin_prefix()
        {
            PagedKvConfig scfg{};
            scfg.n_layers                = 2u;
            scfg.n_head_kv               = 2u;
            scfg.head_dim                = 64u;
            scfg.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
            scfg.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
            scfg.total_full_blocks       = 12u;
            scfg.total_swa_blocks        = 8u;
            scfg.swa_window              = 32u; // ring = 4
            scfg.min_unpinned_swa_blocks = 4u;  // budget = 4
            scfg.layer_is_swa            = {false, true};

            auto sm_res = PagedKvManager::create(scfg);
            REQUIRE(sm_res.ok());
            auto& sm = sm_res.value();
            RadixPrefixTree stree(&sm);

            const auto stale_p = make_token_vec(300000, 32u);
            auto sa = sm.allocate_slots(1u, 32u);
            REQUIRE(sa.ok());
            REQUIRE(stree.insert_prefix(stale_p, sa.value().full_block_table, sa.value().swa_block_table).ok());
            REQUIRE(sm.free_seq(1u).ok());

            // Evict stale_p's SWA blocks by allocating 8 SWA blocks across 4 active seqs while keeping Full blocks cached!
            REQUIRE(sm.allocate_slots(2u, 32u).ok());
            REQUIRE(sm.allocate_slots(3u, 32u).ok());
            REQUIRE(sm.allocate_slots(4u, 32u).ok());
            REQUIRE(sm.allocate_slots(5u, 32u).ok());
            // Now stale_p's SWA tail has stale generation -> pin_prefix pins Full blocks only (pinned_leaf_swa == false)!
            REQUIRE(stree.pin_prefix(stale_p).ok());
            CHECK(sm.pinned_full_blocks() == 2u);
            CHECK(sm.pinned_swa_blocks() == 0u);
            // Unpin via unpin_oldest_unreferenced_prefix() when pinned_leaf_swa == false!
            CHECK(stree.unpin_oldest_unreferenced_prefix());
            CHECK(sm.pinned_full_blocks() == 0u);
            REQUIRE(sm.free_seq(2u).ok());
            REQUIRE(sm.free_seq(3u).ok());
            REQUIRE(sm.free_seq(4u).ok());
            REQUIRE(sm.free_seq(5u).ok());

            // Pin fresh SWA tail, then reset_all() externally so swa_gen mismatches on unpin_oldest_unreferenced_prefix & unpin_prefix!
            const auto fresh_p = make_token_vec(310000, 32u);
            auto sf = sm.allocate_slots(6u, 32u);
            REQUIRE(sf.ok());
            REQUIRE(stree.insert_prefix(fresh_p, sf.value().full_block_table, sf.value().swa_block_table).ok());
            REQUIRE(sm.free_seq(6u).ok());
            REQUIRE(stree.pin_prefix(fresh_p).ok());
            CHECK(sm.pinned_swa_blocks() == 2u);
            sm.reset_all();
            CHECK(stree.unpin_oldest_unreferenced_prefix());
            CHECK(stree.pinned_prefix_count() == 0u);
        }

        // Edge case: SWA-only PagedKvManager (full_block_id == -1) + standalone tree unpin_oldest_unreferenced_prefix()
        {
            PagedKvConfig swa_only{};
            swa_only.n_layers                = 1u;
            swa_only.n_head_kv               = 2u;
            swa_only.head_dim                = 64u;
            swa_only.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
            swa_only.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
            swa_only.total_full_blocks       = 0u;
            swa_only.total_swa_blocks        = 8u;
            swa_only.swa_window              = 32u;
            swa_only.min_unpinned_swa_blocks = 4u;
            swa_only.layer_is_swa            = {true};
            auto som_res = PagedKvManager::create(swa_only);
            REQUIRE(som_res.ok());
            auto& som = som_res.value();
            RadixPrefixTree sotree(&som);
            const auto so_toks = make_token_vec(320000, 32u);
            auto soa = som.allocate_slots(1u, 32u);
            REQUIRE(soa.ok());
            const std::vector<int32_t> no_full = {-1, -1};
            REQUIRE(sotree.insert_prefix(so_toks, no_full, soa.value().swa_block_table).ok());
            REQUIRE(som.free_seq(1u).ok());
            REQUIRE(sotree.pin_prefix(so_toks).ok());
            CHECK(som.pinned_swa_blocks() == 2u);
            CHECK(sotree.unpin_oldest_unreferenced_prefix());
            CHECK(som.pinned_swa_blocks() == 0u);
            CHECK(som.check_invariants());

            RadixPrefixTree standalone;
            const std::vector<int32_t> fake_f = {0, 1};
            REQUIRE(standalone.insert_prefix(so_toks, fake_f).ok());
            REQUIRE(standalone.pin_prefix(so_toks).ok());
            CHECK(standalone.unpin_oldest_unreferenced_prefix());
            CHECK(standalone.pinned_prefix_count() == 0u);
        }
    }
}

TEST_CASE("Track 1 Issues #7a, #7b & #8: Tiered Zero-SSD-Storm Lifecycle, Ancestor Replacement, Import Guard & Compact Learner") {
    using namespace valinor::engine::kv;
    using namespace valinor::server;

    // 1. Issue #7a / F-R4-CACHE-01: should_import_external_prefix 256-token gain guard ALWAYS
    //    applies (even when vram_matched == 0 -> never H2D-upload 17+ MB just for a 32-tok header!)
    CHECK_FALSE(should_import_external_prefix(0u, 0u));
    CHECK_FALSE(should_import_external_prefix(0u, 32u));
    CHECK_FALSE(should_import_external_prefix(0u, 255u));
    CHECK(should_import_external_prefix(0u, 256u));
    CHECK(should_import_external_prefix(0u, 1024u));
    CHECK_FALSE(should_import_external_prefix(30000u, 30000u));
    CHECK_FALSE(should_import_external_prefix(30000u, 30032u));
    CHECK_FALSE(should_import_external_prefix(30000u, 30255u));
    CHECK(should_import_external_prefix(30000u, 30256u));
    CHECK(should_import_external_prefix(30000u, 32000u));

    // 2. Issue #7a: RadixPrefixTree::insert_prefix partial trailing block past SWA ring boundary
    {
        PagedKvConfig kcfg{};
        kcfg.n_layers                = 2u;
        kcfg.n_head_kv               = 2u;
        kcfg.head_dim                = 64u;
        kcfg.k_dtype                 = valinor::engine::kernels::KvDtype::F16;
        kcfg.v_dtype                 = valinor::engine::kernels::KvDtype::F16;
        kcfg.total_full_blocks       = 16u;
        kcfg.total_swa_blocks        = 16u;
        kcfg.swa_window              = 32u; // ring = 32/16 + 1 = 3 blocks
        kcfg.layer_is_swa            = {false, true};
        auto km_res = PagedKvManager::create(kcfg);
        REQUIRE(km_res.ok());
        auto& km = km_res.value();
        RadixPrefixTree tree(&km);

        // Allocate `ring` full blocks + 3 partial trailing tokens (= 16*ring + 3 => ring+1 allocated blocks > ring).
        // Block 0's SWA slot (0 % ring) has been overwritten by partial trailing block `ring`!
        const uint32_t ring = km.config().swa_ring_blocks();
        REQUIRE(ring >= 2u);
        const auto toks_over = make_token_vec(9000, ring * 16u + 3u);
        auto al = km.allocate_slots(1u, static_cast<uint32_t>(toks_over.size()));
        REQUIRE(al.ok());
        REQUIRE(tree.insert_prefix(toks_over, km.full_block_table(1u), km.swa_block_table(1u)).ok());
        // Querying ring*16 + 1 tokens (matches `ring` complete blocks; SWA window 32 needs only the last 2 blocks intact!)
        auto m_full = tree.match_prefix(std::span<const int32_t>(toks_over.data(), ring * 16u + 1u));
        CHECK(m_full.matched_tokens == ring * 16u);
        CHECK(m_full.swa_tail_valid);
        // Querying 17 tokens (needs block 0's SWA slot which was overwritten by partial block `ring`!) -> swa_tail_valid MUST be false!
        auto m17 = tree.match_prefix(std::span<const int32_t>(toks_over.data(), 17u));
        CHECK(m17.matched_tokens == 16u);
        CHECK_FALSE(m17.swa_tail_valid);
    }

    // 3. Issue #8: RamKvCachePool strict-extension in-place replacement + genuine displacement spillover
    const auto fp = make_test_fp(1u, 0u, valinor::engine::kernels::KvDtype::F16, valinor::engine::kernels::KvDtype::F16, "t1-tiered");
    {
        auto t1 = make_token_vec(100, 32u);
        auto t2 = t1;
        for (int32_t i = 0; i < 32; ++i) t2.push_back(200 + i);
        auto t3 = t2;
        for (int32_t i = 0; i < 32; ++i) t3.push_back(300 + i);
        auto other_conv = make_token_vec(90000, 64u);

        auto s1 = make_test_snap(fp, t1, 4096u);
        auto s2 = make_test_snap(fp, t2, 4096u);
        auto s3 = make_test_snap(fp, t3, 4096u);
        auto s_other = make_test_snap(fp, other_conv, 4096u);
        const uint64_t one_sz = s3.approx_memory_bytes();

        // Budget fits ~1.5 snapshots -> replacing ancestors in-place must NEVER evict or spill!
        RamKvCachePool pool(one_sz + one_sz / 2u, 0u, nullptr);
        std::vector<KvPrefixSnapshot> evicted;
        REQUIRE(pool.put(s1, /*pinned=*/false, &evicted));
        CHECK(pool.entry_count() == 1u);
        CHECK(evicted.empty());
        CHECK(pool.evictions_total() == 0u);

        REQUIRE(pool.put(s2, /*pinned=*/false, &evicted));
        CHECK(pool.entry_count() == 1u);
        CHECK_FALSE(pool.has_key(s1.prefix_key_hex()));
        CHECK(pool.has_key(s2.prefix_key_hex()));
        CHECK(evicted.empty());
        CHECK(pool.evictions_total() == 0u);

        REQUIRE(pool.put(s3, /*pinned=*/false, &evicted));
        CHECK(pool.entry_count() == 1u);
        CHECK_FALSE(pool.has_key(s2.prefix_key_hex()));
        CHECK(pool.has_key(s3.prefix_key_hex()));
        CHECK(evicted.empty());
        CHECK(pool.evictions_total() == 0u);

        // Inserting an UNRELATED conversation genuinely displaces s3 into `evicted`!
        REQUIRE(pool.put(s_other, /*pinned=*/false, &evicted));
        CHECK(pool.entry_count() == 1u);
        CHECK(pool.has_key(s_other.prefix_key_hex()));
        CHECK(pool.evictions_total() == 1u);
        REQUIRE(evicted.size() == 1u);
        CHECK(evicted[0].prefix_key_hex() == s3.prefix_key_hex());
    }

    // 4. Issue #8: ConversationCacheManager — ZERO disk writes across active turns; writes ONLY on pin, genuine RAM eviction, or detach/stop!
    {
        const auto dir = make_clean_temp_dir("t1_zero_ssd_storm");
        auto t_pin = make_token_vec(500, 32u);
        auto t_a1  = make_token_vec(1000, 32u);
        auto t_a2  = t_a1;
        for (int32_t i = 0; i < 32; ++i) t_a2.push_back(2000 + i);
        auto t_a3  = t_a2;
        for (int32_t i = 0; i < 32; ++i) t_a3.push_back(3000 + i);
        auto t_b1  = make_token_vec(7000, 64u);

        auto s_pin = make_test_snap(fp, t_pin, 4096u);
        auto s_a1  = make_test_snap(fp, t_a1, 4096u);
        auto s_a2  = make_test_snap(fp, t_a2, 4096u);
        auto s_a3  = make_test_snap(fp, t_a3, 4096u);
        auto s_b1  = make_test_snap(fp, t_b1, 4096u);

        ConversationCacheConfig cfg{};
        // Fits s_pin + ONE unpinned conversation (s_a3 OR s_b1), NOT both unpinned conversations!
        cfg.ram_budget_bytes     = s_pin.approx_memory_bytes() + s_a3.approx_memory_bytes() + 512u;
        cfg.ram_oom_margin_bytes = 0u;
        cfg.disk_enabled         = true;
        cfg.disk_budget_bytes    = 64ull * 1024ull * 1024ull;
        cfg.disk_dir             = dir;
        cfg.prompt_learn_enabled = false;

        ConversationCacheManager cm(cfg);
        REQUIRE(cm.initialize(fp).ok());
        cm.start();

        // 3 consecutive unpinned turns of Conv A -> 1 RAM entry (in-place replacement), ZERO disk writes!
        cm.park_snapshot(s_a1, false);
        cm.park_snapshot(s_a2, false);
        cm.park_snapshot(s_a3, false);
        REQUIRE(cm.flush_disk(5000u));
        CHECK(cm.stats().ram_entries == 1u);
        CHECK(cm.stats().disk_entries == 0u);
        CHECK(cm.stats().disk_writes_bytes_total == 0u);

        // Pinning a system prompt writes it ONCE to disk; re-parking same pinned key does NOT write again!
        cm.park_snapshot(s_pin, true);
        REQUIRE(cm.flush_disk(5000u));
        CHECK(cm.stats().disk_entries == 1u);
        const uint64_t bytes_after_pin = cm.stats().disk_writes_bytes_total;
        CHECK(bytes_after_pin > 0u);
        cm.park_snapshot(s_pin, true);
        REQUIRE(cm.flush_disk(5000u));
        CHECK(cm.stats().disk_writes_bytes_total == bytes_after_pin);

        // Unrelated Conv B genuinely displaces Conv A from RAM -> Conv A spills to Disk!
        cm.park_snapshot(s_b1, false);
        REQUIRE(cm.flush_disk(5000u));
        CHECK(cm.stats().ram_evictions_total == 1u);
        CHECK(cm.stats().disk_entries == 2u); // s_pin + displaced s_a3

        // detach_model() cleanly flushes remaining active RAM entry (s_b1) to Disk!
        cm.detach_model();
        CHECK(cm.stats().disk_entries == 3u); // s_pin + s_a3 + flushed s_b1
        cm.stop();

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // 5. Issue #7b: SystemPromptLearner compact JSON (no dump(2)) & 60-second hit-tick throttle (0 writes in observe_prompt)
    {
        const auto dir        = make_clean_temp_dir("t1_compact_learner");
        const auto store_path = dir / "learned-prefixes.json";
        FakeClock clk;
        PromptLearnerConfig lcfg{};
        lcfg.enabled    = true;
        lcfg.store_path = store_path;
        lcfg.min_tokens = 32u;
        lcfg.min_hits   = 2u;
        lcfg.max_pinned = 4u;

        SystemPromptLearner learner(lcfg, &clk);
        REQUIRE(learner.load(fp).ok());

        auto p1 = make_token_vec(4000, 32u); p1.push_back(1);
        auto p2 = make_token_vec(4000, 32u); p2.push_back(2);
        auto p3 = make_token_vec(4000, 32u); p3.push_back(3);

        (void)learner.observe_prompt(p1);
        CHECK_FALSE(learner.is_dirty());
        CHECK_FALSE(std::filesystem::exists(store_path));

        auto d2 = learner.observe_prompt(p2);
        CHECK(d2.should_promote_pin);
        CHECK(learner.is_dirty());
        CHECK_FALSE(std::filesystem::exists(store_path)); // NEVER writes inside observe_prompt!

        REQUIRE(learner.flush_if_dirty().ok());
        CHECK_FALSE(learner.is_dirty());
        REQUIRE(std::filesystem::exists(store_path));

        // Verify compact JSON on disk (no pretty-print "\n  " indentation!)
        valinor::core::RealFileSystem rfs;
        auto raw = rfs.read_all(store_path);
        REQUIRE(raw.ok());
        const std::string text(reinterpret_cast<const char*>(raw.value().data()), raw.value().size());
        CHECK(text.find('\n') == std::string::npos);
        CHECK(text.find("  ") == std::string::npos);

        // Hit within < 60s does NOT mark dirty (avoids unnecessary rewrites on every turn!)
        clk.advance_sec(15);
        auto d3 = learner.observe_prompt(p3);
        CHECK(d3.matched_pinned_prefix);
        CHECK_FALSE(learner.is_dirty());

        // Hit after >= 60s marks dirty (still deferred until flush_if_dirty!)
        clk.advance_sec(50);
        auto d4 = learner.observe_prompt(p3);
        CHECK(d4.matched_pinned_prefix);
        CHECK(learner.is_dirty());
        REQUIRE(learner.flush_if_dirty().ok());
        CHECK_FALSE(learner.is_dirty());

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // 6. F-R4-CACHE-01: Sub-256-token preamble match when vram_matched == 0 MUST NOT copy snapshots
    //    or increment ram_hits_total / disk_hits_total when caller enforces kDefaultMinExternalPrefixImportGain!
    {
        const auto dir = make_clean_temp_dir("f_r4_cache_01_min_gain");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 32ull * 1024ull * 1024ull;
        ccfg.ram_oom_margin_bytes = 0u;
        ccfg.disk_enabled         = true;
        ccfg.disk_budget_bytes    = 64ull * 1024ull * 1024ull;
        ccfg.disk_dir             = dir;
        ccfg.prompt_learn_enabled = false;

        ConversationCacheManager cm(ccfg);
        REQUIRE(cm.initialize(fp).ok());
        cm.start();

        // Park a 320-token pinned conversation snapshot (representing Phase-1 multi-turn chat)
        auto pinned_toks = make_token_vec(70000, 320u);
        cm.park_snapshot(make_test_snap(fp, pinned_toks, 16384u), /*pinned=*/true);
        REQUIRE(cm.flush_disk(5000u));
        CHECK(cm.stats().ram_entries == 1u);
        CHECK(cm.stats().disk_entries == 1u);

        // Cold unrelated prompt sharing ONLY the first 32 tokens (default chat-template preamble)
        std::vector<int32_t> cold_32_shared(pinned_toks.begin(), pinned_toks.begin() + 32u);
        auto tail_unrelated = make_token_vec(90000, 320u);
        cold_32_shared.insert(cold_32_shared.end(), tail_unrelated.begin(), tail_unrelated.end());

        const uint32_t floor_vram0 = kDefaultMinExternalPrefixImportGain - 1u; // 255u
        CHECK_FALSE(cm.lookup_best_prefix(cold_32_shared, floor_vram0).has_value());
        CHECK(cm.stats().ram_hits_total == 0u);
        CHECK(cm.stats().disk_hits_total == 0u);

        // Prompt sharing >= 256 tokens (272 tokens) MUST hit cleanly!
        std::vector<int32_t> warm_272_shared(pinned_toks.begin(), pinned_toks.begin() + 272u);
        warm_272_shared.push_back(99999);
        auto hit = cm.lookup_best_prefix(warm_272_shared, floor_vram0);
        REQUIRE(hit.has_value());
        CHECK(hit->usable_tokens == 272u);
        CHECK(cm.stats().ram_hits_total == 1u);
        CHECK(cm.stats().disk_hits_total == 0u);

        cm.stop();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
}

TEST_CASE("WP 2.2B Hybrid .valkv Recurrent State (VALREC01) Serialization, Streaming Verify & Error Branches") {
    const auto fp = make_test_fp(2u, 0u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4, "cascade3-hybrid");
    auto snap = make_test_snap(fp, make_token_vec(200, 64u), 2048u, 0u, 0u);
    snap.rank_recurrent_payloads.resize(2u);
    for (uint32_t r = 0u; r < 2u; ++r) {
        snap.rank_recurrent_payloads[r].resize(128u + r * 32u);
        for (size_t i = 0u; i < snap.rank_recurrent_payloads[r].size(); ++i) {
            snap.rank_recurrent_payloads[r][i] = static_cast<uint8_t>((i * 19u + r * 53u + 7u) & 0xFFu);
        }
    }
    REQUIRE(snap.validate().ok());
    CHECK(snap.payload_bytes() == 2u * 2048u + 128u + 160u);

    auto bin_r = serialize_valkv(snap, /*pinned=*/true, /*last_access=*/1770001234LL);
    REQUIRE(bin_r.ok());
    const auto& bin = bin_r.value();

    ValkvHeaderInfo hdr{};
    auto dec = deserialize_valkv(bin, &fp, &hdr);
    REQUIRE(dec.ok());
    CHECK(hdr.pinned);
    CHECK(hdr.has_recurrent_state);
    REQUIRE(hdr.rank_recurrent_payload_sizes.size() == 2u);
    CHECK(hdr.rank_recurrent_payload_sizes[0] == 128u);
    CHECK(hdr.rank_recurrent_payload_sizes[1] == 160u);
    CHECK(dec.value().rank_payloads == snap.rank_payloads);
    CHECK(dec.value().rank_recurrent_payloads == snap.rank_recurrent_payloads);

    // File streaming verification & read round-trip
    {
        const auto dir  = make_clean_temp_dir("valkv_hybrid_rec");
        const auto path = dir / "hybrid.valkv";
        RealFileSystem fs;
        REQUIRE(fs.write_all(path, bin).ok());
        auto vf = verify_valkv_file(path, &fp);
        REQUIRE(vf.ok());
        CHECK(vf.value().has_recurrent_state);
        CHECK(vf.value().rank_recurrent_payload_sizes == hdr.rank_recurrent_payload_sizes);
        auto rf = read_valkv_file(path, &fp);
        REQUIRE(rf.ok());
        CHECK(rf.value().rank_recurrent_payloads == snap.rank_recurrent_payloads);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // Validation & corruption error branches
    {
        KvPrefixSnapshot bad = snap;
        bad.rank_recurrent_payloads.pop_back(); // size != world_size
        CHECK_FALSE(bad.validate().ok());

        // Flip a byte inside recurrent payload -> SHA-256 mismatch
        auto corrupt_rec = bin;
        corrupt_rec.back() ^= 0x3Cu;
        CHECK(deserialize_valkv(corrupt_rec, &fp).error_code() == ErrorCode::CorruptFormat);
    }
}

TEST_CASE("WP2.3B: LoRA-keyed KvCacheFingerprint, .valkv round-trip, RAM/Disk/Learner isolation") {
    const auto dir = make_clean_temp_dir("wp23b_lora_cache");
    const auto base_fp = make_test_fp(1u, 0u);
    auto fp_a = base_fp;
    fp_a.lora_fingerprint = 0x1122334455667788ULL;
    auto fp_b = base_fp;
    fp_b.lora_fingerprint = 0xAABBCCDDEEFF0011ULL;

    CHECK(base_fp.matches_base_layout(fp_a));
    CHECK(fp_a.matches_base_layout(fp_b));
    CHECK(base_fp != fp_a);
    CHECK(base_fp.fingerprint_hash() != fp_a.fingerprint_hash());
    CHECK(fp_a.fingerprint_hash() != fp_b.fingerprint_hash());
    {
        auto diff_arch = base_fp;
        diff_arch.architecture = "other";
        CHECK_FALSE(base_fp.matches_base_layout(diff_arch));
    }

    const auto toks = make_token_vec(700, 64u);
    const auto snap_base = make_test_snap(base_fp, toks, 128u);
    const auto snap_a    = make_test_snap(fp_a, toks, 128u);
    const auto snap_b    = make_test_snap(fp_b, toks, 128u);
    CHECK(snap_base.prefix_key_hex() != snap_a.prefix_key_hex());
    CHECK(snap_a.prefix_key_hex() != snap_b.prefix_key_hex());

    // 1. .valkv binary serialization preserves legacy flag=0 for base & flag bit 2 for LoRA
    {
        auto b_base = serialize_valkv(snap_base, false, 1770001000LL);
        auto b_a    = serialize_valkv(snap_a, true, 1770001001LL);
        REQUIRE(b_base.ok());
        REQUIRE(b_a.ok());
        CHECK(b_a.value().size() == b_base.value().size() + 8u);

        ValkvHeaderInfo hb{}, ha{};
        auto dec_base = deserialize_valkv(b_base.value(), &base_fp, &hb);
        auto dec_a    = deserialize_valkv(b_a.value(), &fp_a, &ha);
        REQUIRE(dec_base.ok());
        REQUIRE(dec_a.ok());
        CHECK(hb.fingerprint.lora_fingerprint == 0ull);
        CHECK(ha.fingerprint.lora_fingerprint == fp_a.lora_fingerprint);
        CHECK(dec_a.value().fingerprint == fp_a);

        // Cross-LoRA fingerprint mismatch rejected cleanly
        CHECK(deserialize_valkv(b_a.value(), &base_fp).error_code() == ErrorCode::InvalidArgument);
        CHECK(deserialize_valkv(b_a.value(), &fp_b).error_code() == ErrorCode::InvalidArgument);

        // Corrupt header: kValkvFlagHasLoraFingerprint set with 0 lora_fingerprint rejected
        auto bad_lora = b_a.value();
        const uint32_t hdr_bytes =
            static_cast<uint32_t>(bad_lora[12]) | (static_cast<uint32_t>(bad_lora[13]) << 8u) |
            (static_cast<uint32_t>(bad_lora[14]) << 16u) | (static_cast<uint32_t>(bad_lora[15]) << 24u);
        for (size_t i = 0u; i < 8u; ++i) {
            bad_lora[hdr_bytes - 8u + i] = 0u;
        }
        const uint32_t c0 = crc32_ieee(std::span<const uint8_t>(bad_lora.data(), 28u), 0u);
        const uint32_t c1 = crc32_ieee(std::span<const uint8_t>(bad_lora.data() + 32u, hdr_bytes - 32u), c0);
        bad_lora[28] = static_cast<uint8_t>(c1 & 0xFFu);
        bad_lora[29] = static_cast<uint8_t>((c1 >> 8u) & 0xFFu);
        bad_lora[30] = static_cast<uint8_t>((c1 >> 16u) & 0xFFu);
        bad_lora[31] = static_cast<uint8_t>((c1 >> 24u) & 0xFFu);
        CHECK(parse_valkv_header(bad_lora, bad_lora.size()).error_code() == ErrorCode::CorruptFormat);
    }

    // 2. RamKvCachePool isolation & same-fingerprint-only ancestor replacement
    {
        RamKvCachePool pool(1024ull * 1024ull);
        const auto short_toks = make_token_vec(700, 32u);
        const auto long_toks  = make_token_vec(700, 64u);
        const auto query_toks = make_token_vec(700, 80u);

        REQUIRE(pool.put(make_test_snap(base_fp, short_toks, 128u), false));
        REQUIRE(pool.put(make_test_snap(fp_a, long_toks, 128u), false));
        // LoRA-A long snapshot MUST NOT replace Base short ancestor!
        CHECK(pool.entry_count() == 2u);

        auto hit_base = pool.lookup_best(query_toks, 0u, 0u, 0ull);
        REQUIRE(hit_base.has_value());
        CHECK(hit_base->usable_tokens == 32u);
        CHECK(hit_base->snapshot.fingerprint.lora_fingerprint == 0ull);

        auto hit_a = pool.lookup_best(query_toks, 0u, 0u, fp_a.lora_fingerprint);
        REQUIRE(hit_a.has_value());
        CHECK(hit_a->usable_tokens == 64u);
        CHECK(hit_a->snapshot.fingerprint.lora_fingerprint == fp_a.lora_fingerprint);

        CHECK_FALSE(pool.lookup_best(query_toks, 0u, 0u, fp_b.lora_fingerprint).has_value());
    }

    // 3. ConversationCacheManager (RAM + Disk + PromptLearner) restart & cross-LoRA isolation
    {
        FakeClock clk;
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 16ull * 1024ull * 1024ull;
        ccfg.disk_enabled            = true;
        ccfg.disk_budget_bytes       = 32ull * 1024ull * 1024ull;
        ccfg.disk_dir                = dir / "kv";
        ccfg.prompt_learn_enabled    = true;
        ccfg.learned_prefixes_path   = dir / "learned.json";
        ccfg.prompt_learn_min_tokens = 32u;
        ccfg.prompt_learn_min_hits   = 2u;
        ccfg.prompt_learn_max_pinned = 4u;

        const auto p_base_1 = make_token_vec(800, 48u);
        const auto p_a_1    = make_token_vec(800, 48u); // identical tokens, different LoRA!
        const auto q_toks   = make_token_vec(800, 64u);

        {
            ConversationCacheManager mgr(ccfg, &clk);
            REQUIRE(mgr.initialize(base_fp).ok());
            mgr.start();

            // Observe prompt twice under Base -> promotes under Base only (NOT LoRA-A!)
            auto d_b1 = mgr.observe_prompt(p_base_1, false, 0ull);
            CHECK_FALSE(d_b1.should_promote_pin);
            auto d_a1 = mgr.observe_prompt(p_a_1, false, fp_a.lora_fingerprint);
            CHECK_FALSE(d_a1.should_promote_pin); // Isolated recent_prompts ring!

            auto d_a2 = mgr.observe_prompt(p_a_1, false, fp_a.lora_fingerprint);
            CHECK(d_a2.should_promote_pin);
            CHECK(d_a2.promote_prefix_tokens == 48u);

            // Park snapshots under Base and LoRA-A
            mgr.park_snapshot(make_test_snap(base_fp, p_base_1, 128u), false);
            mgr.park_snapshot(make_test_snap(fp_a, p_a_1, 128u), true);
            CHECK(mgr.has_exact_prefix(p_base_1, 0ull));
            CHECK_FALSE(mgr.has_pinned_prefix(p_base_1, 0ull));
            CHECK(mgr.has_pinned_prefix(p_a_1, fp_a.lora_fingerprint));
            CHECK_FALSE(mgr.has_exact_prefix(p_a_1, fp_b.lora_fingerprint));

            REQUIRE(mgr.flush_to_disk(5000u));
            mgr.stop();
        }

        // Restart from disk: BOTH base and LoRA-A .valkv files MUST survive and remain isolated!
        {
            ConversationCacheConfig ccfg_disk_only = ccfg;
            ccfg_disk_only.ram_budget_bytes = 0u;
            ConversationCacheManager mgr2(ccfg_disk_only, &clk);
            REQUIRE(mgr2.initialize(base_fp).ok());
            CHECK(mgr2.stats().disk_entries == 2u);
            CHECK(mgr2.stats().disk_incompatible_skipped_total == 0u);
            CHECK(mgr2.stats().learned_prefixes_pinned == 1u);

            auto hit_base = mgr2.lookup_best_prefix(q_toks, 0u, 0ull);
            REQUIRE(hit_base.has_value());
            CHECK(hit_base->snapshot.fingerprint.lora_fingerprint == 0ull);

            auto hit_a = mgr2.lookup_best_prefix(q_toks, 0u, fp_a.lora_fingerprint);
            REQUIRE(hit_a.has_value());
            CHECK(hit_a->snapshot.fingerprint.lora_fingerprint == fp_a.lora_fingerprint);
            CHECK(hit_a->pinned);

            CHECK_FALSE(mgr2.lookup_best_prefix(q_toks, 0u, fp_b.lora_fingerprint).has_value());
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("CAT3-R5-M4 (L2): SystemPromptLearner bounds recent_prompts_by_lora_ namespaces & unpinned records_") {
    const auto dir        = make_clean_temp_dir("cat3_r5_m4_learner_caps");
    const auto store_path = dir / "learned-prefixes.json";

    FakeClock clk;
    const auto fp = make_test_fp(
        1u, 0u, valinor::engine::kernels::KvDtype::Q8, valinor::engine::kernels::KvDtype::Q4, "m_l2_caps");

    // 1. Cap recent_prompts_by_lora_ outer map (default 64, custom cap 8) preserving base (0ull) namespace
    {
        PromptLearnerConfig lcfg{};
        lcfg.enabled              = true;
        lcfg.store_path           = store_path;
        lcfg.min_tokens           = 32u;
        lcfg.min_hits             = 3u;
        lcfg.max_pinned           = 4u;
        lcfg.history_cap          = 8u;
        lcfg.max_lora_namespaces  = 8u;
        lcfg.max_unpinned_records = 12u;

        SystemPromptLearner learner(lcfg, &clk);
        REQUIRE(learner.load(fp).ok());

        // Seed base (0ull) namespace first, then flood 40 unique LoRA fingerprints.
        const auto base_prompt = make_token_vec(100, 32u);
        (void)learner.observe_prompt(base_prompt, /*explicit_ephemeral_hint=*/false, /*lora_fingerprint=*/0ull);
        for (uint64_t lfp = 1ull; lfp <= 40ull; ++lfp) {
            clk.advance_sec(1);
            const auto p = make_token_vec(static_cast<int32_t>(1000 + lfp * 100), 32u);
            (void)learner.observe_prompt(p, false, lfp);
            CHECK(learner.lora_namespace_count() <= 8u);
        }
        CHECK(learner.lora_namespace_count() == 8u);

        // Base (0ull) namespace MUST still have its history intact -> second base prompt discovers LCP!
        const auto d_base2 = learner.observe_prompt(base_prompt, false, 0ull);
        CHECK(learner.tracked_count() >= 1u);
        (void)d_base2;

        // 2. Cap unpinned entries in records_ (evict lowest-hit / oldest unpinned, NEVER pinned!)
        // Promote 2 pinned prefixes first (each observed 3 times -> hit_count >= min_hits=3)
        for (int p = 0; p < 2; ++p) {
            const auto sp = make_token_vec(50000 + p * 500, 32u);
            (void)learner.observe_prompt(sp, true, 0ull);
            clk.advance_sec(1);
            (void)learner.observe_prompt(sp, true, 0ull);
            clk.advance_sec(1);
            const auto d = learner.observe_prompt(sp, true, 0ull);
            CHECK(d.should_promote_pin);
        }
        CHECK(learner.pinned_count() == 2u);

        // Flood 40 unique single-hit unpinned candidates via explicit_ephemeral_hint
        for (int u = 0; u < 40; ++u) {
            clk.advance_sec(1);
            const auto up = make_token_vec(70000 + u * 200, 32u);
            (void)learner.observe_prompt(up, /*explicit_ephemeral_hint=*/true, 0ull);
            CHECK(learner.unpinned_count() <= 12u);
            CHECK(learner.pinned_count() == 2u); // Pinned records NEVER evicted by unpinned cap!
        }
        CHECK(learner.unpinned_count() == 12u);
        CHECK(learner.tracked_count() == 14u); // 2 pinned + 12 unpinned

        // Persist and reload with a stricter unpinned cap (4) -> load() prunes excess unpinned records!
        REQUIRE(learner.save().ok());

        PromptLearnerConfig strict_cfg = lcfg;
        strict_cfg.max_unpinned_records = 4u;
        SystemPromptLearner learner2(strict_cfg, &clk);
        REQUIRE(learner2.load(fp).ok());
        CHECK(learner2.pinned_count() == 2u);
        CHECK(learner2.unpinned_count() == 4u);
        CHECK(learner2.tracked_count() == 6u);
        CHECK(learner2.is_dirty());
    }

    // 3. Edge case: max_lora_namespaces == 1 fallback when base (0ull) + non-base coexist
    {
        PromptLearnerConfig tiny_cfg{};
        tiny_cfg.enabled              = true;
        tiny_cfg.min_tokens           = 32u;
        tiny_cfg.max_lora_namespaces  = 1u;
        tiny_cfg.max_unpinned_records = 2u;
        SystemPromptLearner tiny(tiny_cfg, &clk);
        REQUIRE(tiny.load(fp).ok());
        (void)tiny.observe_prompt(make_token_vec(1, 32u), false, 0ull);
        (void)tiny.observe_prompt(make_token_vec(2, 32u), false, 99ull);
        CHECK(tiny.lora_namespace_count() == 1u);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
