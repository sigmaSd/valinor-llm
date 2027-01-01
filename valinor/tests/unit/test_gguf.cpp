#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/gguf.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace valinor::core;

namespace {

class GgufBuilder {
public:
    explicit GgufBuilder(uint32_t version = 3) : version_(version) {}

    void add_kv_raw(const std::string& key, GgufValueType type, const std::vector<uint8_t>& payload) {
        kvs_.push_back({key, static_cast<uint32_t>(type), payload});
    }

    void add_kv_raw_type(const std::string& key, uint32_t raw_type, const std::vector<uint8_t>& payload) {
        kvs_.push_back({key, raw_type, payload});
    }

    template <typename T>
    void add_scalar(const std::string& key, GgufValueType type, T val) {
        std::vector<uint8_t> p(sizeof(T));
        std::memcpy(p.data(), &val, sizeof(T));
        add_kv_raw(key, type, p);
    }

    void add_bool(const std::string& key, bool v) {
        add_kv_raw(key, GgufValueType::Bool, {static_cast<uint8_t>(v ? 1 : 0)});
    }

    void add_string(const std::string& key, const std::string& s) {
        std::vector<uint8_t> p;
        append_le<uint64_t>(p, s.size());
        p.insert(p.end(), s.begin(), s.end());
        add_kv_raw(key, GgufValueType::String, p);
    }

    void add_u32_array(const std::string& key, const std::vector<uint32_t>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Uint32));
        append_le<uint64_t>(p, vals.size());
        for (uint32_t v : vals) append_le<uint32_t>(p, v);
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_u8_array(const std::string& key, const std::vector<uint8_t>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Uint8));
        append_le<uint64_t>(p, vals.size());
        p.insert(p.end(), vals.begin(), vals.end());
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_u64_array(const std::string& key, const std::vector<uint64_t>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Uint64));
        append_le<uint64_t>(p, vals.size());
        for (uint64_t v : vals) append_le<uint64_t>(p, v);
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_str_array(const std::string& key, const std::vector<std::string>& vals) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::String));
        append_le<uint64_t>(p, vals.size());
        for (const auto& s : vals) {
            append_le<uint64_t>(p, s.size());
            p.insert(p.end(), s.begin(), s.end());
        }
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_nested_array(const std::string& key, const std::vector<std::vector<uint16_t>>& nested) {
        std::vector<uint8_t> p;
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Array));
        append_le<uint64_t>(p, nested.size());
        for (const auto& inner : nested) {
            append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Uint16));
            append_le<uint64_t>(p, inner.size());
            for (uint16_t v : inner) append_le<uint16_t>(p, v);
        }
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_deeply_nested_array(const std::string& key, uint32_t depth) {
        std::vector<uint8_t> p;
        for (uint32_t d = 0; d < depth; ++d) {
            append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Array));
            append_le<uint64_t>(p, 1);
        }
        append_le<uint32_t>(p, static_cast<uint32_t>(GgufValueType::Uint8));
        append_le<uint64_t>(p, 1);
        p.push_back(7);
        add_kv_raw(key, GgufValueType::Array, p);
    }

    void add_tensor(const std::string& name, std::vector<uint64_t> dims, GgufQuantType qtype) {
        tensors_.push_back({name, std::move(dims), static_cast<uint32_t>(qtype), 0, true, false, 0});
    }

    void add_tensor_raw(const std::string& name, std::vector<uint64_t> dims, uint32_t raw_type,
                        uint64_t forced_bytes, bool custom_offset = false, uint64_t offset_val = 0) {
        tensors_.push_back({name, std::move(dims), raw_type, forced_bytes, false, custom_offset, offset_val});
    }

    std::vector<uint8_t> build(uint32_t alignment = 32) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        append_le<uint32_t>(out, version_);
        append_le<uint64_t>(out, tensors_.size());
        append_le<uint64_t>(out, kvs_.size());

        for (const auto& kv : kvs_) {
            append_le<uint64_t>(out, kv.key.size());
            out.insert(out.end(), kv.key.begin(), kv.key.end());
            append_le<uint32_t>(out, kv.raw_type);
            out.insert(out.end(), kv.payload.begin(), kv.payload.end());
        }

        uint64_t data_cursor = 0;
        for (const auto& t : tensors_) {
            uint64_t sz = t.forced_bytes;
            if (t.compute_size) {
                auto r = compute_tensor_byte_size(static_cast<GgufQuantType>(t.raw_type), t.dims);
                REQUIRE(r.ok());
                sz = r.value();
            }
            const uint64_t off = t.custom_offset ? t.offset_val : data_cursor;

            append_le<uint64_t>(out, t.name.size());
            out.insert(out.end(), t.name.begin(), t.name.end());
            append_le<uint32_t>(out, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_le<uint64_t>(out, d);
            append_le<uint32_t>(out, t.raw_type);
            append_le<uint64_t>(out, off);

            const uint64_t mask = static_cast<uint64_t>(alignment) - 1;
            data_cursor = (data_cursor + sz + mask) & ~mask;
        }

        const uint64_t mask = static_cast<uint64_t>(alignment) - 1;
        const size_t aligned_hdr = static_cast<size_t>((out.size() + mask) & ~mask);
        out.resize(aligned_hdr + static_cast<size_t>(data_cursor), 0xAB);
        return out;
    }

private:
    template <typename T>
    static void append_le(std::vector<uint8_t>& out, T val) {
        const auto* p = reinterpret_cast<const uint8_t*>(&val);
        out.insert(out.end(), p, p + sizeof(T));
    }

    struct KvItem {
        std::string          key;
        uint32_t             raw_type = 0;
        std::vector<uint8_t> payload;
    };
    struct TensorItem {
        std::string           name;
        std::vector<uint64_t> dims;
        uint32_t              raw_type      = 0;
        uint64_t              forced_bytes  = 0;
        bool                  compute_size  = true;
        bool                  custom_offset = false;
        uint64_t              offset_val    = 0;
    };

    uint32_t                version_ = 3;
    std::vector<KvItem>     kvs_;
    std::vector<TensorItem> tensors_;
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::string name) {
        dir = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE("GGUF v2 and v3 reading with all 13 value types, conversions, and nested arrays") {
    TempDirGuard tmp("valinor_test_gguf_types");
    RealFileSystem fs;

    CHECK(draft_kind_name(DraftKind::None) == "none");
    CHECK(draft_kind_name(DraftKind::DFlash2) == "dflash2");
    CHECK(draft_kind_name(DraftKind::DSpine) == "dspine");
    CHECK(draft_kind_name(DraftKind::DSpine2) == "dspine2");
    CHECK(draft_kind_name(DraftKind::DFly2) == "dfly2");
    CHECK(draft_kind_name(DraftKind::Mtp) == "mtp");
    CHECK(draft_kind_name(DraftKind::Other) == "other");
    CHECK(draft_kind_name(static_cast<DraftKind>(99)) == "none");

    for (uint32_t ver : {2u, 3u}) {
        GgufBuilder b(ver);
        b.add_scalar<uint8_t>("k.u8", GgufValueType::Uint8, 250);
        b.add_scalar<int8_t>("k.i8_neg", GgufValueType::Int8, -42);
        b.add_scalar<int8_t>("k.i8_pos", GgufValueType::Int8, 12);
        b.add_scalar<uint16_t>("k.u16", GgufValueType::Uint16, 60000);
        b.add_scalar<int16_t>("k.i16_neg", GgufValueType::Int16, -12345);
        b.add_scalar<int16_t>("k.i16_pos", GgufValueType::Int16, 123);
        b.add_scalar<uint32_t>("k.u32", GgufValueType::Uint32, 3000000000u);
        b.add_scalar<int32_t>("k.i32_neg", GgufValueType::Int32, -987654321);
        b.add_scalar<int32_t>("k.i32_pos", GgufValueType::Int32, 777);
        b.add_scalar<float>("k.f32", GgufValueType::Float32, 3.25f);
        b.add_bool("k.bool_t", true);
        b.add_bool("k.bool_f", false);
        b.add_string("k.str", "valinor-native-gguf");
        b.add_string("k.empty_str", "");
        b.add_scalar<uint64_t>("k.u64", GgufValueType::Uint64, 9000000000000ULL);
        b.add_scalar<uint64_t>("k.u64_big", GgufValueType::Uint64, std::numeric_limits<uint64_t>::max());
        b.add_scalar<int64_t>("k.i64_neg", GgufValueType::Int64, -9000000000000LL);
        b.add_scalar<int64_t>("k.i64_pos", GgufValueType::Int64, 555);
        b.add_scalar<double>("k.f64", GgufValueType::Float64, 2.718281828);
        b.add_u8_array("k.arr_u8", {1, 2, 3});
        b.add_u32_array("k.arr_u32", {1, 2, 3, 4});
        b.add_u64_array("k.arr_u64", {100, 200, 300});
        b.add_str_array("k.arr_str", {"alpha", "beta", "gamma"});
        b.add_nested_array("k.arr_nested", {{10, 20}, {30}});
        b.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 64);
        b.add_tensor("blk.0.attn_q.weight", {256, 4}, GgufQuantType::Q4_K);

        const auto p = tmp.dir / ("v" + std::to_string(ver) + ".gguf");
        const auto bytes = b.build(64);
        REQUIRE(fs.write_all(p, bytes).ok());

        auto res = read_gguf_file(p);
        REQUIRE(res.ok());
        const auto& g = res.value();
        CHECK(g.version == ver);
        CHECK(g.alignment == 64);
        CHECK((g.data_offset % 64) == 0);
        CHECK(g.find_kv("missing.key") == nullptr);
        CHECK(g.find_tensor("missing.tensor") == nullptr);

        // Full value conversion matrix (as_uint, as_int, as_double, as_bool, as_string, as_array)
        CHECK(g.find_kv("k.u8")->as_uint().value() == 250);
        CHECK(g.find_kv("k.u8")->as_int().value() == 250);
        CHECK(g.find_kv("k.u8")->as_double().value() == doctest::Approx(250.0));
        CHECK_FALSE(g.find_kv("k.u8")->as_bool().has_value());
        CHECK_FALSE(g.find_kv("k.u8")->as_string().has_value());
        CHECK(g.find_kv("k.u8")->as_array() == nullptr);

        CHECK(g.find_kv("k.i8_neg")->as_int().value() == -42);
        CHECK_FALSE(g.find_kv("k.i8_neg")->as_uint().has_value());
        CHECK(g.find_kv("k.i8_pos")->as_uint().value() == 12);
        CHECK(g.find_kv("k.u16")->as_uint().value() == 60000);
        CHECK(g.find_kv("k.u16")->as_int().value() == 60000);
        CHECK(g.find_kv("k.i16_neg")->as_int().value() == -12345);
        CHECK_FALSE(g.find_kv("k.i16_neg")->as_uint().has_value());
        CHECK(g.find_kv("k.i16_pos")->as_uint().value() == 123);
        CHECK(g.find_kv("k.u32")->as_uint().value() == 3000000000u);
        CHECK(g.find_kv("k.u32")->as_int().value() == 3000000000LL);
        CHECK(g.find_kv("k.i32_neg")->as_int().value() == -987654321);
        CHECK_FALSE(g.find_kv("k.i32_neg")->as_uint().has_value());
        CHECK(g.find_kv("k.i32_pos")->as_uint().value() == 777);
        CHECK(g.find_kv("k.f32")->as_double().value() == doctest::Approx(3.25));
        CHECK_FALSE(g.find_kv("k.f32")->as_uint().has_value());
        CHECK_FALSE(g.find_kv("k.f32")->as_int().has_value());
        CHECK(g.find_kv("k.bool_t")->as_bool().value() == true);
        CHECK(g.find_kv("k.bool_f")->as_bool().value() == false);
        CHECK_FALSE(g.find_kv("k.bool_t")->as_double().has_value());
        CHECK(g.find_kv("k.str")->as_string().value() == "valinor-native-gguf");
        CHECK(g.find_kv("k.empty_str")->as_string().value().empty());
        CHECK(g.find_kv("k.u64")->as_uint().value() == 9000000000000ULL);
        CHECK(g.find_kv("k.u64")->as_int().value() == 9000000000000LL);
        CHECK_FALSE(g.find_kv("k.u64_big")->as_int().has_value());
        CHECK(g.find_kv("k.i64_neg")->as_int().value() == -9000000000000LL);
        CHECK_FALSE(g.find_kv("k.i64_neg")->as_uint().has_value());
        CHECK(g.find_kv("k.i64_pos")->as_uint().value() == 555);
        CHECK(g.find_kv("k.f64")->as_double().value() == doctest::Approx(2.718281828));

        const auto* nested = g.find_kv("k.arr_nested")->as_array();
        REQUIRE(nested != nullptr);
        CHECK(nested->element_count == 2);
        CHECK(nested->elements[0].as_array()->elements[1].as_uint().value() == 20);
        CHECK(nested->elements[1].as_array()->elements[0].as_uint().value() == 30);

        const auto* t = g.find_tensor("blk.0.attn_q.weight");
        REQUIRE(t != nullptr);
        CHECK(t->quant_type == GgufQuantType::Q4_K);
        CHECK(t->byte_size == 4ULL * 144ULL);

        // Skip-large-arrays path across u8, u32, u64, string, and nested arrays
        GgufReadOptions skip_opts;
        skip_opts.skip_large_arrays     = true;
        skip_opts.large_array_threshold = 1;
        auto skipped_res = read_gguf_file(p, skip_opts);
        REQUIRE(skipped_res.ok());
        CHECK(skipped_res.value().find_kv("k.arr_u8")->as_array()->skipped == true);
        CHECK(skipped_res.value().find_kv("k.arr_u32")->as_array()->skipped == true);
        CHECK(skipped_res.value().find_kv("k.arr_u64")->as_array()->skipped == true);
        CHECK(skipped_res.value().find_kv("k.arr_str")->as_array()->skipped == true);
        CHECK(skipped_res.value().find_kv("k.arr_nested")->as_array()->skipped == true);
        CHECK(skipped_res.value().find_tensor("blk.0.attn_q.weight") != nullptr);
    }
}

TEST_CASE("All 33 active Tier-A quant types (incl. Q4_1/Q5_1/IQ1_S/IQ1_M/IQ4_KS) and 4 dropped legacy quants") {
    CHECK(kActiveTierAQuants.size() == 33);
    CHECK(kDroppedLegacyQuants.size() == 4);
    CHECK(static_cast<uint32_t>(GgufQuantType::Q4_1) == 3);
    CHECK(static_cast<uint32_t>(GgufQuantType::Q5_1) == 7);
    CHECK(static_cast<uint32_t>(GgufQuantType::IQ1_S) == 19);
    CHECK(static_cast<uint32_t>(GgufQuantType::IQ1_M) == 29);
    CHECK(static_cast<uint32_t>(GgufQuantType::IQ3_K) == 43);
    CHECK(static_cast<uint32_t>(GgufQuantType::IQ3_KS) == 44);
    CHECK(static_cast<uint32_t>(GgufQuantType::IQ4_KS) == 48);
    CHECK(get_quant_type_info(GgufQuantType::Q4_1).block_size == 32);
    CHECK(get_quant_type_info(GgufQuantType::Q4_1).block_bytes == 20);
    CHECK(get_quant_type_info(GgufQuantType::Q5_1).block_size == 32);
    CHECK(get_quant_type_info(GgufQuantType::Q5_1).block_bytes == 24);
    CHECK(get_quant_type_info(GgufQuantType::IQ1_S).block_size == 256);
    CHECK(get_quant_type_info(GgufQuantType::IQ1_S).block_bytes == 50);
    CHECK(get_quant_type_info(GgufQuantType::IQ1_M).block_size == 256);
    CHECK(get_quant_type_info(GgufQuantType::IQ1_M).block_bytes == 56);
    CHECK(get_quant_type_info(GgufQuantType::IQ3_K).block_bytes == 110);
    CHECK(get_quant_type_info(GgufQuantType::IQ3_KS).block_bytes == 104);
    CHECK(get_quant_type_info(GgufQuantType::IQ6_K).block_bytes == 212);
    CHECK(get_quant_type_info(GgufQuantType::IQ4_KS).block_bytes == 140);
    CHECK(parse_quant_type_name("q4_1") == GgufQuantType::Q4_1);
    CHECK(parse_quant_type_name("q5_1") == GgufQuantType::Q5_1);
    CHECK(parse_quant_type_name("iq1_s") == GgufQuantType::IQ1_S);
    CHECK(parse_quant_type_name("iq1_m") == GgufQuantType::IQ1_M);
    CHECK(parse_quant_type_name("iq4_ks") == GgufQuantType::IQ4_KS);
    CHECK(parse_quant_type_name("Q4_K") == GgufQuantType::Q4_K);
    CHECK(parse_quant_type_name("NONEXISTENT") == GgufQuantType::Unknown);
    CHECK(get_quant_type_info_raw(999).type == GgufQuantType::Unknown);

    TempDirGuard tmp("valinor_test_gguf_quants");
    RealFileSystem fs;

    GgufBuilder b(3);
    b.add_string("general.architecture", "muse-glimmer");
    b.add_scalar<uint32_t>("muse-glimmer.block_count", GgufValueType::Uint32, 2);
    for (auto q : kActiveTierAQuants) {
        CHECK(is_active_tier_a_quant(q));
        CHECK_FALSE(is_dropped_legacy_quant(q));
        const auto info = get_quant_type_info(q);
        CHECK(info.block_size > 0);
        CHECK(info.block_bytes > 0);
        b.add_tensor("w." + std::string(info.name), {256, 2}, q);
    }
    // Also add non-weight metadata tensor types (F32, I8, I16, I32, I64, Q8_1, Q8_K)
    b.add_tensor("norm.f32", {256}, GgufQuantType::F32);
    b.add_tensor("idx.i8", {256}, GgufQuantType::I8);
    b.add_tensor("idx.i16", {256}, GgufQuantType::I16);
    b.add_tensor("idx.i32", {256}, GgufQuantType::I32);
    b.add_tensor("idx.i64", {256}, GgufQuantType::I64);
    b.add_tensor("act.q8_1", {256}, GgufQuantType::Q8_1);
    b.add_tensor("act.q8_k", {256}, GgufQuantType::Q8_K);

    const auto p = tmp.dir / "all_tier_a.gguf";
    REQUIRE(fs.write_all(p, b.build()).ok());

    auto sum_res = read_gguf_summary(p);
    REQUIRE(sum_res.ok());
    const auto& sum = sum_res.value();
    CHECK_FALSE(sum.has_dropped_legacy_quants());
    CHECK_FALSE(sum.has_unknown_quant);
    CHECK(sum.quant_tensor_counts.at(GgufQuantType::IQ4_KS) == 1);
    CHECK(sum.quant_byte_counts.at(GgufQuantType::IQ4_KS) == 2ULL * 140ULL);

    // Verify all 4 dropped legacy quants are classified and flagged in GgufModelSummary
    GgufBuilder dropped_b(3);
    dropped_b.add_string("general.architecture", "llama");
    for (auto dq : kDroppedLegacyQuants) {
        CHECK(is_dropped_legacy_quant(dq));
        CHECK_FALSE(is_active_tier_a_quant(dq));
        const auto info = get_quant_type_info(dq);
        dropped_b.add_tensor("legacy." + std::string(info.name), {256, 1}, dq);
    }
    const auto dp = tmp.dir / "dropped_legacy.gguf";
    REQUIRE(fs.write_all(dp, dropped_b.build()).ok());

    auto dsum = read_gguf_summary(dp);
    REQUIRE(dsum.ok());
    CHECK(dsum.value().has_dropped_legacy_quants());
    CHECK(dsum.value().dropped_legacy_quants.size() == 4);
}

TEST_CASE("Multi-shard GGUF discovery, summary extraction, looping, drafter metadata, and shard errors") {
    TempDirGuard tmp("valinor_test_gguf_shards");
    RealFileSystem fs;

    GgufBuilder s1(3);
    s1.add_string("general.architecture", "hy_v4_flash");
    s1.add_string("general.name", "Synthetic-Hy4");
    s1.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 0);
    s1.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 3);
    s1.add_scalar<uint32_t>("hy_v4_flash.block_count", GgufValueType::Uint32, 4);
    s1.add_scalar<uint32_t>("hy_v4_flash.embedding_length", GgufValueType::Uint32, 512);
    s1.add_scalar<uint32_t>("hy_v4_flash.attention.head_count", GgufValueType::Uint32, 8);
    // Omit head_count_kv to verify fallback to head_count!
    s1.add_scalar<uint32_t>("hy_v4_flash.expert_count", GgufValueType::Uint32, 16);
    s1.add_scalar<uint32_t>("hy_v4_flash.expert_used_count", GgufValueType::Uint32, 2);
    s1.add_scalar<uint32_t>("hy_v4_flash.attention.sliding_window", GgufValueType::Uint32, 512);
    s1.add_scalar<float>("hy_v4_flash.rope.freq_base", GgufValueType::Float32, 1000000.0f);
    s1.add_scalar<float>("hy_v4_flash.final_logit_softcapping", GgufValueType::Float32, 30.0f);
    s1.add_scalar<uint32_t>("loop.start", GgufValueType::Uint32, 1);
    s1.add_scalar<uint32_t>("loop.end", GgufValueType::Uint32, 3);
    s1.add_scalar<uint32_t>("loop.count", GgufValueType::Uint32, 0); // Clamped to 1
    s1.add_string("loop.kv_mode", "per_iter");
    s1.add_tensor("token_embd.weight", {256, 1024}, GgufQuantType::Q8_0);
    s1.add_tensor("blk.0.attn_q.weight", {256, 256}, GgufQuantType::Q4_K);

    GgufBuilder s2(3);
    s2.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 1);
    s2.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 3);
    s2.add_string("shard2.only_key", "found_on_s2");
    s2.add_tensor("blk.0.ffn_exps_packed.weight", {256, 64, 4}, GgufQuantType::IQ4_KS);

    GgufBuilder s3(3);
    s3.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 2);
    s3.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 3);
    s3.add_tensor("per_layer_token_embd.weight", {256, 64}, GgufQuantType::Q4_0);
    s3.add_tensor_raw("mystery.weight", {256}, 999u, 0); // Unknown quant type

    const auto p1 = tmp.dir / "model-00001-of-00003.gguf";
    const auto p2 = tmp.dir / "model-00002-of-00003.gguf";
    const auto p3 = tmp.dir / "model-00003-of-00003.gguf";
    REQUIRE(fs.write_all(p1, s1.build()).ok());
    REQUIRE(fs.write_all(p2, s2.build()).ok());
    REQUIRE(fs.write_all(p3, s3.build()).ok());

    auto sh_res = read_gguf_sharded(p2);
    REQUIRE(sh_res.ok());
    CHECK(sh_res.value().shards.size() == 3);
    CHECK(sh_res.value().tensors.size() == 5);
    CHECK(sh_res.value().find_kv("shard2.only_key")->as_string().value() == "found_on_s2");
    CHECK(sh_res.value().find_kv("absent.key") == nullptr);
    CHECK(sh_res.value().find_tensor("absent.tensor") == nullptr);
    CHECK(sh_res.value().find_tensor("blk.0.ffn_exps_packed.weight")->shard_index == 1);
    CHECK(sh_res.value().find_tensor("per_layer_token_embd.weight")->shard_index == 2);

    const auto sum = summarize_gguf_model(sh_res.value());
    CHECK(sum.architecture == "hy_v4_flash");
    CHECK(sum.head_count_kv == 8); // Fell back to head_count
    CHECK(sum.shard_count == 3);
    CHECK(sum.vocab_size == 1024);
    CHECK(sum.is_moe());
    CHECK(sum.has_unknown_quant);
    CHECK(sum.dense_bytes > 0);
    CHECK(sum.moe_expert_bytes > 0);
    CHECK(sum.ple_bytes > 0);
    CHECK(sum.q4k_dense_bytes > 0);
    CHECK(sum.has_loop_metadata);
    CHECK(sum.loop_default_count == 1);

    // Shard error paths:
    // 1. Missing shard
    REQUIRE(fs.remove_file(p3));
    CHECK(read_gguf_sharded(p1).error_code() == ErrorCode::NotFound);

    // 2. split.no mismatch on shard 3
    GgufBuilder s3_bad_no(3);
    s3_bad_no.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 99);
    s3_bad_no.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 3);
    REQUIRE(fs.write_all(p3, s3_bad_no.build()).ok());
    CHECK(read_gguf_sharded(p1).error_code() == ErrorCode::CorruptFormat);

    // 3. Duplicate tensor across shards
    GgufBuilder s3_dup(3);
    s3_dup.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 2);
    s3_dup.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 3);
    s3_dup.add_tensor("blk.0.attn_q.weight", {256, 256}, GgufQuantType::Q4_K);
    REQUIRE(fs.write_all(p3, s3_dup.build()).ok());
    CHECK(read_gguf_sharded(p1).error_code() == ErrorCode::CorruptFormat);

    // 4. Shards discovered by filename pattern even without split.count KV
    GgufBuilder f1(3), f2(3);
    f1.add_string("general.architecture", "llama");
    f1.add_tensor("a", {256}, GgufQuantType::F32);
    f2.add_tensor("b", {256}, GgufQuantType::F32);
    const auto fp1 = tmp.dir / "nosplitkv-00001-of-00002.gguf";
    const auto fp2 = tmp.dir / "nosplitkv-00002-of-00002.gguf";
    REQUIRE(fs.write_all(fp1, f1.build()).ok());
    REQUIRE(fs.write_all(fp2, f2.build()).ok());
    auto inferred = read_gguf_sharded(fp1);
    REQUIRE(inferred.ok());
    CHECK(inferred.value().shards.size() == 2);

    // 5. Invalid split.count == 0, mismatched filename total, and non-sharded filename with split.count > 1
    {
        GgufBuilder bad(3);
        bad.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 0);
        const auto bp = tmp.dir / "bad_sc0.gguf";
        REQUIRE(fs.write_all(bp, bad.build()).ok());
        CHECK(read_gguf_sharded(bp).error_code() == ErrorCode::CorruptFormat);
    }
    {
        GgufBuilder bad(3);
        bad.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 4);
        const auto bp = tmp.dir / "mismatch-00001-of-00002.gguf";
        REQUIRE(fs.write_all(bp, bad.build()).ok());
        CHECK(read_gguf_sharded(bp).error_code() == ErrorCode::CorruptFormat);
    }
    {
        GgufBuilder bad(3);
        bad.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 2);
        const auto bp = tmp.dir / "plain_name.gguf";
        REQUIRE(fs.write_all(bp, bad.build()).ok());
        CHECK(read_gguf_sharded(bp).error_code() == ErrorCode::CorruptFormat);
    }
    CHECK(read_gguf_summary(tmp.dir / "nonexistent.gguf").error_code() == ErrorCode::NotFound);

    // Drafter detection: DFlash2, DSpine, DFly2, DSpine2, MTP
    auto test_draft = [&](const std::string& fname, const GgufBuilder& db, DraftKind expected) {
        const auto dp = tmp.dir / fname;
        REQUIRE(fs.write_all(dp, db.build()).ok());
        auto r = read_gguf_summary(dp);
        REQUIRE(r.ok());
        CHECK(r.value().draft_kind == expected);
    };
    {
        GgufBuilder db(3);
        db.add_string("general.architecture", "dflash");
        db.add_u32_array("dflash.target_layers", {4, 12, 24});
        test_draft("dflash2.gguf", db, DraftKind::DFlash2);
    }
    {
        GgufBuilder db(3);
        db.add_string("general.architecture", "dflash");
        db.add_bool("dflash.attention.causal", true);
        test_draft("dspine.gguf", db, DraftKind::DSpine);
    }
    {
        GgufBuilder db(3);
        db.add_string("general.architecture", "dflash");
        db.add_string("dflash.kind", "dfly2");
        db.add_bool("dfly.confidence_head", true);
        test_draft("dfly2.gguf", db, DraftKind::DFly2);
    }
    {
        GgufBuilder db(3);
        db.add_string("general.architecture", "dspine2");
        test_draft("dspine2.gguf", db, DraftKind::DSpine2);
    }
    {
        GgufBuilder db(3);
        db.add_string("general.architecture", "qwen4exp");
        db.add_scalar<uint32_t>("qwen4exp.nextn_predict_layers", GgufValueType::Uint32, 1);
        test_draft("mtp.gguf", db, DraftKind::Mtp);
    }
}

TEST_CASE("WP1B.5 GgufLoopMetadata: canonical loop.* and Dory2-style <arch>.* fallback keys") {
    TempDirGuard tmp("valinor_test_gguf_loop_meta");
    RealFileSystem fs;

    // 1. Architecture-prefixed Dory2-style keys (<arch>.num_loops, recurrent_kv_cache_mode="per_loop", etc.)
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "dory2");
        b.add_string("general.type", "model");
        b.add_scalar<uint32_t>("dory2.block_count", GgufValueType::Uint32, 16);
        b.add_scalar<uint32_t>("dory2.embedding_length", GgufValueType::Uint32, 2048);
        b.add_scalar<uint32_t>("dory2.loop_start", GgufValueType::Uint32, 4);
        b.add_scalar<uint32_t>("dory2.loop_end", GgufValueType::Uint32, 12);
        b.add_scalar<uint32_t>("dory2.num_loops", GgufValueType::Uint32, 3);
        b.add_scalar<uint32_t>("dory2.loop_conditioning.max_loops", GgufValueType::Uint32, 6);
        b.add_string("dory2.recurrent_kv_cache_mode", "per_loop");
        b.add_bool("dory2.loop_input_mixing", true);
        b.add_scalar<uint32_t>("dory2.loop_conditioning.dim", GgufValueType::Uint32, 128);
        b.add_scalar<float>("dory2.loop_halt_threshold", GgufValueType::Float32, 0.85f);

        const auto p = tmp.dir / "dory2_loop.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_res = read_gguf_summary(p);
        REQUIRE(sum_res.ok());
        const auto& s = sum_res.value();
        CHECK(s.general_type == "model");
        CHECK(s.has_loop_metadata);
        CHECK(s.loop.present);
        CHECK(s.loop.start == 4u);
        CHECK(s.loop.end == 12u);
        CHECK(s.loop.count == 3u);
        CHECK(s.loop.max_count == 6u);
        CHECK(s.loop.kv_mode == "per_iter");
        CHECK(s.loop.has_input_mixing);
        CHECK(s.loop.input_mixing == doctest::Approx(1.0f));
        CHECK(s.loop.conditioning_dim == 128u);
        CHECK(s.loop.halt_threshold == doctest::Approx(0.85f));
        // Mirrored legacy summary fields stay in sync
        CHECK(s.loop_start == 4u);
        CHECK(s.loop_end == 12u);
        CHECK(s.loop_default_count == 3u);
        CHECK(s.loop_kv_mode == "per_iter");
    }

    // 2. Canonical loop.* keys take precedence over <arch>.* + float input_mixing + shared mode
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "muse-glimmer");
        b.add_string("general.type", "adapter");
        b.add_scalar<uint32_t>("muse-glimmer.num_loops", GgufValueType::Uint32, 2);
        b.add_scalar<uint32_t>("muse-glimmer.max_loops", GgufValueType::Uint32, 4);
        b.add_string("muse-glimmer.loop_kv_mode", "per-loop");
        b.add_scalar<uint32_t>("muse-glimmer.loop_conditioning_dim", GgufValueType::Uint32, 32);
        b.add_scalar<uint32_t>("loop.start", GgufValueType::Uint32, 24);
        b.add_scalar<uint32_t>("loop.end", GgufValueType::Uint32, 28);
        b.add_scalar<uint32_t>("loop.count", GgufValueType::Uint32, 4);
        b.add_scalar<uint32_t>("loop.max_count", GgufValueType::Uint32, 8);
        b.add_string("loop.kv_mode", "SHARED");
        b.add_scalar<float>("loop.input_mixing", GgufValueType::Float32, 0.35f);
        b.add_scalar<uint32_t>("loop.conditioning_dim", GgufValueType::Uint32, 64);
        b.add_scalar<float>("loop.halt_threshold", GgufValueType::Float32, 0.5f);

        const auto p = tmp.dir / "canon_loop.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_res = read_gguf_summary(p);
        REQUIRE(sum_res.ok());
        const auto& s = sum_res.value();
        CHECK(s.general_type == "adapter");
        CHECK(s.loop.present);
        CHECK(s.loop.start == 24u);
        CHECK(s.loop.end == 28u);
        CHECK(s.loop.count == 4u);
        CHECK(s.loop.max_count == 8u);
        CHECK(s.loop.kv_mode == "shared");
        CHECK(s.loop.has_input_mixing);
        CHECK(s.loop.input_mixing == doctest::Approx(0.35f));
        CHECK(s.loop.conditioning_dim == 64u);
        CHECK(s.loop.halt_threshold == doctest::Approx(0.5f));
    }

    // 3. Fallback when only <arch>.num_loops & <arch>.block_count present (defaults loop range to [0, block_count))
    //    and <arch>.loop_input_mixing float + <arch>.loop_kv_mode + <arch>.max_loops
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "dory2");
        b.add_scalar<uint32_t>("dory2.block_count", GgufValueType::Uint32, 8);
        b.add_scalar<uint32_t>("dory2.num_loops", GgufValueType::Uint32, 2);
        b.add_scalar<uint32_t>("dory2.max_loops", GgufValueType::Uint32, 5);
        b.add_string("dory2.loop_kv_mode", "shared");
        b.add_scalar<float>("dory2.loop_input_mixing", GgufValueType::Float32, 0.2f);
        b.add_scalar<uint32_t>("dory2.loop_conditioning_dim", GgufValueType::Uint32, 16);

        const auto p = tmp.dir / "dory2_minimal.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_res = read_gguf_summary(p);
        REQUIRE(sum_res.ok());
        const auto& s = sum_res.value();
        CHECK(s.loop.present);
        CHECK(s.loop.start == 0u);
        CHECK(s.loop.end == 8u);
        CHECK(s.loop.count == 2u);
        CHECK(s.loop.max_count == 5u);
        CHECK(s.loop.kv_mode == "shared");
        CHECK(s.loop.has_input_mixing);
        CHECK(s.loop.input_mixing == doctest::Approx(0.2f));
        CHECK(s.loop.conditioning_dim == 16u);
    }

    // 4. Canonical bool loop.input_mixing = false & unknown kv_mode fallback
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "llama");
        b.add_bool("loop.input_mixing", false);
        b.add_string("loop.kv_mode", "custom_mode");
        const auto p = tmp.dir / "canon_bool_false.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_res = read_gguf_summary(p);
        REQUIRE(sum_res.ok());
        CHECK(sum_res.value().loop.present);
        CHECK_FALSE(sum_res.value().loop.has_input_mixing);
        CHECK(sum_res.value().loop.input_mixing == doctest::Approx(0.0f));
        CHECK(sum_res.value().loop.kv_mode == "custom_mode");
    }
}

TEST_CASE("GGUF corrupt, truncated, bad-magic, deep-nesting, and overflow rejection") {
    TempDirGuard tmp("valinor_test_gguf_corrupt");
    RealFileSystem fs;

    auto write_and_fail = [&](const std::string& name, const std::vector<uint8_t>& bytes,
                              ErrorCode expected, GgufReadOptions opts = {}) {
        const auto p = tmp.dir / name;
        REQUIRE(fs.write_all(p, bytes).ok());
        auto r = read_gguf_file(p, opts);
        CHECK_FALSE(r.ok());
        CHECK(r.error_code() == expected);
    };

    // Too small / bad magic / unsupported version
    write_and_fail("tiny.gguf", {'G', 'G', 'U', 'F'}, ErrorCode::CorruptFormat);
    std::vector<uint8_t> bad_magic(32, 0);
    bad_magic[0] = 'X';
    write_and_fail("bad_magic.gguf", bad_magic, ErrorCode::CorruptFormat);

    std::vector<uint8_t> ver1(32, 0);
    std::memcpy(ver1.data(), "GGUF", 4);
    uint32_t v = 1;
    std::memcpy(ver1.data() + 4, &v, 4);
    write_and_fail("ver1.gguf", ver1, ErrorCode::UnsupportedFormat);

    // Absurd tensor count & KV count
    std::vector<uint8_t> huge_nt(32, 0);
    std::memcpy(huge_nt.data(), "GGUF", 4);
    v = 3;
    std::memcpy(huge_nt.data() + 4, &v, 4);
    uint64_t big = 99'000'000ULL;
    std::memcpy(huge_nt.data() + 8, &big, 8);
    write_and_fail("huge_nt.gguf", huge_nt, ErrorCode::CorruptFormat);

    std::vector<uint8_t> huge_kv(32, 0);
    std::memcpy(huge_kv.data(), "GGUF", 4);
    std::memcpy(huge_kv.data() + 4, &v, 4);
    std::memcpy(huge_kv.data() + 16, &big, 8);
    write_and_fail("huge_kv.gguf", huge_kv, ErrorCode::CorruptFormat);

    // Invalid KV value type id (99)
    {
        GgufBuilder b(3);
        b.add_kv_raw_type("bad.type", 99u, {0});
        write_and_fail("bad_vtype.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Corrupt string length exceeding file
    {
        GgufBuilder b(3);
        std::vector<uint8_t> p(8);
        uint64_t slen = 1000000ULL;
        std::memcpy(p.data(), &slen, 8);
        b.add_kv_raw("bad.str", GgufValueType::String, p);
        write_and_fail("bad_str.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Array count exceeding remaining bytes
    {
        GgufBuilder b(3);
        std::vector<uint8_t> p(12);
        uint32_t et = static_cast<uint32_t>(GgufValueType::Uint32);
        uint64_t cnt = 1'000'000ULL;
        std::memcpy(p.data(), &et, 4);
        std::memcpy(p.data() + 4, &cnt, 8);
        b.add_kv_raw("bad.arr", GgufValueType::Array, p);
        write_and_fail("bad_arr.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Deeply nested array (> kMaxArrayNestingDepth)
    {
        GgufBuilder b(3);
        b.add_deeply_nested_array("deep.arr", 10);
        write_and_fail("deep_arr.gguf", b.build(), ErrorCode::CorruptFormat);
        GgufReadOptions skip_opts;
        skip_opts.skip_large_arrays     = true;
        skip_opts.large_array_threshold = 0;
        write_and_fail("deep_arr_skip.gguf", b.build(), ErrorCode::CorruptFormat, skip_opts);
    }

    // Corrupt alignment (non-power-of-two = 48)
    {
        GgufBuilder b(3);
        b.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 48);
        write_and_fail("bad_align.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Invalid bool byte = 2
    {
        GgufBuilder b(3);
        b.add_kv_raw("bad.bool", GgufValueType::Bool, {2});
        write_and_fail("bad_bool.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Invalid tensor n_dims == 0 and n_dims == 5
    {
        GgufBuilder b(3);
        b.add_tensor_raw("bad.dims0", {}, static_cast<uint32_t>(GgufQuantType::F32), 0);
        write_and_fail("bad_ndims0.gguf", b.build(), ErrorCode::CorruptFormat);
    }
    {
        GgufBuilder b(3);
        b.add_tensor_raw("bad.dims5", {1, 1, 1, 1, 1}, static_cast<uint32_t>(GgufQuantType::F32), 0);
        write_and_fail("bad_ndims5.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Duplicate tensor inside single shard
    {
        GgufBuilder b(3);
        b.add_tensor("dup.w", {256}, GgufQuantType::F32);
        b.add_tensor("dup.w", {256}, GgufQuantType::F32);
        write_and_fail("dup_local.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Tensor offset overflow
    {
        GgufBuilder b(3);
        b.add_tensor_raw("ov.w", {4}, static_cast<uint32_t>(GgufQuantType::F32), 16,
                         /*custom_offset=*/true, std::numeric_limits<uint64_t>::max());
        write_and_fail("off_ov.gguf", b.build(), ErrorCode::Overflow);
    }

    // Truncated header / data_offset past EOF / truncated tensor payload / byte-by-byte header truncation fuzz
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "muse-glimmer");
        b.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 4096);
        b.add_str_array("k.strs", {"hello", "world", "valinor"});
        b.add_u32_array("k.u32s", {1, 2, 3, 4});
        b.add_nested_array("k.nest", {{1, 2}, {3, 4}});
        b.add_tensor("w", {256, 4}, GgufQuantType::Q4_K);
        const auto full = b.build(4096);

        // Truncate at every single offset from 24 up to header+padding (< 4096) to verify zero crashes & clean errors!
        for (size_t cut = 24; cut < 320; cut += 5) {
            std::vector<uint8_t> part(full.begin(), full.begin() + static_cast<ptrdiff_t>(std::min(cut, full.size())));
            write_and_fail("fuzz_" + std::to_string(cut) + ".gguf", part, ErrorCode::CorruptFormat);
        }
        // Truncate right after tensor table but before 4096-byte data_offset (tests data_offset > file_size)
        {
            std::vector<uint8_t> part(full.begin(), full.begin() + 3000);
            write_and_fail("trunc_before_data_off.gguf", part, ErrorCode::CorruptFormat);
        }
        // Skip-mode truncation inside skipped string array
        {
            GgufReadOptions skip_opts;
            skip_opts.skip_large_arrays     = true;
            skip_opts.large_array_threshold = 1;
            std::vector<uint8_t> part(full.begin(), full.begin() + 135);
            write_and_fail("trunc_skip_arr.gguf", part, ErrorCode::CorruptFormat, skip_opts);
        }
        // Truncated tensor payload (cut inside the 576-byte Q4_K tensor after data_offset 4096)
        {
            auto bytes = full;
            bytes.resize(4096 + 100);
            write_and_fail("trunc_tensor.gguf", bytes, ErrorCode::CorruptFormat);

            // With validate_tensor_bounds = false, header-only read succeeds cleanly!
            GgufReadOptions no_bounds;
            no_bounds.validate_tensor_bounds = false;
            auto nb_res = read_gguf_file(tmp.dir / "trunc_tensor.gguf", no_bounds);
            REQUIRE(nb_res.ok());
            CHECK(nb_res.value().tensors.size() == 1);
        }

        // FaultInjector I/O read failure mid-parse
        const auto p = tmp.dir / "io_fail.gguf";
        REQUIRE(fs.write_all(p, full).ok());
        ScopedFault f(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "read fail"), false, 2, 1);
        auto io_r = read_gguf_file(p);
        CHECK_FALSE(io_r.ok());
    }

    // Non-divisible Q4_K tensor inside GGUF file fails cleanly
    {
        GgufBuilder b(3);
        b.add_tensor_raw("bad.q4k", {100, 2}, static_cast<uint32_t>(GgufQuantType::Q4_K), 0);
        write_and_fail("bad_q4k_dim.gguf", b.build(), ErrorCode::CorruptFormat);
    }

    // Shard filename parser edge cases + corrupt shard 2
    {
        GgufBuilder single(3);
        single.add_string("general.architecture", "llama");
        for (const std::string& weird : {"a-of-.gguf", "no-dash-of-00002.gguf", "m-abc-of-def.gguf",
                                         "m-00000-of-00002.gguf", "m-00003-of-00002.gguf"}) {
            const auto wp = tmp.dir / weird;
            REQUIRE(fs.write_all(wp, single.build()).ok());
            auto r = read_gguf_sharded(wp);
            REQUIRE(r.ok());
            CHECK(r.value().shards.size() == 1);
        }
        // Corrupt shard 2 inside valid 2-shard set
        GgufBuilder s1(3);
        s1.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 0);
        s1.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 2);
        const auto sp1 = tmp.dir / "corruptsh-00001-of-00002.gguf";
        const auto sp2 = tmp.dir / "corruptsh-00002-of-00002.gguf";
        REQUIRE(fs.write_all(sp1, s1.build()).ok());
        REQUIRE(fs.write_all(sp2, std::vector<uint8_t>(32, 0xFF)).ok());
        CHECK(read_gguf_sharded(sp1).error_code() == ErrorCode::CorruptFormat);
    }

    // compute_tensor_byte_size edge cases
    CHECK(compute_tensor_byte_size(GgufQuantType::Unknown, std::array<uint64_t, 1>{32}).error_code() == ErrorCode::UnsupportedFormat);
    CHECK(compute_tensor_byte_size(GgufQuantType::F32, std::span<const uint64_t>{}).error_code() == ErrorCode::CorruptFormat);
    CHECK(compute_tensor_byte_size(GgufQuantType::F32, std::array<uint64_t, 1>{0}).value() == 0);
    CHECK(compute_tensor_byte_size(GgufQuantType::Q4_K, std::array<uint64_t, 2>{100, 4}).error_code() == ErrorCode::CorruptFormat);
    CHECK(compute_tensor_byte_size(GgufQuantType::F32, std::array<uint64_t, 1>{std::numeric_limits<uint64_t>::max()}).error_code() == ErrorCode::Overflow);
    CHECK(compute_tensor_byte_size(GgufQuantType::F32, std::array<uint64_t, 3>{4, 1ULL << 40, 1ULL << 40}).error_code() == ErrorCode::Overflow);
    CHECK(compute_tensor_byte_size(GgufQuantType::F32, std::array<uint64_t, 2>{1ULL << 40, 1ULL << 30}).error_code() == ErrorCode::Overflow);
}

TEST_CASE("Synthetic 52-layer Muse-Glimmer GGUF summary & optional env-gated real GGUF smoke test") {
    // 1. Deterministic host-independent synthetic 52-layer Muse-Glimmer Q4_K GGUF header summary
    //    (covers all summary fields & dominant quant histogram branches identically on Windows & Linux CI!)
    {
        TempDirGuard tmp("valinor_test_gguf_synth_muse");
        RealFileSystem fs;

        GgufBuilder b(3);
        b.add_string("general.architecture", "muse-glimmer");
        b.add_string("general.name", "Muse-Glimmer-Synthetic-52L");
        b.add_scalar<uint32_t>("muse-glimmer.block_count", GgufValueType::Uint32, 52u);
        b.add_scalar<uint32_t>("muse-glimmer.embedding_length", GgufValueType::Uint32, 6656u);
        b.add_scalar<uint32_t>("muse-glimmer.feed_forward_length", GgufValueType::Uint32, 19968u);
        b.add_scalar<uint32_t>("muse-glimmer.attention.head_count", GgufValueType::Uint32, 32u);
        b.add_scalar<uint32_t>("muse-glimmer.attention.head_count_kv", GgufValueType::Uint32, 2u);
        b.add_scalar<uint32_t>("muse-glimmer.attention.key_length", GgufValueType::Uint32, 128u);
        b.add_scalar<uint32_t>("muse-glimmer.attention.sliding_window", GgufValueType::Uint32, 2048u);
        b.add_scalar<uint32_t>("muse-glimmer.context_length", GgufValueType::Uint32, 262144u);
        b.add_tensor("token_embd.weight", {256, 64}, GgufQuantType::Q4_K);
        b.add_tensor("blk.0.attn_q.weight", {256, 256}, GgufQuantType::Q4_K);
        b.add_tensor("blk.0.attn_norm.weight", {256}, GgufQuantType::F32);
        b.add_tensor("blk.0.ffn_gate.weight", {256, 512}, GgufQuantType::Q4_K);
        b.add_tensor("blk.0.ffn_up.weight", {256, 512}, GgufQuantType::Q4_K);
        b.add_tensor("blk.0.ffn_down.weight", {512, 256}, GgufQuantType::Q4_K);
        b.add_tensor("output.weight", {256, 64}, GgufQuantType::Q6_K);

        const auto p = tmp.dir / "synth_muse_52l.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());

        auto sum_res = read_gguf_summary(p);
        REQUIRE(sum_res.ok());
        const auto& sum = sum_res.value();
        CHECK(sum.gguf_version == 3u);
        CHECK(sum.architecture == "muse-glimmer");
        CHECK(sum.block_count == 52u);
        CHECK(sum.embedding_length == 6656u);
        CHECK(sum.feed_forward_length == 19968u);
        CHECK(sum.head_count == 32u);
        CHECK(sum.head_count_kv == 2u);
        CHECK(sum.key_length == 128u);
        CHECK(sum.sliding_window == 2048u);
        CHECK(sum.context_length == 262144u);
        CHECK(sum.dominant_weight_quant == GgufQuantType::Q4_K);
        CHECK(sum.embed_bytes > 0u);
        CHECK(sum.ffn_dense_bytes > 0u);
        CHECK(sum.q4k_dense_bytes > 0u);
        CHECK(sum.dense_bytes > sum.ffn_dense_bytes);
        CHECK_FALSE(sum.has_dropped_legacy_quants());
        CHECK_FALSE(sum.is_moe());

        // Exercise empty string metadata, large skipped string/array (> cursor chunk size),
        // zero-alignment rejection, and malformed split filename edge cases.
        GgufBuilder edge_b(3);
        edge_b.add_string("general.architecture", "muse-glimmer");
        edge_b.add_string("custom.empty_str", "");
        edge_b.add_string("custom.big_skip", std::string(100000u, 'X')); // > 64 KiB reader buffer
        edge_b.add_u8_array("custom.big_u8_arr", std::vector<uint8_t>(100000u, 7u));
        edge_b.add_nested_array("custom.nested_skip", {{1u, 2u}, {3u, 4u}});
        edge_b.add_tensor("w0", {32}, GgufQuantType::F32);
        const auto edge_p = tmp.dir / "edge_skip.gguf";
        REQUIRE(fs.write_all(edge_p, edge_b.build()).ok());
        auto edge_res = read_gguf_summary(edge_p);
        REQUIRE(edge_res.ok());
        CHECK(edge_res.value().architecture == "muse-glimmer");

        // Alignment == 0 must be rejected as CorruptFormat
        GgufBuilder zero_align_b(3);
        zero_align_b.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 0u);
        zero_align_b.add_tensor("w0", {32}, GgufQuantType::F32);
        const auto za_p = tmp.dir / "zero_align.gguf";
        REQUIRE(fs.write_all(za_p, zero_align_b.build()).ok());
        CHECK(read_gguf_summary(za_p).error_code() == ErrorCode::CorruptFormat);

        // Split filename edge cases: "-of-" at offset < 2 and "--of-" with empty shard digits
        const auto bad_s1 = tmp.dir / "-of-00002.gguf";
        const auto bad_s2 = tmp.dir / "a--of-00002.gguf";
        REQUIRE(fs.write_all(bad_s1, edge_b.build()).ok());
        REQUIRE(fs.write_all(bad_s2, edge_b.build()).ok());
        auto r_s1 = read_gguf_sharded(bad_s1);
        auto r_s2 = read_gguf_sharded(bad_s2);
        REQUIRE(r_s1.ok());
        REQUIRE(r_s2.ok());
        CHECK(r_s1.value().shards.size() == 1u);
        CHECK(r_s2.value().shards.size() == 1u);
    }

    // 2. Optional env-gated real-model header smoke test (zero hardcoded personal paths!)
    const char* env_path = std::getenv("VALINOR_TEST_MODEL_PATH");
    if (env_path == nullptr || env_path[0] == '\0') {
        return;
    }
    const std::filesystem::path model_path(env_path);
    RealFileSystem fs;
    if (!fs.is_regular_file(model_path)) {
        MESSAGE("Skipping optional VALINOR_TEST_MODEL_PATH GGUF test (absent): " << model_path.string());
        return;
    }

    auto sum_res = read_gguf_summary(model_path);
    REQUIRE(sum_res.ok());
    const auto& sum = sum_res.value();
    CHECK(sum.gguf_version >= 2u);
    CHECK_FALSE(sum.architecture.empty());
    CHECK(sum.block_count > 0u);
    CHECK(sum.total_tensor_bytes > 0u);
    CHECK_FALSE(sum.has_dropped_legacy_quants());
}

TEST_CASE("WP 1C.4 GGUF summary tracks DFlash2 selector_codebook_bytes and dflash_fc_bytes") {
    TempDirGuard tmp("valinor_test_gguf_wp1c4");
    RealFileSystem fs;

    GgufBuilder b(3);
    b.add_string("general.architecture", "dflash2");
    b.add_scalar<uint32_t>("dflash2.block_count", GgufValueType::Uint32, 5);
    b.add_scalar<uint32_t>("dflash2.embedding_length", GgufValueType::Uint32, 256);
    b.add_tensor("fc.weight", {1280, 256}, GgufQuantType::Q4_K);
    b.add_tensor("selector_predecessor.weight", {256, 128}, GgufQuantType::F16);
    b.add_tensor("selector_successor.weight", {256, 128}, GgufQuantType::F16);
    b.add_tensor("blk.0.attn_q.weight", {256, 256}, GgufQuantType::Q4_K);

    const auto p = tmp.dir / "dflash2_meta.gguf";
    REQUIRE(fs.write_all(p, b.build()).ok());

    auto sum_res = read_gguf_summary(p);
    REQUIRE(sum_res.ok());
    const auto& sum = sum_res.value();
    const uint64_t exp_fc   = (1280ULL / 256ULL) * 256ULL * 144ULL;
    const uint64_t exp_sel  = 2ULL * 256ULL * 128ULL * 2ULL;
    const uint64_t exp_attn = (256ULL / 256ULL) * 256ULL * 144ULL;
    CHECK(sum.dflash_fc_bytes == exp_fc);
    CHECK(sum.selector_codebook_bytes == exp_sel);
    CHECK(sum.total_tensor_bytes == exp_fc + exp_sel + exp_attn);
}

TEST_CASE("WP 2.2B Nemotron-H MoE GGUF summary: per-layer arrays, SSM/MoE metadata, and fallback classification") {
    TempDirGuard tmp("valinor_test_gguf_nemotron_h_moe");
    RealFileSystem fs;

    // 1. Tensor-classified 3-layer Nemotron-H MoE (Mamba2 + MoE + Attention) with per-layer arrays
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "nemotron_h_moe");
        b.add_string("general.name", "Cascade-3-Test");
        b.add_scalar<uint32_t>("nemotron_h_moe.block_count", GgufValueType::Uint32, 3u);
        b.add_scalar<uint32_t>("nemotron_h_moe.embedding_length", GgufValueType::Uint32, 256u);
        b.add_u32_array("nemotron_h_moe.feed_forward_length", {0u, 256u, 0u});
        b.add_scalar<uint32_t>("nemotron_h_moe.attention.head_count", GgufValueType::Uint32, 4u);
        b.add_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, 0u, 2u});
        b.add_scalar<uint32_t>("nemotron_h_moe.attention.key_length", GgufValueType::Uint32, 64u);
        b.add_scalar<uint32_t>("nemotron_h_moe.attention.value_length", GgufValueType::Uint32, 64u);
        b.add_scalar<uint32_t>("nemotron_h_moe.rope.dimension_count", GgufValueType::Uint32, 64u);
        b.add_scalar<uint32_t>("nemotron_h_moe.expert_count", GgufValueType::Uint32, 8u);
        b.add_scalar<uint32_t>("nemotron_h_moe.expert_used_count", GgufValueType::Uint32, 2u);
        b.add_scalar<uint32_t>("nemotron_h_moe.expert_feed_forward_length", GgufValueType::Uint32, 128u);
        b.add_scalar<uint32_t>("nemotron_h_moe.expert_shared_feed_forward_length", GgufValueType::Uint32, 256u);
        b.add_bool("nemotron_h_moe.expert_weights_norm", true);
        b.add_scalar<float>("nemotron_h_moe.expert_weights_scale", GgufValueType::Float32, 2.5f);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.conv_kernel", GgufValueType::Uint32, 4u);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.state_size", GgufValueType::Uint32, 16u);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.group_count", GgufValueType::Uint32, 2u);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.inner_size", GgufValueType::Uint32, 256u);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.time_step_rank", GgufValueType::Uint32, 4u);

        b.add_tensor("token_embd.weight", {256, 64, 1, 1}, GgufQuantType::Q8_0);
        b.add_tensor("blk.0.ssm_in.weight", {256, 580, 1, 1}, GgufQuantType::Q8_0);
        b.add_tensor("blk.0.ssm_out.weight", {256, 256, 1, 1}, GgufQuantType::Q8_0);
        b.add_tensor("blk.1.ffn_up_exps.weight", {256, 128, 8, 1}, GgufQuantType::IQ4_NL);
        b.add_tensor("blk.1.ffn_down_exps.weight", {128, 256, 8, 1}, GgufQuantType::IQ4_NL);
        b.add_tensor("blk.1.ffn_up_shexp.weight", {256, 256, 1, 1}, GgufQuantType::Q8_0);
        b.add_tensor("blk.2.attn_q.weight", {256, 256, 1, 1}, GgufQuantType::Q8_0);
        b.add_tensor("output.weight", {256, 64, 1, 1}, GgufQuantType::Q8_0);

        const auto p = tmp.dir / "c3_tensors.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_r = read_gguf_summary(p);
        REQUIRE(sum_r.ok());
        const auto& s = sum_r.value();
        CHECK(s.architecture == "nemotron_h_moe");
        CHECK(s.block_count == 3u);
        CHECK(s.n_mamba_layers == 1u);
        CHECK(s.n_moe_layers == 1u);
        CHECK(s.n_attn_layers == 1u);
        CHECK(s.feed_forward_length == 256u);
        CHECK(s.head_count_kv == 2u);
        CHECK(s.expert_count == 8u);
        CHECK(s.expert_used_count == 2u);
        CHECK(s.expert_feed_forward_length == 128u);
        CHECK(s.expert_shared_feed_forward_length == 256u);
        CHECK(s.expert_weights_norm);
        CHECK(s.expert_weights_scale == doctest::Approx(2.5f));
        CHECK(s.ssm_conv_kernel == 4u);
        CHECK(s.ssm_state_size == 16u);
        CHECK(s.ssm_group_count == 2u);
        CHECK(s.ssm_inner_size == 256u);
        CHECK(s.ssm_time_step_rank == 4u);
        CHECK(s.moe_expert_bytes > 0u);
        CHECK(s.dense_bytes > s.embed_bytes);
        CHECK(s.is_moe());
    }

    // 2. Metadata-array fallback path when per-layer tensors are absent (e.g., stub metadata files)
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "nemotron_h_moe");
        b.add_scalar<uint32_t>("nemotron_h_moe.block_count", GgufValueType::Uint32, 6u);
        b.add_scalar<uint32_t>("nemotron_h_moe.embedding_length", GgufValueType::Uint32, 2688u);
        b.add_u32_array("nemotron_h_moe.feed_forward_length", {0u, 1856u, 0u, 1856u, 0u, 0u});
        b.add_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, 0u, 2u, 0u, 0u, 2u});
        b.add_scalar<uint32_t>("nemotron_h_moe.expert_count", GgufValueType::Uint32, 128u);
        b.add_scalar<uint32_t>("nemotron_h_moe.ssm.inner_size", GgufValueType::Uint32, 4096u);
        b.add_tensor("token_embd.weight", {256, 32}, GgufQuantType::Q8_0);

        const auto p = tmp.dir / "c3_fallback.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_r = read_gguf_summary(p);
        REQUIRE(sum_r.ok());
        const auto& s = sum_r.value();
        CHECK(s.n_attn_layers == 2u);
        CHECK(s.n_moe_layers == 2u);
        CHECK(s.n_mamba_layers == 2u);
        CHECK(s.feed_forward_length == 1856u);
        CHECK(s.head_count_kv == 2u);
    }

    // 3. Edge-case coverage: malformed blk.<non-digit>.weight names, empty metadata arrays,
    //    non-MoE array fallback, and truncated-array skip paths.
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "nemotron_h_moe");
        b.add_scalar<uint32_t>("nemotron_h_moe.block_count", GgufValueType::Uint32, 4u);
        b.add_scalar<uint32_t>("nemotron_h_moe.embedding_length", GgufValueType::Uint32, 256u);
        b.add_u32_array("nemotron_h_moe.feed_forward_length", {});
        b.add_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, 2u, 0u, 2u});
        b.add_tensor("blk.notanum.attn_q.weight", {256, 256}, GgufQuantType::Q8_0);
        b.add_tensor("blk..attn_q.weight", {256, 256}, GgufQuantType::Q8_0);
        b.add_tensor("blk.nodot", {256}, GgufQuantType::F32);
        b.add_tensor("token_embd.weight", {256, 32}, GgufQuantType::Q8_0);

        const auto p = tmp.dir / "c3_edges.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_r = read_gguf_summary(p);
        REQUIRE(sum_r.ok());
        const auto& s = sum_r.value();
        CHECK(s.n_attn_layers == 2u);
        CHECK(s.n_moe_layers == 0u);
        CHECK(s.n_mamba_layers == 0u);
    }

    // 4. Dense model without blk.* tensors falls back to n_attn_layers == block_count;
    //    plus ffn_gate_inp-only MoE tensor classification.
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "llama");
        b.add_scalar<uint32_t>("llama.block_count", GgufValueType::Uint32, 4u);
        b.add_scalar<uint32_t>("llama.attention.head_count", GgufValueType::Uint32, 8u);
        b.add_tensor("token_embd.weight", {64, 32}, GgufQuantType::F16);
        const auto p = tmp.dir / "dense_fallback.gguf";
        REQUIRE(fs.write_all(p, b.build()).ok());
        auto sum_r = read_gguf_summary(p);
        REQUIRE(sum_r.ok());
        CHECK(sum_r.value().n_attn_layers == 4u);

        GgufBuilder b2(3);
        b2.add_string("general.architecture", "nemotron_h_moe");
        b2.add_scalar<uint32_t>("nemotron_h_moe.block_count", GgufValueType::Uint32, 2u);
        b2.add_scalar<uint32_t>("nemotron_h_moe.expert_count", GgufValueType::Uint32, 8u);
        b2.add_tensor("blk.0.ffn_gate_inp.weight", {64, 8}, GgufQuantType::F32);
        const auto p2 = tmp.dir / "moe_router_only.gguf";
        REQUIRE(fs.write_all(p2, b2.build()).ok());
        auto sum_r2 = read_gguf_summary(p2);
        REQUIRE(sum_r2.ok());
        CHECK(sum_r2.value().n_moe_layers == 1u);
    }
}

TEST_CASE("CAT3-R5-M3 / M5: GgufFile::header_hash() and GgufModelSummary::header_hash are tensor-data-sensitive") {
    TempDirGuard tmp("valinor_test_gguf_m5_weight_hash");
    RealFileSystem fs;

    // 1. Small GGUF (tensor data <= 12 KiB): identical headers/shapes/types with 1-byte flip in weights -> distinct hash
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "muse-glimmer");
        b.add_string("general.name", "M5-Small-Weight-Hash");
        b.add_tensor("blk.0.attn_q.weight", {256, 8}, GgufQuantType::Q4_K); // 1152 bytes

        auto bytes_a = b.build();
        auto bytes_b = bytes_a;
        const auto pa = tmp.dir / "small_a.gguf";
        const auto pb = tmp.dir / "small_b.gguf";
        REQUIRE(fs.write_all(pa, bytes_a).ok());

        auto ga1 = read_gguf_file(pa);
        auto ga2 = read_gguf_file(pa);
        REQUIRE(ga1.ok());
        REQUIRE(ga2.ok());
        CHECK(ga1.value().header_hash == ga2.value().header_hash); // Deterministic

        // Flip 1 byte inside tensor weight data (after data_offset)
        REQUIRE(ga1.value().data_offset + 128u < bytes_b.size());
        bytes_b[static_cast<size_t>(ga1.value().data_offset + 128u)] ^= 0x01u;
        REQUIRE(fs.write_all(pb, bytes_b).ok());

        auto gb = read_gguf_file(pb);
        REQUIRE(gb.ok());
        CHECK(ga1.value().data_offset == gb.value().data_offset);
        CHECK(ga1.value().file_size == gb.value().file_size);
        CHECK(ga1.value().header_hash != gb.value().header_hash);

        // Fault injection during uncached small-data sample read (alignment=65536 puts data_offset past 64 KiB buffer)
        {
            GgufBuilder ba(3);
            ba.add_string("general.architecture", "muse-glimmer");
            ba.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 65536u);
            ba.add_tensor("blk.0.attn_q.weight", {256, 8}, GgufQuantType::Q4_K);
            const auto pa_big_align = tmp.dir / "small_align64k.gguf";
            REQUIRE(fs.write_all(pa_big_align, ba.build(65536u)).ok());
            ScopedFault sample_fail(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "sample read fail"), false, 3, 1);
            CHECK_FALSE(read_gguf_file(pa_big_align).ok());
        }
    }

    // 2. Large GGUF (tensor data > 12 KiB = 3 * 4 KiB): 1-byte flip at start, midpoint, or end -> all distinct hashes!
    {
        GgufBuilder b(3);
        b.add_string("general.architecture", "nemotron_h_moe");
        b.add_string("general.name", "M5-Large-Weight-Hash");
        b.add_scalar<uint32_t>("general.alignment", GgufValueType::Uint32, 65536u);
        b.add_tensor("blk.0.ffn_up_exps.weight", {256, 64, 4}, GgufQuantType::F16); // 128 KiB tensor data

        const auto base_bytes = b.build(65536u);
        const auto p_base     = tmp.dir / "large_base.gguf";
        REQUIRE(fs.write_all(p_base, base_bytes).ok());
        auto g_base = read_gguf_file(p_base);
        REQUIRE(g_base.ok());
        const uint64_t data_off   = g_base.value().data_offset;
        const uint64_t data_bytes = g_base.value().file_size - data_off;
        REQUIRE(data_bytes > 3ULL * 4096ULL);

        auto flip_at = [&](const std::string& fname, uint64_t abs_offset) -> uint64_t {
            auto copy = base_bytes;
            REQUIRE(abs_offset < copy.size());
            copy[static_cast<size_t>(abs_offset)] ^= 0x80u;
            const auto p = tmp.dir / fname;
            REQUIRE(fs.write_all(p, copy).ok());
            auto r = read_gguf_file(p);
            REQUIRE(r.ok());
            return r.value().header_hash;
        };

        const uint64_t h_base  = g_base.value().header_hash;
        const uint64_t h_start = flip_at("large_flip_start.gguf", data_off + 17u);
        const uint64_t h_mid   = flip_at("large_flip_mid.gguf", data_off + data_bytes / 2u);
        const uint64_t h_end   = flip_at("large_flip_end.gguf", g_base.value().file_size - 9u);

        CHECK(h_start != h_base);
        CHECK(h_mid != h_base);
        CHECK(h_end != h_base);
        CHECK(h_start != h_mid);
        CHECK(h_start != h_end);
        CHECK(h_mid != h_end);

        // Fault injection on each of the 3 sample windows (start, mid, end) returns clean I/O error
        // Calls: 0=file_size, 1=mtime_ns, 2=header read_range, 3=start sample, 4=mid sample, 5=end sample
        for (uint32_t skip : {3u, 4u, 5u}) {
            ScopedFault sf(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "large sample fail"), false, skip, 1);
            CHECK_FALSE(read_gguf_file(p_base).ok());
        }
    }

    // 3. Multi-shard GGUF: 1-byte weight flip in shard 2 updates summarize_gguf_model().header_hash!
    {
        GgufBuilder s1(3);
        s1.add_string("general.architecture", "nemotron_h_moe");
        s1.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 0u);
        s1.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 2u);
        s1.add_tensor("token_embd.weight", {256, 4}, GgufQuantType::Q8_0);

        GgufBuilder s2(3);
        s2.add_scalar<uint32_t>("split.no", GgufValueType::Uint32, 1u);
        s2.add_scalar<uint32_t>("split.count", GgufValueType::Uint32, 2u);
        s2.add_tensor("blk.0.ffn_up_exps.weight", {256, 8}, GgufQuantType::IQ4_NL);

        const auto p1 = tmp.dir / "m5shard-00001-of-00002.gguf";
        const auto p2 = tmp.dir / "m5shard-00002-of-00002.gguf";
        const auto s2_bytes = s2.build();
        REQUIRE(fs.write_all(p1, s1.build()).ok());
        REQUIRE(fs.write_all(p2, s2_bytes).ok());

        auto sum_before = read_gguf_summary(p1);
        REQUIRE(sum_before.ok());

        // Flip 1 weight byte in shard 2 while keeping shard 1 byte-for-byte identical
        auto s2_flipped = s2_bytes;
        s2_flipped.back() ^= 0x42u;
        REQUIRE(fs.write_all(p2, s2_flipped).ok());

        auto sum_after = read_gguf_summary(p1);
        REQUIRE(sum_after.ok());
        CHECK(sum_before.value().header_hash != sum_after.value().header_hash);
    }
}
