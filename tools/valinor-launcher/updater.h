#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

struct ValinorUpdateInfo {
    bool        checked          = false;
    bool        update_available = false;
    std::string repo             = "chaples55/valinor-llm";
    std::string current_commit;
    std::string current_date;
    std::string remote_tag;
    std::string remote_commit;
    std::string remote_short_commit;
    std::string remote_built_at;
    std::string notes;
    std::string asset_filename;
    std::string asset_url;
    std::string asset_sha256;
    uint64_t    asset_size       = 0;
    bool        can_rollback     = false;
    std::string error;
};

struct ValinorUpdateState {
    std::string phase = "idle"; // "idle", "checking", "downloading", "verifying", "applying", "restarting", "done", "error"
    std::string message;
    uint64_t    downloaded_bytes = 0;
    uint64_t    total_bytes      = 0;
    double      speed_bps        = 0.0;
};

// Build metadata stamped at build time (UTC ISO-8601 + Git HEAD SHA)
std::string valinor_build_git_sha();
std::string valinor_build_git_short_sha();
std::string valinor_build_date();
std::string valinor_platform_asset_key(); // "win-x64-hip" or "linux-x64-hip"

// Parse UTC ISO-8601 timestamp ("YYYY-MM-DDTHH:MM:SSZ", "YYYY-MM-DDTHH:MM:SS+00:00",
// "YYYY-MM-DD HH:MM:SS", or "YYYY-MM-DD") into Unix epoch seconds (pure UTC math).
bool valinor_parse_utc_timestamp(const std::string & iso, int64_t & out_epoch_s);

// Returns true only when remote release is a different commit AND is not older than
// (or same timestamp as) the current build — prevents offering downgrades on local dev builds.
bool valinor_is_remote_release_newer(
    const std::string & current_commit,
    const std::string & current_date,
    const std::string & remote_commit,
    const std::string & remote_built_at);

// App install directories & rollback detection
std::string valinor_get_exe_path();
std::string valinor_get_exe_dir();
std::string valinor_get_data_dir();    // %LOCALAPPDATA%\Valinor or ~/.local/share/valinor (or override / VALINOR_DATA_DIR)
std::string valinor_get_config_dir();  // %APPDATA%\Valinor or ~/.config/valinor (or override / VALINOR_CONFIG_DIR)
void        valinor_set_data_dir_override(const std::string & dir);
void        valinor_set_config_dir_override(const std::string & dir);
std::string valinor_get_data_dir_override();
std::string valinor_get_config_dir_override();
void        valinor_set_relaunch_args(const std::vector<std::string> & args);
std::vector<std::string> valinor_get_relaunch_args();
bool        valinor_is_valid_sha256_hex(const std::string & sha);
bool        valinor_is_valid_github_repo_slug(const std::string & repo);
void        valinor_set_allowed_update_repo_override(const std::string & repo);
std::string valinor_get_allowed_update_repo_override();
bool        valinor_is_trusted_update_repo(const std::string & repo);
bool        valinor_is_safe_asset_filename(const std::string & fname);
bool        valinor_is_allowed_rocm_family(const std::string & gpu_family);
bool        valinor_escape_ps_single_quoted(const std::string & in, std::string & out);
bool        valinor_build_ps_expand_archive_script(
    const std::string & archive_path,
    const std::string & dest_dir,
    std::string & script_out);
bool        valinor_can_rollback();

// Fetch manifest.json from the latest versioned GitHub Release and compare against VALINOR_GIT_SHA
ValinorUpdateInfo valinor_check_for_update(const std::string & repo);

// Download archive, verify SHA-256, and stage + execute atomic swap & relaunch.
// On success: caller should stop any running llama-server and exit its event loop (or on Linux execv happens inside).
// Sets should_exit_out = true when the launcher process must exit to let the updater finalize the swap.
bool valinor_download_and_apply_update(
    const ValinorUpdateInfo & info,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out);

// Roll back to previous installed version (app.prev on Windows, previous symlink on Linux)
bool valinor_trigger_rollback(
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out);

// One-click AMD TheRock 10.2 official tarball download & extract for a detected GPU family ("gfx103X", "gfx110X", "gfx120X")
std::string valinor_therock_tarball_url(const std::string & gpu_family);
bool valinor_download_and_extract_therock(
    const std::string & gpu_family,
    const std::string & target_dir,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::string & installed_rocm_dir_out,
    std::string & err_out);

nlohmann::json valinor_update_info_to_json(const ValinorUpdateInfo & info);
nlohmann::json valinor_update_state_to_json(const ValinorUpdateState & st);
