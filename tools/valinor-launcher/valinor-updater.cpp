// Valinor Windows Self-Update & Rollback Helper (valinor-updater.exe)
// Tiny zero-DLL Win32 helper launched detached by valinor-launcher.exe:
//   1. Waits for the launcher PID to exit (releasing file locks on .exe/.dll)
//   2. Extracts the verified release archive into <app-dir>.new (via built-in tar.exe)
//   3. Moves <app-dir> -> <app-dir>.prev (preserved for rollback) and <app-dir>.new -> <app-dir>
//   4. Restores <app-dir>.prev automatically if anything fails
//   5. Relaunches valinor-launcher.exe

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <shellapi.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

static void log_line(const fs::path & log_file, const std::string & msg) {
    std::ofstream ofs(log_file, std::ios::app);
    if (ofs.is_open()) {
        ofs << msg << "\n";
    }
}

static bool wait_for_pid_exit(DWORD pid, int timeout_ms) {
    if (pid == 0) return true;
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (!h) return true; // already exited
    DWORD wr = WaitForSingleObject(h, (DWORD) timeout_ms);
    CloseHandle(h);
    return wr == WAIT_OBJECT_0;
}

static bool retry_rename(const fs::path & from, const fs::path & to, int retries = 25) {
    std::error_code ec;
    for (int i = 0; i < retries; ++i) {
        ec.clear();
        fs::rename(from, to, ec);
        if (!ec) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
}

static int run_hidden(const std::wstring & cmdline) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = cmdline;
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) code;
}

static std::wstring quote_win_arg(const std::wstring & s) {
    if (!s.empty() && s.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return s;
    }
    std::wstring out = L"\"";
    for (auto it = s.begin(); ; ++it) {
        size_t num_bs = 0;
        while (it != s.end() && *it == L'\\') { ++it; ++num_bs; }
        if (it == s.end()) {
            out.append(num_bs * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(num_bs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(num_bs, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

static bool escape_ps_single_quoted_w(const std::wstring & in, std::wstring & out) {
    out.clear();
    out.reserve(in.size() + 8);
    for (wchar_t c : in) {
        if (c == L'\0' || c == L'\r' || c == L'\n') {
            out.clear();
            return false;
        }
        if (c == L'\'') {
            out += L"''";
        } else {
            out.push_back(c);
        }
    }
    return true;
}

static std::wstring encode_ps_utf16le_base64(const std::wstring & script) {
    static constexpr wchar_t kB64[] =
        L"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<unsigned char> bytes;
    bytes.reserve(script.size() * 2);
    for (wchar_t wc : script) {
        const unsigned short u = static_cast<unsigned short>(wc);
        bytes.push_back(static_cast<unsigned char>(u & 0xFFu));
        bytes.push_back(static_cast<unsigned char>((u >> 8) & 0xFFu));
    }
    std::wstring out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const unsigned int b0 = bytes[i];
        const unsigned int b1 = (i + 1 < bytes.size()) ? bytes[i + 1] : 0u;
        const unsigned int b2 = (i + 2 < bytes.size()) ? bytes[i + 2] : 0u;
        const unsigned int n  = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kB64[(n >> 18) & 0x3Fu]);
        out.push_back(kB64[(n >> 12) & 0x3Fu]);
        out.push_back((i + 1 < bytes.size()) ? kB64[(n >> 6) & 0x3Fu] : L'=');
        out.push_back((i + 2 < bytes.size()) ? kB64[n & 0x3Fu] : L'=');
    }
    return out;
}

static void launch_detached(const fs::path & exe_path, const std::vector<std::wstring> & relaunch_args) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = quote_win_arg(exe_path.wstring());
    for (const auto & ra : relaunch_args) {
        cmd += L" " + quote_win_arg(ra);
    }
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS, nullptr, exe_path.parent_path().wstring().c_str(), &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR * argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return 1;

    bool do_apply    = false;
    bool do_rollback = false;
    DWORD wait_pid   = 0;
    fs::path app_dir;
    fs::path archive_path;
    fs::path relaunch_path;
    std::vector<std::wstring> relaunch_args;

    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--apply") {
            do_apply = true;
        } else if (a == L"--rollback") {
            do_rollback = true;
        } else if (a == L"--wait-pid" && i + 1 < argc) {
            wait_pid = (DWORD) std::wcstoul(argv[++i], nullptr, 10);
        } else if (a == L"--app-dir" && i + 1 < argc) {
            app_dir = fs::path(argv[++i]);
        } else if (a == L"--archive" && i + 1 < argc) {
            archive_path = fs::path(argv[++i]);
        } else if (a == L"--relaunch" && i + 1 < argc) {
            relaunch_path = fs::path(argv[++i]);
        } else if (a == L"--relaunch-arg" && i + 1 < argc) {
            relaunch_args.push_back(argv[++i]);
        }
    }
    LocalFree(argv);

    if (app_dir.empty()) {
        return 2;
    }

    fs::path log_file = app_dir.parent_path() / L"updates" / L"updater.log";
    std::error_code ec;
    fs::create_directories(log_file.parent_path(), ec);

    log_line(log_file, "=== Valinor Updater starting ===");
    wait_for_pid_exit(wait_pid, 15000);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    fs::path prev_dir = app_dir;
    prev_dir += L".prev";
    fs::path new_dir = app_dir;
    new_dir += L".new";

    if (do_rollback) {
        log_line(log_file, "Performing rollback...");
        if (!fs::is_directory(prev_dir, ec)) {
            log_line(log_file, "ERROR: prev_dir does not exist");
            return 3;
        }
        fs::path tmp_dir = app_dir;
        tmp_dir += L".rollback_tmp";
        fs::remove_all(tmp_dir, ec);
        if (!retry_rename(app_dir, tmp_dir)) {
            log_line(log_file, "ERROR: could not move current app_dir aside");
            return 4;
        }
        if (!retry_rename(prev_dir, app_dir)) {
            retry_rename(tmp_dir, app_dir);
            log_line(log_file, "ERROR: could not restore prev_dir");
            return 5;
        }
        retry_rename(tmp_dir, prev_dir);
        log_line(log_file, "Rollback succeeded; relaunching...");
        if (!relaunch_path.empty()) {
            launch_detached(relaunch_path, relaunch_args);
        }
        return 0;
    }

    if (do_apply) {
        if (archive_path.empty() || !fs::is_regular_file(archive_path, ec)) {
            log_line(log_file, "ERROR: archive not found");
            return 6;
        }

        fs::remove_all(new_dir, ec);
        fs::create_directories(new_dir, ec);

        // Windows 10/11 built-in tar.exe extracts both .zip and .tar.gz natively
        std::wstring cmd = L"tar.exe -xf " + quote_win_arg(archive_path.wstring()) + L" -C " + quote_win_arg(new_dir.wstring());
        int rc = run_hidden(cmd);
        if (rc != 0) {
            // Fallback to PowerShell Expand-Archive with strict single-quote escaping + UTF-16LE -EncodedCommand
            std::wstring esc_arch, esc_dest;
            if (escape_ps_single_quoted_w(archive_path.wstring(), esc_arch) &&
                escape_ps_single_quoted_w(new_dir.wstring(), esc_dest)) {
                const std::wstring ps_script =
                    L"Expand-Archive -Force -LiteralPath '" + esc_arch + L"' -DestinationPath '" + esc_dest + L"'";
                const std::wstring ps =
                    L"powershell.exe -NoProfile -ExecutionPolicy Bypass -EncodedCommand " + encode_ps_utf16le_base64(ps_script);
                rc = run_hidden(ps);
            } else {
                log_line(log_file, "ERROR: archive or staging path contains invalid control characters");
                rc = -1;
            }
        }
        if (rc != 0) {
            log_line(log_file, "ERROR: archive extraction failed");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path, relaunch_args);
            return 7;
        }

        // Unwrap single top-level folder inside archive if present
        fs::path payload_dir = new_dir;
        if (!fs::is_regular_file(payload_dir / L"valinor-launcher.exe", ec)) {
            for (const auto & e : fs::directory_iterator(new_dir, ec)) {
                if (e.is_directory(ec) && fs::is_regular_file(e.path() / L"valinor-launcher.exe", ec)) {
                    payload_dir = e.path();
                    break;
                }
            }
        }
        auto is_nonempty_file = [](const fs::path & p) {
            std::error_code fec;
            return fs::is_regular_file(p, fec) && fs::file_size(p, fec) > 0;
        };
        const bool has_launcher      = is_nonempty_file(payload_dir / L"valinor-launcher.exe");
        const bool has_native_server = is_nonempty_file(payload_dir / L"valinor-server.exe");
        const bool has_classic_srv   = is_nonempty_file(payload_dir / L"llama-server.exe");
        const bool app_had_native    = is_nonempty_file(app_dir / L"valinor-server.exe");
        if (!has_launcher || (!has_native_server && !has_classic_srv) || (app_had_native && !has_native_server)) {
            const std::string reason = !has_launcher
                ? "missing valinor-launcher.exe"
                : ((!has_native_server && !has_classic_srv)
                    ? "missing server binary (valinor-server.exe / llama-server.exe)"
                    : "missing valinor-server.exe required for Native bundle");
            log_line(log_file, "ERROR: extracted archive invalid (" + reason + ")");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path, relaunch_args);
            return 8;
        }

        // Swap: delete old .prev -> move app_dir to .prev -> move payload_dir to app_dir
        fs::remove_all(prev_dir, ec);
        if (!retry_rename(app_dir, prev_dir)) {
            log_line(log_file, "ERROR: failed to move app_dir to .prev (file locked?)");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path, relaunch_args);
            return 9;
        }

        if (!retry_rename(payload_dir, app_dir)) {
            log_line(log_file, "ERROR: failed to move new payload to app_dir; restoring .prev");
            retry_rename(prev_dir, app_dir);
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path, relaunch_args);
            return 10;
        }

        if (payload_dir != new_dir) {
            fs::remove_all(new_dir, ec);
        }
        fs::remove(archive_path, ec);

        log_line(log_file, "Update applied cleanly! Relaunching...");
        if (!relaunch_path.empty()) {
            launch_detached(relaunch_path, relaunch_args);
        }
        return 0;
    }

    return 0;
}

#else
int main() { return 0; }
#endif
