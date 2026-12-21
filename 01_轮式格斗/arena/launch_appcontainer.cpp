#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <sddl.h>
#pragma comment(lib, "advapi32.lib")

#include <string>
#include <vector>

namespace {
// Reserved launcher statuses. A contestant's exit code can never impersonate one.
constexpr int host_failure = 240;

int launch(const wchar_t* executable, PSID sid) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    wchar_t windows[MAX_PATH];
    const auto windows_length = GetWindowsDirectoryW(windows, MAX_PATH);
    if (!windows_length || windows_length >= MAX_PATH) return host_failure;
    wchar_t local_app_data[MAX_PATH];
    const auto local_length = GetEnvironmentVariableW(L"LOCALAPPDATA", local_app_data, MAX_PATH);
    if (!local_length || local_length >= MAX_PATH) return host_failure;
    std::wstring environment = L"LOCALAPPDATA=" + std::wstring(local_app_data);
    environment.push_back(L'\0');
    environment += L"SystemRoot=" + std::wstring(windows);
    environment.push_back(L'\0');

    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) return host_failure;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        CloseHandle(job);
        return host_failure;
    }

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.StartupInfo.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.StartupInfo.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    HANDLE streams[] = {startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput,
                        startup.StartupInfo.hStdError};
    constexpr DWORD attribute_count = 6;
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, attribute_count, 0, &size);
    std::vector<unsigned char> storage(size);
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(startup.lpAttributeList, attribute_count, 0, &size)) {
        CloseHandle(job);
        return host_failure;
    }

    SECURITY_CAPABILITIES capabilities{sid, nullptr, 0, 0};
    DWORD app_packages = PROCESS_CREATION_ALL_APPLICATION_PACKAGES_OPT_OUT;
    DWORD children = PROCESS_CREATION_CHILD_PROCESS_RESTRICTED;
    // Contestants use only their standard streams and need no access to the Windows desktop.
    DWORD64 mitigations = PROCESS_CREATION_MITIGATION_POLICY_WIN32K_SYSTEM_CALL_DISABLE_ALWAYS_ON;
    const auto set = [&](DWORD_PTR key, void* value, SIZE_T bytes) {
        return UpdateProcThreadAttribute(startup.lpAttributeList, 0, key, value, bytes, nullptr, nullptr);
    };
    PROCESS_INFORMATION process{};
    std::wstring command = L"\"" + std::wstring(executable) + L"\"";
    const bool configured =
        set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &capabilities, sizeof(capabilities)) &&
        set(PROC_THREAD_ATTRIBUTE_ALL_APPLICATION_PACKAGES_POLICY, &app_packages, sizeof(app_packages)) &&
        set(PROC_THREAD_ATTRIBUTE_CHILD_PROCESS_POLICY, &children, sizeof(children)) &&
        set(PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY, &mitigations, sizeof(mitigations)) &&
        set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, streams, sizeof(streams)) &&
        set(PROC_THREAD_ATTRIBUTE_JOB_LIST, &job, sizeof(job));
    const bool created = configured &&
        CreateProcessW(executable, command.data(), nullptr, nullptr, TRUE,
                       EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | DETACHED_PROCESS,
                       environment.data(), nullptr, &startup.StartupInfo, &process);
    const DWORD error = created ? ERROR_SUCCESS : GetLastError();
    DeleteProcThreadAttributeList(startup.lpAttributeList);
    if (!created) {
        CloseHandle(job);
        if (configured && (error == ERROR_BAD_EXE_FORMAT || error == ERROR_EXE_MACHINE_TYPE_MISMATCH ||
                           error == ERROR_MOD_NOT_FOUND || error == ERROR_DLL_INIT_FAILED)) return 1;
        return host_failure;
    }

    CloseHandle(process.hThread);
    const DWORD wait_result = WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    const bool obtained_exit = wait_result == WAIT_OBJECT_0 && GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hProcess);
    CloseHandle(job);
    if (!obtained_exit) return host_failure;
    return exit_code == host_failure ? 1 : static_cast<int>(exit_code);
}
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 3) return host_failure;
    PSID sid = nullptr;
    if (!ConvertStringSidToSidW(argv[2], &sid)) return host_failure;
    const int result = launch(argv[1], sid);
    LocalFree(sid);
    return result;
}
