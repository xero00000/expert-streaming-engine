#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int path_list_contains(const char * list, const char * entry) {
    const size_t entry_len = strlen(entry);
    const char * cur = list;
    while (cur && *cur) {
        const char * sep = strchr(cur, ':');
        const size_t len = sep ? (size_t) (sep - cur) : strlen(cur);
        if (len == entry_len && strncmp(cur, entry, len) == 0) {
            return 1;
        }
        cur = sep ? sep + 1 : NULL;
    }
    return 0;
}

static int append_cuda_stub_ld_path(void) {
    const char * stub_dir = getenv("ESE_LINUXDEPLOY_CUDA_STUB_DIR");
    if (!stub_dir || !*stub_dir) {
        return 0;
    }
    const char * current = getenv("LD_LIBRARY_PATH");
    if (!current || !*current) {
        return setenv("LD_LIBRARY_PATH", stub_dir, 1);
    }
    if (path_list_contains(current, stub_dir)) {
        return 0;
    }
    const size_t len = strlen(current) + 1 + strlen(stub_dir) + 1;
    char * combined = malloc(len);
    if (!combined) {
        return -1;
    }
    snprintf(combined, len, "%s:%s", current, stub_dir);
    const int rc = setenv("LD_LIBRARY_PATH", combined, 1);
    free(combined);
    return rc;
}

// Tauri clears bytes 8-10 in this executable's ELF padding. An ELF launcher
// also lets the pinned linuxdeploy receive exclusions absent from Tauri's CLI.
int main(int argc, char ** argv) {
    const int plugin_mode = getenv("LINUXDEPLOY_PLUGIN_MODE") != NULL;
    // A plugin callback already runs inside the extracted AppImage. Reuse
    // its linuxdeploy executable so nested extraction cannot remove the
    // outer invocation's temporary directory.
    const char * real = getenv(plugin_mode ? "LINUXDEPLOY" : "ESE_REAL_LINUXDEPLOY");
    if (!real || !*real) {
        fputs("The real linuxdeploy executable is missing.\n", stderr);
        return 1;
    }
    if (!strcmp(real, argv[0])) {
        fputs("linuxdeploy launcher recursion is not allowed.\n", stderr);
        return 1;
    }
    // linuxdeploy resolves DT_NEEDED entries with ldd before applying
    // --exclude-library. Exposing a stub libcuda.so.1 solely to linuxdeploy
    // lets headless CI runners satisfy ldd while --exclude-library libcuda.so*
    // ensures the driver stub is never copied into the AppImage.
    if (append_cuda_stub_ld_path() != 0) {
        perror("Could not configure LD_LIBRARY_PATH for linuxdeploy");
        return 1;
    }
    const char * excluded[] = {
        "libcuda.so*", "libnvidia-*", "libvulkan.so*", "libcudart.so*", "libcublas.so*",
        "libcublasLt.so*", "libnccl.so*", "libggml.so*", "libllama.so*", "libmtmd.so*", "libgomp.so*",
    };
    const size_t count = sizeof(excluded) / sizeof(excluded[0]);
    char ** args = calloc((size_t) argc + count * 2 + 2, sizeof(*args));
    if (!args) return 1;
    size_t next = 0;
    args[next++] = (char *) real;
    if (!plugin_mode) args[next++] = "--appimage-extract-and-run";
    for (size_t i = 0; i < count; ++i) {
        args[next++] = "--exclude-library";
        args[next++] = (char *) excluded[i];
    }
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--appimage-extract-and-run")) args[next++] = argv[i];
    }
    args[next] = NULL;
    execv(real, args);
    const int status = errno == ENOENT ? 127 : 1;
    perror("Could not run the pinned linuxdeploy");
    free(args);
    return status;
}
