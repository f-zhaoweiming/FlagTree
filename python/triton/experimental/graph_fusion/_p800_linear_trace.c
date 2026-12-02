// Launch observation for the isolated P800 capability worker. P800 KL3 image ABI.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

struct image {
    uint32_t type;
    uint64_t code;
    uint32_t size, pc, params;
    uint64_t hash;
    const char *name;
};

static atomic_uint active, launches, projections;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static int (*launch)(void *);

static void resolve_launch(void) {
    launch = dlsym(RTLD_NEXT, "xpu_launch_async");
    if (!launch) {
        void *lib = dlopen("libxpurt.so.2", RTLD_NOW | RTLD_NOLOAD);
        if (lib) launch = dlsym(lib, "xpu_launch_async");
    }
}

void f06_probe_begin(void) {
    atomic_store(&launches, 0);
    atomic_store(&projections, 0);
    atomic_store(&active, 1);
}

int f06_probe_end(void) {
    atomic_store(&active, 0);
    return atomic_load(&launches) == 1 && atomic_load(&projections) == 1;
}

int xpu_launch_async(void *image) {
    pthread_once(&once, resolve_launch);
    if (!launch) return -1;
    if (atomic_load(&active)) {
        const struct image *info = image;
        atomic_fetch_add(&launches, 1);
        if (info && info->type == 1 && info->name && strstr(info->name, "fc_one_loop"))
            atomic_fetch_add(&projections, 1);
    }
    return launch(image);
}
