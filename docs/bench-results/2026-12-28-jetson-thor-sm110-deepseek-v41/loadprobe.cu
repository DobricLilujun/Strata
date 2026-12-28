// Loads one cubin with the CUDA driver API on the device in front of us, and says what happened.
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
static const char* why(CUresult r) { const char* s = nullptr; cuGetErrorString(r, &s); return s ? s : "?"; }
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FILE.cubin\n", argv[0]); return 2; }
    FILE* f = fopen(argv[1], "rb"); if (!f) { perror("open"); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char* buf = (char*) malloc(n); if (fread(buf, 1, n, f) != (size_t) n) { fprintf(stderr, "short read\n"); return 2; } fclose(f);
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    int maj = 0, mnr = 0, nsm = 0;
    cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&mnr, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&nsm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    printf("device 0: sm_%d%d, %d SMs\n", maj, mnr, nsm);
    CUcontext ctx; CUresult r = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (r != CUDA_SUCCESS) { printf("ctx: %s\n", why(r)); return 1; }
    cuCtxSetCurrent(ctx);
    CUmodule m; r = cuModuleLoadData(&m, buf);
    if (r == CUDA_SUCCESS) {
        CUfunction fn = nullptr;
        printf("%s: LOADS on this device\n", argv[1]);
        if (cuModuleGetFunction(&fn, m, nullptr) == CUDA_SUCCESS) printf("  (first function resolved)\n");
        cuModuleUnload(m); return 0;
    }
    printf("%s: REFUSED -> %d %s\n", argv[1], (int) r, why(r));
    return 1;
}
