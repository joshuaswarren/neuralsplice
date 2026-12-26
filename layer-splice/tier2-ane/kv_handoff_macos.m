// Same-process KV exchange. The producer request and the GPU texture retain the
// same IOSurface; only the explicit reference arm locks or copies KV on the CPU.
#import <CoreVideo/CVPixelBuffer.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <stdint.h>
#import <string.h>
#import <time.h>

void *horizon_open_shared_output(const char *, const char *, size_t, IOSurfaceRef);
void *horizon_lock(void *, int, size_t);
int horizon_unlock(void *, int);
int horizon_run(void *);
void horizon_close(void *);

// v1: dense little-endian fp16 [layer, K/V, head, token, dim]. Texture
// rows add no stride to that flat sequence. Only the last row may be padded.
typedef struct {
    uint32_t layers, heads, tokens, dim, width, height;
} KVLayout;
_Static_assert(sizeof(KVLayout) == 24, "KVLayout must match Python and Metal");

typedef struct {
    uint64_t prefill_ns, attach_ns, decode_ns;
} KVTiming;

@interface KVSession : NSObject {
@public
    void *model;
    IOSurfaceRef shared, copied;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> query, result;
    MTLTextureDescriptor *texture;
    KVLayout layout;
    size_t inputBytes, kvBytes, rowBytes;
}
@end

@implementation KVSession
- (void)dealloc {
    if (model) horizon_close(model);
    if (shared) CFRelease(shared);
    if (copied) CFRelease(copied);
}
@end

static IOSurfaceRef makeKVSurface(KVLayout l) {
    size_t row = l.width * sizeof(uint16_t);
    size_t size = IOSurfaceAlignProperty(kIOSurfaceAllocSize, row * l.height);
    NSDictionary *props = @{(id)kIOSurfaceWidth: @(l.width), (id)kIOSurfaceHeight: @(l.height),
        (id)kIOSurfaceBytesPerElement: @2, (id)kIOSurfaceBytesPerRow: @(row),
        (id)kIOSurfaceAllocSize: @(size),
        (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_OneComponent16Half)};
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (surface && (IOSurfaceGetBytesPerRow(surface) != row || IOSurfaceGetAllocSize(surface) < row * l.height)) {
        CFRelease(surface);
        return NULL;
    }
    return surface;
}

void *kv_open(const char *mil, const char *weights, const char *shader, const KVLayout *layout, size_t inputBytes) {
    @autoreleasepool {
        const KVLayout l = *layout;
        if (!l.layers || !l.heads || !l.tokens || !l.dim || l.dim > 128 ||
            !l.width || l.width > 16384 || l.width % 256 || !l.height || l.height > 16384)
            return NULL;
        size_t texels = (size_t)l.width * l.height;
        // Divide before multiplying: both the physical image and the shader's
        // 32-bit offsets must cover the entire declared payload.
        size_t row = (size_t)2 * l.tokens * l.dim;
        if (l.heads > texels / row || l.layers > texels / (row * l.heads)) return NULL;
        KVSession *s = [KVSession new];
        s->layout = l;
        s->inputBytes = inputBytes;
        s->kvBytes = row * l.heads * l.layers * sizeof(uint16_t);
        s->rowBytes = (size_t)l.layers * l.heads * l.dim * sizeof(float);
        s->device = MTLCreateSystemDefaultDevice();
        if (!s->device || !s->device.hasUnifiedMemory) return NULL;
        s->queue = [s->device newCommandQueue];
        s->texture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
            width:l.width height:l.height mipmapped:NO];
        s->texture.storageMode = MTLStorageModeShared;
        s->texture.usage = MTLTextureUsageShaderRead;
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(shader) encoding:NSUTF8StringEncoding error:&error];
        if (!source) {
            NSLog(@"KV shader source: %@", error);
            return NULL;
        }
        id<MTLLibrary> lib = [s->device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"kv_attention"];
        if (fn) s->pipeline = [s->device newComputePipelineStateWithFunction:fn error:&error];
        if (!s->pipeline) {
            NSLog(@"KV shader pipeline: %@", error);
            return NULL;
        }
        s->query = [s->device newBufferWithLength:s->rowBytes options:MTLResourceStorageModeShared];
        s->result = [s->device newBufferWithLength:s->rowBytes options:MTLResourceStorageModeShared];
        s->shared = makeKVSurface(l);
        if (!s->queue || !s->query || !s->result || !s->shared) return NULL;
        s->model = horizon_open_shared_output(mil, weights, s->inputBytes, s->shared);
        return s->model ? (__bridge_retained void *)s : NULL;
    }
}

static BOOL copyKV(KVSession *s) {
    if (IOSurfaceLock(s->shared, kIOSurfaceLockReadOnly, NULL)) return NO;
    if (IOSurfaceLock(s->copied, 0, NULL)) {
        IOSurfaceUnlock(s->shared, kIOSurfaceLockReadOnly, NULL);
        return NO;
    }
    memcpy(IOSurfaceGetBaseAddress(s->copied), IOSurfaceGetBaseAddress(s->shared), s->kvBytes);
    int dst = IOSurfaceUnlock(s->copied, 0, NULL);
    int src = IOSurfaceUnlock(s->shared, kIOSurfaceLockReadOnly, NULL);
    return !dst && !src;
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

int kv_sample(void *handle, int reference, const void *activations, const float *query,
    float *out, KVTiming *timing) {
    @autoreleasepool {
        KVSession *s = (__bridge KVSession *)handle;
        @synchronized (s) {
            // The reference surface is allocated off the clock and never in the shared-only path.
            if (reference && !s->copied && !(s->copied = makeKVSurface(s->layout))) return -2;
            memcpy(s->query.contents, query, s->rowBytes);
            uint64_t start = now();
            void *input = horizon_lock(s->model, 0, s->inputBytes);
            if (!input) return -1;
            memcpy(input, activations, s->inputBytes);
            // evaluate is synchronous: no consumer can see a partially written surface.
            if (horizon_unlock(s->model, 0) || horizon_run(s->model)) return -1;
            uint64_t ready = now();
            if (reference && !copyKV(s)) return -2;
            IOSurfaceRef backing = reference ? s->copied : s->shared;
            id<MTLTexture> kv = [s->device newTextureWithDescriptor:s->texture iosurface:backing plane:0];
            if (!kv.iosurface || IOSurfaceGetID(kv.iosurface) != IOSurfaceGetID(backing)) return -2;
            uint64_t attached = now();
            id<MTLCommandBuffer> command = [s->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
            if (!enc) return -3;
            [enc setComputePipelineState:s->pipeline];
            [enc setTexture:kv atIndex:0];
            [enc setBuffer:s->query offset:0 atIndex:0];
            [enc setBuffer:s->result offset:0 atIndex:1];
            [enc setBytes:&s->layout length:sizeof(s->layout) atIndex:2];
            size_t groups = (size_t)s->layout.layers * s->layout.heads;
            [enc dispatchThreads:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:
                MTLSizeMake(MIN(groups, s->pipeline.threadExecutionWidth), 1, 1)];
            [enc endEncoding];
            [command commit];
            // The next sample may reuse the ANE output only after this GPU read.
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"KV decode: %@", command.error);
                return -3;
            }
            uint64_t decoded = now();
            memcpy(out, s->result.contents, s->rowBytes);
            *timing = (KVTiming){ready - start, attached - ready, decoded - attached};
            return 0;
        }
    }
}

void kv_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}
