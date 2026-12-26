// Build: clang -O2 -fobjc-arc -dynamiclib -framework Foundation -framework IOSurface horizon_macos.m -o horizon.dylib
// Use the same in-memory MIL and IOSurface contract as omarchy-ane/tools/native-macos/ane_inmem_run.m.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>

@protocol ANE
+ (id)modelWithMILText:(NSData *)text weights:(NSDictionary *)weights optionsPlist:(NSData *)options;
+ (id)inMemoryModelWithDescriptor:(id)descriptor;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)indices outputs:(NSArray *)outputs
    outputIndices:(NSArray *)outputsIdx weightsBuffer:(id)buffer perfStats:(id)stats procedureIndex:(NSNumber *)index;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)loadWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)evaluateWithQoS:(unsigned)qos options:(NSDictionary *)opts request:(id)request error:(NSError **)error;
- (BOOL)unloadWithQoS:(unsigned)qos error:(NSError **)error;
@end

static const size_t bytes = 256 * sizeof(_Float16);
static const unsigned qos = 21;

@interface HorizonModel : NSObject {
@public
    IOSurfaceRef input, output;
    id<ANE> model;
    id request;
    NSString *stage;
    BOOL loaded;
}
@end

@implementation HorizonModel
- (void)dealloc {
    if (loaded) [model unloadWithQoS:qos error:NULL];
    if (input) CFRelease(input);
    if (output) CFRelease(output);
    if (stage) [NSFileManager.defaultManager removeItemAtPath:stage error:NULL];
}
@end

static IOSurfaceRef makeSurface(size_t size) {
    if (!size || size > SIZE_MAX - 16383) return NULL;
    const size_t allocation = (size + 16383) & ~(size_t)16383;
    NSDictionary *props = @{(id)kIOSurfaceWidth: @(allocation), (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(allocation),
        (id)kIOSurfaceAllocSize: @(allocation), (id)kIOSurfacePixelFormat: @0};
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static void *openModel(const char *milPath, const char *weightPath, size_t inBytes, size_t outBytes,
    IOSurfaceRef output) {
    @autoreleasepool {
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW))
            return NULL;
        NSData *mil = [NSData dataWithContentsOfFile:@(milPath)];
        NSData *weights = [NSData dataWithContentsOfFile:@(weightPath)];
        if (!mil || !weights) return NULL;
        NSData *options = [NSPropertyListSerialization dataWithPropertyList:@{ @"stage_nonce": NSUUID.UUID.UUIDString }
            format:NSPropertyListBinaryFormat_v1_0 options:0 error:NULL];
        id descriptor = [NSClassFromString(@"_ANEInMemoryModelDescriptor") modelWithMILText:mil
            weights:@{ @"@model_path/weights.bin": @{ @"offset": @0, @"data": weights } } optionsPlist:options];
        if (!descriptor) return NULL;
        HorizonModel *h = [HorizonModel new];
        h->model = [NSClassFromString(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:descriptor];
        NSString *name = [h->model hexStringIdentifier];
        if (!name.length || [name rangeOfString:@"/"].location != NSNotFound || [name hasPrefix:@"."]) return NULL;
        NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:name];
        NSError *error = nil;
        if (![NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:NO
            attributes:nil error:&error]) return NULL;
        h->stage = dir;
        if (![mil writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
            ![weights writeToFile:[dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) return NULL;
        if (![h->model compileWithQoS:qos options:@{} error:&error] ||
            ![h->model loadWithQoS:qos options:@{} error:&error]) {
            NSLog(@"ANE load: %@", error);
            return NULL;
        }
        h->loaded = YES;
        h->input = makeSurface(inBytes);
        h->output = output ? (IOSurfaceRef)CFRetain(output) : makeSurface(outBytes);
        if (!h->input || !h->output) return NULL;
        Class wrapper = NSClassFromString(@"_ANEIOSurfaceObject");
        id src = [wrapper objectWithIOSurface:h->input], dst = [wrapper objectWithIOSurface:h->output];
        if (!src || !dst) return NULL;
        h->request = [NSClassFromString(@"_ANERequest") requestWithInputs:@[src] inputIndices:@[@0]
            outputs:@[dst] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        return h->request ? (__bridge_retained void *)h : NULL;
    }
}

void *horizon_open_sized(const char *milPath, const char *weightPath, size_t inBytes, size_t outBytes) {
    return openModel(milPath, weightPath, inBytes, outBytes, NULL);
}

void *horizon_open_shared_output(const char *milPath, const char *weightPath, size_t inBytes,
    IOSurfaceRef output) {
    return output ? openModel(milPath, weightPath, inBytes, 0, output) : NULL;
}

void *horizon_open(const char *milPath, const char *weightPath) {
    return horizon_open_sized(milPath, weightPath, bytes, bytes);
}

void *horizon_lock(void *handle, int output, size_t size) {
    HorizonModel *h = (__bridge HorizonModel *)handle;
    IOSurfaceRef surface = output ? h->output : h->input;
    IOSurfaceLockOptions flags = output ? kIOSurfaceLockReadOnly : 0;
    if (size > IOSurfaceGetAllocSize(surface) || IOSurfaceLock(surface, flags, NULL)) return NULL;
    void *p = IOSurfaceGetBaseAddress(surface);
    if (!p) IOSurfaceUnlock(surface, flags, NULL);
    return p;
}

int horizon_unlock(void *handle, int output) {
    HorizonModel *h = (__bridge HorizonModel *)handle;
    return IOSurfaceUnlock(output ? h->output : h->input, output ? kIOSurfaceLockReadOnly : 0, NULL);
}

int horizon_run(void *handle) {
    @autoreleasepool {
        HorizonModel *h = (__bridge HorizonModel *)handle;
        NSError *error = nil;
        if (![h->model evaluateWithQoS:qos options:@{} request:h->request error:&error]) {
            NSLog(@"ANE eval: %@", error);
            return -1;
        }
        return 0;
    }
}

int horizon_eval(void *handle, const void *x, void *scores) {
    void *input = horizon_lock(handle, 0, bytes);
    if (!input) return -1;
    memcpy(input, x, bytes);
    if (horizon_unlock(handle, 0) || horizon_run(handle)) return -1;
    void *output = horizon_lock(handle, 1, bytes);
    if (!output) return -1;
    memcpy(scores, output, bytes);
    return horizon_unlock(handle, 1);
}

void horizon_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}
