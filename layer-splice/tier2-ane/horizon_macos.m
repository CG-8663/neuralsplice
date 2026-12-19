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

static IOSurfaceRef makeSurface(void) {
    const size_t allocation = 16384;
    NSDictionary *props = @{(id)kIOSurfaceWidth: @(allocation), (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(allocation),
        (id)kIOSurfaceAllocSize: @(allocation), (id)kIOSurfacePixelFormat: @0};
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

void *horizon_open(const char *milPath, const char *weightPath) {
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
        h->input = makeSurface();
        h->output = makeSurface();
        if (!h->input || !h->output) return NULL;
        Class wrapper = NSClassFromString(@"_ANEIOSurfaceObject");
        id src = [wrapper objectWithIOSurface:h->input], dst = [wrapper objectWithIOSurface:h->output];
        if (!src || !dst) return NULL;
        h->request = [NSClassFromString(@"_ANERequest") requestWithInputs:@[src] inputIndices:@[@0]
            outputs:@[dst] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        return h->request ? (__bridge_retained void *)h : NULL;
    }
}

int horizon_eval(void *handle, const void *x, void *scores) {
    @autoreleasepool {
        HorizonModel *h = (__bridge HorizonModel *)handle;
        if (IOSurfaceLock(h->input, 0, NULL)) return -1;
        memcpy(IOSurfaceGetBaseAddress(h->input), x, bytes);
        if (IOSurfaceUnlock(h->input, 0, NULL)) return -1;
        NSError *error = nil;
        if (![h->model evaluateWithQoS:qos options:@{} request:h->request error:&error]) {
            NSLog(@"ANE eval: %@", error);
            return -1;
        }
        if (IOSurfaceLock(h->output, kIOSurfaceLockReadOnly, NULL)) return -1;
        memcpy(scores, IOSurfaceGetBaseAddress(h->output), bytes);
        return IOSurfaceUnlock(h->output, kIOSurfaceLockReadOnly, NULL);
    }
}

void horizon_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}
