// Small synchronous bridge for a Python film timeline. No Xcode project needed.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeState;
static id<MTLBuffer> target;
static id<MTLTexture> field;

int setup(const char *path, int width, int height) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return -1;
        queue = [device newCommandQueue];
        NSError *error = nil;
        NSString *text = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&error];
        if (!text) { NSLog(@"%@", error); return -2; }
        id<MTLLibrary> lib = [device newLibraryWithSource:text options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return -3; }
        pipeState = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"shot"] error:&error];
        if (!pipeState) { NSLog(@"%@", error); return -4; }
        target = [device newBufferWithLength:width*height*4 options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
            width:129 height:97 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        field = [device newTextureWithDescriptor:desc];
        return (target && field) ? 0 : -5;
    }
}

void *render(float *params, float *map, unsigned int width, unsigned int height) {
    @autoreleasepool {
        [field replaceRegion:MTLRegionMake2D(0,0,129,97) mipmapLevel:0 withBytes:map bytesPerRow:129*8];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeState];
        [enc setBuffer:target offset:0 atIndex:0];
        [enc setBytes:params length:128*sizeof(float) atIndex:1];
        [enc setTexture:field atIndex:0];
        [enc dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { NSLog(@"%@", cb.error); return NULL; }
        return target.contents;
    }
}

// Additive anti-aliased trails. Each consecutive row is a polyline in screen pixels.
#include <math.h>
void streaks(float *img, int w, int h, const float *points, int n, int segments) {
    for (int j=0; j<n; j++) {
        const float *a=points+2*j*(segments+1);
        for(int i=0;i<segments;i++,a+=2) {
            if (!isfinite(a[0]+a[1]+a[2]+a[3])) continue;
            float dx=a[2]-a[0], dy=a[3]-a[1], l=sqrtf(dx*dx+dy*dy);
            int m=ceilf(1.35f*l);
            if(m>256 || !m) continue;
            float f=(i+.5f)/segments;
            float gain=(.04f+f*f)*l/m;
            for(int k=0;k<m;k++) {
                float x=a[0]+dx*k/m,y=a[1]+dy*k/m;
                if(x<0 || x>=w-1 || y<0 || y>=h-1) continue;
                int u=x,v=y;
                float xx=x-u,yy=y-v;
                float *r=img+v*w+u;
                r[0]+=gain*(1-xx)*(1-yy); r[1]+=gain*xx*(1-yy);
                r[w]+=gain*(1-xx)*yy; r[w+1]+=gain*xx*yy;
            }
        }
    }
}
