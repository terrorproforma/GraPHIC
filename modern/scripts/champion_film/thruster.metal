// Millimetres. Each field sample lives at (r,z) on the solver's node grid.
// The section plane cuts the physical solids. Density is a false-colour
// emission integral through the axisymmetric volume, not optical radiance.
#include <metal_stdlib>
using namespace metal;

float noise(float2 p) {
    float3 q = fract(float3(p.xyx)*float3(.1031,.11369,.13787));
    q += dot(q, q.yzx+19.19);
    return fract((q.x+q.y)*q.z);
}
float rounded(float2 v, float fillet) {
    v += fillet;
    return min(max(v.x,v.y),0.f)+length(max(v,0.f))-fillet;
}
float2 closer(float2 a,float2 b) {return a.x<b.x ? a:b;}
float bore(float z,constant float* c) {
    int i = z<c[21]?0:(z<c[22]?1:2);
    float t=saturate((z-c[20+i])/(c[21+i]-c[20+i]));
    return mix(c[24+i],c[25+i],t);
}
float2 hardware(float3 p,constant float* c) {
    float r=length(p.xy), z=p.z, L=c[23], cut=p.x-c[6];
    float rb=bore(z,c);
    float spread=c[8];
    float2 d=float2(rounded(float2(abs(r-rb-.5*c[28])-.5*c[28],abs(z-L*.5)-L*.5),.28),1);
    d=closer(d,float2(rounded(float2(r-c[24]-c[28],abs(z+1.1+spread*1.8)-1.05),.32),2));
    for (int i=0;i<int(c[30]);i++) {
        constant float* a=c+32+i*8;
        float v=z-spread*(i==3?1.65:float(i)-1.0);
        float u=saturate((v-a[0])/(a[1]-a[0]));
        float lo=mix(a[2],a[3],u), hi=mix(a[4],a[5],u);
        float dr=max(lo-r,r-hi),dz=max(a[0]-v,v-a[1]);
        d=closer(d,float2(rounded(float2(dr,dz),.24),float(i+3)));
    }
    // Outer yoke envelope. Hide the near shell to expose the actual magnets.
    if (c[9] > 0.f) {
        float a=rounded(float2(abs(r-(c[29]-.75))-.75,abs(z-L*.5)-L*.5),.16);
        d=closer(d,float2(max(a,p.x-(c[9]*90.-47.)),7));
    }
    d.x = rounded(float2(d.x,cut),.095);
    return d;
}
float3 normalAt(float3 p,constant float* c) {
    float2 E=float2(.035,0);
    return normalize(float3(hardware(p+E.xyy,c).x-hardware(p-E.xyy,c).x,
                            hardware(p+E.yxy,c).x-hardware(p-E.yxy,c).x,
                            hardware(p+E.yyx,c).x-hardware(p-E.yyx,c).x));
}
float3 surface(float3 p,float3 rd,int mat,constant float* c) {
    float3 n=normalAt(p,c);
    float r=length(p.xy);
    float ang=atan2(p.y,p.x);
    float3 R=reflect(rd,n);
    float3 key=normalize(float3(.42,.83,.53));
    float3 fill=normalize(float3(-.62,-.48,.64));
    float up=saturate(dot(n,key));
    float ao=0.;
    for (int i=1;i<=4;i++) {
        float range=float(i*i)*.60;
        ao+=saturate(1.-hardware(p+n*range,c).x/range);
    }
    ao=exp(-.54*ao);
    float vis=1., dist=.24;
    for(int i=0;i<14;i++){
        float q=hardware(p+key*dist+n*.08,c).x;
        vis=min(vis,saturate(6.*q/dist));dist+=clamp(q,.28,5.);
    }
    bool sliced = p.x>c[6]-.06;
    float3 base=float3(.60,.58,.54);
    if(mat==2)base=float3(.78,.225,.065);
    if(mat==3 || mat==5)base=float3(.48,.163,.062);
    if(mat==4)base=float3(.162,.218,.282);
    if(mat==6)base=float3(.72,.36,.12);
    if(mat==7)base=float3(.12,.153,.192);
    float fresnel=pow(1.-saturate(dot(n,-rd)),4.);
    float metal=mat==1?.08:1.;
    float l=abs(n.z)>.87?r:p.z;
    float grain=noise(float2(floor(l*18.), floor(ang*5.)));
    float lathe=1.+(.105*sin(47.*l)+.18*(grain-.5))*metal;
    float3 light=float3(.068,.098,.165)*(.65+.45*n.y) + float3(1.5,1.42,1.30)*up*vis
                 +float3(.23,.47,.91)*saturate(dot(n,fill));
    float3 spec=float3(1,.955,.85)*(exp(-pow((R.y-.66)*7.,2.))*1.25+
              exp(-abs(R.z+.53)*32.)*1.3+pow(saturate(dot(R,key)),50.)*3.);
    spec+=float3(.36,.62,1.)*(exp(-abs(R.y+.88)*15.)*2.4 + exp(-abs(R.x+.62)*30.)*1.3);
    spec+=float3(.43,.68,1.)*fresnel*1.8;
    float3 col=base*light*(1.-.48*metal)+spec*mix(float3(.065),base*1.5,metal)*lathe;
    if(sliced) {
        float hatching=.91+.09*cos((p.z+abs(p.y))*8.);
        col=mix(col,base*(.41+.16*cos(p.z*.08))*hatching,.8);
    }
    // Brushed metal, turned edge highlights and machining lines.
    if(metal>.5 && !sliced) {
        float edge=0.;
        if(mat>=3 && mat<=6) {
            constant float* a=c+32+(mat-3)*8;
            float v=p.z-c[8]*(mat==6?1.65:float(mat-4));
            float t=saturate((v-a[0])/(a[1]-a[0]));
            float dr=min(abs(r-mix(a[2],a[3],t)),abs(r-mix(a[4],a[5],t)));
            edge=abs(n.z)>.86?dr:min(abs(v-a[0]),abs(v-a[1]));
        } else edge=abs(p.z-c[23]);
        col*=.72+.21*cos(ang*2.-p.z*.14)+.13*grain;
        col+=base*(.8*exp(-abs(edge-.38)*13.)+.28*exp(-abs(edge-.72)*12.));
        col*=1.-.53*exp(-abs(edge-1.05)*13.);
        col+=float3(.62,.72,.91)*exp(-abs(R.y-.4)*62.)*.9;
    }
    float nearBore=exp(-abs(r-bore(p.z,c))*.43);
    float plumeSide=exp(-abs(p.z-c[23])*.22);
    col=col*ao+float3(.06,.25,1.0)*c[11]*(nearBore*.85+plumeSide*.20);
    return col*c[10];
}
float2 bounds(float3 ro,float3 rd,float3 lo,float3 hi) {
    float3 a=(lo-ro)/rd,b=(hi-ro)/rd,L=min(a,b),H=max(a,b);
    return float2(max(max(L.x,L.y),L.z),min(min(H.x,H.y),H.z));
}
float3 scene(float2 uv, constant float* c, texture2d<float> field, float jitter) {
    float yaw=c[2],pitch=c[3],roll=c[4];
    float3 eye=float3(cos(yaw)*cos(pitch),sin(pitch),sin(yaw)*cos(pitch));
    float3 right=float3(-sin(yaw),0,cos(yaw)),up=cross(right,eye);
    float2 xy=uv-float2(c[12],c[13]);
    xy=float2(xy.x*cos(roll)+xy.y*sin(roll),xy.y*cos(roll)-xy.x*sin(roll));
    float3 target=float3(0,0,c[5]);
    float3 ro=target+eye*c[7];
    float3 rd=normalize(-eye*c[7]+(xy.x*right+xy.y*up)*c[1]+.00001);
    float2 range=bounds(ro,rd,float3(-41,-41,-4.-c[8]*2.),float3(41,41,c[23]+c[8]*2.+1.));
    float3 col=float3(.0017,.0027,.005)+float3(.003,.006,.012)*exp(-length(uv-float2(.22,.23))*2.);
    float end=1.e4;
    if(range.x<range.y) {
        float d=range.x;
        for(int i=0;i<168 && d<range.y;i++) {
            float3 p=ro+rd*d;
            float2 info=hardware(p,c);
            if(info.x<.022) {
                col=surface(p,rd,int(info.y),c);
                end=d;
                break;
            }
            d+=max(.015,info.x*.72);
        }
    }
    if(c[0]>0.) {
        constexpr sampler tex(coord::pixel, address::clamp_to_edge,filter::linear);
        float zmax=c[23]*128./68.;
        float2 v=bounds(ro,rd,float3(-48,-48,0),float3(48,48,zmax));
        end=min(end,v.y);
        float3 volume=0.;
        float trans=1.;
        float step=.56;
        for(float t=v.x+step*jitter;t<end && trans>.009;t+=step) {
            float3 p=ro+t*rd;
            float r=length(p.xy);
            if(r>48. || (p.z<c[23] && r>bore(p.z,c))) continue;
            float2 f=field.sample(tex,float2(p.z*128./zmax,r*2.)+.5).xy;
            float u=saturate((f.x-14.35)/5.65);
            float a=min(.55,c[0]*step*(.115*u*u*u*u+.002*u*u));
            float3 emit=mix(float3(.106,.026,.99),float3(.01,.48,2.6),smoothstep(.23,.68,u));
            emit=mix(emit,float3(1.6,2.25,2.45),smoothstep(.775,1.,u));
            if(c[14]>0.) {
                float potential=saturate(f.y/c[31]);
                emit=mix(float3(.21,.05,.95),float3(2.2,.52,.06),potential);
            }
            volume+=trans*a*emit;
            trans*=1.-a;
        }
        col=col*trans+volume;
    }
    return col;
}
kernel void shot(device uchar4* dst [[buffer(0)]], constant float* c [[buffer(1)]],
                 texture2d<float> field [[texture(0)]], uint2 id [[thread_position_in_grid]],
                 uint2 size [[threads_per_grid]]) {
    float2 uv=(float2(id)+.5-.5*float2(size))/float(size.y);
    uv.y=-uv.y;
    float seed=noise(float2(id));
    float3 hdr=scene(uv,c,field,seed);
    float3 color=clamp((hdr*(2.51*hdr+.03))/(hdr*(2.43*hdr+.59)+.14),0.,1.);
    color=pow(color,float3(1./2.2))*(1.-.18*dot(uv,uv));
    dst[id.x+size.x*id.y]=uchar4(uchar3(clamp(color*255.+seed-.5,0.,255.)),255);
}
