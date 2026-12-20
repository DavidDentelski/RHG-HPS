// Sparse, independent physical faults. Each selected policy takes the first
// passing attempt from a shared sequence per root, including all its own retries.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <random>
#include <bit>
#include <array>
#include <vector>
#include <algorithm>
#include <stdexcept>
using U=uint64_t;
constexpr int MAXW=96, MAXP=8;
struct Node {
    const U* g; const U* z; const U* m;
    int ng,nz,cost,nch;
    int ch[16];
};
struct Cut {
    const U* count; const U* force;
    double f;
    int k;
};
static inline void add(U* a,const U* b,int n) {
    for(int j=0;j<n;j++)a[j]^=b[j];
}
struct Sampler {
    const Node* nodes;
    int nw;
    std::mt19937_64 rng;
    double logq;
    long long gap;
    U cur[MAXW];
    std::vector<const U*> applied;
    int paid=0;
    inline double unit(){return double(rng() >> 11)*0x1p-53;}
    inline long long skip(){return (long long) (std::log1p(-unit())*logq);}
    Sampler(const Node* nodes_,int n,double rate,U seed):nodes(nodes_),nw(n),rng(seed),logq(1/std::log1p(-rate)) {
        gap=skip();applied.reserve(256);
    }
    inline void clear(){std::memset(cur,0,nw*sizeof(U));applied.clear();paid=0;}
    inline void inject(const Node& u) {
        int total=u.ng+u.nz;
        while(gap<total){
            const U* b;
            if(gap<u.ng){
                U j=rng();while(j<1)j=rng(); // 2^64 - 1 divisible by 15
                b=u.g+(16*gap+1+(j%15))*nw;
            } else b=u.z+(gap-u.ng)*nw;
            applied.push_back(b);
            add(cur,b,nw);
            gap+=1+skip();
        }
        gap-=total;
    }
    inline bool zero(const U* mask) {
        U v=0; for(int j=0;j<nw;j++)v|=cur[j]&mask[j];
        return v==0;
    }
    void child(int id) {
        const Node& u=nodes[id];
        for(;;){
            auto before=applied.size();
            paid+=u.cost;
            for(int j=0;j<u.nch;j++)child(u.ch[j]);
            inject(u);
            if(applied.size()==before||!u.m||zero(u.m))return;
            while(applied.size()>before){add(cur,applied.back(),nw);applied.pop_back();}
            if(paid>100000000)throw std::runtime_error("retry overflow");
        }
    }
    inline bool accept(const Cut& c,double ticket){
        if(c.k<0)return true;
        if(c.force&&!zero(c.force))return false;
        if(!c.count)return true;
        int h=0;
        for(int j=0;j<nw;j++)h+=std::popcount(cur[j]&c.count[j]);
        return h<c.k||(h==c.k&&ticket<c.f);
    }
};
extern "C" int draw(const Node* nodes,int nw,int n,double p,U seed,
        int nr,const int* roots,int np,const Cut* cuts,int nt,const int* tail,
        U* output,int* cost) {
    if(nw>MAXW||np>MAXP||n<1||nw<1||np<1||p<=0||p>=1)return 1;
    try {
        Sampler s(nodes,nw,p,seed);
        for(int t=0;t<n;t++){
            U* out=output+t*nw;
            int* q=cost+t;
            for(int r=0;r<nr;r++){
                const Node& u=nodes[roots[r]];
                int open=(1<<np)-1;
                int running=0;
                while(open){
                    s.clear();
                    s.paid=u.cost;
                    for(int i=0;i<u.nch;i++)s.child(u.ch[i]);
                    s.inject(u);
                    running+=s.paid;
                    if(running>100000000)return 2;
                    double ticket=s.unit();
                    for(int j=0;j<np;j++)if((open>>j)&1){
                        if(s.applied.empty()||s.accept(cuts[r*np+j],ticket)){
                            add(out+j*n*nw,s.cur,nw);
                            q[j*n]+=running;
                            open^=1<<j;
                        }
                    }
                }
            }
            s.clear();
            for(int j=0;j<nt;j++){s.inject(nodes[tail[j]]);}
            if(!s.applied.empty())for(int j=0;j<np;j++)add(out+j*n*nw,s.cur,nw);
        }
        return 0;
    }catch(...){return 3;}
}
// Pack only terminal detectors that are visible in the given correlation test.
// Emit an extra dirty flag for a paired record that needs independent decoding.
extern "C" void select_bits(const U* src, const U* other, int nw, int n, const int* ids, int len, unsigned char* dst,unsigned char* obs,unsigned char* dirty) {
    int ld=(len+7)/8;
    for(int i=0;i<n;i++){
        const U* a=src+i*nw;
        if(other){
            const U* b=other+i*nw;
            U v=0;for(int k=0;k<nw;k++)v|=a[k]^b[k];
            if(v==0){dirty[i]=0;continue;}
        }
        dirty[i]=1;
        obs[i]=(a[ids[len]>>6]>>(ids[len]&63))&1;
        for(int j=0;j<len;j++){
            int h=ids[j];
            dst[i*ld+(j>>3)]|= ((a[h>>6]>>(h&63))&1)<<(j&7);
        }
    }
}
