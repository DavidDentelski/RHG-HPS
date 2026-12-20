#include <random>
#include <cmath>
#include <bit>
#include <vector>
#include <cstring>
#include <cstdint>
using U=uint64_t;
constexpr int H=8,M=72;
struct Node{const U* cz;const U* ph; const U* count; int ng,nz,cost,nch,ch[16];};
struct Cut{const double* prob;int off,bits;};
struct Engine {
    std::mt19937_64 rng;
    const Node* node;
    const Cut* cuts;
    int nw,arms;
    U w[H][M];
    std::vector<const U*> hist[H];
    int paid[H];
    double logq;
    long long gap;
    inline double uniform(){return (rng()>>11)*0x1p-53;}
    inline long long skip(){return (long long)(std::log1p(-uniform())/logq);}
    Engine(U seed,int nw_,int na,const Node* v,const Cut* c,double p):rng(seed),node(v),cuts(c),nw(nw_),arms(na),logq(std::log1p(-p)) {
        gap=skip();
        for(int i=0;i<arms;i++)hist[i].reserve(256);
    }
    inline void apply(int a,const U* v) {
        for(int j=0;j<nw;j++)w[a][j]^=v[j];
    }
    inline void inject(const Node& u,unsigned mask) {
        int total=u.ng+u.nz;
        while(gap<total) {
            const U* v;
            if(gap<u.ng) {
                U j;do{j=rng();}while(!j);
                v=u.cz+(16*gap+1+(j%15))*nw;
            } else v=u.ph+(gap-u.ng)*nw;
            for(unsigned b=mask;b;b&=b-1){
                int a=std::countr_zero(b);apply(a,v);hist[a].push_back(v);
            }
            gap+=1+skip();
        }
        gap-=total;
    }
    inline int count(int a,const U* m) {
        int s=0;for(int z=0;z<nw;z++)s+=std::popcount(w[a][z]&m[z]);return s;
    }
    bool visit(int id,unsigned mask) {
        const Node& u=node[id];int start[H];
        for(unsigned b=mask;b;b&=b-1){int a=std::countr_zero(b);start[a]=hist[a].size();}
        while(mask){
            for(unsigned b=mask;b;b&=b-1){int a=std::countr_zero(b);paid[a]+=u.cost;if(paid[a]>10000000)return false;}
            for(int q=0;q<u.nch;q++)if(!visit(u.ch[q],mask))return false;
            inject(u,mask);
            if(!u.count)return true;
            unsigned again=0;
            double t=-1;
            for(unsigned b=mask;b;b&=b-1){
                int a=std::countr_zero(b);
                const Cut& c=cuts[id*arms+a];
                if(int(hist[a].size())==start[a])continue;
                int j=c.off/64, k=c.off%64;
                U val=w[a][j]>>k;
                if(k+c.bits>64)val|=w[a][j+1]<<(64-k);
                double f=c.prob[val&((1u<<c.bits)-1)];
                if(f>=1)continue;
                if(f>0){if(t<0)t=uniform(); if(t<f)continue;}
                again|=1u<<a;
                while(int(hist[a].size())>start[a]){apply(a,hist[a].back());hist[a].pop_back();}
            }
            mask=again;
        }
        return true;
    }
};
extern "C" int sample(const Node* node,const Cut* cuts,int root,int nw,int arms,double p,U seed,int n,U* out,int* prep){
    if(nw>M||arms>H||p<=0||p>=1||root<0)return 1;
    Engine e(seed,nw,arms,node,cuts,p);
    for(int i=0;i<n;i++){
        for(int a=0;a<arms;a++){
            std::memset(e.w[a],0,nw*sizeof(U));
            e.hist[a].clear();e.paid[a]=0;
        }
        if(!e.visit(root,(1u<<arms)-1))return 2;
        e.inject(node[root+1],(1u<<arms)-1);
        for(int a=0;a<arms;a++){
            std::memcpy(out+(a*n+i)*nw,e.w[a],nw*sizeof(U));prep[a*n+i]=e.paid[a];
        }
    }
    return 0;
}
