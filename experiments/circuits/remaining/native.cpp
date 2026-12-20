#include <numpy/random/bitgen.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>

using namespace std;
using U=uint64_t;
using I=int64_t;
// Use the pinned NumPy wheel's own distributions with the caller's generator.
extern "C" I random_geometric(bitgen_t*, double);
extern "C" void random_bounded_uint64_fill(bitgen_t*,U,U,I,bool,U*);
struct Node{
    I next,sites,cz,phase;
    const U *tab,*ph,*mask;
};
static_assert(sizeof(Node)==7*sizeof(I) && sizeof(void*)==8);
// The preorder array maps each subtree to [id, next). Children veto only on
// nonzero local checks. The outer weighted cut stays in paired.joint.
struct Context{
    bitgen_t* bg;
    I words;
    double p;
    const Node *tree;
    I count;
    vector<I> gaps;
    vector<U> source;
    void fill(U* w, I n, I len, const U* tab, bool cz){
        if(!len || !p) return;
        I total=n*len, prev=-1;
        double avg=total*p;
        while(prev+1<total){
            I draws=max<I>(24,I(avg+5*pow(avg,0.5)));
            // Consume the same overshoot and the same integer draws as sample.fill.
            gaps.resize(draws);
            I used=0;
            for(I a=0;a<draws;a++){
                prev+=random_geometric(bg,p);
                if(prev<total) gaps[used++]=prev;
            }
            if(cz && used){
                source.resize(used);
                random_bounded_uint64_fill(bg,1,14,used,false,source.data());
            }
            for(I a=0;a<used;a++){
                U* out=w+words*(gaps[a]/len);
                I col=gaps[a]%len;
                const U* in=tab+words*(cz?16*col+source[a]:col);
                for(I z=0;z<words;z++)out[z]^=in[z];
            }
            avg=(total-prev)*p;
        }
    }
    void take(I id, I n, U *out,I *paid,bool veto){
        auto& u=tree[id];
        if(u.next<=id || u.next>count)throw 1;
        vector<I> pending(n),cost(n);
        for(I a=0;a<n;a++)pending[a]=a;
        vector<U> v(n*words);
        for(int attempt=0;!pending.empty();attempt++){
            if(attempt>=100000)throw 2;
            I size=pending.size();
            fill_n(v.data(),size*words,0);
            fill_n(cost.data(),size,id+1==u.next?u.sites:0);
            for(I child=id+1;child<u.next;child=tree[child].next)
                take(child,size,v.data(),cost.data(),true);
            fill(v.data(),size,u.cz,u.tab,true);
            fill(v.data(),size,u.phase,u.ph,false);
            I left=0;
            for(I a=0;a<size;a++){
                I j=pending[a];
                paid[j]+=cost[a];  // Charge rejected attempts too.
                U bad=0;
                if(veto)for(I k=0;k<words;k++)bad|=v[a*words+k]&u.mask[k];
                if(bad)pending[left++]=j;
                else for(I k=0;k<words;k++)out[j*words+k]^=v[a*words+k];
            }
            pending.resize(left);
        }
    }
};
extern "C" int drawtree(bitgen_t* bg,I words,double p,const Node* tree,I count,I n,U* out,I* paid,I veto){
    try{
        if(!bg || !tree || !out || !paid || count<1 || words<1 || n<1 || !(p>0 && p<1))return 1;
        Context ctx{bg,words,p,tree,count,{}, {}};
        ctx.take(0,n,out,paid,veto);
        return 0;
    }catch(...){return 2;}
}
