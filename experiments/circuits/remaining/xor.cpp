#include <stdint.h>
extern "C" void merge(const int64_t n, const int64_t words, uint64_t* out, const uint64_t* in, const int64_t* dest, const int64_t* source) {
    for(int64_t i=0;i<n;++i){
        uint64_t *a=out+dest[i]*words;
        const uint64_t *b=in+source[i]*words;
        for(int64_t j=0;j<words;++j) a[j]^=b[j];
    }
}
