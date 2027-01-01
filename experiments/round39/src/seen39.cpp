#include <vector>
#include <cstdint>
#include <algorithm>
using U=uint64_t;
using I=int64_t;
struct Slot{U key=0;int first=-1;};
struct History{
    std::vector<Slot> table;
    size_t mask;
    const I* e;
    int n;
    Slot& find(int u,int w){
        U key=(U(u+1)<<32)|unsigned(w),x=key;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        size_t j=(x^(x>>31))&mask;
        while(table[j].key && table[j].key!=key)j=(j+1)&mask;
        return table[j];
    }
    History(const I *ev,int count):e(ev),n(count){
        size_t cap=16;while(cap<n*1.55)cap*=2;
        table.resize(cap);mask=cap-1;
        for(int i=0;i<n;i++){
            int u=e[3*i],w=e[3*i+1];
            auto &r=find(u,w);
            if(r.first<0)r={((U(u+1)<<32)|unsigned(w)),i};
        }
    }
};
extern "C" History *new39(const I *e,int n){return new History(e,n);}
extern "C" void del39(History *h){delete h;}
extern "C" int count39(History *h,const I *r,const int *ids,int n,int width,uint8_t *dest){
    int bad=0;
    #pragma omp parallel for num_threads(15) schedule(dynamic,64) reduction(+:bad)
    for(int i=0;i<n;i++){
        int row=r[i],u=h->e[3*row],k=0;
        I t=h->e[3*row+2];
        for(int j=0;j<width;j++){
            int at=h->find(u,ids[width*i+j]).first;
            bool hit=at>=0&&h->e[at*3+2]<t;
            k+=hit;
            if(j==0)dest[2*i+1]=hit;
        }
        dest[2*i]=k;
        bad+=k<dest[2*i+1];
    }
    return bad;
}
