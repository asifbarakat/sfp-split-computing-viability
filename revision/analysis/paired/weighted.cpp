// COCO 101-point interpolation. Inputs use stable score order per category and area.
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cmath>
#include <utility>
struct Event {uint16_t id, hit, valid, run;};
static_assert(sizeof(Event)==8);
extern "C" __declspec(dllexport) void score(int N,int B,int D,const uint8_t* weights,
  const uint16_t* gt,const Event* events,const double* rec,double* out){
    std::vector<std::pair<int,int>> hits[10];
    for(int b=0;b<B;++b){
        const uint8_t* w=weights+b*N;
        int ng=0;
        for(int i=0;i<N;++i) ng+=gt[i]*w[i];
        if(!ng){
            std::fill(out+b*10,out+b*10+10,-1.);
            continue;
        }
        for(auto &v:hits)v.clear();
        int tp[10]={},corr[10]={},all=0;
        auto add=[&](Event e,int m){
            all+=m;
            for(unsigned mask=1023^e.valid;mask;mask&=mask-1) corr[__builtin_ctz(mask)]+=m;
            for(unsigned mask=e.hit;mask;mask&=mask-1){
                int j=__builtin_ctz(mask);
                tp[j]+=m;
                hits[j].emplace_back(tp[j],all-corr[j]);
            }
        };
        for(int i=0;i<D;){
            Event e=events[i];
            int m=w[e.id];
            if(e.run>1){ // tied scores inside one image, preserve original within-copy ordering
                for(int k=0;k<m;++k)for(int j=i;j<i+e.run;++j)add(events[j],1);
            }else if(e.valid==1023 && !e.hit)all+=m;
            else if(m)add(e,m);
            i+=e.run;
        }
        for(int j=0;j<10;++j){
            double best=0.,sum=0.;
            int r=100;
            for(auto it=hits[j].rbegin();it!=hits[j].rend();++it){
                const double recall=double(it->first)/ng;
                while(r>=0 && rec[r]>recall){sum+=best;--r;}
                best=std::max(best,double(it->first)/it->second);
            }
            out[b*10+j]=(sum+(r+1)*best)/101.;
        }
    }
}
