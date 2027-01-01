#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" void checkcert(const double *f,const float *h,const float *z,const int *w,int n,int width,int seed,int kind,double *out){
    const int gaps[]={10,20,40},scales[]={1,1,2},limit[]={3,6,12};
    int step=gaps[kind],scale=scales[kind],cap=limit[kind];
    for(int i=0;i<n;i++){
        auto x=f+3LL*width*i;auto q=z+width*i;
        int a=0,b=0;double first=-1,second=-1;float top=-INFINITY,next=-INFINITY;
        for(int j=0;j<width;j++){
            double p=x[3*j];
            if(p>first){second=first;first=p;a=j;}else if(p>second)second=p;
            if(q[j]>top){next=top;top=q[j];b=j;}else if(q[j]>next)next=q[j];
        }
        if(a==b||first<=second||top<=next||first<=0)continue;
        int keep=(first-x[3*a+1]>second+1.e-12*first);
        int u=std::min(step-1,int(step*(first-second)/first));
        int v=std::min(cap,int(scale*(top-q[a])/(kind?1:2)));
        int c=kind?std::min(6,int(h[(i*width+a)*3]*0.5)):0;
        int k=((u*(cap+1)+v)*7+c);
        double *p=out+(((seed*step*(cap+1)*7+k)*2+keep)*4);
        p[0]+=w[i];p[1]+=w[i]*(a==0);p[2]+=w[i]*(b==0);p[3]+=w[i]*(first-second)/first;
    }
}
