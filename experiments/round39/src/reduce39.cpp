#include <cstdint>
#include <cmath>
using B=uint8_t;
extern "C" int reduce39(int n,int m,int period,const B *a,const B *z,const B *geo,const int *w,
    const int *block,const B *flags,double *tot,double *sub,double *change){
    int error=0;
    #pragma omp parallel for num_threads(5) reduction(+:error)
    for(int s=0;s<5;s++){
        for(int i=0;i<n;++i){
            int row=i*5+s;
            const B *r=a+row*25;
            const B *e=period?nullptr:z+row*7;
            int y=geo[row],c=y&7;
            if((r[0]==2)!=(c==0||c==1) || (r[1]==2)!=(c==0||c==2) || c>5 || (c>=4 && r[2]==2))error++;
            int list[25],cnt=0;
            list[cnt++]=0;
            list[cnt++]=(c<3?1:5);
            list[cnt++]=(c<3?2+c:c==3?6:7);
            if(c>=4)list[cnt++]=c+4;
            if(y&32)list[cnt++]=10;
            if(y&8){list[cnt++]=11;if(c>=4)list[cnt++]=12;}
            if(y&16)list[cnt++]=13;
            if(!period){
                list[cnt++]=14+flags[4*i];
                list[cnt++]=18+flags[4*i+1];
                list[cnt++]=20+flags[4*i+2];
                if(flags[4*i+3])list[cnt++]=22;
                if(!flags[4*i] && c>=4)list[cnt++]=23;
            }
            if(c>=4 && !(y&16))list[cnt++]=24;
            double weight=w[i],rr[32],hit[32];
            for(int k=0;k<m;k++){
                int v=k<25?r[k]:e[k-25];
                if(v<2 || v>202)error++;
                rr[k]=2.*weight/v;hit[k]=v==2?weight:0.;
                double *p=tot+((block[i]*5+s)*m+k)*4;
                p[0]+=rr[k];p[1]+=hit[k];p[2]+=(c>=4)*hit[k];p[3]+=(v<=20)*weight;
                int anchors[]={7,6,8};
                for(int j=0;j<3;j++){
                    int old=r[anchors[j]];
                    double *u=change+((s*3+j)*m+k)*4;
                    u[0]+=(old!=2&&v==2)*weight;u[1]+=(old==2&&v!=2)*weight;
                    u[2]+=(v<old)*weight;u[3]+=(v>old)*weight;
                }
            }
            for(int t=0;t<cnt;t++){
                double *p=sub+((list[t]*5+s)*(m+1))*2;
                p[0]+=weight;p[1]+=weight;
                for(int k=0;k<m;k++){p[k*2+2]+=rr[k];p[k*2+3]+=hit[k];}
            }
        }
    }
    return error;
}
