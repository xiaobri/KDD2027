// Reuse the original finite-step recurrence and cutoff cursor, without modifying caches.
#include "round13/ppr.cpp"
#include <array>
#include <limits>
namespace {
struct Item { int i, prev; double c; };
struct List {
    std::vector<int> head, touched;
    std::vector<Item> cells;
    double peak[202]{}, sq[202]{}, raw[202]{}, loss[202]{};
    explicit List(int nodes) : head(nodes,-1) {}
    void add(int i,int h,double c) {
        if (c<=0.) return;
        if (head[h]<0) touched.push_back(h);
        cells.push_back({i,head[h],c});
        head[h]=static_cast<int>(cells.size())-1;
        raw[i]+=c;
        peak[i]=std::max(peak[i],c);
        sq[i]+=c*c;
    }
    struct Two {
        double a=-2., b=-2.;
        int id=-1;
        inline void see(int i,double val) {
            if (val>a) { b=a; a=val; id=i; }
            else if (val>b) b=val;
        }
        inline double other(int i) const { return i==id ? b : a; }
    };
    // out columns: total, maximum, squared sum, robust margin, shared mass fraction.
    // h is removed from *every* candidate at once. Also consider no deletion.
    void finish(int n,double *out) {
        int sorted[202];
        std::iota(sorted, sorted+n, 0);
        std::sort(sorted, sorted+n, [this](int a,int b){return raw[a]>raw[b];});
        double best=raw[sorted[0]];
        for(int i=0;i<n;++i){
            out[5*i]=raw[i]; out[5*i+1]=peak[i]; out[5*i+2]=sq[i];
            out[5*i+3]=raw[i]-raw[sorted[i==sorted[0]]]; out[5*i+4]=0.;
        }
        for(int h:touched) {
            Two adjusted, weights;
            for(int k=head[h];k!=-1;k=cells[k].prev) {
                const auto& x=cells[k];
                loss[x.i]=x.c;
                adjusted.see(x.i,std::max(0.,raw[x.i]-x.c));
                weights.see(x.i,x.c);
            }
            // Only affected candidates can get worse. Their best unaffected rival
            // is the first position outside this neighbor's support.
            for(int j=0;j<n;++j) if(loss[sorted[j]]==0.) {
                adjusted.see(sorted[j],raw[sorted[j]]);
                break;
            }
            for(int k=head[h];k!=-1;k=cells[k].prev) {
                const auto& x=cells[k];
                int i=x.i;
                double gap=std::max(0.,raw[i]-x.c)-adjusted.other(i);
                out[5*i+3]=std::min(out[5*i+3],gap);
                out[5*i+4]+=std::min(x.c,std::max(0.,weights.other(i)));
                loss[i]=0.;
            }
            head[h]=-1;
        }
        for(int i=0;i<n;++i) {
            if(best>0.) out[5*i+3]/=best;
            if(raw[i]>0.) out[5*i+4]/=raw[i];
            if(raw[i]<std::numeric_limits<double>::min())
                out[5*i+4]=(raw[i]>0.)?std::min(out[5*i+4],1.):0.;
            raw[i]=peak[i]=sq[i]=0.;
        }
        touched.clear(); cells.clear();
    }
};

template<class T>
struct Joint : Workspace<T> {
    using Base=Workspace<T>;
    using Base::g; using Base::cursor; using Base::alpha; using Base::p; using Base::active;
    using Base::cached; using Base::memo;
    std::vector<T> mass;
    std::vector<int> used;
    List list;
    Joint(const Graph<T>& g,const Cursor<T>& init,double a)
        :Base(g,init,a),mass(g.start.size()),list(g.start.size()){}
    void score(int s,int steps,const int* ids,int width,int first,double* out) {
        int depth=steps>=9?3:(steps>=5?2:1);
        p[s]=1.; active.push_back(s);
        for(int k=0;k<steps-depth;++k) this->advance(s);
        for(int u:active) if(cursor.degree[u]>0.) p[u]=p[u]*(1.-alpha)/cursor.degree[u];
        for(int panel=0;panel<(width==first?1:2);++panel) {
            int n=panel?width-first+1:first;
            for(int i=0;i<n;++i) {
                int v=ids[panel && i ? first+i-1 : i];
                if(v==s) list.raw[i]=alpha;
                T exact=list.raw[i];
                for(int j=g.start[v];j<cursor.end[v];++j) {
                    const auto& e=g.edges[j];
                    int h=e.node;
                    T from=p[h];
                    if(depth==2) {
                        if(memo[h]<0.) {
                            memo[h]=this->template pull<1>(h,s)*(1.-alpha)/cursor.degree[h];
                            cached.push_back(h);
                        }
                        from=memo[h];
                    } else if(depth==3)
                        from=this->template pull<2>(h,s)*(1.-alpha)/cursor.degree[h];
                    T add=from*e.weight;
                    if constexpr(sizeof(T)>8) exact+=add;
                    if(add>0.) {
                        if(mass[h]==0.) used.push_back(h);
                        mass[h]+=add;
                    }
                }
                for(int h:used) { list.add(i,h,double(mass[h])); mass[h]=0.; }
                // Extreme Taobao timestamps can produce subnormal scores.
                // Round the total only once, as in the reference, for such entries.
                if constexpr(sizeof(T)>8) {
                    if (exact<std::numeric_limits<double>::min()) list.raw[i]=double(exact);
                }
                used.clear();
            }
            list.finish(n,out+panel*first*5);
        }
        for(int u:active) p[u]=0.;
        active.clear();
        for(int v:cached) memo[v]=-1.;
        cached.clear();
    }
};
template<class T>
void evaluate_joint(const int* e,const int64_t* rows,const int* ids,int nodes,int n,int width,
                    int first,int steps,double alpha,double half,bool sum,int threads,double* out) {
    Graph<T> graph(e,nodes,rows[n-1],half,sum);
    Cursor<T> start(graph);
    start.before(graph,e[3*rows[0]+2]);
    const int total=width+(first<width);
    std::atomic<int> done{0};
    #pragma omp parallel num_threads(threads)
    {
        Joint<T> w(graph,start,alpha);
        #pragma omp for schedule(dynamic,8)
        for(int i=0;i<n;++i) {
            int64_t k=rows[i];
            w.cursor.before(graph,e[3*k+2]);
            w.score(e[3*k],steps,ids+int64_t(i)*width,width,first,out+int64_t(i)*total*5);
            int j=++done;
            if(j%std::max(100,n/10)==0) std::fprintf(stderr,"joint %d/%d\n",j,n);
        }
    }
}
}
extern "C" void joint(const int* e,const int64_t* rows,const int* ids,int nodes,int n,
                      int width,int first,int steps,double alpha,double half,bool sum,
                      int threads,double* out) {
    auto f=half<=86400.?evaluate_joint<long double>:evaluate_joint<double>;
    f(e,rows,ids,nodes,n,width,first,steps,alpha,half,sum,threads,out);
}
// GPU supplies one distinct (neighbor,mass) per active edge and target.
extern "C" void reduce_lists(int nodes,int n,int width,int first,int threads,
                              const int* offsets,const int* neighbors,const double* value,
                              const double* restart,double* out) {
    const int total=width+(first<width);
    #pragma omp parallel num_threads(threads)
    {
        List list(nodes);
        #pragma omp for schedule(dynamic,8)
        for(int r=0;r<n;++r) {
            for(int b=0;b<(first==width?1:2);++b) {
                int m=b?width-first+1:first;
                for(int i=0;i<m;++i) {
                    int j=r*width+((b && i)? first+i-1:i);
                    list.raw[i]=restart[j];
                    for(int k=offsets[j];k<offsets[j+1];++k)
                        if(value[k]>0.) list.add(i,neighbors[k],value[k]);
                }
                list.finish(m,out+(int64_t(r)*total+b*first)*5);
            }
        }
    }
}
