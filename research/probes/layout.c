/* Exact two-layout search over a small part of the engine's graph.
   Read n m, then m rows "u v required_xor cost". Negative one means hard.
   Vertex 0 is pinned to 0. A paid edge is one separately charged conversion. */
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_V = 22, MAX_E = 1024 };
typedef struct { int u,v,p,miss; int64_t cost; } Edge;
typedef struct { int edge,next; } Arc;
static Edge edges[MAX_E];
static Arc arcs[2*MAX_E];
static int first[MAX_V], na;

static int error(const char *msg) {
    fprintf(stderr, "%s\n",msg);
    return 2;
}
static void link_edge(int v, int i) {
    arcs[na]=(Arc){i,first[v]};
    first[v]=na++;
}
/* A blank or commented line is ignored. Reject extra fields. */
static int readrow(int count, int64_t *v) {
    char line[512];
    while(fgets(line,sizeof(line),stdin)){
        if(!strchr(line,'\n')&&!feof(stdin))return -1;
        line[strcspn(line,"#")]=0;
        char *p=line;
        p+=strspn(p," \t\r\n");
        if(!*p)continue;
        for(int i=0;i<count;i++){
            char *end;
            errno=0;
            long long t=strtoll(p,&end,10);
            if(errno||end==p||(*end&&!strchr(" \t\r\n",*end)))return -1;
            v[i]=(int64_t)t;
            p=end;
        }
        return p[strspn(p," \t\r\n")]?-1:1;
    }
    return ferror(stdin)?-1:0;
}
static int bit(uint32_t mask,int v) {
    return v?(int)((mask>>(v-1))&1u):0;
}
int main(void) {
    int64_t z[4];
    if(readrow(2,z)!=1||z[0]<1||z[0]>MAX_V||z[1]<0||z[1]>MAX_E)
        return error("Expected vertex count 1..22 and edge count 0..1024.");
    int n=(int)z[0],m=(int)z[1];
    for(int v=0;v<n;v++)first[v]=-1;
    int bad=0;
    int64_t score=0;
    for(int i=0;i<m;i++){
        if(readrow(4,z)!=1||z[0]<0||z[0]>=n||z[1]<0||z[1]>=n||
           z[0]==z[1]||z[2]<0||z[2]>1||z[3]<-1||z[3]>INT64_C(1000000000000))
            return error("Invalid edge. See probes/README.md.");
        Edge *e=&edges[i];
        *e=(Edge){(int)z[0],(int)z[1],(int)z[2],(int)z[2],z[3]};
        link_edge(e->u,i);link_edge(e->v,i);
        if(e->miss){if(e->cost<0)bad++;else score+=e->cost;}
    }
    if(readrow(0,z)!=0)return error("Unexpected input after last edge.");
    if(bad)puts("default (all zero) violates a hard constraint");
    else printf("default (all zero) cost = %"PRId64"\n",score);

    /* Gray order flips just one vertex at a time. Track incident changes. */
    uint32_t bestmask=0,mask=0,ways=0;
    int64_t best=INT64_MAX;
    for(uint32_t i=0;i<(UINT32_C(1)<<(n-1));i++){
        if(i){
            unsigned v=1;
            for(uint32_t k=i;!(k&1);k>>=1)v++;
            mask^=UINT32_C(1)<<(v-1);
            for(int j=first[v];j!=-1;j=arcs[j].next){
                Edge *e=&edges[arcs[j].edge];
                e->miss^=1;
                int dir=e->miss?1:-1;
                if(e->cost<0)bad+=dir;else score+=dir*e->cost;
            }
        }
        if(bad)continue;
        if(score<best){best=score;bestmask=mask;ways=1;}
        else if(score==best)ways++;
    }
    if(!ways){puts("infeasible hard constraints");return 1;}
    printf("minimum cost = %"PRId64"\noptimal assignments = %"PRIu32"\n",best,ways);
    printf("orientation");
    for(int v=0;v<n;v++)printf(" %d",bit(bestmask,v));
    puts("");
    int64_t check=0;
    for(int i=0;i<m;i++){
        Edge e=edges[i];
        if((bit(bestmask,e.u)^bit(bestmask,e.v))!=e.p){
            if(e.cost<0)return error("Internal constraint error.");
            check+=e.cost;
            printf("pay edge %d (%d,%d) cost = %"PRId64"\n",i+1,e.u,e.v,e.cost);
        }
    }
    return check==best?0:error("Internal objective error.");
}
