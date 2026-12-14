/* Two addends, one sum-only consumer. One tick = 2^-10.
   All source values in this experiment are exactly representable in binary32.
   The communication step is 4 ticks. A 12-bit residue wraps every 16 units.
   This example has its own hypotheses, independent of atgcheck.c. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

enum { TICKS=1024, STEP=4, MOD=4096 };
static int nearest_even(int x,int spacing) {
    int m=abs(x), q=m/spacing, rem=m%spacing;
    if(2*rem>spacing||(2*rem==spacing&&(q&1)))q++;
    return (x<0?-q:q)*spacing;
}
/* Finite normal binary16 values or zero in this small test domain.
   Round to 11 significant bits, including the implicit leading bit. */
static int store_half(int x) {
    int spacing=1;
    while(abs(x)>=2048*spacing)spacing*=2;
    return nearest_even(x,spacing);
}
static uint32_t encode(int x) {
    return ((uint32_t)(nearest_even(x,STEP)/STEP))&(MOD-1u);
}
static int combine(uint32_t a,uint32_t b) {
    int s=(int)((a+b)&(MOD-1u));
    return (s>=MOD/2?s-MOD:s)*STEP;
}
static int direct(int x,int y) {return combine(encode(x),encode(y));}
static int stored(int x,int y) {return direct(store_half(x),store_half(y));}
static void row(int x,int y) {
    printf("%12.6f %12.6f %12.6f %12.6f %12.6f\n",
           (double)x/TICKS,(double)y/TICKS,(double)(x+y)/TICKS,
           (double)direct(x,y)/TICKS,(double)stored(x,y)/TICKS);
}
int main(void) {
    puts("           x            y         true       direct   half-first");
    for(int i=0;i<=12;i+=4){
        int x=TICKS<<i;
        row(x,384-x);
    }
    if(direct(4096*TICKS,384-4096*TICKS)!=384 ||
       stored(4096*TICKS,384-4096*TICKS)!=0)return 1;
    if(nearest_even(2,4)!=0||nearest_even(6,4)!=8||
       nearest_even(-2,4)!=0||nearest_even(-6,4)!=-8)return 1;
    int count=0,dmax=0,smax=0;
    for(int p=0;p<=13;p++)for(int phase=-4;phase<=4;phase++){
        int x=(TICKS<<p)+phase;
        for(int sum=-8176;sum<=8176;sum++){
            int y=sum-x, d=abs(direct(x,y)-sum), s=abs(stored(x,y)-sum);
            if(d>STEP)return 1;
            if(d>dmax)dmax=d;
            if(s>smax)smax=s;
            count++;
        }
    }
    printf("in-contract pairs = %d\n",count);
    printf("max direct error in ticks = %d\n",dmax);
    printf("max half-first error in ticks = %d\n",smax);
    puts("deliberate range violation (the receiver cannot infer the wrap)");
    row(8*TICKS,0);
    return dmax==STEP && smax>STEP && direct(8*TICKS,0)==-8*TICKS ? 0:1;
}
