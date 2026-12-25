#include "b15.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main(){
    Balance p{6,3,100,600,0,0,100};p[23]=691;
    int all=0,neg=0,hu=0,sw=0,chi=0,pung=0;
    for(int seed=141950000;seed<141950512;seed++){
        int s=seed%4;
        regional::Table g(false,shuffleWall(108,seed));
        while(!g.done()){
            Replies r;
            for(int i=0;i<4;i++){
                auto v=g.view(i);
                r[i]=i==s?balanceAction(v,p).action:choose(v,-1).action;
                if(i!=s||v.actor!=s||v.phase!="DISCARD"||v.legal.size()<2)continue;
                all++;neg+=v.fan.total<0;hu+=std::find(v.legal.begin(),v.legal.end(),"HU")!=v.legal.end();
                chi+=v.packs.back().type==1;
                pung+=v.packs.back().type==2;
                auto u=v;u.fan.total=0;
                auto alt=balanceAction(u,p).action;
                if(alt!=r[i]){
                    if(sw<4)std::cout<<seed<<" seat "<<s<<" fan "<<v.fan.total<<" after "<<v.packs.back().type<<" "<<r[i]<<" -> "<<alt<<"\n";
                    sw++;
                }
            }
            g.advance(r);
        }
    }
    std::cout<<"512 walls, forced discard with choices "<<all<<" chi "<<chi<<" pung "<<pung<<" negative "<<neg<<" legal HU "<<hu<<" changed "<<sw<<std::endl;
}
