// Pure arithmetic, no operating-system or network functions. All arrays supplied by caller.
function trainModel(train, val, name, epochs=30, seed=2026, shortProbability=.20) {
 const nt=train.length/193, nv=val.length/193;
 let rng=seed>>>0;
 function uniform(){ rng=(Math.imul(1664525,rng)+1013904223)>>>0; return rng/4294967296; }
 const zero=n=>new Float64Array(n), tanh=Math.tanh;
 let layers=[];
 function dense(name,I,O,bias=true){
   const n=(I+1)*O,w=zero(n), bnd=1/Math.sqrt(I);
   for(let k=0;k<n;k++)w[k]=(uniform()*2-1)*bnd;
   if(!bias)w.fill(0,I*O);const L={name,I,O,w,bias,grad:zero(n),m:zero(n),v:zero(n),y:zero(O),delta:zero(I)};
   layers.push(L);return L;
 }
 const pen=dense('pen_encoder',19,16),eye=dense('eye_encoder',8,10),fuse=dense('fuse',26,24),
       repair=dense('repair',18,16),outputs=dense('outputs',24,20);
 function forward(L,x,o,act){
   const {w,I,O,y}=L;
   for(let j=0,h=0;j<O;j++){
     let s=w[I*O+j];
     for(let i=0;i<I;i++)s+=x[o+i]*w[h++];
     y[j]=act?tanh(s):s;
   }
   return y;
 }
 function backward(L,x,o,dy,act,prop){
   const {I,O,w,y,grad,delta}=L;
   if(prop)delta.fill(0);
   for(let j=0,h=0;j<O;j++){
     const d=act?dy[j]*(1-y[j]*y[j]):dy[j];
     if(L.bias)grad[I*O+j]+=d;
     if(prop){for(let i=0;i<I;i++){grad[h]+=d*x[o+i];delta[i]+=w[h++]*d;}}
     else{for(let i=0;i<I;i++)grad[h++]+=d*x[o+i];}
   }
   return delta;
 }
 const join=zero(26),local=zero(18),pred=zero(32),d=zero(32),dc=zero(20),dr=zero(16),dp=zero(16),de=zero(10);

 // Q attends to 20 or 10 eye tokens with two heads. All score reductions are over time.
 const useEye=name!=='A',att=!['A','B','B0'].includes(name),gated=att&&!['X','C'].includes(name),task=name==='E'||name==='E0';
 const geom=name!=='E0',supervise=gated&&name!=='D0';
 const Q=att?dense('cross.q',16,16,false):null,PQ=att?dense('cross.point_q',4,16):null,
       K=att?dense('cross.key.0',8,16):null,V=att?dense('cross.value',8,8):null,
       Rel=att?dense('cross.relative',5,2,false):null,Cond=att&&name!=='X'?dense('condition',4,24,false):null,
       Gate1=gated?dense('reliability.quality.0',24,12):null,Gate2=gated?dense('reliability.quality.2',12,1):null,
       Task=task?dense('cross.task',16,16,false):null;
 if(task)Task.w.fill(0);
 const zeroes=(n,m)=>Array.from({length:n},()=>zero(m));
 const point=zeroes(8,4), token=zeroes(20,8),keys=zeroes(20,16),values=zeroes(20,8),
       dkey=zeroes(20,16),dval=zeroes(20,8),pointQ=zeroes(8,16),dPQ=zeroes(8,16);
 const dQ=zero(16),dT=zero(16), quality=zero(24),rateGrad=zero(1);
 const zInt=zero(8),zGeo=zero(8),wInt=zero(320),wGeo=zero(320),qFull=zero(128),qOther=zero(128);
 const iJoin=zero(26),gJoin=zero(26),iEye=zero(10),gEye=zero(10),iF=zero(24),gF=zero(24),iFpre=zero(24),gFpre=zero(24);
 const dCi=zero(20),dCg=zero(20),dC=zero(24),dComb=zero(24),iProb=zero(4),dPred=zero(20),dHidden=zero(16),dEye=zero(10),
       dZi=zero(8),dZs=zero(8),tmp16=zero(16);
 const medX=zero(20),medY=zero(20),radii=zero(20),scoreBuf=zero(20),relBuf=zero(5);
 function lowerMedian(x,t) {
   for(let i=1;i<t;i++){let a=x[i],j=i;while(j>0&&x[j-1]>a){x[j]=x[j-1];j--}x[j]=a;}
   return x[(t-1)>>1];
 }
 function inputs(a,o,offset,t,h){
   const ox=t===20? .5*(a[o+27]+a[o+41]):.5,oy=a[o+28];
   for(let i=0;i<8;i++){
     const p=point[i];p[0]=3*(a[o+27+2*i]-ox);p[1]=3*(a[o+28+2*i]-oy);p[2]=2*i/7-1;p[3]=p[2]**2;
     pointQ[i].set(forward(PQ,p,0,false));
   }
   const q=forward(Q,h,0,false),sq=task?forward(Task,h,0,false):tmp16;
   for(let i=0;i<128;i++){let j=i%16,u=q[j]+pointQ[i>>4][j];qFull[i]=u+sq[j];qOther[i]=u-sq[j]}
   let x=0,y=0,x2=0,y2=0,change=0,over=0,rad=0;
   for(let i=0;i<t;i++){
     let u=a[offset+151+2*i]-ox,v=a[offset+152+2*i]-oy;
     medX[i]=u;medY[i]=v;x+=u;y+=v;x2+=u*u;y2+=v*v;
     if(v<0)over++;
     if(i) change+=Math.sqrt((u-medX[i-1])**2+(v-medY[i-1])**2);
   }
   let mx=lowerMedian(medX,t),my=lowerMedian(medY,t);
   for(let i=0;i<t;i++){
     let u=a[offset+151+2*i]-ox,v=a[offset+152+2*i]-oy;
     let du=u-mx,dv=v-my,tok=token[i],r2=du*du+dv*dv;
     radii[i]=Math.sqrt(r2);rad+=radii[i];
     tok[0]=u*4;tok[1]=(v-.21)*4;tok[2]=du*4;tok[3]=dv*4;tok[4]=2*i/(t-1)-1;
     tok[5]=tok[4]*tok[4];tok[6]=Math.log1p(r2/.0289);tok[7]=tok[1]*tok[1];
     keys[i].set(forward(K,tok,0,true));values[i].set(forward(V,tok,0,false));
   }
   if(!gated)return 1;
   quality.set(h);quality[16]=4*Math.sqrt(Math.max(0,x2/t-(x/t)**2));quality[17]=4*Math.sqrt(Math.max(0,y2/t-(y/t)**2));
   quality[18]=3*mx;quality[19]=3*my;quality[20]=3*rad/t;quality[21]=3*lowerMedian(radii,t);
   quality[22]=3*change/(t-1);quality[23]=over/t;
   const val=forward(Gate2,forward(Gate1,quality,0,true),0,false)[0];
   return 1/(1+Math.exp(-val))
 }
 function attention(t,q,z,W){
   z.fill(0);
   for(let l=0;l<2;l++){
     let wk=Rel.w,off=l*5,x=l*8,c=l*4;
     for(let i=0;i<8;i++){
       let a=i*16+x,mx=-Infinity,wo=(l*8+i)*20,px=point[i][0]/3,py=point[i][1]/3;
       for(let j=0;j<t;j++){
         let kj=keys[j],u=token[j][0]/4-px,v=token[j][1]/4+.21-py;
         let s=0;for(let r=0;r<8;r++)s+=q[a+r]*kj[x+r];
         s=s*Math.SQRT1_2*.5+u*wk[off]+v*wk[off+1]+u*u*wk[off+2]+v*v*wk[off+3]+u*v*wk[off+4]-token[j][6];
         W[wo+j]=s;if(s>mx)mx=s;
       }
       let den=0;
       for(let j=0;j<t;j++)den+=(W[wo+j]=Math.exp(W[wo+j]-mx));
       for(let j=0;j<t;j++){let s=(W[wo+j]/=den);for(let r=c;r<c+4;r++)z[r]+=s*values[j][r]*.125}
     }
   }
 }
 function attentionGrad(t,q,W,dZ,sign){
   for(let l=0;l<2;l++){
     let dw=Rel.grad,off=l*5,x=l*8,c=l*4;
     for(let i=0;i<8;i++){
       let wo=(l*8+i)*20,a=i*16+x,avg=0,px=point[i][0]/3,py=point[i][1]/3,dpq=dPQ[i];
       for(let j=0;j<t;j++){
         let s=W[wo+j],ds=0;for(let r=c;r<c+4;r++){ds+=values[j][r]*dZ[r];dval[j][r]+=s*.125*dZ[r]}
         scoreBuf[j]=ds*.125;avg+=s*scoreBuf[j];
       }
       for(let j=0;j<t;j++){
         let ds=W[wo+j]*(scoreBuf[j]-avg),t0=ds*Math.SQRT1_2*.5;
         const u=token[j][0]/4-px,v=token[j][1]/4+.21-py,k=keys[j],dk=dkey[j];
         dw[off]+=ds*u;dw[off+1]+=ds*v;dw[off+2]+=ds*u*u;dw[off+3]+=ds*v*v;dw[off+4]+=ds*u*v;
         for(let r=0;r<8;r++){
           let p=x+r,da=t0*k[p];dpq[p]+=da;dQ[p]+=da;dT[p]+=sign*da;dk[p]+=t0*q[a+r];
         }
       }
     }
   }
 }

 let total=0,hit=0,tail=0,gap=0,tan=0,smoothN=0;
 const per=128; let step=0;
 function sample(a,row,partial,run,ramp,scale){
   const offset=row*193,o=offset+(partial?59:0), label=a[offset+150];
   const h=forward(pen,a,o,true);
   join.set(h);local.set(h);local[16]=a[o+17];local[17]=a[o+18];
   const off=forward(repair,local,0,false),t=partial?10:20;
   let rate=1,scores=dPred;
   if(!att){
     if(useEye)join.set(forward(eye,a,o+19,true),16);
     scores=forward(outputs,forward(fuse,join,0,true),0,false);
   }else{
     rate=inputs(a,o,offset,t,h);
     attention(t,qFull,zInt,wInt);
     if(task)attention(t,qOther,zGeo,wGeo);
     iEye.set(forward(eye,zInt,0,true));iJoin.set(h);
     for(let j=0;j<10;j++)iJoin[j+16]=rate*iEye[j];
     iFpre.set(forward(fuse,iJoin,0,false));
     for(let j=0;j<24;j++)iF[j]=tanh(iFpre[j]);
     const classes=forward(outputs,iF,0,false);
     let norm=0,m=Math.max(classes[0],classes[1],classes[2],classes[3]);
     for(let j=0;j<4;j++){scores[j]=classes[j];norm+=(iProb[j]=Math.exp(classes[j]-m));}
     for(let j=0;j<4;j++)iProb[j]/=norm;
     if(task){
       gEye.set(forward(eye,zGeo,0,true));gJoin.set(h);
       for(let j=0;j<10;j++)gJoin[j+16]=rate*gEye[j];
       gFpre.set(forward(fuse,gJoin,0,false));
     } else gFpre.set(iFpre);
     const cond=Cond?forward(Cond,iProb,0,false):zero(24);
     for(let j=0;j<24;j++)gF[j]=tanh(gFpre[j]+cond[j]);
     const all=forward(outputs,gF,0,false);
     for(let j=4;j<20;j++)scores[j]=all[j];
   }
   let best=0;
   for(let j=1;j<4;j++)if(scores[j]>scores[best])best=j;
   if(best===label)hit++;
   if(run){
     let sum=0;
     for(let j=0;j<4;j++){dc[j]=Math.exp(scores[j]-scores[best]);sum+=dc[j];}
     for(let j=0;j<4;j++)dc[j]=2*(dc[j]/sum-(label===j?1:0));
   }
   for(let j=0;j<16;j++){pred[j]=a[o+27+j]+.10*off[j];pred[16+j]=a[o+43+j]+.16*scores[4+j];}
   for(let j=0;j<32;j++){
     const err=pred[j]-a[offset+118+j];
     total+=err*err;if(j>=16)tail+=err*err;
     d[j]=err*62.5;
   }
   if(!run || geom)for(let k=0;k<4;k++){
      const i=8*k+6, j=(i+2)%32;
      let gx=pred[i]-pred[j],gy=pred[i+1]-pred[j+1];
      gap+=gx*gx+gy*gy;
      gx*=300*ramp;gy*=300*ramp;
      d[i]+=gx;d[i+1]+=gy;d[j]-=gx;d[j+1]-=gy;
      const ux=pred[i]-pred[i-2],uy=pred[i+1]-pred[i-1],vx=pred[j+2]-pred[j],vy=pred[j+3]-pred[j+1];
      const A=Math.max(1e-5,Math.sqrt(ux*ux+uy*uy)), B=Math.max(1e-5,Math.sqrt(vx*vx+vy*vy));
      const cos=(ux*vx+uy*vy)/(A*B);
      tan+=1-cos;smoothN++;
      if(run){
        const k1=ramp*scale/A, k2=ramp*scale/B;
        const dux=k1*((A>1e-5?cos*ux/A:0)-vx/B),duy=k1*((A>1e-5?cos*uy/A:0)-vy/B);
        const dvx=k2*((B>1e-5?cos*vx/B:0)-ux/A),dvy=k2*((B>1e-5?cos*vy/B:0)-uy/A);
        d[i]+=dux;d[i+1]+=duy;d[i-2]-=dux;d[i-1]-=duy;
        d[j+2]+=dvx;d[j+3]+=dvy;d[j]-=dvx;d[j+1]-=dvy;
      }
   }
   if(!run)return;
   for(let j=0;j<16;j++){dr[j]=d[j]*.10;dc[4+j]=d[16+j]*.16;}
   if(!att){
   const diff=backward(fuse,join,0,backward(outputs,fuse.y,0,dc,false,true),true,true);
   const dl=backward(repair,local,0,dr,false,true);
   for(let j=0;j<16;j++)dp[j]=diff[j]+dl[j];
   backward(pen,a,o,dp,true,false);
   if(useEye){for(let j=0;j<10;j++)de[j]=diff[16+j];backward(eye,a,o+19,de,true,false);}
     return;
   }
   // Chain rule for soft class conditioning, including its effect on the geometry branch.
   for(let j=4;j<20;j++)dCg[j]=dc[j];
   const dgv=backward(outputs,gF,0,dCg,false,true);
   for(let r=0;r<24;r++)dC[r]=dgv[r]*(1-gF[r]*gF[r]);
   let di=Cond?backward(Cond,iProb,0,dC,false,true):zero(4),average=0;
   for(let r=0;r<4;r++)average+=di[r]*iProb[r];
   for(let r=0;r<4;r++)dCi[r]=dc[r]+iProb[r]*(di[r]-average);
   const div=backward(outputs,iF,0,dCi,false,true);
   for(let r=0;r<24;r++)dComb[r]=div[r]*(1-iF[r]*iF[r])+(task?0:dC[r]);
   const diff=backward(fuse,iJoin,0,dComb,false,true);
   for(let j=0;j<16;j++)dp[j]=diff[j];
   let drate=0;
   for(let j=0;j<10;j++){drate+=diff[j+16]*iEye[j];dEye[j]=diff[j+16]*rate;}
   eye.y.set(iEye);
   dZi.set(backward(eye,zInt,0,dEye,true,true));
   if(task){
     const diff2=backward(fuse,gJoin,0,dC,false,true);
     for(let j=0;j<16;j++)dp[j]+=diff2[j];
     for(let j=0;j<10;j++){drate+=diff2[j+16]*gEye[j];dEye[j]=diff2[j+16]*rate;}
     eye.y.set(gEye);
     dZs.set(backward(eye,zGeo,0,dEye,true,true));
   }
   if(gated){
     const valid=a[offset+(partial?192:191)];
     rateGrad[0]=drate*rate*(1-rate)+(supervise?rate-valid:0);
     const dmid=backward(Gate2,Gate1.y,0,rateGrad,false,true);
     const dStats=backward(Gate1,quality,0,dmid,true,true);
     for(let j=0;j<16;j++)dp[j]+=dStats[j];
   }
   dQ.fill(0);dT.fill(0);
   for(let j=0;j<8;j++)dPQ[j].fill(0);
   for(let j=0;j<t;j++){dkey[j].fill(0);dval[j].fill(0);}
   attentionGrad(t,qFull,wInt,dZi,1);
   if(task)attentionGrad(t,qOther,wGeo,dZs,-1);
   for(let j=0;j<t;j++){
     K.y.set(keys[j]);backward(K,token[j],0,dkey[j],true,false);
     backward(V,token[j],0,dval[j],false,false);
   }
   for(let j=0;j<8;j++)backward(PQ,point[j],0,dPQ[j],false,false);
   const dqh=backward(Q,h,0,dQ,false,true);
   const dth=task?backward(Task,h,0,dT,false,true):tmp16;
   const dl=backward(repair,local,0,dr,false,true);
   for(let j=0;j<16;j++)dp[j]+=dl[j]+dqh[j]+dth[j];
   backward(pen,a,o,dp,true,false);
 }
 function update(lr,count){
   let n2=0;
   for(const l of layers){const g=l.grad;for(let i=0;i<g.length;i++)n2+=g[i]*g[i];}
   const shrink=Math.min(1/count,10/(Math.sqrt(n2)+1e-6));
   const rate=lr/(1-.9**step),adj=1/Math.sqrt(1-.999**step);
   for(const l of layers){
     if(!useEye&&l===eye)continue;
     const {w,grad,m,v}=l;
     for(let i=0;i<w.length;i++){
        const g=grad[i]*shrink;
        m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;
        w[i]=w[i]*(1-lr*.0001)-rate*m[i]/(Math.sqrt(v[i])*adj+1e-8);
        grad[i]=0;
     }
   }
 }
 let history=[];
 const ix=new Int32Array(nt);
 rng=(seed^7461333)>>>0;
 for(let epoch=history.length+1;epoch<=epochs;epoch++){
    const lr=.00035+.002325*(1+Math.cos(Math.PI*(epoch-1)/epochs));
    const ramp=geom?Math.min(1,epoch/(epochs*.25)):0;
    for(let i=0;i<nt;i++)ix[i]=i;
    for(let i=nt-1;i>0;i--){const j=Math.floor(uniform()*(i+1)),z=ix[i];ix[i]=ix[j];ix[j]=z;}
    total=hit=tail=gap=tan=smoothN=0;
    for(let q=0;q<nt;q+=per){
       const end=Math.min(nt,q+per),short=uniform()<shortProbability,count=end-q;
       let valid=count*4;
       for(let i=q;i<end;i++)sample(train,ix[i],short,true,ramp,1.5*count/valid);
       step++;update(lr,count);
    }
    const mse=total/(32*nt);
    total=hit=tail=gap=tan=smoothN=0;
    for(let i=0;i<nv;i++)sample(val,i,false,false,0,0);
    if(!Number.isFinite(total))throw Error('Diverged');
    history.push({seed,epoch,train_mse:mse,val_mse:total/(32*nv),val_accuracy:hit/nv,val_tail_rmse:Math.sqrt(tail/(8*nv)),val_c0:gap/(4*nv),val_g1:tan/smoothN});
 }
 return {layers:layers.map(l=>({name:l.name,I:l.I,O:l.O,w:Array.from(l.w),m:Array.from(l.m),v:Array.from(l.v)})),history,rng,step};
}

if (typeof module !== 'undefined') module.exports = {trainModel};
