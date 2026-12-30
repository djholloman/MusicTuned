// Browser versions of the notebook's recommenders (modelled on Surprise).
function Recommender(d){
  const U=d.users.length,I=d.songs.length,P=d.plays;
  const byU=Array.from({length:U},()=>new Map()),byI=Array.from({length:I},()=>new Map());
  let mu=0; for(const[u,i,r]of P){byU[u].set(i,r);byI[i].set(u,r);mu+=r} mu/=P.length;
  const mean=m=>m.size?[...m.values()].reduce((a,b)=>a+b,0)/m.size:mu;
  const muU=byU.map(mean),muI=byI.map(mean),clip=x=>Math.min(5,Math.max(0,x));
  let seed=1; const rand=()=>(seed=(seed*16807)%2147483647)/2147483647;

  // ALS baselines for pearson_baseline
  const bu=Array(U).fill(0),bi=Array(I).fill(0);
  for(let e=0;e<10;e++){
    byI.forEach((m,i)=>{let s=0;for(const[u,r]of m)s+=r-mu-bu[u];bi[i]=s/(10+m.size)});
    byU.forEach((m,u)=>{let s=0;for(const[i,r]of m)s+=r-mu-bi[i];bu[u]=s/(15+m.size)});
  }
  const base=(u,i)=>mu+bu[u]+bi[i];

  // shrunk pearson_baseline similarity of one row against all rows
  function sims(id,rows,cols,b){
    const acc=new Map();
    for(const[c,r]of rows[id]){const x=r-b(id,c);
      for(const[o,r2]of cols[c]){if(o===id)continue;const y=r2-b(o,c);
        const a=acc.get(o)||acc.set(o,[0,0,0,0]).get(o);a[0]++;a[1]+=x*y;a[2]+=x*x;a[3]+=y*y}}
    const out=new Map();
    for(const[o,[n,xy,xx,yy]]of acc)if(n>=2&&xx&&yy)out.set(o,xy/Math.sqrt(xx*yy)*(n-1)/(n-1+100));
    return out;
  }
  function knn(pairs,k,minK){
    const top=pairs.filter(p=>p[0]>0).sort((a,b)=>b[0]-a[0]).slice(0,k);
    if(top.length<minK)return mu;
    return top.reduce((a,[s,r])=>a+s*r,0)/top.reduce((a,[s])=>a+s,0);
  }

  let svdModel;
  function svd(){
    if(svdModel)return svdModel;
    const F=100,lr=.005,reg=.2,init=()=>Float64Array.from({length:F},()=>(rand()-.5)*.2);
    const p=byU.map(init),q=byI.map(init),a=Array(U).fill(0),c=Array(I).fill(0);
    for(let e=0;e<10;e++)for(const[u,i,r]of P){
      const x=p[u],y=q[i];let dot=0;for(let f=0;f<F;f++)dot+=x[f]*y[f];
      const err=r-mu-a[u]-c[i]-dot;a[u]+=lr*(err-reg*a[u]);c[i]+=lr*(err-reg*c[i]);
      for(let f=0;f<F;f++){const t=x[f];x[f]+=lr*(err*y[f]-reg*t);y[f]+=lr*(err*t-reg*y[f])}
    }
    return svdModel=(u,i)=>mu+a[u]+c[i]+p[u].reduce((s,v,f)=>s+v*q[i][f],0);
  }

  let coModel;
  function cocluster(){
    if(coModel)return coModel;
    const K=5,cu=byU.map(()=>rand()*K|0),ci=byI.map(()=>rand()*K|0);let au,ai,ac;
    const avg=(n,key)=>{const s=Array(n).fill(0),t=Array(n).fill(0);for(const[u,i,r]of P){const k=key(u,i);s[k]+=r;t[k]++}return s.map((v,k)=>t[k]?v/t[k]:mu)};
    const means=()=>{au=avg(K,u=>cu[u]);ai=avg(K,(u,i)=>ci[i]);ac=avg(K*K,(u,i)=>cu[u]*K+ci[i])};
    const est=(u,i,g,h)=>ac[g*K+h]+muU[u]-au[g]+muI[i]-ai[h];
    const assign=(rows,own,err)=>rows.forEach((m,x)=>{let best=Infinity;for(let k=0;k<K;k++){let s=0;for(const[y,r]of m)s+=(r-err(x,y,k))**2;if(s<best){best=s;own[x]=k}}});
    for(let e=0;e<10;e++){means();assign(byU,cu,(u,i,k)=>est(u,i,k,ci[i]));assign(byI,ci,(i,u,k)=>est(u,i,cu[u],k))}
    means();return coModel=(u,i)=>est(u,i,cu[u],ci[i]);
  }

  function predictor(method,u){
    if(method==='svd'){const f=svd();return i=>f(u,i)}
    if(method==='cluster'){const f=cocluster();return i=>f(u,i)}
    if(method==='user'){const s=sims(u,byU,byI,base);return i=>knn([...byI[i]].map(([v,r])=>[s.get(v)||0,r]),30,9)}
    const mine=[...byU[u]].map(([j,r])=>[sims(j,byI,byU,(i,v)=>base(v,i)),r]);
    return i=>knn(mine.map(([s,r])=>[s.get(i)||0,r]),30,6);
  }
  // Top 5 unplayed songs, then ranked by predicted - 1/sqrt(listeners)
  this.forUser=(method,u)=>{
    const f=predictor(method,u),out=[];
    for(let i=0;i<I;i++)if(byI[i].size&&!byU[u].has(i))out.push([i,clip(f(i))]);
    return out.sort((a,b)=>b[1]-a[1]).slice(0,5).map(([i,s])=>[i,s-1/Math.sqrt(byI[i].size)]).sort((a,b)=>b[1]-a[1]);
  };
  this.popular=()=>byI.map((m,i)=>[i,muI[i],m.size]).filter(x=>x[2]).sort((a,b)=>b[1]-a[1]||b[2]-a[2]).slice(0,10);

  // TF-IDF (unigrams + bigrams) cosine similarity, one row per title
  const stop=new Set('a an and are as at be by for from i in is it me my of on or our so that the this to we with you your'.split(' '));
  this.similar=id=>{
    const seen=new Set(),docs=[];
    d.songs.forEach((s,i)=>{if(i!==id&&s[1]===d.songs[id][1])return;if(seen.has(s[1]))return;seen.add(s[1]);
      const w=(`${s[1]} ${s[2]} ${s[3]}`.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[]).filter(t=>!stop.has(t));
      const tf=new Map();for(const t of w.concat(w.slice(1).map((x,n)=>w[n]+' '+x)))tf.set(t,(tf.get(t)||0)+1);docs.push([i,tf])});
    const df=new Map();for(const[,tf]of docs)for(const t of tf.keys())df.set(t,(df.get(t)||0)+1);
    for(const[,tf]of docs){let n=0;for(const[t,c]of tf){const v=c*(Math.log((1+docs.length)/(1+df.get(t)))+1);tf.set(t,v);n+=v*v}for(const[t,v]of tf)tf.set(t,v/Math.sqrt(n))}
    const me=docs.find(x=>x[0]===id)[1];
    return docs.filter(x=>x[0]!==id).map(([i,tf])=>{let s=0;for(const[t,v]of me)s+=v*(tf.get(t)||0);return[i,s]}).filter(x=>x[1]>0).sort((a,b)=>b[1]-a[1]).slice(0,10);
  };
}
if(typeof module!=='undefined')module.exports=Recommender;
