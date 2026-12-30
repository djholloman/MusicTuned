const $=id=>document.getElementById(id);
function demo(){ // invented songs, so the app runs before real data is added
  const A=['Paper Lanterns','Glass Harbor','Neon Orchard','The Quiet Miles'],W=['River','Signal','Ember','Window','Satellite','Garden'];
  const songs=[],users=[],plays=[];let s=7;const r=()=>(s=s*16807%2147483647)/2147483647;
  A.forEach((a,x)=>W.forEach((w,y)=>songs.push([x*6+y,`${w} ${['Song','Lights','Road','Waltz'][x]}`,`${a} Vol. ${1+y%2}`,a,1975+x*10+y])));
  for(let u=0;u<80;u++){users.push(u);songs.forEach((_,i)=>{const fan=(i/6|0)===u%4;if(r()<(fan?.7:.2))plays.push([u,i,1+(r()*(fan?5:2)|0)])})}
  return{songs,users,plays};
}
(async()=>{
  let data,real=true;
  try{const res=await fetch('data.json');if(!res.ok)throw 0;data=await res.json()}catch{data=demo();real=false}
  const rec=new Recommender(data);
  const label=i=>`${data.songs[i][1]} (${data.songs[i][3]})`,byLabel=new Map(data.songs.map((s,i)=>[label(i),i]));
  const options=(el,list)=>list.forEach(v=>el.append(new Option(v,v)));
  options($('users'),data.users.slice(0,500));options($('songs'),[...byLabel.keys()]);
  $('user').value=data.users.includes(6958)?6958:data.users[0];$('song').value=label(0);
  $('status').textContent=(real?'':'Demo data with made-up songs. ')+`${data.users.length} listeners, ${data.songs.length} songs, ${data.plays.length} play records.`;
  $('method').onchange=()=>{const m=$('method').value;$('userBox').hidden=m==='popular'||m==='content';$('songBox').hidden=m!=='content';$('results').replaceChildren();$('note').textContent=''};
  $('go').disabled=false;
  $('go').onclick=()=>{
    const m=$('method').value,u=data.users.indexOf(Number($('user').value)),song=byLabel.get($('song').value);
    $('results').replaceChildren();
    if(m==='content'&&song===undefined)return $('note').textContent='Choose a song title from the list.';
    if(!['content','popular'].includes(m)&&(u<0||!$('user').value))return $('note').textContent='That listener ID is not in the data. Choose one from the list.';
    $('go').disabled=true;$('note').textContent='Working…';
    setTimeout(()=>{
      const rows=m==='popular'?rec.popular():m==='content'?rec.similar(song):rec.forUser(m,u);
      $('note').textContent=!rows.length?'No matches found.':m==='popular'?'Score is average plays per listener.':m==='content'?'Score is text similarity, from 0 to 1.':'Score is predicted plays, adjusted down for songs with few listeners.';
      for(const[i,score]of rows){const li=document.createElement('li'),t=document.createElement('div'),a=document.createElement('small'),v=document.createElement('span');
        t.textContent=data.songs[i][1];a.textContent=data.songs[i][3];t.append(a);v.textContent=score.toFixed(2);li.append(t,v);$('results').append(li)}
      $('go').disabled=false;
    },30);
  };
  const dec={};for(const s of data.songs)if(s[4]>0){const k=s[4]-s[4]%10;dec[k]=(dec[k]||0)+1}
  const max=Math.max(...Object.values(dec));
  for(const k in dec){const row=document.createElement('div');row.className='bar';const b=document.createElement('i');b.style.width=100*dec[k]/max+'%';
    const t=document.createElement('span'),n=document.createElement('span'),w=document.createElement('span');t.textContent=k+'s';n.textContent=dec[k];w.style.alignSelf='center';w.append(b);b.style.display='block';row.append(t,w,n);$('decades').append(row)}
})();
