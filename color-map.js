/* Small piecewise-linear display palettes. These are pseudocolors, not CIE RGB. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.OpticalColors=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  const palettes={viridis:[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],plasma:[[13,8,135],[126,3,168],[204,71,120],[248,149,64],[240,249,33]],turbo:[[48,18,59],[40,188,235],[164,252,60],[248,95,30],[122,4,3]],coolwarm:[[59,76,192],[142,176,254],[221,221,221],[244,154,123],[180,4,38]]};
  function rgb(t,name='viridis'){
    if(name==='phase'){const h=((t%1)+1)%1*6,i=Math.floor(h),f=h-i;return [[1,f,0],[1-f,1,0],[0,1,f],[0,1-f,1],[f,0,1],[1,0,1-f]][i];}
    const a=palettes[name]||palettes.viridis,x=Math.max(0,Math.min(1,t))*(a.length-1),i=Math.min(a.length-2,Math.floor(x)),f=x-i;return a[i].map((v,k)=>(v+(a[i+1][k]-v)*f)/255);
  }
  const css=(t,name)=>'rgb('+rgb(t,name).map(x=>Math.round(x*255)).join(',')+')';
  function fraction(value,domain){return domain[1]>domain[0]?(value-domain[0])/(domain[1]-domain[0]):.5;}
  function range(values){let lo=Infinity,hi=-Infinity;for(const x of values)if(Number.isFinite(x)){lo=Math.min(lo,x);hi=Math.max(hi,x);}return Number.isFinite(lo)?[lo,hi]:[0,0];}
  function legendSVG(domain,palette='viridis',dark=false,width=260,title='波长伪彩色 / nm'){
    const id='scale-'+Math.random().toString(36).slice(2),a=domain[0],b=domain[1],format=x=>Number(x.toFixed(6)).toString(),text=dark?'#d1e5ed':'#355866',bg=dark?'#101d2ae8':'#fff',stops=Array.from({length:33},(_,i)=>'<stop offset="'+i/32+'" stop-color="'+css(a===b?.5:i/32,palette)+'"/>').join('');
    return '<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="57" viewBox="0 0 '+width+' 57"><rect width="100%" height="100%" rx="4" fill="'+bg+'"/><defs><linearGradient id="'+id+'">'+stops+'</linearGradient></defs><text x="9" y="14" fill="'+text+'" style="fill:'+text+';font-size:10px" font-size="10" font-family="Arial,Microsoft YaHei,sans-serif">'+title+'</text><rect x="9" y="20" width="'+(width-18)+'" height="9" fill="url(#'+id+')"/><text x="9" y="45" fill="'+text+'" style="fill:'+text+';font-size:10px" font-size="10" font-family="Arial,sans-serif">'+format(a)+'</text><text x="'+(width-9)+'" y="45" text-anchor="end" fill="'+text+'" style="fill:'+text+';font-size:10px" font-size="10" font-family="Arial,sans-serif">'+(a===b?'':format(b))+'</text></svg>';
  }
  return {palettes,rgb,css,fraction,range,legendSVG};
});
