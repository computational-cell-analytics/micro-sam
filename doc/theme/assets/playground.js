(function(){
  var NS='http://www.w3.org/2000/svg';
  function el(n,a){var e=document.createElementNS(NS,n);for(var k in a)e.setAttribute(k,a[k]);return e;}
  function $(id){return document.getElementById(id);}
  function empty(n){while(n.firstChild)n.removeChild(n.firstChild);}

  /* segmentation demos */
  /* x, y, size, rotation, form. The cells 3 and 4 touch. */
  var CELLS=[[95,88,.2,10,{long:.25,arms:1}],[250,70,.17,140,{rough:.7}],[425,88,.2,-30,{long:.35,arms:2}],[441,226,.18,0,{touch:[3.346,264]}],[340,205,.25,0,{arms:1,touch:[.205,228]}],
    [165,212,.2,-60,{long:.4,arms:1}],[70,318,.16,35,{rough:.5}],[250,322,.18,110,{long:.15,arms:2}],[495,330,.18,-15,{long:.3,rough:1.2}]];
  var PAIR={4:3,3:4}, MISSED=[1,6], demos=[], lastDemo=null;
  var PAL=['#5A4B99','#4A9E80','#E97A59','#C99A2E','#237A62','#B54A2E','#3F3378','#7A2E1B','#8A661A'];

  /* Cells that look like a phase contrast image. Each seed gives another cell. */
  function rand(seed){return function(){seed=seed+0x6D2B79F5|0;var t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  /* o.long: elongation, o.rough: irregularity, o.arms: number of protrusions, o.drift: change over slices or frames,
     o.touch: the angle and the radius where the cell touches its neighbour. */
  function outline(seed,o){
    var r=rand(seed), rough=o.rough===undefined?1:o.rough, waves=[[2,.13],[3,.12],[4,.08],[5,.06],[7,.035],[11,.014]], arms=[], pts=[], i;
    waves=waves.map(function(w){return [w[0],w[1]*rough*(.5+r()),r()*6.283];});
    for(i=0;i<(o.arms||0);i++)arms.push([r()*6.283,.3+r()*.3,.2+r()*.12]);
    function near(a,b){var d=Math.abs(a-b)%6.283;return Math.min(d,6.283-d);}
    for(i=0;i<96;i++){
      var a=i/96*6.283, q=1;
      waves.forEach(function(w,k){q+=w[1]*Math.cos(w[0]*a+w[2]+(o.drift||0)*(k%2?.5:-.4));});
      arms.forEach(function(m){q+=m[1]*Math.exp(-Math.pow(near(a,m[0])/m[2],2));});
      q*=195;
      if(o.touch)q+=(o.touch[1]-q)*Math.exp(-Math.pow(near(a,o.touch[0])/.5,2));
      var l=1+(o.long||0);pts.push([q*Math.cos(a)*l,q*Math.sin(a)/l]);
    }
    return pts;
  }
  function points(pts){return pts.map(function(p){return p[0].toFixed(1)+','+p[1].toFixed(1);}).join(' ');}
  function paintCell(parent,pts,transform,seed,o){
    var r=rand(seed+99), g=el('g',{transform:transform}), i, s=points(pts), n=[(r()-.5)*70,(r()-.5)*50], turn=r()*180;
    g.appendChild(el('polygon',{points:s,fill:'none',stroke:'#FBFAFC','stroke-width':46,opacity:.75,filter:'url(#cell-halo)'}));
    g.appendChild(el('polygon',{points:s,fill:'url(#cell-body)',stroke:'#6E677C','stroke-width':9,'stroke-linejoin':'round'}));
    for(i=0;i<34;i++){
      var p=pts[Math.floor(r()*pts.length)], f=.25+.62*Math.sqrt(r()), dark=r()<.6;
      g.appendChild(el('circle',{cx:(p[0]*f).toFixed(1),cy:(p[1]*f).toFixed(1),r:(4+r()*8).toFixed(1),fill:dark?'#544D63':'#FBFAFC',opacity:(.25+r()*.35).toFixed(2)}));
    }
    if(o&&o.dividing)g.appendChild(el('rect',{x:-16,y:-95,width:32,height:190,rx:14,fill:'#4B445A',opacity:.75,transform:'rotate('+o.dividing+')'}));
    else{
      var k=el('g',{transform:'translate('+n[0].toFixed(1)+' '+n[1].toFixed(1)+') rotate('+turn.toFixed(0)+')'});
      k.appendChild(el('ellipse',{rx:82,ry:64,fill:'#A29BAE',stroke:'#5F586E','stroke-width':6,opacity:.8}));
      k.appendChild(el('circle',{cx:-24,cy:8,r:14,fill:'#4B445A',opacity:.75}));
      if(r()<.6)k.appendChild(el('circle',{cx:28,cy:-14,r:10,fill:'#4B445A',opacity:.65}));
      g.appendChild(k);
    }
    parent.appendChild(g);
  }
  var noise=null;
  function grain(){
    if(noise)return noise;
    var c=document.createElement('canvas'), x, d, r=rand(5), i;c.width=280;c.height=190;x=c.getContext('2d');d=x.createImageData(280,190);
    for(i=0;i<d.data.length;i+=4){var v=r()+r()-1;d.data[i]=d.data[i+1]=d.data[i+2]=v>0?255:30;d.data[i+3]=Math.abs(v)*46;}
    x.putImageData(d,0,0);noise=c.toDataURL();return noise;
  }
  /* Add the background, a group for the cells and the noise. It returns the group. */
  function microscope(svg,before,height,width){
    width=width||560;
    var g=el('g',{'pointer-events':'none','aria-hidden':'true','clip-path':'url(#image-'+height+')'}), cells=el('g',{});
    g.appendChild(el('rect',{width:width,height:height,fill:'url(#image-light)'}));g.appendChild(cells);
    g.appendChild(el('image',{href:grain(),width:560,height:Math.max(380,height),preserveAspectRatio:'none'}));
    svg.insertBefore(g,before);return cells;
  }

  function boxAttr(x1,y1,x2,y2){return {x:Math.min(x1,x2),y:Math.min(y1,y2),width:Math.abs(x2-x1),height:Math.abs(y2-y1),rx:3,fill:'none',stroke:'#221D33','stroke-width':2.5,'stroke-dasharray':'9 6'};}
  function pathD(pts){return 'M'+pts.map(function(p){return p[0].toFixed(1)+' '+p[1].toFixed(1);}).join('L');}
  function scribbleNode(pts,type){return el('path',{d:pathD(pts),fill:'none',stroke:type==='pos'?'#237A62':'#B54A2E','stroke-width':6,'stroke-linecap':'round','stroke-linejoin':'round','pointer-events':'none'});}
  function promptNode(p){
    if(p.kind==='box'){var r=el('rect',boxAttr(p.x,p.y,p.x+p.w,p.y+p.h));r.setAttribute('pointer-events','none');if(p.state==='division')r.setAttribute('fill','rgba(194,64,155,.3)');return r;}
    if(p.kind==='scribble')return scribbleNode(p.pts,p.type);
    var g=el('g',{transform:'translate('+p.x.toFixed(1)+' '+p.y.toFixed(1)+')','pointer-events':'none'});
    g.appendChild(el('circle',{r:11,fill:p.type!=='pos'?'#B54A2E':p.state==='division'?'#C2409B':'#4A9E80',stroke:'#FBF2E9','stroke-width':2.5}));
    g.appendChild(el('path',{d:p.type==='pos'?'M-5 0H5M0-5V5':'M-5 0H5',stroke:'#FBF2E9','stroke-width':3,'stroke-linecap':'round'}));
    return g;
  }
  /* Whether a position is inside an outline with this center, size and rotation. */
  function inOutline(pts,cx,cy,size,turn,x,y){
    var a=-turn*Math.PI/180, dx=(x-cx)/size, dy=(y-cy)/size, u=dx*Math.cos(a)-dy*Math.sin(a), v=dx*Math.sin(a)+dy*Math.cos(a), inside=false;
    pts.forEach(function(p,k,all){var o=all[(k||all.length)-1];if((p[1]>v)!==(o[1]>v)&&u<(o[0]-p[0])*(v-p[1])/(o[1]-p[1])+p[0])inside=!inside;});
    return inside;
  }

  /* The prompt tools of the 2d and the 3d playground: points, boxes, scribbles, Batched and T.
     d.cells(): the visible cells as {i,x,y,done,inside(x,y)}, d.dropMask(): remove the current mask, d.draw(): draw the demo,
     d.where(): the slice for the hints, d.goal(): what S does, d.z(): the current slice.
     Optional: d.height: the height of the image, d.added(p): called for a new prompt, d.selected(): the prompt that T changes. */
  function promptTools(d){
    var root=d.root, svg=d.svg, st=d.st, api=d.api, hint=d.hint, gV=root.querySelector('.g-preview'), batchedEl=root.querySelector('.batched'), tool=root.querySelector('input[value=scribble]'), drag=null;
    function pt(ev){var p=svg.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;return p.matrixTransform(svg.getScreenCTM().inverse());}
    svg.addEventListener('pointerdown',function(ev){
      if(ev.button)return; lastDemo=api;
      var p=pt(ev), ci=ev.target.getAttribute&&ev.target.getAttribute('data-i');
      if(d.height&&p.y>d.height)return;
      drag={x:p.x,y:p.y,cell:ci===null||ci===undefined?-1:+ci,pts:[[p.x,p.y]]};
      if(st.tool!=='point'){try{svg.setPointerCapture(ev.pointerId);}catch(e){} ev.preventDefault();}
    });
    svg.addEventListener('pointermove',function(ev){
      if(!drag||st.tool==='point')return;
      var p=pt(ev); empty(gV);
      if(st.tool==='box'){gV.appendChild(el('rect',boxAttr(drag.x,drag.y,p.x,p.y)));}
      else{drag.pts.push([p.x,p.y]);var line=scribbleNode(drag.pts,st.mode);line.setAttribute('opacity',.7);gV.appendChild(line);}
    });
    svg.addEventListener('pointerup',function(ev){
      if(!drag)return; var p=pt(ev), o=drag; drag=null; empty(gV);
      if(st.tool==='point'){addPoint(p.x,p.y,o.cell);}
      else if(st.tool==='box'){
        if(Math.abs(p.x-o.x)<10||Math.abs(p.y-o.y)<10){hint('Hold the mouse button and <b>drag</b> to draw a box around a cell.');return;}
        addBox(Math.min(o.x,p.x),Math.min(o.y,p.y),Math.abs(p.x-o.x),Math.abs(p.y-o.y));
      }else{
        if(o.pts.length<4){hint('Hold the mouse button and <b>drag</b> to draw a line across a cell.');return;}
        addScribble(o.pts);
      }
    });
    svg.addEventListener('pointercancel',function(){drag=null;empty(gV);});

    function add(p){if(st.leak){st.leak=false;d.dropMask();}p.z=d.z();if(d.added)d.added(p);st.prompts.push(p);d.draw();}
    function addPoint(x,y,cell){
      if(d.cells().some(function(c){return c.i===cell&&c.done;})){hint('This cell is already committed'+d.where()+'. Pick another one.');return;}
      var fix=st.leak&&st.mode==='pos';
      add({kind:'point',x:x,y:y,type:st.mode,cell:cell});
      hint(fix?'Point placed. Press <b>T</b> to make it negative, then press <b>S</b> again.':st.mode==='pos'?'Point placed'+d.where()+'. '+d.goal():'Negative point placed'+d.where()+'. Press <b>S</b> to update the mask.');
    }
    function addBox(x,y,w,h){
      var best=-1,bd=1e9,cx=x+w/2,cy=y+h/2;
      d.cells().forEach(function(c){if(c.done)return;if(c.x>x&&c.x<x+w&&c.y>y&&c.y<y+h){var r=Math.hypot(c.x-cx,c.y-cy);if(r<bd){bd=r;best=c.i;}}});
      add({kind:'box',x:x,y:y,w:w,h:h,cell:best});
      hint(best<0?'No cell lies inside this box. Clear with <b>Shift + C</b> and draw the box around a whole cell.':'Box drawn'+d.where()+'. '+d.goal());
    }
    function addScribble(pts){
      var hit=[], cells=d.cells();pts.forEach(function(p){cells.forEach(function(c){if(!c.done&&hit.indexOf(c.i)<0&&c.inside(p[0],p[1]))hit.push(c.i);});});
      add({kind:'scribble',pts:pts,type:st.mode,cells:hit});
      hint(st.mode==='pos'?(hit.length?'Scribble drawn'+d.where()+'. '+d.goal():'The scribble touches no cell. Draw it across a cell.'):'Negative scribble drawn'+d.where()+'. Press <b>S</b> to update the mask.');
    }
    /* Find the cells that these prompts select. */
    function resolve(prompts,isDone){
      var pos=[],neg={},seen={},r={neg:neg,scribble:false,box:false,batched:!!batchedEl&&batchedEl.checked,note:''};
      prompts.forEach(function(p){
        if(p.kind==='point'){if(p.cell>=0){if(p.type==='pos')pos.push({c:p.cell,k:'point'});else neg[p.cell]=1;}}
        else if(p.kind==='box'){r.box=true;if(p.cell>=0)pos.push({c:p.cell,k:'box'});}
        else{r.scribble=true;if(p.type==='pos')p.cells.forEach(function(c){pos.push({c:c,k:'scribble'});});else p.cells.forEach(function(c){neg[c]=1;});}
      });
      r.targets=pos.filter(function(t){if(neg[t.c]||isDone(t.c)||seen[t.c])return false;seen[t.c]=1;return true;});
      if(r.targets.length>1&&r.scribble)r.note='The positive prompts touch '+r.targets.length+' cells, so the mask covers all of them as one object. For separate objects, scribble on one cell at a time. ';
      else if(r.targets.length>1&&!r.batched){r.note=(batchedEl?'Without <b>Batched</b>, all':'All')+' prompts describe one object, so only the first cell was segmented. ';r.targets=[r.targets[0]];}
      /* The cells that share one mask, so that they get one color. */
      r.joined=r.scribble?[r.targets.map(function(t){return t.c;})]:[];
      return r;
    }
    function setMode(m){st.mode=m;root.querySelector('.mode-label').textContent='Prompt: '+(m==='pos'?'positive':'negative');}
    /* As in napari, the last point or scribble is still selected, so it changes too. */
    function toggle(){
      setMode(st.mode==='pos'?'neg':'pos');
      var last=d.selected?d.selected():st.prompts.filter(function(p){return p.z===d.z()&&(p.kind==='point')===(st.tool==='point');}).pop(), changed=last&&last.kind!=='box';
      if(changed){last.type=st.mode;d.draw();}
      var which=changed?'This prompt and the next prompts are ':'The next prompts are ';
      hint(st.mode==='pos'?which+'<b>positive</b>: they mark the object.':which+'<b>negative</b>: they mark what does not belong to the object.'+(st.tool==='box'?' Boxes are always positive, switch to Points or Scribble.':''));
    }
    /* Batched and scribbles do not work together, so each of them disables the other one. */
    function updateBatched(){
      if(!batchedEl)return;
      var scribble=st.tool==='scribble'||st.prompts.some(function(p){return p.kind==='scribble';});
      if(scribble)batchedEl.checked=false;
      batchedEl.disabled=scribble;batchedEl.parentNode.classList.toggle('off',scribble);
      batchedEl.parentNode.title=scribble?'Not available with scribbles. Commit or clear them, and select Points or Box.':'';
      tool.disabled=batchedEl.checked;
      tool.parentNode.title=tool.disabled?'Not available with Batched. Untick Batched to use scribbles.':'';
    }
    Array.prototype.forEach.call(root.querySelectorAll('.toolpick input'),function(r){r.addEventListener('change',function(){
      st.tool=r.value;updateBatched();svg.style.touchAction=st.tool==='point'?'manipulation':'none';lastDemo=api;
      hint(st.tool==='point'?'Points: click on a cell. Press <b>T</b> to make the point negative.':st.tool==='box'?'Box: hold the mouse button and drag a rectangle around one cell.':'Scribble: hold the mouse button and draw a rough line across a cell.');
    });});
    if(batchedEl)batchedEl.addEventListener('change',function(){
      lastDemo=api;updateBatched();
      if(!batchedEl.checked){hint('Batched is off: all prompts describe one object.');return;}
      hint('Batched is on: you get one object for each box or positive point.'+(st.mode==='neg'?' The next points are still negative, press <b>T</b> to change this.':''));
    });
    return {addPoint:addPoint,resolve:resolve,setMode:setMode,toggle:toggle,updateBatched:updateBatched};
  }

  function makeDemo(root){
    function q(s){return root.querySelector(s);}
    var svg=q('.stage'), gC=q('.g-cells'), gP=q('.g-prompts'), gV=q('.g-preview'), hintEl=q('.hint');
    var flow=q('.flow'), tasks=root.querySelectorAll('.tasks li');
    var st={mode:'pos',tool:'point',prompts:[],cur:[],auto:[],done:{},col:{},next:0,leak:false,flags:{},autoUsed:false,joined:[]}, nodes=[];
    var api={root:root,visible:false};

    var image=microscope(svg,gC,380), shapes=CELLS.map(function(c,i){return outline(11+i*7,c[4]);});
    CELLS.forEach(function(c,i){
      var place='translate('+c[0]+' '+c[1]+') rotate('+c[3]+') scale('+c[2]+')';
      paintCell(image,shapes[i],place,i);
      var u=el('polygon',{points:points(shapes[i]),transform:place,'class':'cell','data-i':i,tabindex:'0',role:'button','aria-label':'Cell '+(i+1)});
      u.addEventListener('keydown',function(ev){if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();lastDemo=api;tools.addPoint(c[0],c[1],i);}});
      gC.appendChild(u);nodes.push(u);
    });
    function colour(i){if(st.col[i]===undefined)st.col[i]=st.next++%PAL.length;return PAL[st.col[i]];}
    function hint(h){hintEl.innerHTML=h;}
    var tools=promptTools({root:root,svg:svg,st:st,api:api,hint:hint,draw:draw,z:function(){return 0;},where:function(){return '';},
      goal:function(){return 'Press <b>S</b> to segment the object.';},dropMask:function(){st.cur=[];},
      cells:function(){return CELLS.map(function(c,i){return {i:i,x:c[0],y:c[1],done:st.done[i],inside:function(x,y){return inOutline(shapes[i],c[0],c[1],c[2],c[3],x,y);}};});}});
    function segment(){
      if(!st.prompts.length){hint('Add a prompt first: click, drag a box or scribble on a cell.');return;}
      var r=tools.resolve(st.prompts,function(i){return st.done[i];}), tg=r.targets, neg=r.neg;
      st.cur=tg.map(function(t){return t.c;});st.leak=false;
      tg.forEach(function(t){var pr=PAIR[t.c];if(t.k==='point'&&pr!==undefined&&st.cur.indexOf(pr)<0&&!st.done[pr]&&!neg[pr]){st.cur.push(pr);st.leak=true;}});
      if(st.cur.length&&!st.leak){if(Object.keys(neg).length&&st.cur.some(function(c){return PAIR[c]!==undefined;}))st.flags.neg=1;if(r.box)st.flags.box=1;if(r.scribble)st.flags.scribble=1;if(r.batched&&st.cur.length>=3)st.flags.batched=1;}
      if(st.leak&&!r.scribble)tg.forEach(function(t){if(t.k==='point'&&PAIR[t.c]!==undefined)r.joined.push([t.c,PAIR[t.c]]);});
      st.joined=r.scribble?[st.cur]:r.joined;
      draw();
      if(st.leak){hint('The two cells touch, so the mask covers both. Click the other cell, press <b>T</b> to make this point negative, then press <b>S</b> again. A box around one cell avoids this.');return;}
      hint(st.cur.length?r.note+'Mask predicted. Press <b>C</b> to commit it.':'No object found. Positive prompts belong on the cell, negative prompts next to it.');
    }
    function commit(){
      var n;
      if(st.cur.length){st.flags.basic=1;st.cur.forEach(function(i){st.done[i]=1;colour(i);});st.joined.forEach(function(g){g.forEach(function(i){if(st.cur.indexOf(i)>=0)st.col[i]=st.col[g[0]];});});st.auto=st.auto.filter(function(i){return !st.done[i];});}
      else if(st.auto.length){st.auto.forEach(function(i){st.done[i]=1;colour(i);});st.auto=[];st.autoUsed=true;}
      else{hint('Nothing to commit yet. Press <b>S</b> to segment first.');return;}
      st.cur=[];st.prompts=[];st.leak=false;tools.setMode('pos');
      n=Object.keys(st.done).length;
      if(n===CELLS.length&&st.autoUsed)st.flags.auto=1;
      draw();
      if(n===CELLS.length){hint('All cells are in <b>committed_objects</b>. In napari you would now save that layer.');return;}
      n=Object.keys(st.done).map(function(i){return st.col[i];}).filter(function(c,k,all){return all.indexOf(c)===k;}).length;
      hint(n+(n===1?' object':' objects')+' committed. '+(n===1?'Every object gets its own color, because each one is segmented independently. ':'')+(st.autoUsed?'Now add the missed cells with prompts.':'Click the next cell.'));
    }
    function auto(){
      st.prompts=[];st.cur=[];st.leak=false;
      st.auto=CELLS.map(function(c,i){return i;}).filter(function(i){return !st.done[i]&&MISSED.indexOf(i)<0;});
      draw();
      hint(st.auto.length?'Automatic Segmentation found '+st.auto.length+' separate cells, one color each, and missed some. Press <b>C</b> to commit the result, then add the missed cells with prompts.':'Automatic Segmentation found nothing new. Add the remaining cells with prompts.');
    }
    function clearAll(all){st.prompts=[];st.cur=[];st.leak=false;if(all){st.done={};st.col={};st.next=0;st.auto=[];st.flags={};st.autoUsed=false;}tools.setMode('pos');draw();hint(start());}
    function start(){return 'Start here: click any cell to place a <b>positive point</b>, then press <b>S</b>.';}
    function draw(){
      tools.updateBatched();
      if(flow){var on=st.leak?0:st.cur.length?2:st.prompts.length?1:0;Array.prototype.forEach.call(flow.children,function(li,i){li.className=i===on?'on':'';});}
      Array.prototype.forEach.call(tasks,function(li){li.className=st.flags[li.getAttribute('data-flag')]?'ok':'';});
      nodes.forEach(function(n,i){var a=st.auto.indexOf(i)>=0,c=st.cur.indexOf(i)>=0;n.setAttribute('class','cell'+(st.done[i]?' done':c?' current':a?' auto':''));n.style.fill=st.done[i]||(a&&!c)?colour(i):'';});
      empty(gP);
      st.prompts.forEach(function(p){gP.appendChild(promptNode(p));});
    }
    var acts={seg:segment,commit:commit,toggle:tools.toggle,clear:function(){clearAll(false);},reset:function(){clearAll(true);},auto:auto};
    Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){b.addEventListener('click',function(){lastDemo=api;acts[b.getAttribute('data-act')]();});});
    api.key=function(ev){var k=ev.key.toLowerCase();if(k==='s')segment();else if(k==='t')tools.toggle();else if(k==='c'){ev.shiftKey?clearAll(false):commit();}};
    if('IntersectionObserver' in window){new IntersectionObserver(function(e){api.visible=e[0].isIntersecting;},{threshold:.25}).observe(root);}else api.visible=true;
    hint(start());draw();demos.push(api);
  }
  makeDemo($('demo-lab'));

  /* 3D volume demo */
  (function(){
    var root=$('demo-3d'); function q(s){return root.querySelector(s);}
    var svg=q('.stage'), gC=q('.g-cells'), gP=q('.g-prompts'), vol=q('.vol'), hintEl=q('.hint'), flow=q('.flow'), tasks=root.querySelectorAll('.tasks li'), range=$('z-range'), applyEl=q('.apply'), autoEl=q('.auto-apply');
    var Z=32, MID=15;
    var OBJ=[
      {x:160,y:205,r:0,dx:1.2,dy:-.6,p:profile(15,14.6,.25),f:{arms:1,touch:[.205,228]}},
      {x:425,y:125,r:-40,dx:-.9,dy:1,p:profile(19,11,.21),f:{long:.2,arms:1}},
      {x:430,y:300,r:110,dx:.7,dy:0,p:profile(10,9.5,.17),f:{long:.2,arms:1}},
      {x:261,y:226,r:0,dx:1.2,dy:-.6,p:profile(16,9,.18),f:{touch:[3.346,264]}}
    ];
    /* The cells 0 and 3 touch. */
    var TOUCH={0:3,3:0};
    /* The automatic segmentation misses this cell. */
    var MISS=2;
    /* The size of a cell in each slice: the center slice, half of the height and the largest size. */
    function profile(center,half,size){
      var a=[];for(var z=0;z<Z;z++){var d=(z-center)/half;a.push(Math.abs(d)<.97?size*Math.sqrt(1-d*d):0);}
      return a;
    }
    var st={z:MID,mode:'pos',tool:'point',prompts:[],cur:{},auto:{},autoUsed:false,whole:false,leak:false,flags:{},joined:[],done:none(),col:{},next:0}, image=microscope(svg,gC,380);
    var shapes=OBJ.map(function(o,i){return o.p.map(function(s,z){return outline(41+i*9,Object.assign({drift:z*.095},o.f));});});
    function shape(i,z){return shapes[i][z];}
    function none(){return OBJ.map(function(){return {};});}
    var api={root:root,visible:false};
    function pos(o,z){return [o.x+(z-MID)*o.dx,o.y+(z-MID)*o.dy];}
    function extent(o){var a=[];o.p.forEach(function(s,z){if(s>0)a.push(z);});return a;}
    function colour(i){if(st.col[i]===undefined)st.col[i]=st.next++;return PAL[st.col[i]%PAL.length];}
    function hint(t){hintEl.innerHTML=t;}
    function n(z){return z+1;}
    /* Name the slices as ranges, for example 'slices 2 to 12 and 14 to 24'. */
    function span(a){
      var runs=[];
      a.forEach(function(z){var last=runs[runs.length-1];if(last&&z===last[1]+1)last[1]=z;else runs.push([z,z]);});
      var text=runs.map(function(r){return r[0]===r[1]?n(r[0]):n(r[0])+' to '+n(r[1]);});
      return (a.length===1?'slice ':'slices ')+(text.length>1?text.slice(0,-1).join(', ')+' and '+text[text.length-1]:text[0]);
    }
    function missing(i){return extent(OBJ[i]).filter(function(z){return !st.done[i][z];});}
    function has(i,z){return (st.cur[i]||[]).indexOf(z)>=0;}
    function current(){return Object.keys(st.cur);}
    function found(){return Object.keys(st.auto);}
    var tools=promptTools({root:root,svg:svg,st:st,api:api,hint:hint,draw:draw,z:function(){return st.z;},where:function(){return ' in slice '+n(st.z);},
      goal:function(){return applyEl.checked?'Press <b>S</b> to segment the object in all slices.':'Press <b>S</b> to segment this slice, or tick <b>Apply to Volume</b> first.';},
      dropMask:function(){st.cur={};},
      cells:function(){
        var a=[];
        OBJ.forEach(function(o,i){var s=o.p[st.z],c=pos(o,st.z);if(s)a.push({i:i,x:c[0],y:c[1],done:st.done[i][st.z],inside:function(x,y){return inOutline(shape(i,st.z),c[0],c[1],s,o.r,x,y);}});});
        return a;
      }});

    /* As in napari, a single negative point is a stop if it is the only prompt in its slice.
       Above or below the other prompts it ends the object. Batched ignores it between them. */
    function useStops(prompts){
      var count={}, low=0, high=Z-1;
      prompts.forEach(function(p){count[p.z]=(count[p.z]||0)+1;});
      function stop(p){return p.kind==='point'&&p.type==='neg'&&count[p.z]===1;}
      var zs=prompts.filter(function(p){return !stop(p);}).map(function(p){return p.z;}), first=Math.min.apply(null,zs), last=Math.max.apply(null,zs);
      var used=prompts.filter(function(p){
        if(!zs.length||!stop(p))return true;
        if(p.z<first){low=Math.max(low,p.z+1);return false;}
        if(p.z>last){high=Math.min(high,p.z-1);return false;}
        return !q('.batched').checked;
      });
      return {prompts:used,low:low,high:high,stopped:low>0||high<Z-1};
    }
    function segment(){
      var whole=applyEl.checked, here=st.prompts.filter(function(p){return p.z===st.z;});
      if(!st.prompts.length){hint('Add a prompt first: click, drag a box or scribble on a cell in the current slice.');return;}
      if(!whole&&!here.length){hint('Without <b>Apply to Volume</b>, only the current slice is segmented, and slice '+n(st.z)+' has no prompt. Tick the checkbox or go to a slice with a prompt.');return;}
      var use=whole?useStops(st.prompts):{prompts:here,low:st.z,high:st.z};
      function slices(i){return missing(i).filter(function(z){return z>=use.low&&z<=use.high;});}
      var r=tools.resolve(use.prompts,function(i){return !slices(i).length;});
      st.cur={};st.leak=false;st.whole=whole;
      r.targets.forEach(function(t){st.cur[t.c]=slices(t.c);});
      r.targets.forEach(function(t){var o=TOUCH[t.c];if(t.k==='point'&&o!==undefined&&!st.cur[o]&&!r.neg[o]&&slices(o).length){st.cur[o]=slices(o);st.leak=true;r.joined.push([t.c,o]);}});
      st.joined=r.scribble?[current()]:r.joined;
      if(r.targets.length&&!st.leak){if(r.box)st.flags.box=1;if(r.scribble)st.flags.scribble=1;if(r.batched&&r.targets.length>1)st.flags.batched=1;if(r.targets.some(function(t){return r.neg[TOUCH[t.c]];}))st.flags.neg=1;}
      if(r.targets.length&&!whole)st.flags.slice=1;
      draw();
      if(st.leak){hint('The two cells touch, so the mask covers both. Click the other cell in slice '+n(use.prompts[0].z)+', press <b>T</b> to make this point negative, then press <b>S</b> again. A box around one cell avoids this.');return;}
      if(!r.targets.length){hint('No object found. Positive prompts belong on the cell, negative prompts next to it.');return;}
      if(!whole){hint(r.note+'Only slice '+n(st.z)+' is segmented, because Apply to Volume is off. The other slices are still grey. Tick <b>Apply to Volume</b> and press <b>S</b> again.');return;}
      var check=' Move through the slices to check, then press <b>C</b>.';
      if(r.targets.length>1){hint((r.scribble?r.note+'The mask covers all their slices.':r.targets.length+' objects are segmented in all their slices.')+check);return;}
      var zs=span(st.cur[r.targets[0].c]);
      hint(r.note+(use.stopped?'The single negative point ends the object, so the mask covers only '+zs+'.':(st.prompts.length===1?'One prompt was enough: the':'The')+' cell is segmented in every slice it appears in, '+zs+'.')+check);
    }
    function auto(){
      var whole=autoEl.checked, here=[];
      st.prompts=[];st.cur={};st.leak=false;
      OBJ.forEach(function(o,i){
        if(i===MISS)return;
        var zs=missing(i);if(zs.indexOf(st.z)>=0)here.push(i);
        if(!whole)zs=zs.filter(function(z){return z===st.z||(st.auto[i]||[]).indexOf(z)>=0;});
        if(zs.length)st.auto[i]=zs;
      });
      draw();
      var count=whole?found().length:here.length, cells=count===1?' cell':' separate cells, one color each';
      if(!count){hint('Automatic Segmentation found nothing new'+(whole?'':' in slice '+n(st.z))+'. Add the remaining cells with prompts.');return;}
      if(!whole){hint('Automatic Segmentation found '+count+cells+', but only in slice '+n(st.z)+', because its Apply to Volume is off. Tick it and run again to segment the whole volume.');return;}
      hint('Automatic Segmentation found '+count+cells+', in all slices'+(missing(MISS).length?', and missed one':'')+'. Press <b>C</b> to commit the result'+(missing(MISS).length?', then add the missed cell with a prompt.':'.'));
    }
    function commit(){
      var ids=current(), miss=[], automatic=!ids.length&&found().length>0;
      if(automatic){st.cur=st.auto;st.auto={};st.joined=[];st.autoUsed=true;ids=current();}
      if(!ids.length){hint('Nothing to commit yet. Press <b>S</b> to segment first.');return;}
      var fresh=ids.filter(function(i){return !Object.keys(st.done[i]).length;});
      ids.forEach(function(i){st.cur[i].forEach(function(z){st.done[i][z]=1;});colour(i);if(missing(i).length)miss.push(i);});
      st.joined.forEach(function(g){g.forEach(function(i){if(fresh.indexOf(String(i))>=0)st.col[i]=st.col[g[0]];});});
      if(st.whole&&!automatic)st.flags.basic=1;
      found().forEach(function(i){st.auto[i]=st.auto[i].filter(function(z){return !st.done[i][z];});if(!st.auto[i].length)delete st.auto[i];});
      st.cur={};st.prompts=[];st.leak=false;tools.setMode('pos');
      var full=OBJ.filter(function(o,i){return !missing(i).length;}).length;if(full===OBJ.length&&st.autoUsed)st.flags.auto=1;draw();
      if(miss.length){hint('Committed, but '+(ids.length>1?'some cells are':'the cell is')+' still missing in '+(miss.length>1?'other slices':span(missing(miss[0])))+'. Add a prompt there, segment and commit again.');return;}
      hint(full===OBJ.length?'All cells are committed through the whole volume. In napari you would now save <b>committed_objects</b>.':'Committed in every slice of the '+(ids.length>1?'cells':'cell')+'. '+full+' of '+OBJ.length+' cells done, '+(automatic&&missing(MISS).length?'now add the missed cell with a prompt.':'pick the next one.'));
    }
    /* Without Apply to Volume, only the prompts and the mask of the current slice are removed. */
    function clear(){
      if(applyEl.checked){st.prompts=[];st.cur={};}
      else{
        st.prompts=st.prompts.filter(function(p){return p.z!==st.z;});
        current().forEach(function(i){st.cur[i]=st.cur[i].filter(function(z){return z!==st.z;});if(!st.cur[i].length)delete st.cur[i];});
      }
      st.leak=false;tools.setMode('pos');draw();
      hint(st.prompts.length||current().length?'Slice '+n(st.z)+' is cleared. Tick <b>Apply to Volume</b> to clear all slices.':start());
    }
    function reset(){st.prompts=[];st.cur={};st.leak=false;st.done=none();st.col={};st.next=0;st.auto={};st.autoUsed=false;tools.setMode('pos');setZ(MID);hint(start());}
    function start(){return 'Start here: click any cell to place a <b>positive point</b>, then press <b>S</b>.';}
    function setZ(z){st.z=Math.max(0,Math.min(Z-1,z));range.value=st.z;draw();}

    function draw(){
      tools.updateBatched();
      var step=st.leak?0:current().length?(st.whole?2:1):st.prompts.length?1:found().length?2:0;
      Array.prototype.forEach.call(flow.children,function(li,i){li.className=i===step?'on':'';});
      Array.prototype.forEach.call(tasks,function(li){li.className=st.flags[li.getAttribute('data-flag')]?'ok':'';});
      empty(gC);empty(gP);empty(image);
      q('.zlabel').textContent='Slice '+n(st.z)+' of '+Z;
      OBJ.forEach(function(o,i){
        var s=o.p[st.z];if(!s)return;var c=pos(o,st.z);
        var isCur=has(i,st.z), isDone=st.done[i][st.z], isAuto=!isCur&&!isDone&&(st.auto[i]||[]).indexOf(st.z)>=0;
        var place='translate('+c[0]+' '+c[1]+') rotate('+o.r+') scale('+s+')';paintCell(image,shape(i,st.z),place,i);
        var u=el('polygon',{points:points(shape(i,st.z)),transform:place,'class':'cell'+(isDone?' done':isCur?' current':isAuto?' auto':''),'data-i':i,tabindex:'0',role:'button','aria-label':'Cell '+(i+1)+' in slice '+n(st.z)});
        if(isDone||isAuto)u.style.fill=colour(i);
        u.addEventListener('keydown',function(ev){if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();lastDemo=api;tools.addPoint(c[0],c[1],i);}});
        gC.appendChild(u);
      });
      st.prompts.forEach(function(p){if(p.z===st.z)gP.appendChild(promptNode(p));});
      /* stacked view */
      empty(vol);
      /* The prompts are above all slices, so that no slice hides them. */
      var X0=64,W=380,SK=96,D=88,GAP=6.7,marks=el('g',{'pointer-events':'none'});
      for(var z=0;z<Z;z++){(function(z){
        var y=10+(Z-1-z)*GAP, plane='matrix('+(W/560)+' 0 '+(-SK/380)+' '+(D/380)+' '+(X0+SK)+' '+y+')';
        var g=el('g',{'class':'pl'+(z===st.z?' on':''),tabindex:'0',role:'button','aria-label':'Go to slice '+n(z)});
        g.appendChild(el('path',{d:'M'+(X0+SK)+' '+y+'H'+(X0+SK+W)+'L'+(X0+W)+' '+(y+D)+'H'+X0+'Z'}));
        OBJ.forEach(function(o,i){
          var s=o.p[z];if(!s)return;var c=pos(o,z),u=c[0]/560,v=c[1]/380;
          var isCur=has(i,z),isDone=st.done[i][z],isAuto=!isCur&&!isDone&&(st.auto[i]||[]).indexOf(z)>=0;
          g.appendChild(el('polygon',{points:points(shape(i,z)),transform:plane+' translate('+c[0]+' '+c[1]+') rotate('+o.r+') scale('+s+')',fill:isDone||isAuto?colour(i):isCur?'rgba(90,75,153,.55)':'#B9B4C2','fill-opacity':isAuto?.5:1,stroke:isCur?'#3F3378':isAuto?'#221D33':'none','stroke-width':(3/s).toFixed(1)}));
        });
        st.prompts.forEach(function(p){
          if(p.z!==z)return;
          if(p.kind==='point'){marks.appendChild(el('circle',{cx:X0+SK*(1-p.y/380)+W*p.x/560,cy:y+D*p.y/380,r:6,fill:p.type==='pos'?'#4A9E80':'#B54A2E',stroke:'#FBF2E9','stroke-width':2}));return;}
          var flat=el('g',{transform:plane});flat.appendChild(promptNode(p));marks.appendChild(flat);
        });
        var tx=el('text',{x:X0-8,y:y+D-6,'text-anchor':'end'});
        /* Label every fifth slice and the current slice. */
        if(z===st.z||(n(z)===1||n(z)%5===0)&&Math.abs(z-st.z)>2){tx.textContent=n(z);g.appendChild(tx);}
        g.addEventListener('click',function(){lastDemo=api;setZ(z);});
        g.addEventListener('keydown',function(ev){if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();setZ(z);}});
        vol.appendChild(g);
      })(z);}
      var cap=el('text',{x:X0-8,y:10+(Z-1)*GAP+D+14,'text-anchor':'end'});cap.textContent='slice';vol.appendChild(cap);vol.appendChild(marks);
    }
    range.addEventListener('input',function(){lastDemo=api;setZ(+range.value);});
    applyEl.addEventListener('change',function(){lastDemo=api;hint(applyEl.checked?'Apply to Volume is on: <b>S</b> now segments the object in all slices.':'Apply to Volume is off: <b>S</b> segments only the current slice.');});
    autoEl.addEventListener('change',function(){lastDemo=api;hint('Automatic Segmentation now runs on '+(autoEl.checked?'the whole volume.':'the current slice only.'));});
    var acts={seg:segment,commit:commit,toggle:tools.toggle,clear:clear,reset:reset,auto:auto,up:function(){setZ(st.z+1);},down:function(){setZ(st.z-1);}};
    Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){b.addEventListener('click',function(){lastDemo=api;acts[b.getAttribute('data-act')]();});});
    api.key=function(ev){var k=ev.key.toLowerCase();if(k==='s')segment();else if(k==='t')tools.toggle();else if(k==='c'){ev.shiftKey?clear():commit();}};
    if('IntersectionObserver' in window){new IntersectionObserver(function(e){api.visible=e[0].isIntersecting;},{threshold:.25}).observe(root);}else api.visible=true;
    hint(start());draw();demos.push(api);
  })();

  /* classifier demo (pixel: tissue, object: cells) */
  var clsDemo=(function(){
    var root=$('demo-cls'); function q(s){return root.querySelector(s);}
    var cv=q('canvas'), ctx=cv.getContext('2d'), W=560, H=380, SC=2, hintEl=q('.hint'), flow=q('.flow'), pick=q('.clspick');
    var api={root:root,visible:false}, mode=null, label=0, strokes=[], pred=null, stale=false, showPred=true, drag=null;
    function rng(s){return function(){s|=0;s=s+0x6D2B79F5|0;var t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
    function hex(c){return [parseInt(c.slice(1,3),16),parseInt(c.slice(3,5),16),parseInt(c.slice(5,7),16)];}
    var M={
      pix:{title:'Try it: classify tissue',
        intro:'A schematic H&E-stained tissue section, as a pathologist sees it. You show the classifier a few strokes per tissue type and it labels every pixel.',
        key:'<b>Four kinds of tissue:</b> large, crowded nuclei (bottom right), pink fibers with a few thin nuclei, many small dark dots, and white fat cells (top left). Which class stands for which tissue is up to you.',
        names:['Class 1','Class 2','Class 3','Class 4'], cols:['#C99A2E','#5A4B99','#4A9E80','#E97A59'],
        desc:['the tissue with large, crowded nuclei','the pink fibrous tissue','the area with many small dark dots','the white fat cells'],
        sim:{0:[2,1,3],1:[3,0,2],2:[0,1,3],3:[1,2,0]},
        ex:[[0,[[415,315],[450,300],[490,318],[525,300]]],[1,[[300,235],[340,215],[385,200],[430,170]]]]},
      obj:{title:'Try it: classify nuclei',
        intro:'A schematic H&E-stained tissue section. Every outlined nucleus is one segmented object. You show the classifier a few nuclei per cell type and it labels all the others.',
        key:'<b>Three kinds of nuclei:</b> large, pale and oval, small, dark and round, thin and elongated. Which class stands for which kind is up to you. The light outlines are the instance segmentation you need before you start.',
        names:['Class 1','Class 2','Class 3'], cols:['#C99A2E','#4A9E80','#5A4B99'],
        desc:['the large pale nuclei','the small dark round nuclei','the thin elongated nuclei'],
        sim:{0:[1,2],1:[0,2],2:[1,0]}, ex:[]}
    };
    /* pixel mode: ground truth map and schematic H&E image */
    var SEEDS=[[60,40,3],[150,30,3],[250,45,3],[120,150,2],[230,130,2],[330,110,2],[60,230,2],[200,240,1],[330,210,1],[440,150,1],[500,60,1],[100,330,1],[420,300,0],[500,250,0],[300,330,0],[520,350,0]];
    var pmap=new Uint8Array(W*H), pbase=document.createElement('canvas'); pbase.width=W*SC; pbase.height=H*SC;
    (function(){
      var sm=document.createElement('canvas');sm.width=W;sm.height=H;var sx=sm.getContext('2d'),im=sx.createImageData(W,H),d=im.data;
      var BASE=[[206,146,190],[241,176,203],[229,178,210],[252,246,243]],r=rng(11);
      for(var y=0;y<H;y++)for(var x=0;x<W;x++){
        var wx=x+18*Math.sin(y/37)+10*Math.sin(y/13),wy=y+16*Math.sin(x/41)+8*Math.sin(x/17),bd=1e12,c=0;
        for(var i=0;i<SEEDS.length;i++){var dx=wx-SEEDS[i][0],dy=wy-SEEDS[i][1],dd=dx*dx+dy*dy;if(dd<bd){bd=dd;c=SEEDS[i][2];}}
        pmap[y*W+x]=c;var n=(r()-.5)*10,k=(y*W+x)*4;d[k]=BASE[c][0]+n;d[k+1]=BASE[c][1]+n;d[k+2]=BASE[c][2]+n;d[k+3]=255;
      }
      sx.putImageData(im,0,0);var b=pbase.getContext('2d');b.drawImage(sm,0,0,W*SC,H*SC);b.scale(SC,SC);
      function at(x,y){return x<0||y<0||x>=W||y>=H?-1:pmap[(y|0)*W+(x|0)];}
      function place(n,c,fn){var k=0,t=0;while(k<n&&t<n*40){t++;var x=r()*W,y=r()*H;if(at(x,y)===c&&fn(x,y)!==false)k++;}}
      place(34,3,function(x,y){var R=13+r()*11;if(at(x-R,y)!==3||at(x+R,y)!==3||at(x,y-R)!==3||at(x,y+R)!==3)return false;b.beginPath();b.arc(x,y,R,0,7);b.fillStyle='#FFFDFC';b.fill();b.lineWidth=1.6;b.strokeStyle='#E3A0BE';b.stroke();});
      b.lineWidth=1.3;b.strokeStyle='rgba(205,105,155,.5)';
      place(70,1,function(x,y){b.beginPath();var on=false;for(var s=-30;s<=30;s+=4){var px=x+s*.9,py=y-s*.42+4*Math.sin((x+s)/9);if(at(px,py)===1){on?b.lineTo(px,py):b.moveTo(px,py);on=true;}else on=false;}b.stroke();});
      place(75,1,function(x,y){b.save();b.translate(x,y);b.rotate(-.44+(r()-.5)*.5);b.beginPath();b.ellipse(0,0,7,2.1,0,0,7);b.fillStyle='#6E4A9A';b.fill();b.restore();});
      place(250,0,function(x,y){b.save();b.translate(x,y);b.rotate(r()*3);b.beginPath();b.ellipse(0,0,5+r()*2.2,3.8+r()*1.6,0,0,7);b.fillStyle='rgba(86,54,138,.9)';b.fill();b.restore();});
      place(560,2,function(x,y){b.beginPath();b.arc(x,y,2+r()*.9,0,7);b.fillStyle='#37286B';b.fill();});
    })();
    /* object mode: nuclei of three cell types on a schematic H&E background */
    var NUC=[], omap=new Uint8Array(W*H), obase=null, user={};
    function inTumor(x,y){return x+y*.95<285+26*Math.sin(y/38)+14*Math.sin(x/23);}
    function buildObj(){
      var r=rng(29), i;
      function free(x,y,R){if(x<R+6||y<R+6||x>W-R-6||y>H-R-6)return false;for(var k=0;k<NUC.length;k++){var n=NUC[k];if(Math.hypot(n.x-x,n.y-y)<n.R+R+5)return false;}return true;}
      function add(count,type,gen){var k=0,t=0;while(k<count&&t<count*400){t++;var c=gen();if(c&&free(c.x,c.y,c.R)){c.type=type;NUC.push(c);k++;}}}
      add(15,0,function(){var x=r()*330,y=r()*330;if(!inTumor(x+22,y+22))return null;var rx=15+r()*4;return {x:x,y:y,rx:rx,ry:rx*(.68+r()*.12),a:r()*3.1,R:rx};});
      add(12,2,function(){var x=r()*W,y=r()*H;if(inTumor(x-30,y-30))return null;return {x:x,y:y,rx:16+r()*3,ry:4.4+r(),a:-.44+(r()-.5)*.5,R:17};});
      add(16,1,function(){var cx=r()<.6?[330,150]:[430,290],x=cx[0]+(r()-.5)*230,y=cx[1]+(r()-.5)*190;if(inTumor(x-12,y-12))return null;var rr=7+r()*1.6;return {x:x,y:y,rx:rr,ry:rr,a:0,R:rr};});
      NUC.forEach(function(n,idx){
        var ca=Math.cos(n.a),sa=Math.sin(n.a),R=Math.ceil(n.rx)+1;
        for(var y=Math.max(0,(n.y-R)|0);y<=Math.min(H-1,(n.y+R)|0);y++)for(var x=Math.max(0,(n.x-R)|0);x<=Math.min(W-1,(n.x+R)|0);x++){
          var dx=x-n.x,dy=y-n.y,u=(dx*ca+dy*sa)/n.rx,v=(-dx*sa+dy*ca)/n.ry;if(u*u+v*v<=1)omap[y*W+x]=idx+1;}
      });
      obase=document.createElement('canvas');obase.width=W*SC;obase.height=H*SC;
      var sm=document.createElement('canvas');sm.width=W;sm.height=H;var sx=sm.getContext('2d'),im=sx.createImageData(W,H),d=im.data;
      for(var y=0;y<H;y++)for(var x=0;x<W;x++){var t=inTumor(x,y),nz=(r()-.5)*(t?16:9),k=(y*W+x)*4;d[k]=(t?214:241)+nz;d[k+1]=(t?170:176)+nz;d[k+2]=(t?214:203)+nz;d[k+3]=255;}
      sx.putImageData(im,0,0);var b=obase.getContext('2d');b.drawImage(sm,0,0,W*SC,H*SC);b.scale(SC,SC);
      b.lineWidth=1.3;b.strokeStyle='rgba(205,105,155,.5)';
      for(i=0;i<110;i++){var fx=r()*W,fy=r()*H;if(inTumor(fx,fy))continue;b.beginPath();var on=false;for(var s=-34;s<=34;s+=4){var px=fx+s*.9,py=fy-s*.42+4*Math.sin((fx+s)/9);if(!inTumor(px,py)){on?b.lineTo(px,py):b.moveTo(px,py);on=true;}else on=false;}b.stroke();}
      var t0=NUC.filter(function(n){return n.type===0;})[2],t1=NUC.filter(function(n){return n.type===1;})[0];
      M.obj.ex=[[0,[[t0.x-9,t0.y+2],[t0.x+9,t0.y-2]]],[1,[[t1.x-4,t1.y],[t1.x+4,t1.y]]]];
    }
    var NFILL=['#C4AEDD','#46307F','#5E3F97'];
    function nucleus(n){ctx.beginPath();ctx.ellipse(n.x,n.y,n.rx,n.ry,n.a,0,7);}
    function hint(t){hintEl.innerHTML=t;}
    function setMode(m){
      if(mode===m)return;mode=m;var c=M[m];if(m==='obj'&&!obase)buildObj();
      $('cls-title').textContent=c.title;$('cls-intro').textContent=c.intro;$('cls-key').innerHTML=c.key;
      pick.innerHTML=c.names.map(function(nm,i){return '<label><input type="radio" name="clspick" id="clspick-'+i+'" value="'+i+'"'+(i===0?' checked':'')+'><span><i class="sw" style="background:'+c.cols[i]+'"></i>'+nm+'</span></label>';}).join('');
      label=0;strokes=[];user={};pred=null;stale=false;showPred=true;q('[data-act=toggle]').textContent='Hide prediction';
      hint(start());draw();
    }
    function start(){return mode==='pix'?'Start here: choose <b>Class 1</b> and draw a stroke across the crowded nuclei at the bottom right.':'Start here: choose <b>Class 1</b> and draw a stroke across one of the large pale nuclei at the top left.';}
    function draw(){
      var c=M[mode],step=!strokes.length?0:(!pred||stale)?1:2;
      Array.prototype.forEach.call(flow.children,function(li,i){li.className=i===step?'on':'';});
      ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W*SC,H*SC);
      if(mode==='pix'){
        ctx.drawImage(pbase,0,0);
        if(pred&&showPred){ctx.globalAlpha=.62;ctx.drawImage(pred.canvas,0,0,W*SC,H*SC);ctx.globalAlpha=1;}
      }else{
        ctx.drawImage(obase,0,0);ctx.setTransform(SC,0,0,SC,0,0);
        NUC.forEach(function(n,i){
          var shown=pred&&showPred;nucleus(n);ctx.fillStyle=shown?c.cols[pred.obj[i]]:NFILL[n.type];ctx.fill();
          ctx.lineWidth=shown?2:1.5;ctx.strokeStyle=shown?'#221D33':'#FBF2E9';ctx.stroke();
          if(!shown&&n.type===0){ctx.fillStyle='rgba(88,58,140,.55)';[[-.35,-.2],[.3,.25],[.05,-.4],[-.1,.35]].forEach(function(o){ctx.beginPath();ctx.arc(n.x+o[0]*n.rx,n.y+o[1]*n.ry,1.5,0,7);ctx.fill();});}
        });
      }
      ctx.setTransform(SC,0,0,SC,0,0);ctx.lineCap='round';ctx.lineJoin='round';
      strokes.concat(drag?[drag]:[]).forEach(function(s){
        [[10,'#FFFFFF'],[6,c.cols[s.label]]].forEach(function(w){ctx.beginPath();s.pts.forEach(function(p,i){i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]);});if(s.pts.length===1)ctx.lineTo(s.pts[0][0]+.1,s.pts[0][1]);ctx.lineWidth=w[0];ctx.strokeStyle=w[1];ctx.stroke();});
      });
    }
    function samples(s){var out=[];for(var i=0;i<s.pts.length;i++){var a=s.pts[i],b=s.pts[Math.min(i+1,s.pts.length-1)],n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/3));for(var k=0;k<n;k++){var x=a[0]+(b[0]-a[0])*k/n,y=a[1]+(b[1]-a[1])*k/n;if(x>=0&&y>=0&&x<W&&y<H)out.push((y|0)*W+(x|0));}}return out;}
    function train(){
      var c=M[mode],K=c.names.length,votes=[],used={},i;
      for(i=0;i<K;i++)votes.push(new Array(K).fill(0));
      user={};
      strokes.forEach(function(s){
        samples(s).forEach(function(k){
          if(mode==='pix'){votes[pmap[k]][s.label]++;used[s.label]=1;}
          else{var id=omap[k];if(id)user[id-1]=s.label;}
        });
      });
      if(mode==='obj')Object.keys(user).forEach(function(i){votes[NUC[i].type][user[i]]++;used[user[i]]=1;});
      if(Object.keys(used).length<2){hint(strokes.length?'One class is not enough to learn from. Pick a second class and paint a stroke on a different '+(mode==='pix'?'tissue':'kind of nucleus')+'.':'Paint examples first: pick a class and draw a stroke.');return;}
      var map=[],unseen=[];
      for(i=0;i<K;i++){var best=-1,bv=0;votes[i].forEach(function(v,l){if(v>bv){bv=v;best=l;}});map[i]=best;if(best<0)unseen.push(i);}
      unseen.forEach(function(t){for(var j=0;j<c.sim[t].length;j++){var o=c.sim[t][j];if(unseen.indexOf(o)<0){map[t]=map[o];break;}}});
      if(mode==='pix'){
        var pc=document.createElement('canvas');pc.width=W;pc.height=H;var px=pc.getContext('2d'),im=px.createImageData(W,H),d=im.data,rgb=c.cols.map(hex),ok=0;
        for(var k=0;k<W*H;k++){var l=map[pmap[k]],col=rgb[l];d[k*4]=col[0];d[k*4+1]=col[1];d[k*4+2]=col[2];d[k*4+3]=255;if(l===pmap[k])ok++;}
        px.putImageData(im,0,0);pred={canvas:pc,acc:Math.round(ok/(W*H)*100)};
      }else pred={obj:NUC.map(function(n){return map[n.type];})};
      stale=false;showPred=true;q('[data-act=toggle]').textContent='Hide prediction';draw();
      var free=c.names.map(function(x,i){return i;}).filter(function(i){return !used[i];});
      if(unseen.length){var t=unseen[0];hint('The classifier has never seen '+c.desc[t]+', so it put '+(mode==='pix'?'that area':'them')+' into <b>'+c.names[map[t]]+'</b>. '+(free.length?'Pick <b>'+c.names[free[0]]+'</b>, which you have not used yet,':'Pick the class it should get,')+' paint a stroke there and train again.');return;}
      if(mode==='pix'){var dm={};map.forEach(function(l){dm[l]=1;});hint(Object.keys(dm).length===K?'Every kind of tissue has its own class now. In real data you keep correcting until the result is good enough.':'Prediction done, but two kinds of tissue share a class. Paint an example with a different class on one of them and train again.');}
      else{
        var distinct=map[0]!==map[1]&&map[1]!==map[2]&&map[0]!==map[2];
        hint('All nuclei are classified. Each one gets the class that fits best, based on the nuclei you painted.'+(distinct?'':' Two cell types still share a class: paint more examples to separate them.'));
      }
    }
    function pos(ev){var r=cv.getBoundingClientRect();return [(ev.clientX-r.left)/r.width*W,(ev.clientY-r.top)/r.height*H];}
    cv.addEventListener('pointerdown',function(ev){if(ev.button)return;lastDemo=api;try{cv.setPointerCapture(ev.pointerId);}catch(e){}ev.preventDefault();drag={label:label,pts:[pos(ev)]};draw();});
    cv.addEventListener('pointermove',function(ev){if(!drag)return;drag.pts.push(pos(ev));draw();});
    function end(){if(!drag)return;strokes.push(drag);drag=null;stale=true;draw();hint('Stroke added for <b>'+M[mode].names[strokes[strokes.length-1].label]+'</b>. Paint more examples or press <b>Shift + T</b> to train.');}
    cv.addEventListener('pointerup',end);cv.addEventListener('pointercancel',end);
    pick.addEventListener('change',function(ev){label=+ev.target.value;lastDemo=api;});
    var acts={train:train,
      clear:function(){strokes=[];pred=null;stale=false;draw();hint(start());},
      toggle:function(){showPred=!showPred;q('[data-act=toggle]').textContent=showPred?'Hide prediction':'Show prediction';draw();},
      example:function(){strokes=M[mode].ex.map(function(e){return {label:e[0],pts:e[1]};});pred=null;stale=true;draw();hint('Two example strokes are painted, one for <b>'+M[mode].names[0]+'</b> and one for <b>'+M[mode].names[1]+'</b>. Press <b>Shift + T</b> to train.');}};
    Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){b.addEventListener('click',function(){lastDemo=api;acts[b.getAttribute('data-act')]();});});
    api.key=function(ev){var k=ev.key.toLowerCase();if(!ev.shiftKey)return;if(k==='t')train();else if(k==='c')acts.clear();};
    if('IntersectionObserver' in window){new IntersectionObserver(function(e){api.visible=e[0].isIntersecting;},{threshold:.25}).observe(root);}else api.visible=true;
    demos.push(api);
    return {setMode:setMode};
  })();

  /* batch playground. It follows the navigation rules of the batch annotator for the segmentation task. */
  (function(){
    var root=$('play-batch'); function q(s){return root.querySelector(s);}
    var svg=q('.stage'), gC=q('.g-cells'), gP=q('.g-prompts'), cover=q('.cover'), files=q('.files'), hintEl=q('.hint'), title=q('.batch-title'), continueEl=q('.continue'), tasks=root.querySelectorAll('.tasks li');
    /* x, y, size, rotation, form */
    var IMAGES=[
      [[110,95,.2,20,{long:.3,arms:1}],[300,120,.19,-40,{rough:.6}],[460,250,.2,60,{long:.35,arms:2}],[200,280,.21,0,{arms:1}]],
      [[95,250,.19,-20,{long:.4}],[250,100,.2,80,{arms:2}],[400,110,.17,0,{rough:.5}],[330,280,.2,30,{long:.25,arms:1}],[485,285,.16,10,{rough:1.2}]],
      [[140,120,.21,-60,{long:.2,arms:2}],[380,190,.23,15,{arms:1}],[190,305,.16,100,{long:.35}]],
      [[90,85,.17,0,{rough:.6}],[255,190,.21,45,{long:.3,arms:1}],[435,95,.2,-15,{arms:2}],[440,295,.18,70,{long:.3}],[100,300,.18,-35,{long:.2,arms:1}]]
    ];
    var LAST=IMAGES.length-1, saved, session, st={}, nodes=[], api={root:root,visible:false};
    var image=microscope(svg,gC,380), shapes=IMAGES.map(function(cells,n){return cells.map(function(c,i){return outline(101+n*31+i*7,c[4]);});});
    function name(n){return 'image_'+(n+1)+'.tif';}
    function objects(n){return n+(n===1?' object':' objects');}
    function hint(h){hintEl.innerHTML=h;}
    /* The tool asks in a dialog. Here, the question and its buttons are in the hint. */
    function ask(question,yes,no){
      hint('<b>'+question+'</b><div class="bar"><button class="kbtn main" type="button">OK</button><button class="kbtn" type="button">Cancel</button></div>');
      var buttons=hintEl.querySelectorAll('button');
      buttons[0].onclick=function(){lastDemo=api;yes();};buttons[1].onclick=function(){lastDemo=api;no();};
    }
    function setPrompts(){st.prompts=[];st.cur=[];st.auto=[];st.leak=false;}
    var tools=promptTools({root:root,svg:svg,st:st,api:api,hint:hint,draw:draw,height:380,z:function(){return 0;},where:function(){return '';},
      goal:function(){return 'Press <b>S</b> to segment the object.';},dropMask:function(){st.cur=[];},
      cells:function(){return session?IMAGES[session.open].map(function(c,i){return {i:i,x:c[0],y:c[1],done:st.done[i]!==undefined,inside:function(x,y){return inOutline(shapes[session.open][i],c[0],c[1],c[2],c[3],x,y);}};}):[];}});
    function open(n){
      session.open=n;session.visited[n]=1;setPrompts();st.done=Object.assign({},saved[n]);st.next=Object.keys(st.done).length;tools.setMode('pos');
      empty(image);empty(gC);
      nodes=IMAGES[n].map(function(c,i){
        var place='translate('+c[0]+' '+c[1]+') rotate('+c[3]+') scale('+c[2]+')', u=el('polygon',{points:points(shapes[n][i]),transform:place,'class':'cell','data-i':i,tabindex:'0',role:'button','aria-label':'Cell '+(i+1)});
        paintCell(image,shapes[n][i],place,n*10+i);
        u.addEventListener('keydown',function(ev){if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();lastDemo=api;tools.addPoint(c[0],c[1],i);}});
        gC.appendChild(u);return u;
      });
      draw();
    }
    function isDone(n){return session.skip&&saved[n]&&!session.visited[n];}
    function firstFrom(n){while(n<=LAST&&isDone(n))n++;return n;}
    function save(){
      saved[session.open]=Object.assign({},st.done);
      if(st.next)st.flags.save=1;
      if(saved.every(function(r){return r&&Object.keys(r).length;}))st.flags.all=1;
    }
    function start(){
      if(session){hint('The batch is already open. Press <b>N</b> to go to the next image.');return;}
      session={open:0,visited:{},skip:continueEl.checked};
      var first=firstFrom(0), old=saved.some(Boolean);
      if(first>LAST){session=null;hint('All images have already been annotated. To review or edit them, clear <b>Continue Annotation</b> and click <b>Annotate Images</b> again.');return;}
      if(session.skip&&first>0)st.flags.resume=1;
      if(!session.skip&&old)st.flags.review=1;
      open(first);
      hint(first>0?name(first)+' is the first image without a result, so the tool starts here.':saved[0]?'The tool starts at the first image again and loads its saved result.':'The first image is open. Click <b>Automatic Segmentation</b>, or mark a cell and press <b>S</b>.');
    }
    function next(){
      if(!st.next){
        st.flags.empty=1;draw();
        ask('Nothing is annotated yet. Do you wish to continue to the next image?',function(){leave('an empty result');},function(){hint('You are still at '+name(session.open)+'. Segment a cell and press <b>C</b> first.');});
        return;
      }
      leave(objects(objectCount(st.done)));
    }
    function leave(result){
      var from=session.open;save();
      var n=firstFrom(from+1);
      if(n>LAST){draw();ask('You annotated the last image. Do you want to close napari?',function(){shut('Each image has its result in the output folder.');},function(){hint('napari stays open, and the result of '+name(from)+' is saved. Press <b>Shift + N</b> to go back.');});return;}
      open(n);
      hint('Saved '+result+' for '+name(from)+'. '+(n>from+1?'The tool skipped the images that already have a result. ':'')+(saved[n]?'This image shows its saved result.':'Now annotate '+name(n)+'.'));
    }
    function previous(){
      if(!session.open){hint('This is the first image.');return;}
      var from=session.open, keep=st.next||saved[from];
      if(keep)save();
      open(from-1);
      if(saved[from-1]&&st.next)st.flags.back=1;
      draw();
      hint((keep?'Saved the result of '+name(from)+'. ':'')+name(from-1)+(st.next?' shows its saved result. You can add more objects.':' has no objects yet.'));
    }
    function shut(message){session=null;setPrompts();st.done={};st.next=0;draw();hint('napari is closed. '+message);}
    function close(){
      var lost=JSON.stringify(st.done)!==JSON.stringify(saved[session.open]||{});
      shut(lost?'The new objects of '+name(session.open)+' are not saved. The tool saves when you go to another image, so press <b>N</b> before you close napari.':'The saved results are in the output folder. Click <b>Annotate Images</b> to continue.');
    }
    function segment(){
      if(!st.prompts.length){hint('Add a prompt first: click, drag a box or scribble on a cell.');return;}
      var r=tools.resolve(st.prompts,function(i){return st.done[i]!==undefined;});
      st.cur=r.targets.map(function(t){return t.c;});draw();
      hint(st.cur.length?r.note+'Mask predicted. Press <b>C</b> to commit it.':'No object found. Positive prompts belong on the cell, negative prompts next to it.');
    }
    function auto(){
      setPrompts();
      st.auto=nodes.map(function(u,i){return i;}).filter(function(i){return st.done[i]===undefined;});draw();
      hint(st.auto.length?'Automatic Segmentation found '+objects(st.auto.length)+'. Press <b>C</b> to commit the result.':'Automatic Segmentation found nothing new.');
    }
    function objectCount(done){return Object.keys(done).map(function(i){return done[i];}).filter(function(c,k,ids){return ids.indexOf(c)===k;}).length;}
    function commit(){
      if(st.cur.length){st.cur.forEach(function(i){st.done[i]=st.next;});st.next++;st.auto=st.auto.filter(function(i){return st.done[i]===undefined;});}
      else if(st.auto.length){st.auto.forEach(function(i){st.done[i]=st.next++;});st.auto=[];}
      else{hint('Nothing to commit yet. Press <b>S</b> or run Automatic Segmentation first.');return;}
      st.cur=[];st.prompts=[];tools.setMode('pos');draw();
      hint(objects(objectCount(st.done))+' in <b>committed_objects</b>. Press <b>N</b> to save the result and go to the next image.');
    }
    function clear(){st.prompts=[];st.cur=[];tools.setMode('pos');draw();hint('Prompts and the current object are cleared.');}
    function reset(){saved=IMAGES.map(function(){return null;});st.flags={};continueEl.checked=true;session=null;setPrompts();st.done={};st.next=0;tools.setMode('pos');draw();hint('Start here: click <b>Annotate Images</b>.');}
    function draw(){
      cover.style.display=session?'none':'';
      Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){var act=b.getAttribute('data-act');b.disabled=act==='start'?!!session:act==='reset'?false:!session||(act==='previous'&&!session.open);});
      continueEl.disabled=!!session;continueEl.parentNode.classList.toggle('off',!!session);
      title.textContent=session?'Image '+(session.open+1)+'/'+IMAGES.length+': '+name(session.open):'Batch Navigation';
      files.innerHTML=IMAGES.map(function(cells,n){
        var r=saved[n], text=r?objects(objectCount(r))+' saved':'No result';
        return '<li class="'+(r?'saved':'')+(session&&session.open===n?' open':'')+'"><b>'+name(n)+'</b>'+text+'</li>';
      }).join('');
      Array.prototype.forEach.call(tasks,function(li){li.className=st.flags[li.getAttribute('data-flag')]?'ok':'';});
      if(session)nodes.forEach(function(u,i){
        var done=st.done[i]!==undefined, cur=st.cur.indexOf(i)>=0, found=st.auto.indexOf(i);
        u.setAttribute('class','cell'+(done?' done':cur?' current':found>=0?' auto':''));
        u.style.fill=done?PAL[st.done[i]%PAL.length]:found>=0&&!cur?PAL[(st.next+found)%PAL.length]:'';
      });
      empty(gP);st.prompts.forEach(function(p){gP.appendChild(promptNode(p));});
    }
    st.mode='pos';st.tool='point';
    var acts={start:start,next:next,previous:previous,close:close,seg:segment,commit:commit,toggle:tools.toggle,clear:clear,auto:auto,reset:reset};
    Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){b.addEventListener('click',function(){lastDemo=api;acts[b.getAttribute('data-act')]();});});
    api.key=function(ev){
      var k=ev.key.toLowerCase(), act={s:'seg',t:'toggle',c:ev.shiftKey?'clear':'commit',n:ev.shiftKey?'previous':'next'}[k];
      if(!act)return;
      if(!session)hint('Click <b>Annotate Images</b> first.');else acts[act]();
    };
    reset();demos.push(api);
  })();

  /* A click does not focus a cell, so it does not get the focus frame. The Tab key still focuses it. */
  Array.prototype.forEach.call(document.querySelectorAll('svg.stage, svg.vol'),function(svg){
    svg.addEventListener('mousedown',function(ev){ev.preventDefault();if(document.activeElement&&svg.contains(document.activeElement))document.activeElement.blur();});
  });

  document.addEventListener('keydown',function(ev){
    if(ev.ctrlKey||ev.metaKey||ev.altKey)return;
    var t=ev.target.tagName, ty=ev.target.type;if(t==='TEXTAREA'||t==='SELECT'||(t==='INPUT'&&ty!=='radio'&&ty!=='checkbox'&&ty!=='range'))return;
    function onScreen(x){if(x.root.offsetParent===null)return false;var r=x.root.getBoundingClientRect();return r.bottom>60&&r.top<window.innerHeight-40;}
    var d=lastDemo&&onScreen(lastDemo)?lastDemo:demos.filter(onScreen)[0];
    if(d)d.key(ev);
  });

  /* install configurator */
  var MICROMAMBA='micromamba create -n sam2 -c conda-forge "micro_sam>=2"';
  function C(s){return '<span class="c"># '+s+'</span>';}
  function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
  function build(){
    var hw=document.querySelector('input[name=hw]:checked').value, how=document.querySelector('input[name=how]:checked').value, L=[], note='';
    if(how==='micromamba'){
      L=[C('1. Create a fresh environment (not in base)'),esc(MICROMAMBA),'',C('2. Activate it'),'micromamba activate sam2','',C('3. Check the installation'),'micro_sam info','',C('4. Start napari'),'napari'];
      note='<b>Before you start:</b> Install <a href="https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html">micromamba</a>. '+(hw==='mac'?'':'If you have an NVIDIA GPU, the command also installs PyTorch for it. If <code>micro_sam info</code> does not find the GPU, see <a href="#12-i-have-an-nvidia-gpu-but-micro_sam-runs-on-the-cpu">the FAQ</a>.');
    }else if(how==='pip'){
      L=[C('1. Create a Python 3.12 environment, here with uv'),'uv venv --python 3.12',hw==='win'?'.venv\\Scripts\\activate':'source .venv/bin/activate',''];
      if(hw==='win')L.push(C('2. Only with an NVIDIA GPU: install PyTorch first'),'uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130','',C('3. Install µSAM2 with the annotation tools'),'uv pip install "micro_sam[all]"','',C('4. Check the installation and start napari'),'micro_sam info','napari');
      else L.push(C('2. Install µSAM2 with the annotation tools'),'uv pip install "micro_sam[all]"','',C('3. Check the installation and start napari'),'micro_sam info','napari');
      note=(hw==='mac'?'<b>Note:</b> On an Intel Mac, use micromamba instead of pip.':hw==='linux'?'<b>Note:</b> Older NVIDIA GPUs such as the V100 need PyTorch from the cu126 index. Install it before micro_sam.':'<b>Note:</b> Skip step 2 if you do not have an NVIDIA GPU. The PyTorch command needs a driver that supports CUDA 13. For older GPUs such as the V100, use cu126 instead of cu130.')+' On a server without a display, install <code>micro_sam</code> instead of <code>micro_sam[all]</code>.';
    }else{
      L=[C('1. Get the code'),'git clone https://github.com/computational-cell-analytics/micro-sam','cd micro-sam','',C('2. Create and activate the environment'),'micromamba env create -f environment.yaml','micromamba activate sam2','',C('3. Install micro_sam in editable mode'),'pip install --no-deps -e .','',C('4. Start napari'),'napari'];
      note='<b>For developers and testers.</b> This installs the latest version from GitHub. You can change the code without a new installation.';
    }
    $('cmd').innerHTML=L.join('\n');$('cfg-note').innerHTML=note;
    $('term-title').textContent=how==='micromamba'?'Terminal, micromamba':how==='pip'?'Terminal, pip':'Terminal, from source';
  }
  $('cfg').addEventListener('change',build);build();

  /* tracking playground. It follows the rules of the tracking annotator. */
  (function(){
    var root=$('play-trk'), svg=$('trk-svg'), gC=root.querySelector('.g-cells'), gP=root.querySelector('.g-prompts'), gL=$('trk-lineage'), fr=$('frame'), hintEl=root.querySelector('.hint');
    var applyEl=root.querySelector('.apply'), trackEl=$('trk-track'), framesEl=$('trk-frames'), idsEl=$('trk-ids'), stateEl=$('trk-state'), dbtns=$('dsteps').querySelectorAll('button'), tasks=root.querySelectorAll('.tasks li');
    var N=8, LAST=N-1, SPLIT=3, HEIGHT=290, image=microscope(svg,gC,HEIGHT), api={root:root,visible:false}, st={flags:{}};
    /* The cells: 0 divides into 1 and 2, and 3 does not divide. */
    var FRAMES=[[0,SPLIT],[SPLIT+1,LAST],[SPLIT+1,LAST],[0,LAST]], ALL=[0,1,2,3], shapes={};
    function fx(t){return 70+t*60;}
    function hint(x){hintEl.innerHTML=x;}
    function alive(c,t){return t>=FRAMES[c][0]&&t<=FRAMES[c][1];}
    function geo(c,t){
      if(c===0)return {x:80+t*55,y:100,s:.19+(t===SPLIT?.02:0),r:20+t*12};
      if(c===3)return {x:440-t*32,y:238,s:.165,r:-15-t*9};
      var d=t-SPLIT,sg=c===1?-1:1;return {x:235+d*42,y:100+sg*(24+d*9),s:.13,r:c===1?40+d*10:200-d*10};
    }
    /* The cell is round while it divides. */
    function shape(c,t){
      var form=c===0?(t===SPLIT?{rough:.25}:{long:.25,arms:1,drift:t*.6}):c===3?{long:.3,arms:1,drift:t*.5}:{long:t===SPLIT+1?0:.2,rough:t===SPLIT+1?.4:1,drift:t*.6}, key=c+'-'+t;
      return shapes[key]=shapes[key]||outline([71,75,77,84][c],form);
    }
    function colour(id){return PAL[(id-1)%PAL.length];}
    function frames(){var a=[];for(var t=0;t<N;t++)a.push({});return a;}
    function newTracks(){st.lineage={1:[]};st.id=1;st.state='track';st.prompts=[];st.selected=null;st.cur=frames();}
    function reset(){
      st.t=0;st.tool=st.tool||'point';st.mode='pos';st.leak=false;newTracks();
      st.done=frames();st.committed=[];st.offset=0;st.auto=frames();st.autoLineage=null;st.layer='cur';
      tools.setMode('pos');draw();hint(start());
    }
    function start(){return 'Start here: in frame t0, click a cell, then press <b>S</b>.';}
    /* The menu entries that do not fit this frame. */
    function wrongId(){var end=divisionOf(st.id);return st.lineage[st.id].length>0&&end!==null&&st.t>end;}
    function wrongState(){return st.state==='division'&&(wrongId()||motherOf(st.id)!==undefined);}
    function advice(){
      if(!wrongId()&&!wrongState())return '';
      var free=(st.lineage[st.id]||[]).filter(function(i){return !count(i,0,LAST);}), set=[];
      if(wrongState())set.push('Track State back to <b>track</b>');
      if(wrongId())set.push('Track ID to <b>'+(free.length?free:st.lineage[st.id]).join('</b> or <b>')+'</b>');
      return (wrongId()?'Track '+st.id+' ends at its division in t'+divisionOf(st.id)+'. ':'Track State is still on <b>division</b>, so this prompt marks another division. ')+'Set '+set.join(' and ')+', then press <b>S</b>.';
    }
    function goal(){return advice()?advice():st.state==='division'?'Press <b>S</b> to mark the division of track '+st.id+'.':applyEl.checked?'Press <b>S</b> to track the cell as track '+st.id+'.':'Press <b>S</b> to segment this frame, or tick <b>Apply to All Frames</b> first.';}

    var tools=promptTools({root:root,svg:svg,st:st,api:api,hint:hint,draw:draw,height:HEIGHT,z:function(){return st.t;},where:function(){return ' in frame t'+st.t;},goal:goal,dropMask:function(){},
      added:function(p){p.id=st.id;p.state=st.state;st.selected=p;},
      selected:function(){return st.selected&&st.selected.z===st.t?st.selected:null;},
      cells:function(){return ALL.filter(function(c){return alive(c,st.t);}).map(function(c){var g=geo(c,st.t);return {i:c,x:g.x,y:g.y,done:st.done[st.t][c],inside:function(x,y){return inOutline(shape(c,st.t),g.x,g.y,g.s,g.r,x,y);}};});}});

    /* The last prompt stays selected until the next segmentation, so the menus also change it. */
    function setProperty(name,value){
      var p=st.selected&&st.selected.z===st.t?st.selected:null;st[name]=value;
      if(p)p[name]=value;else st.selected=null;
      /* A daughter does not divide here, so its other prompts change back too. */
      if(motherOf(st.id)!==undefined&&st.state==='track')st.prompts.forEach(function(q){if(q.id===st.id)q.state='track';});
      draw();
      hint((p?'This prompt and the next prompts have ':'The next prompts have ')+'<b>'+(name==='id'?'Track ID '+value:'Track State '+value)+'</b>.'+' '+(p?goal():advice()));
    }
    function count(id,from,to){var k=0;for(var t=from;t<=to;t++)k+=ALL.filter(function(c){return st.cur[t][c]===id;}).length;return k;}
    function erase(id,from,to){for(var t=from;t<=to;t++)ALL.forEach(function(c){if(st.cur[t][c]===id)delete st.cur[t][c];});}
    function divisionOf(id){var f=st.prompts.filter(function(p){return p.id===id&&p.state==='division';}).map(function(p){return p.z;});return f.length?Math.min.apply(null,f):null;}
    function motherOf(id){return Object.keys(st.lineage).map(Number).filter(function(m){return st.lineage[m].indexOf(id)>=0;})[0];}
    function split(id){
      if(st.lineage[id].length)return false;
      var next=Math.max.apply(null,Object.keys(st.lineage).map(Number))+1;
      st.lineage[id]=[next,next+1];st.lineage[next]=[];st.lineage[next+1]=[];return true;
    }
    function isStop(ps){return ps.length===1&&ps[0].kind==='point'&&ps[0].type==='neg';}
    function positive(p){return p.kind==='box'||p.type==='pos';}
    function select(ps){return tools.resolve(ps,function(){return false;});}
    function targets(r){return r.targets.map(function(t){return t.c;});}

    function segmentFrame(id,end){
      var ps=st.prompts.filter(function(p){return p.id===id&&p.z===st.t;});
      if(end!==null&&st.t>end){hint('Track '+id+' ends at its division in frame t'+end+'. Select another <b>Track ID</b> to segment frame t'+st.t+'.');return;}
      if(!ps.length){hint('Track '+id+' has no prompt in frame t'+st.t+'. Add a prompt first, or check the <b>Track ID</b>.');return;}
      if(!ps.some(positive)){hint('Negative prompts alone cannot segment an object. Add a positive prompt.');return;}
      var r=select(ps), hit=targets(r);
      if(!hit.length){hint('No object found. Positive prompts belong on the cell, negative prompts next to it.');return;}
      erase(id,st.t,st.t);hit.forEach(function(c){st.cur[st.t][c]=id;});st.layer='cur';draw();
      hint(r.note+'Only frame t'+st.t+' is segmented, because Apply to All Frames is off. Tick <b>Apply to All Frames</b> and press <b>S</b> again to track the cell.');
    }
    function segment(){
      if(st.prompts.length&&advice()){hint(advice());return;}
      var id=st.id, end=divisionOf(id);
      st.selected=null;
      if(!st.prompts.length){hint('Add a prompt first: click, drag a box or scribble on a cell.');return;}
      if(!applyEl.checked){segmentFrame(id,end);return;}
      /* The track exists already: the division only cuts it and adds the daughters. */
      if(end!==null&&count(id,0,end)){
        st.state='track';erase(id,end+1,LAST);var added=split(id), d=st.lineage[id];draw();
        if(added)st.flags.division=1;
        hint(added?'Track '+id+' now ends at its division in t'+end+', and the menu has the new ids '+d[0]+' and '+d[1]+'. Go to <b>t'+Math.min(end+1,LAST)+'</b>, set Track ID to <b>'+d[0]+'</b>, click one daughter and press <b>S</b>.'
          :'Track '+id+' ends at its division in frame t'+end+'. Select a daughter track (<b>'+d.join('</b> or <b>')+'</b>) to continue.');
        return;
      }
      /* A division marker is not a prompt for the tracking. */
      var by={}, stops=[], note='';
      st.prompts.forEach(function(p){if(p.id===id&&p.state!=='division')(by[p.z]=by[p.z]||[]).push(p);});
      Object.keys(by).forEach(function(t){if(isStop(by[t])){stops.push(+t);delete by[t];}});
      var prompted=Object.keys(by).map(Number), first=Math.min.apply(null,prompted), after=stops.filter(function(t){return t>Math.max.apply(null,prompted);}), last=LAST;
      if(end!==null){split(id);st.state='track';}
      if(!prompted.length){draw();hint('Track '+id+' has no '+(stops.length?'positive prompt':end===null?'prompt':'prompt besides the division')+'. Add a prompt, or check the <b>Track ID</b>.');return;}
      if(!prompted.some(function(t){return by[t].some(positive);})){hint('Negative prompts alone cannot track an object. Add a positive prompt.');return;}
      if(after.length)last=Math.min.apply(null,after)-1;
      if(end!==null)last=Math.min(last,end);
      /* Follow the cell forward from frame to frame. After the division, the mask stays on one daughter only. */
      var here=[], path={}, found=[];
      for(var t=first;t<=last;t++){
        here=here.map(function(c){return t===SPLIT+1&&c===0?1:c;});
        if(by[t]){
          var r=select(by[t]);if(r.targets.length)here=targets(r);
          note=note||r.note;here=here.filter(function(c){return !r.neg[c];});
        }
        if(here.length){path[t]=here.slice();found.push(t);}
      }
      var mother=motherOf(id), begin=mother===undefined?null:divisionOf(mother);
      if(begin!==null)found=found.filter(function(t){return t>begin;});
      if(!found.length){hint('The tracking found no object. Positive prompts belong on the cell, negative prompts next to it.');return;}
      erase(id,0,LAST);found.forEach(function(t){path[t].forEach(function(c){st.cur[t][c]=id;});});
      st.layer='cur';
      if(count(id,0,LAST)&&st.committed.length)st.flags.second=1;
      if(after.length)st.flags.stop=1;
      draw();
      var range='from t'+found[0]+' to t'+found[found.length-1], lostOne=path[SPLIT+1]&&path[SPLIT]&&path[SPLIT].indexOf(0)>=0&&last>SPLIT;
      if(after.length){hint(note+'Track '+id+' goes '+range+'. The single negative point in t'+(last+1)+' ends it.');return;}
      if(lostOne){hint(note+'Track '+id+' goes '+range+', but the cell divides after t'+SPLIT+' and the mask follows only one daughter. Go to <b>t'+SPLIT+'</b>, click the cell, set Track State to <b>division</b> and press <b>S</b>.');return;}
      var sister=mother===undefined?[]:st.lineage[mother].filter(function(i){return i!==id&&!count(i,0,LAST);});
      hint(note+'Track '+id+' goes '+range+'. '+(sister.length?'Now go to <b>t'+(begin+1)+'</b>, set Track ID to <b>'+sister[0]+'</b>, click the <b>other daughter</b> and press <b>S</b>.':'Move through the frames to check, then press <b>C</b>.'));
    }
    function commit(){
      var auto=st.layer==='auto', from=auto?st.auto:st.cur, lineage=auto?st.autoLineage:st.lineage, offset=st.offset, ids=[];
      from.forEach(function(f,t){ALL.forEach(function(c){if(!f[c]||st.done[t][c])return;var id=f[c]+offset;st.done[t][c]=id;if(ids.indexOf(id)<0)ids.push(id);});});
      if(!ids.length){hint('Nothing to commit yet. Press <b>S</b> to segment first.');return;}
      ids.sort(function(a,b){return a-b;});
      var moved={};ids.forEach(function(id){moved[id]=((lineage||{})[id-offset]||[]).map(function(d){return d+offset;}).filter(function(d){return ids.indexOf(d)>=0;});});
      st.committed.push(moved);st.offset=Math.max.apply(null,ids);
      if(auto){st.auto=frames();if(lineage)st.flags.auto=1;st.layer='cur';}else{newTracks();tools.setMode('pos');}
      draw();
      var left=st.done.some(function(f,t){return ALL.some(function(c){return alive(c,t)&&!f[c];});}), parents=ids.filter(function(id){return moved[id].length;});
      hint('Committed '+(ids.length===1?'track '+ids[0]:'tracks '+ids.join(', '))+(parents.length?', and track '+parents[0]+' divides into '+moved[parents[0]].join(' and '):'')+'. '+(left?'The menu starts again with Track ID 1. Go to <b>t0</b> and track the next cell.':'All cells are tracked. In napari, the result is now in the <b>tracks</b> layer, ready for export.'));
    }
    function clear(){
      var all=applyEl.checked;
      if(all)newTracks();
      else{st.prompts=st.prompts.filter(function(p){return p.z!==st.t;});st.cur[st.t]={};st.selected=null;}
      draw();hint(all?start():'Frame t'+st.t+' is cleared. Tick <b>Apply to All Frames</b> to clear all frames.');
    }
    function autotrack(){
      var track=trackEl.checked, all=framesEl.checked;
      if(track&&st.committed.length){hint('Automatic tracking only works before the first commit. Press <b>Reset</b> to start again.');return;}
      var next=0;
      if(!track&&!all)st.auto[st.t]={};else st.auto=frames();
      for(var t=0;t<N;t++){
        if(!track&&!all&&t!==st.t)continue;
        ALL.forEach(function(c){if(alive(c,t))st.auto[t][c]=track?[1,2,3,4][c]:++next;});
      }
      st.autoLineage=track?{1:[2,3],2:[],3:[],4:[]}:null;st.layer='auto';draw();
      hint(track?'Automatic Tracking segmented all frames and linked the cells, including the division. Move through the frames to check, then press <b>C</b>.'
        :all?'Each frame is segmented on its own, so a cell gets a new id in every frame. Tick <b>Track Timeseries</b> to link the cells.'
        :'Only frame t'+st.t+' is segmented. Tick <b>Track Timeseries</b> to track the cells through all frames.');
    }

    /* The first step that is not done. It is only a suggestion, all actions are always available. */
    function step(){
      if(st.committed.some(function(l){return Object.keys(l).some(function(id){return l[id].length;});}))return -1;
      var mother=st.cur.slice(0,SPLIT+1).map(function(f){return f[0];}).filter(Boolean)[0];
      if(!mother)return 0;
      var d=st.lineage[mother]||[];
      if(!d.length)return 1;
      return 2+d.filter(function(id){return count(id,0,LAST);}).length;
    }
    function drawLineage(){
      var items=[];
      function add(fs,parents,shift,faint){
        var by={};fs.forEach(function(f,t){ALL.forEach(function(c){if(f[c]){var a=by[f[c]]=by[f[c]]||[];if(a.indexOf(t)<0)a.push(t);}});});
        var ids=Object.keys(by).map(Number), placed={};
        function item(id){return {id:id,label:id,colour:colour(id+shift),frames:by[id],faint:faint,to:[]};}
        /* The daughters are above and below their mother. */
        function tree(id){
          if(placed[id]||!by[id])return null;placed[id]=1;
          var d=(parents[id]||[]), me=item(id), up=d[0]&&tree(d[0]);items.push(me);var down=d[1]&&tree(d[1]);
          if(up)me.to.push(up);if(down)me.to.push(down);return me;
        }
        ids.filter(function(id){return !ids.some(function(m){return (parents[m]||[]).indexOf(id)>=0;});}).forEach(tree);
      }
      var parents={};st.committed.forEach(function(l){Object.keys(l).forEach(function(id){parents[id]=l[id];});});
      add(st.done,parents,0,false);add(st.cur,st.lineage,st.offset,false);
      if(st.auto.some(function(f){return Object.keys(f).length;}))add(st.auto,st.autoLineage||{},st.offset,true);
      /* Objects of a single frame share the rows. */
      var rows=[];
      items.forEach(function(o){
        var single=o.frames.length===1&&!o.to.length, r=-1;
        if(single)rows.forEach(function(row,k){if(r<0&&row.single&&row.used.indexOf(o.frames[0])<0)r=k;});
        if(r<0){rows.push({single:single,used:[]});r=rows.length-1;}
        rows[r].used=rows[r].used.concat(o.frames);o.row=r;o.alone=single;
      });
      var top=HEIGHT+24, gap=Math.min(26,104/Math.max(1,rows.length-1)), y0=top+(104-gap*(rows.length-1))/2;
      items.forEach(function(o){o.y=y0+o.row*gap;});
      function text(s,x,y,c,anchor){var n=el('text',{x:x,y:y,fill:c,'text-anchor':anchor||'middle'});n.textContent=s;gL.appendChild(n);return n;}
      items.forEach(function(o){
        var last=o.frames[o.frames.length-1];
        o.to.forEach(function(d){var a=fx(last),b=fx(d.frames[0]),m=(a+b)/2;gL.appendChild(el('path',{d:'M'+a+' '+o.y+'C'+m+' '+o.y+' '+m+' '+d.y+' '+b+' '+d.y,stroke:d.colour,'stroke-width':4,fill:'none',opacity:o.faint?.55:1}));});
        o.frames.forEach(function(t,k){
          if(k&&o.frames[k-1]===t-1)gL.appendChild(el('path',{d:'M'+fx(t-1)+' '+o.y+'H'+fx(t),stroke:o.colour,'stroke-width':4,'stroke-linecap':'round',opacity:o.faint?.55:1}));
          else if(!o.frames.some(function(f){return f===t+1;}))gL.appendChild(el('circle',{cx:fx(t),cy:o.y,r:5,fill:o.colour,opacity:o.faint?.55:1}));
        });
        if(o.alone&&items.length>6)return;
        if(o.frames[0]===0)text('id '+o.label,fx(0)-12,o.y+5,'#221D33','end');else if(last===LAST)text('id '+o.label,fx(LAST)+12,o.y+5,'#221D33','start');else text('id '+o.label,fx(o.frames[0]),o.y-8,'#221D33');
      });
      items.forEach(function(o){if(o.to.length)gL.appendChild(el('circle',{cx:fx(o.frames[o.frames.length-1]),cy:o.y,r:7,fill:'#FBF2E9',stroke:o.colour,'stroke-width':4}));});
      if(!items.length)text('Your tracks appear here, one line for each Track ID.',280,HEIGHT+80,'#4A4559');
      for(var i=0;i<N;i++)text('t'+i,fx(i),HEIGHT+152,'#4A4559');
      gL.appendChild(el('line',{x1:fx(st.t),x2:fx(st.t),y1:HEIGHT+12,y2:HEIGHT+138,stroke:'#221D33','stroke-width':1.5,'stroke-dasharray':'4 3'}));
    }
    function draw(){
      var t=st.t;empty(gC);empty(gP);empty(gL);empty(image);
      $('trk-frame').textContent='Frame t'+t;
      ALL.forEach(function(c){
        if(!alive(c,t))return;
        var g=geo(c,t), place='translate('+g.x+' '+g.y+') rotate('+g.r+') scale('+g.s+')', done=st.done[t][c], cur=!done&&st.cur[t][c], auto=!done&&!cur&&st.auto[t][c], id=done||cur||auto;
        paintCell(image,shape(c,t),place,c+1,{dividing:c===0&&t===SPLIT?90-g.r:0});
        var u=el('polygon',{points:points(shape(c,t)),transform:place,'class':'cell'+(done?' done':cur?' current':auto?' auto':''),'data-i':c,tabindex:'0',role:'button','aria-label':'Cell '+(c+1)+' in frame t'+t});
        if(id){u.style.fill=colour(done||id+st.offset);if(cur)u.style.fillOpacity=.5;}
        u.addEventListener('keydown',function(ev){if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();lastDemo=api;tools.addPoint(g.x,g.y,c);}});
        gC.appendChild(u);
        if(id){
          var side=c===1||c===2, name=el('text',{x:side?g.x+40:g.x,y:side?g.y+5:c===0?g.y+66:g.y-46,'text-anchor':side?'start':'middle','font-family':'Arial, Helvetica, sans-serif','font-size':15,'font-weight':'bold',fill:'#221D33','pointer-events':'none'});
          name.textContent='id '+id;gP.appendChild(name);
        }
      });
      st.prompts.forEach(function(p){if(p.z===t)gP.appendChild(promptNode(p));});
      drawLineage();
      /* The menus */
      empty(idsEl);
      Object.keys(st.lineage).forEach(function(id){
        var label=document.createElement('label'), input=document.createElement('input'), span=document.createElement('span');
        input.type='radio';input.name='trk-id';input.value=id;input.checked=+id===st.id;span.textContent=id;
        input.addEventListener('change',function(){lastDemo=api;setProperty('id',+id);var again=idsEl.querySelector('input:checked');if(again)again.focus({preventScroll:true});});
        label.appendChild(input);label.appendChild(span);idsEl.appendChild(label);
      });
      root.querySelector('input[name=trk-state][value='+st.state+']').checked=true;
      stateEl.classList.toggle('look',wrongState());idsEl.classList.toggle('look',wrongId());
      framesEl.disabled=trackEl.checked;framesEl.parentNode.classList.toggle('off',trackEl.checked);
      var s=step();Array.prototype.forEach.call(dbtns,function(b,i){b.className=i===s?'on':'';});
      Array.prototype.forEach.call(tasks,function(li){li.className=st.flags[li.getAttribute('data-flag')]?'ok':'';});
      fr.value=t;root.querySelector('[data-act=prev]').disabled=t===0;root.querySelector('[data-act=next]').disabled=t===LAST;
    }
    function go(t){st.t=Math.max(0,Math.min(LAST,t));draw();}

    var acts={seg:segment,commit:commit,toggle:tools.toggle,clear:clear,reset:reset,auto:autotrack,prev:function(){go(st.t-1);},next:function(){go(st.t+1);}};
    Array.prototype.forEach.call(root.querySelectorAll('[data-act]'),function(b){b.addEventListener('click',function(){lastDemo=api;acts[b.getAttribute('data-act')]();});});
    fr.addEventListener('input',function(){lastDemo=api;go(+fr.value);});
    applyEl.addEventListener('change',function(){lastDemo=api;hint('Apply to All Frames is '+(applyEl.checked?'on: <b>S</b> tracks the cell through the timeseries.':'off: <b>S</b> segments only the current frame.'));});
    [trackEl,framesEl].forEach(function(box){box.addEventListener('change',function(){lastDemo=api;draw();hint('Automatic Tracking now '+(trackEl.checked?'segments all frames and links the cells.':framesEl.checked?'segments all frames, but does not link the cells.':'segments only the current frame.'));});});
    Array.prototype.forEach.call(root.querySelectorAll('input[name=trk-state]'),function(r){r.addEventListener('change',function(){lastDemo=api;setProperty('state',r.value);});});
    Array.prototype.forEach.call(dbtns,function(b){b.addEventListener('click',function(){lastDemo=api;go(+b.getAttribute('data-f'));});});
    api.key=function(ev){var k=ev.key.toLowerCase();if(k==='s')segment();else if(k==='t')tools.toggle();else if(k==='c'){ev.shiftKey?clear():commit();}};
    if('IntersectionObserver' in window){new IntersectionObserver(function(e){api.visible=e[0].isIntersecting;},{threshold:.2}).observe(root);}else api.visible=true;
    demos.push(api);reset();
  })();

  /* classifiers */
  var CLS={
    obj:{q:'What kind of object is this? For example: which cell type.',need:'An image and an instance segmentation of it',get:'A class for every object, in the prediction layer'},
    pix:{q:'Which region is which? For example: cells and background, or tissue types.',need:'Only an image',get:'A class for every pixel, in the prediction layer'}
  };
  function showClassifier(which){
    var c=CLS[which];
    clsDemo.setMode(which);$('cf-q').textContent=c.q;$('cf-need').textContent=c.need;$('cf-get').textContent=c.get;
    $('sw-obj').setAttribute('aria-pressed',which==='obj');$('sw-pix').setAttribute('aria-pressed',which==='pix');
    Array.prototype.forEach.call(document.querySelectorAll('[data-classifier]'),function(row){row.hidden=row.getAttribute('data-classifier')!==which;});
  }
  $('sw-obj').onclick=function(){showClassifier('obj');};
  $('sw-pix').onclick=function(){showClassifier('pix');};
  showClassifier('obj');
  var dlg=$('zoom');
  $('zoom-close').onclick=function(){if(dlg.close)dlg.close();else dlg.removeAttribute('open');};
  dlg.addEventListener('click',function(ev){if(ev.target===dlg&&dlg.close)dlg.close();});

  /* The figure on the start page: a prompt on a cell, the hippo chews a copy of the cell with its prompt, then the mask appears. */
  (function(){
    var svg=$('hero-stage'), input=svg.querySelector('.hf-in'), output=svg.querySelector('.hf-out'), gFlight=svg.querySelector('.hf-flight'), setMouth=window.getMouth(svg);
    var FIELD=[[92,84,.24,10,{long:.25,arms:1}],[238,70,.2,140,{rough:.7}],[338,150,.21,-70,{long:.3,arms:1}],[178,190,.23,-35,{long:.35,arms:2}],[62,242,.19,80,{rough:.6}],
      [296,272,.22,0,{arms:1}],[168,322,.2,-15,{long:.2,rough:1.2}],[320,388,.2,20,{long:.35,arms:1}],[70,384,.22,-50,{long:.2,arms:1}]];
    var ORDER=[3,1,5,0,7,4,2,6,8], KIND=['box','box','point','point','scribble','scribble','box','point','scribble'], SCALE=.4, MOUTH=[229,116], isStill=matchMedia('(prefers-reduced-motion: reduce)').matches;
    var queue=[], prompted=[], cells=[], isVisible=true, last=[290,410];
    var photos=[microscope(input,null,440,390),microscope(output,null,440,390)], gPrompts=el('g',{'pointer-events':'none'}), gMasks=el('g',{'clip-path':'url(#image-440)'});
    var shapes=FIELD.map(function(c,i){return outline(203+i*7,c[4]);}), mouse=el('path',{d:'M0 0V17L4.2 13.2L7 19.4L10 18L7.2 12H13Z',fill:'#221D33',stroke:'#FBF2E9','stroke-width':1.4,'stroke-linejoin':'round',opacity:0});
    function place(i){var c=FIELD[i];return 'translate('+c[0]+' '+c[1]+') rotate('+c[3]+') scale('+c[2]+')';}

    FIELD.forEach(function(c,i){
      photos.forEach(function(g){paintCell(g,shapes[i],place(i),i+20);});
      var hit=el('polygon',{points:points(shapes[i]),transform:place(i),'class':'hf-cell'});
      hit.addEventListener('click',function(){if(!prompted[i]&&!isStill){addPrompt(i,'point')(1);queue.push(i);}});
      input.appendChild(hit);cells.push(photos[0].lastChild);
    });
    input.appendChild(gPrompts);output.appendChild(gMasks);svg.appendChild(mouse);

    function pause(ms){return new Promise(function(done){setTimeout(done,ms);});}
    function move(node,frames,ms,easing){return node.animate(frames,{duration:ms,easing:easing||'ease-in-out',fill:'forwards'}).finished;}
    function at(i){return [4+FIELD[i][0]*SCALE,22+FIELD[i][1]*SCALE];}
    function tween(ms,draw){
      return new Promise(function(done){
        var start=performance.now();
        requestAnimationFrame(function step(now){
          var t=Math.max(0,Math.min(1,(now-start)/ms));draw(t*t*(3-2*t));
          if(t<1)requestAnimationFrame(step);else done();
        });
      });
    }
    function inField(i,p){var c=FIELD[i], a=c[3]*Math.PI/180;return [c[0]+c[2]*(p[0]*Math.cos(a)-p[1]*Math.sin(a)),c[1]+c[2]*(p[0]*Math.sin(a)+p[1]*Math.cos(a))];}
    /* The positions of the mouse for the prompt. */
    function stroke(i,kind){
      if(kind==='point')return [FIELD[i].slice(0,2)];
      var pts=shapes[i].map(function(p){return inField(i,p);}), line=[], k;
      if(kind==='box'){
        var xs=pts.map(function(p){return p[0];}), ys=pts.map(function(p){return p[1];});
        return [[Math.max(8,Math.min.apply(null,xs)-9),Math.max(8,Math.min.apply(null,ys)-9)],[Math.min(382,Math.max.apply(null,xs)+9),Math.min(432,Math.max.apply(null,ys)+9)]];
      }
      for(k=0;k<=40;k++)line.push(inField(i,[-115+k*5.75,55*Math.sin(k/40*9.4)]));
      return line;
    }
    /* Add a prompt. The function that it returns draws the prompt up to the part t and returns the position of the mouse. */
    function addPrompt(i,kind){
      var line=stroke(i,kind), a=line[0], node;
      if(kind==='box'){
        node=prompted[i]=el('rect',{});gPrompts.appendChild(node);
        return function(t){
          var x=a[0]+(line[1][0]-a[0])*t, y=a[1]+(line[1][1]-a[1])*t, box=boxAttr(a[0],a[1],x,y);
          for(var k in box)node.setAttribute(k,box[k]);
          node.setAttribute('stroke-width',4);node.setAttribute('stroke-dasharray','14 9');return [x,y];
        };
      }
      if(kind==='scribble'){
        node=prompted[i]=scribbleNode(line,'pos');node.setAttribute('stroke-width',10);gPrompts.appendChild(node);
        return function(t){var part=line.slice(0,Math.max(2,Math.round(t*line.length)));node.setAttribute('d',pathD(part));return part[part.length-1];};
      }
      node=prompted[i]=promptNode({kind:'point',type:'pos',x:a[0],y:a[1]});gPrompts.appendChild(node);
      Array.prototype.forEach.call(node.children,function(n){n.setAttribute('transform','scale(1.7)');});
      if(!isStill)node.appendChild(el('circle',{fill:'none',stroke:'#4A9E80','stroke-width':5,opacity:0})).animate([{r:'14px',opacity:.9},{r:'52px',opacity:0}],{duration:500,easing:'ease-out'});
      return function(){return a;};
    }
    function addMask(i){
      var mask=el('polygon',{points:points(shapes[i]),transform:place(i),'class':'hf-mask',fill:PAL[i%PAL.length]});
      gMasks.appendChild(mask);
      if(!isStill)mask.animate([{fillOpacity:0},{fillOpacity:.95,offset:.5},{fillOpacity:.62}],{duration:500});
    }
    function clear(){empty(gPrompts);empty(gMasks);prompted=[];}
    function setMouse(p){last=p;mouse.setAttribute('transform','translate('+(4+p[0]*SCALE)+' '+(22+p[1]*SCALE)+')');}
    async function prompt(i){
      var from=last, to=stroke(i,KIND[i])[0];
      mouse.setAttribute('opacity',1);
      await tween(600,function(t){setMouse([from[0]+(to[0]-from[0])*t,from[1]+(to[1]-from[1])*t]);});
      if(prompted[i])return;
      var draw=addPrompt(i,KIND[i]);
      if(KIND[i]!=='point')await tween(KIND[i]==='box'?550:750,function(t){setMouse(draw(t));});
      await pause(200);
    }
    /* A copy of the cell and its prompt flies into the mouth. */
    async function eat(i){
      var from=at(i), bite=el('g',{}), pair=el('g',{transform:'translate('+(-FIELD[i][0])+' '+(-FIELD[i][1])+')'}), middle=(from[1]+MOUTH[1])/2-8;
      pair.appendChild(cells[i].cloneNode(true));pair.appendChild(prompted[i].cloneNode(true));bite.appendChild(pair);gFlight.appendChild(bite);
      function spot(x,y,s){return 'translate('+x+'px,'+y+'px) scale('+s+')';}
      mouth(0,1,500);
      await move(bite,[{transform:spot(from[0],from[1],SCALE)},{transform:spot((from[0]+MOUTH[0])/2,middle,SCALE*1.1)},{transform:spot(MOUTH[0],MOUTH[1],SCALE*.42)}],650);
      await mouth(1,0,190);
      for(var n=0;n<2;n++){await mouth(0,.55,170);await mouth(.55,0,170);}
      bite.remove();
      addMask(i);
      await pause(450);
    }
    function mouth(from,to,ms){return tween(ms,function(t){setMouth(from+(to-from)*t);});}
    async function play(){
      while(true){
        if(!isVisible){await pause(300);continue;}
        var i=queue.shift();
        if(i===undefined){
          i=ORDER.filter(function(k){return !prompted[k];})[0];
          if(i===undefined){mouse.setAttribute('opacity',0);await pause(3000);clear();continue;}
          await prompt(i);
          if(queue.indexOf(i)>=0)queue.splice(queue.indexOf(i),1);
        }else mouse.setAttribute('opacity',0);
        await eat(i);
      }
    }
    if(isStill){ORDER.forEach(function(i){addPrompt(i,KIND[i])(1);addMask(i);});return;}
    if('IntersectionObserver' in window)new IntersectionObserver(function(e){isVisible=e[0].isIntersecting;}).observe(svg);
    play();
  })();

  /* Steps with one screenshot each */
  Array.prototype.forEach.call(document.querySelectorAll('.stepper'),function(box){
    var buttons=box.querySelectorAll('.cls-steps button'), shot=box.querySelector('.shotbtn'), image=shot.querySelector('img'), nav=box.querySelectorAll('[data-step]'), step=0;
    function show(i){
      step=i;
      Array.prototype.forEach.call(buttons,function(b,j){b.setAttribute('aria-pressed',i===j?'true':'false');});
      var s=buttons[i].dataset;image.src=s.src;image.alt=s.alt;
      box.querySelector('.cap').textContent='Step '+(i+1)+' of '+buttons.length+'. '+s.caption;
      nav[0].disabled=i===0;nav[1].disabled=i===buttons.length-1;
    }
    Array.prototype.forEach.call(buttons,function(b,i){b.addEventListener('click',function(){show(i);});});
    Array.prototype.forEach.call(nav,function(b){b.addEventListener('click',function(){show(step+(+b.dataset.step));});});
    shot.addEventListener('click',function(){$('zoom-img').src=image.getAttribute('src').replace('.webp','-full.webp');$('zoom-img').alt=image.alt;dlg.showModal();});
  });

  /* Highlight a field in the screenshot of the widget */
  Array.prototype.forEach.call(document.querySelectorAll('.fieldmap'),function(box){
    var marks=box.querySelectorAll('.mk');
    Array.prototype.forEach.call(box.querySelectorAll('.bsteps li'),function(li,i){
      li.tabIndex=0;
      ['mouseenter','focus'].forEach(function(e){li.addEventListener(e,function(){marks[i].classList.add('on');});});
      ['mouseleave','blur'].forEach(function(e){li.addEventListener(e,function(){marks[i].classList.remove('on');});});
    });
  });
})();
