let dispose = () => {};
function mount() {
  dispose();
  const root = element.querySelector('.mr-editor');
  if (!root || !props.value) return;
  const data = JSON.parse(props.value), m = data.module, initial = data.original;
  const $ = selector => root.querySelector(selector);
  const safe = text => String(text).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const opt = (id, label, selected) => '<option value="'+safe(id)+'" '+(id==selected?'selected':'')+'>'+safe(label)+'</option>';
  const btn = (id,text,extra='') => '<button type="button" data-act="'+id+'" '+extra+'>'+text+'</button>';
  const row = (key,value) => '<div class="rowx between"><span>'+key+'</span><span class="number">'+value+'</span></div>';
  const notice = (html, tone='blue') => '<div class="notice '+tone+'">'+html+'</div>';
  const equal = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  const copy = obj => structuredClone(obj);
  const clamp = (x,min,max) => Math.max(min, Math.min(x,max));
  const round = x => Math.round(x*100)/100;
  const fields = data.labels, [W,H] = data.pageSize;
  const canBox = (m==='A'||m==='B') && Object.values(data.values).some(Array.isArray);
  let v = copy(data.values), past = [], future = [], lock = false, hide = false, drag = null;
  let scenes = [], selected, choices, record;
  const links = data.links, flagged = Object.keys({...data.alerts,...data.groundAlerts}).map(Number);
  const editedLink = m==='B' && links.find(({beam,pier})=>
    v['H1_'+beam]!==initial['H1_'+beam] || v['H2_'+pier]!==initial['H2_'+pier]);
  const defaultLink = links.find(x=>flagged.includes(x.beam)) || editedLink || links[0];
  const boxes = () => Object.keys(v).filter(k=>Array.isArray(v[k]));
  const preferred = 'pier'+defaultLink?.pier;
  let item = m==='A'?(v[preferred]?preferred:boxes()[0]):m==='B'?String(defaultLink?.beam):'0';
  const dirty = () => !equal(v,data.values);
  const link = () => links.find(x=>x.beam==item);
  const activeRow = () => data.candidates.find(x=>x.candidate_id==item);
  const currentName = key => {
    if (key.startsWith('symbol')) return 'Symbol '+v['number'+key.slice(6)]+' · '+v['direction'+key.slice(6)];
    if (key.startsWith('pier')) return 'Pier ROI '+v['id'+key.slice(4)];
    if (key.startsWith('level')) return 'Beam level';
    if (key.startsWith('beam')) return 'Tie beam';
    if (key.startsWith('ground')) return 'Ground cell';
    return 'Selection';
  };
  const ink = key => key.startsWith('symbol')?'#8345a8':/^(ground|beam)/.test(key)?'#008072':'#135eab';
  const field = (label,key,options=null,step='any') => {
    const html = options ? '<select data-key="'+key+'">'+(options.includes(v[key])?'':opt(v[key]??'','Select…',v[key]??''))+options.map(o=>opt(o,o,v[key])).join('')+'</select>' :
        '<input type="number" step="'+step+'" data-key="'+key+'" value="'+safe(v[key]??'')+'">';
    return '<label class="field">'+label+html+'<small>Original · '+safe(initial[key]??'—')+'</small></label>';
  };
  function checkpoint(before) {
    if (!equal(before,v)) {past.push(before);if(past.length>80)past.shift();future=[];}
    update();
  }
  function update() {
    const changed = dirty();
    for (const [name,disabled] of [['undo',!past.length],['redo',!future.length],['save',!changed],
         ['approve',changed||(!data.approved&&!!data.blocker)],['flag',changed],['reset',equal(v,initial)]]) {
      const button = $('[data-act="'+name+'"]'); if(button)button.disabled=disabled;
    }
    $('#ed-state').textContent=changed?'Unsaved changes':data.status;
    $('#ed-state').className='tag '+(changed?'dirty':(flagged.includes(Number(item)) && m==='B' || data.issue?'warn':''));
    $('#ed-saveinfo').textContent=changed?'Saving reopens this module and all later approvals.':'';
    $('#ed-saveinfo').hidden=!changed;
    if(selected && v[selected]) {
      const [x,y,r,b]=v[selected];
      $('.dimensions').textContent='W '+round(r-x)+'  ×  H '+round(b-y)+' px';
    }
    if(m==='C'){
      for(const cell of root.querySelectorAll('[data-depth]')){
        const r=data.candidates[Number(cell.dataset.depth)], h=v['height'+r.section];
        const depth=Number((h/100-r.h1_m+r.h2_m).toFixed(8));
        cell.textContent=h==null||h<=0||r.h1_m==null||r.h2_m==null?'—':depth<=0?'Excluded':depth.toFixed(3);
      }
    }
    if (m==='D' && $('#ed-total')) $('#ed-total').textContent=Array.from({length:8},(_,i)=>+v['weight'+i]).reduce((a,b)=>a+b,0).toFixed(4);
    if (m==='B' && $('#ed-outlier')) {
      const messages=[];
      for(const [key,label,ref] of [['H1_'+item,'H₁',data.alerts[item]],['H2_'+link().pier,'H₂',data.groundAlerts[item]]]){
        const alert = ref && (Math.abs(v[key])>data.factor*ref || Math.abs(v[key])<ref/data.factor);
        if(alert)messages.push('<b>Check '+label+' · Unusual magnitude</b>Original OCR reading '+initial[key]+' m. Median magnitude of other '+label+' readings is '+Number(ref.toFixed(3))+' m. Check the decimal point on the drawing.');
        $('[data-key="'+key+'"]').parentElement.classList.toggle('alert-field',!!alert);
      }
      $('#ed-outlier').innerHTML=messages.join('<br>');
      $('#ed-outlier').hidden=!messages.length;
    }
  }
  function records() {
    if(m==='A')return Object.keys(v).filter(k=>Array.isArray(v[k])).sort((a,b)=>v[a][0]-v[b][0]).map(k=>opt(k,currentName(k),item)).join('');
    if(m==='C')return data.sources.map((_,i)=>opt(i,'Section drawing · PDF page '+(i+2),item)).join('');
    if(m==='D')return data.sources.map((_,i)=>opt(i,'Report page '+(i+1)+' of '+data.sources.length,item)).join('');
    return links.map(l=>opt(l.beam,'Beam '+String(l.beam).padStart(2,'0')+'  ·  ROI '+data.candidates.find(r=>r.candidate_id===l.beam).pier_id+(m==='B'&&flagged.includes(l.beam)?(data.alerts[l.beam]?'  ·  Check H₁':'  ·  Check H₂'):''),item)).join('');
  }
  function form() {
    if((m==='A'&&!item)||(m==='B'&&!link()))return notice('No detections available for this module. Check the original drawing.','warn');
    if (m==='A') {
      const id=item.match(/[0-9]+/)[0], isPier=item.startsWith('pier');
      const associated=links.filter(l=>l[isPier?'pier':'symbol']==id).map(l=>l.beam);
      return '<h3>'+(isPier?'Pier identification':'Section symbol')+'</h3><div class="fields">'+
        (isPier?field('Pier ID','id'+id,null,1):field('Section number','number'+id,fields)+field('Viewing direction','direction'+id,['left','right']))+
        '</div>'+notice('<b>Linked beam IDs</b>'+(associated.join(', ')||'None'))+
        '<p class="muted">Select a pier or section symbol directly on the drawing. Adjust the outline to match its boundaries.</p>';
    }
    if(m==='B'){
      const p=link().pier;
      const count=links.filter(x=>x.pier===p).length;
      return '<h3>Elevation review</h3><div id="ed-outlier" class="notice warn"></div>'+
        '<div class="fields">'+field('Beam H₁ (m)','H1_'+item)+field('Ground H₂ (m)','H2_'+p)+'</div>'+
        '<div class="summary">'+row('Beam ID',item)+row('Pier ROI',activeRow().pier_id)+row('Section',activeRow().section?activeRow().section+'–'+activeRow().section:'—')+'</div>'+
        '<p class="muted">'+(count>1?'H₂ is shared by '+count+' beams at this ROI. ':'')+'Moving a box updates its location. Enter the reading manually.</p>';
    }
    if(m==='C'){
      const labels=Object.keys(v).map(k=>k.slice(6)).sort((a,b)=>fields.indexOf(a)-fields.indexOf(b));
      const heights=labels.map(label=>{
        const key='height'+label;
        return '<label class="height-row"><b>'+safe(label)+'–'+safe(label)+'</b><span>'+safe(initial[key]??'—')+'</span>'+
          '<input aria-label="Height '+safe(label)+' (cm)" type="number" step="any" min="0" placeholder="—" data-key="'+safe(key)+'" value="'+safe(v[key]??'')+'"></label>';
      }).join('');
      const depths=data.candidates.map((r,i)=>'<div class="height-row"><span>'+safe(r.pier_id??'—')+'</span><span>'+safe(r.section??'—')+'</span><b data-depth="'+i+'"></b></div>').join('');
      return '<h3>Section heights</h3><div class="height-grid"><div class="height-row head"><span>Section</span><span>VLM (cm)</span><span>Review (cm)</span></div>'+
        (heights||notice('No section labels available. Check Module A.','warn'))+'</div>'+
        '<p class="muted">Check each height against the section drawings. A dash indicates no reading. Edits apply to every beam in that section.</p>'+
        '<details><summary>Excavation depth by pier</summary><div class="height-grid"><div class="height-row head"><span>ROI</span><span>Section</span><span>d (m)</span></div>'+depths+'</div></details>';
    }
    const scoreInput=(key,name)=>'<input type="number" step="any" aria-label="'+safe(name)+'" data-key="'+key+'" value="'+v[key]+'">';
    return '<h3>Report inputs</h3><div class="score"><b>Indicator</b><b>Rᵢ</b><b>Weight γᵢ</b>'+
      [...data.indicators,'Excavation depth'].map((name,i)=>'<span>'+safe(name)+'</span>'+(i<7?scoreInput('score'+i,name):'<span>By d</span>')+scoreInput('weight'+i,name+' weight')).join('')+
      '</div>'+row('Total weight','<span id="ed-total"></span>')+
      '<details><summary>Safety factor and depth scores</summary><div class="fields">'+field('Factor λ','factor',[.9,.95,1,1.05,1.1])+['Below 3 m','3 to <5 m','5 to 10 m','Above 10 m'].map((label,i)=>field(label,'depth'+i)).join('')+'</div></details>'+
      '<p class="muted">Save to recalculate P and the risk level, then reopen the draft to verify it.</p>';
  }
  root.innerHTML='<div class="ed-shell"><div class="rowx ed-title">'+btn('back','← Manual review')+'<h2>Module '+m+' · '+safe(data.title)+'</h2><span id="ed-state"></span></div>'+
    '<div class="ed-body"><div class="ed-art ed-pane"><div class="tools rowx between"><select id="ed-record" aria-label="Select review item"></select><div class="rowx">'+
    btn('prev','‹','aria-label="Previous item"')+btn('next','›','aria-label="Next item"')+btn('minus','−','aria-label="Zoom out"')+btn('plus','+','aria-label="Zoom in"')+(m==='C'?'':btn('focus','Focus'))+btn('fit','Fit page')+'</div></div>'+
    '<div class="stages"></div>'+(!canBox?'':'<div class="rowx between editbar"><select id="ed-box" aria-label="Selected rectangle"></select><span class="dimensions"></span><div class="rowx">'+btn('ratio','Lock ratio','class="tiny" aria-pressed="false"')+btn('hide','Hide boxes','class="tiny"')+'</div></div>')+
    '<p class="muted hint">'+(!canBox?'Scroll to zoom. Drag the page to pan.':'Drag inside a box to move it. Drag a handle to resize. Hold Shift on a corner to keep the ratio. Scroll to zoom.')+'</p></div>'+
    '<div class="ed-pane ed-side"><div class="rowx between"><b>Manual edits</b><div class="rowx">'+btn('undo','↶ Undo','class="tiny"')+btn('redo','↷ Redo','class="tiny"')+btn('reset','Reset','class="tiny" title="Restore all original values for this module"')+'</div></div><div class="rule"></div><div id="ed-form" style="display:contents"></div>'+
    '<div class="below">'+(data.issue?notice('<b>Flagged issue</b>'+safe(data.issue),'warn'):'')+(data.blocker?notice(safe(data.blocker),'warn'):'')+
    '<span id="ed-saveinfo" class="muted" hidden></span>'+btn('save','Save changes','class="primary"')+'<div class="rule"></div><label class="field">Review note<textarea id="ed-note" rows="2" placeholder="Issue, verification or resolution"></textarea></label><div class="rowx">'+btn('flag','Flag issue')+btn('approve',data.approved?'Reopen review':data.issue?'Resolve & approve':m==='D'?'Approve & release PDF':'Approve')+'</div></div></div></div></div>';
  record=$('#ed-record');
  const directions={nw:[0,0],n:[.5,0],ne:[1,0],e:[1,.5],se:[1,1],s:[.5,1],sw:[0,1],w:[0,.5]};
  const bounds=boxes=>[Math.min(...boxes.map(b=>b[0])),Math.min(...boxes.map(b=>b[1])),Math.max(...boxes.map(b=>b[2])),Math.max(...boxes.map(b=>b[3]))];
  function displayBox(scene, b) {return scene.rotate?[H-b[3],b[0],H-b[1],b[2]]:b;}
  function originalBox(scene, b){return scene.rotate?[b[1],H-b[2],b[3],H-b[0]]:b;}
  function draw(s) {
    const {node,img,z,x,y}=s;
    img.style.transform='translate('+(x+(s.rotate?H*z:0))+'px,'+y+'px) '+(s.rotate?'rotate(90deg) ':'')+'scale('+z+')';
    for(const [key,el] of s.boxes) {
      const [l,t,r,b]=displayBox(s,v[key]);
      const active=key===selected;
      el.hidden=hide;
      el.classList.toggle('selected',active);
      Object.assign(el.style,{left:(x+l*z)+'px',top:(y+t*z)+'px',width:(r-l)*z+'px',height:(b-t)*z+'px'});
      el.querySelector('.rect-label').hidden=!active;
      el.querySelectorAll('.handle').forEach(h=>h.hidden=!active);
    }
  }
  function frame(s,box,pad=0.8) {
    const [l,t,r,b]=box, w=s.node.clientWidth,h=s.node.clientHeight;
    if(!w||!h)return;
    s.z=Math.min(w/(r-l),h/(b-t))*pad;
    s.x=w/2-(l+r)*s.z/2;s.y=h/2-(t+b)*s.z/2;
    draw(s);
  }
  function focus(s, fit=false) {
    if(!s.fw)return;
    if(m==='D'&&!fit&&Number(item)===0)return frame(s,[105,385,1085,1240],.95);
    if(fit||!s.keys.length)return frame(s,[0,0,s.fw,s.fh],.96);
    let keys=s.keys;
    if(m==='A' && keys.includes(selected)){
      const box=v[selected],cx=(box[0]+box[2])/2,cy=(box[1]+box[3])/2;
      const h=Math.max(275,(box[3]-box[1])*1.45), w=h*s.node.clientWidth/s.node.clientHeight;
      return frame(s,[cx-w/2,cy-h/2,cx+w/2,cy+h/2],.93);
    }
    const b=bounds(keys.map(k=>displayBox(s,v[k])));
    frame(s,b,m==='B'?.60:.87);
  }
  function zoom(s,scale,px=s.node.clientWidth/2,py=s.node.clientHeight/2){
    const z=clamp(s.z*scale,Math.min(s.node.clientWidth/s.fw,s.node.clientHeight/s.fh)*.85,24);
    s.x=px-(px-s.x)*z/s.z;s.y=py-(py-s.y)*z/s.z;s.z=z;draw(s);
  }
  function addScene(title,source,keys,rotate=false) {
    const section=document.createElement('div');
    section.className='sheet';
    section.innerHTML='<div class="cap">'+safe(title)+'</div><div class="viewport"><img alt="'+safe(title)+'" draggable="false"></div>';
    $('.stages').append(section);
    const node=section.querySelector('.viewport'),img=node.querySelector('img');
    const s={node,img,keys,rotate,z:1,x:0,y:0,fw:rotate?H:W,fh:rotate?W:H,boxes:[]};
    scenes.push(s);
    for(const k of keys){
      const box=document.createElement('div');box.className='rect';box.dataset.box=k;
      box.style.setProperty('--ink',ink(k));
      box.innerHTML='<span class="rect-label">'+safe(currentName(k))+'</span>'+Object.entries(directions).map(([d,[x,y]])=>'<i class="handle" data-handle="'+d+'" style="left:'+x*100+'%;top:'+y*100+'%;cursor:'+d+'-resize"></i>').join('');
      node.append(box);s.boxes.push([k,box]);
    }
    img.onload=()=>{img.style.width=img.naturalWidth+'px';img.style.height=img.naturalHeight+'px';
      if(m==='D'||m==='C'){s.fw=img.naturalWidth;s.fh=img.naturalHeight;focus(s)}};
    img.src=data.sources[source];
    node.onwheel=e=>{e.preventDefault();const rect=node.getBoundingClientRect();zoom(s,e.deltaY>0?.87:1.15,e.clientX-rect.left,e.clientY-rect.top)};
    node.onpointerdown=e=>start(e,s);
    node.onpointermove=move;
    node.onpointerup=node.onpointercancel=end;
    node.onlostpointercapture=end;
    observer.observe(node);
  }
  const observer=new ResizeObserver(entries=>{for(const entry of entries){const s=scenes.find(x=>x.node===entry.target);if(s && !drag && (s.lastWidth!==s.node.clientWidth || m==='D')){s.lastWidth=s.node.clientWidth;focus(s)}}});
  function selectBox(k) {
    selected=k;
    if(m==='A') {item=k;record.value=item;
      $('[data-act="prev"]').disabled=record.selectedIndex<=0;
      $('[data-act="next"]').disabled=record.selectedIndex===record.options.length-1;$('#ed-form').innerHTML=form();}
    if($('#ed-box'))$('#ed-box').value=k;
    scenes.forEach(draw); update();
  }
  function render() {
    observer.disconnect();scenes=[];$('.stages').replaceChildren();
    record.innerHTML=records();
    $('[data-act="prev"]').disabled=record.selectedIndex<=0;
    $('[data-act="next"]').disabled=record.selectedIndex===record.options.length-1;
    $('#ed-form').innerHTML=form();
    if(m==='A'){
      choices=Object.keys(v).filter(k=>Array.isArray(v[k]));
      selected=item;addScene('Profile drawing · Pier ROIs and section symbols',0,choices);
    }else if(m==='B'){
      const upper=['level'+item,'beam'+item].filter(k=>v[k]);
      const lower=['ground'+link()?.pier].filter(k=>v[k]);
      choices=upper.concat(lower);
      selected=choices[0];
      addScene('H₁ · Beam elevation and tie beam',0,upper);
      if(link()) addScene('H₂ · Ground elevation in profile data band'+(lower.length?' · Rotated 90°':''),0,lower,!!lower.length);
    }else if(m==='C'){
      selected=null;
      addScene('Section-view drawing · PDF page '+(Number(item)+2),Number(item),[]);
    }else {selected=null;addScene('Draft report · Page '+(Number(item)+1),Number(item),[])}
    if($('#ed-box')) {
      $('.editbar').hidden=!selected;
      $('#ed-box').innerHTML=choices.map(k=>opt(k,currentName(k),selected)).join('');
    }
    scenes.forEach(s=>focus(s));update();
  }
  function start(e,s){
    if(e.button!==0 || drag)return;
    const target=e.target.closest('[data-box]');
    e.preventDefault();
    if(target)selectBox(target.dataset.box);
    s.node.setPointerCapture(e.pointerId);
    drag={s,id:e.pointerId,px:e.clientX,py:e.clientY,x:s.x,y:s.y,dir:e.target.dataset.handle,
      key:target?.dataset.box,box:target?displayBox(s,v[selected]):null,before:copy(v)};
  }
  function resize(box,dir,dx,dy,s,proportional){
    let [l,t,r,b]=box;
    if(!dir){
      dx=clamp(dx,-l,s.fw-r);dy=clamp(dy,-t,s.fh-b);
      return [l+dx,t+dy,r+dx,b+dy];
    }
    const [hx,hy]=directions[dir],u=2*hx-1,w=2*hy-1;
    const ax=u>0?l:u<0?r:(l+r)/2,ay=w>0?t:w<0?b:(t+b)/2;
    const maxW=u>0?s.fw-ax:u<0?ax:2*Math.min(ax,s.fw-ax);
    const maxH=w>0?s.fh-ay:w<0?ay:2*Math.min(ay,s.fh-ay);
    const width=r-l,height=b-t;
    const min=Math.min(6,width,height);
    let newW=clamp(width+dx*u,min,maxW),newH=clamp(height+dy*w,min,maxH);
    if(proportional){
      const k=1+(dx*u*width+dy*w*height)/(u*u*width*width+w*w*height*height);
      const ratio=clamp(k,Math.max(min/width,min/height),Math.min(maxW/width,maxH/height));
      newW=width*ratio;newH=height*ratio;
    }
    return [ax-(1-hx)*newW,ay-(1-hy)*newH,ax+hx*newW,ay+hy*newH];
  }
  function move(e){
    if(!drag||drag.id!==e.pointerId)return;
    const {s,px,py,x,y,key,box,dir}=drag;
    const dx=e.clientX-px,dy=e.clientY-py;
    if(!key){s.x=x+dx;s.y=y+dy}
    else{
      const b=resize(box,dir,dx/s.z,dy/s.z,s,lock || (e.shiftKey&&dir?.length===2));
      v[key]=originalBox(s,b).map(round);update();
    }
    draw(s);
  }
  function end(e){
    if(!drag||drag.id!==e.pointerId)return;
    const prev=drag;drag=null;if(prev.key)checkpoint(prev.before);
  }
  root.oninput=e=>{
    const input=e.target,key=input.dataset.key;
    if(!key || input.tagName!=='INPUT')return;
    if(!input._start)input._start=copy(v);
    if(!input.value && key.startsWith('height')){v[key]=null;update();return}
    if(input.value.trim() && Number.isFinite(Number(input.value))) {
      v[key]=Number(input.value);update();
    }
  };
  root.onchange=e=>{
    const input=e.target, key=input.dataset.key;
    if(input===record){item=input.value;render();return}
    if(input.id==='ed-box'){
      selectBox(input.value);
      if(m==='A')scenes.forEach(s=>focus(s));
      return;
    }
    if(key){
      const before=input._start||copy(v);delete input._start;
      if(!input.value.trim()&&!key.startsWith('height')){
        v=before;input.value=v[key]??'';update();return;
      }
      v[key]=!input.value.trim()?null:/^(number|direction)/.test(key)?input.value:Number(input.value);
      checkpoint(before);
      if(m==='A'){
        record.innerHTML=records();
        for(const [k,el] of scenes[0].boxes)el.querySelector('.rect-label').textContent=currentName(k);
        $('#ed-box').innerHTML=choices.map(k=>opt(k,currentName(k),selected)).join('');
      }
    }
  };
  function action(a){
    const ordered=record.options;
    if(a==='prev'||a==='next'){
      const opt=ordered[record.selectedIndex+(a==='prev'?-1:1)];if(opt){item=opt.value;render()}return;
    }
    if(a==='focus'||a==='fit'){scenes.forEach(s=>focus(s,a==='fit'));return}
    if(a==='plus'||a==='minus'){scenes.forEach(s=>zoom(s,a==='plus'?1.25:.8));return}
    if(a==='ratio'){lock=!lock;$('[data-act="ratio"]').setAttribute('aria-pressed',String(lock));return}
    if(a==='hide'){hide=!hide;$('[data-act="hide"]').textContent=hide?'Show boxes':'Hide boxes';scenes.forEach(draw);return}
    if(a==='undo'||a==='redo'){
      const from=a==='undo'?past:future,to=a==='undo'?future:past;
      if(!from.length)return;to.push(copy(v));v=from.pop();render();return;
    }
    if(a==='reset'){const old=copy(v);v=copy(initial);checkpoint(old);render();return}
    if(a==='back'&&dirty()&&!window.confirm('Discard unsaved changes to Module '+m+'?'))return;
    const note=$('#ed-note').value.trim();
    if((a==='flag'||(a==='approve'&&!data.approved&&(data.issue||m==='B'&&flagged.length)))&&!note){
      const field=$('#ed-note');
      field.setCustomValidity(a==='flag'?'Describe the issue.':data.issue?'Describe how this issue was resolved.':'Edit the reading or record why the original value is valid.');
      field.reportValidity();field.oninput=()=>field.setCustomValidity('');return;
    }
    trigger('click',{module:m,token:data.token,action:a==='approve'&&data.approved?'reopen':a,values:v,note});
  }
  root.onclick=e=>{const b=e.target.closest('[data-act]');if(b&&!b.disabled)action(b.dataset.act)};
  function keydown(e){
    if(!root.isConnected||!root.offsetWidth||e.target.closest('input,textarea,select')||drag)return;
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();action(e.shiftKey?'redo':'undo');return}
    const arrow={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(!arrow||!selected||hide)return;
    e.preventDefault();
    const s=scenes.find(s=>s.keys.includes(selected)), step=e.shiftKey?10:1, before=copy(v);
    v[selected]=originalBox(s,resize(displayBox(s,v[selected]),null,arrow[0]*step,arrow[1]*step,s,false)).map(round);
    draw(s);checkpoint(before);
  }
  document.addEventListener('keydown',keydown);
  dispose=()=>{observer.disconnect();document.removeEventListener('keydown',keydown)};
  render();
}
watch('value',mount);
mount();
