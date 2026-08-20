const $ = (id) => document.getElementById(id);
const video=$('video');
const query=new URLSearchParams(location.search);
const apiBase=query.get('apiBase')||'/api';
video.src=query.get('video')||'/video';
let state, segments=[];
const colors=['#64748b','#22c55e','#3b82f6','#f59e0b','#a855f7','#06b6d4','#ef4444','#ec4899','#84cc16'];

function timeText(value){ value=Math.max(0,Number(value)||0); const m=Math.floor(value/60); const s=value-m*60; return `${String(m).padStart(2,'0')}:${s.toFixed(3).padStart(6,'0')}`; }
function status(message,error=false){ $('status').textContent=message; $('status').style.color=error?'#fca5a5':'#67e8f9'; }
function selectedLabel(){ return $('label').value; }
function render(){
  segments.sort((a,b)=>+a.start_s-+b.start_s); $('count').textContent=`${segments.length} 段`;
  $('list').innerHTML=''; $('segmentsTrack').innerHTML='';
  segments.forEach((segment,index)=>{
    const row=document.createElement('div'); row.className='row'; const labelOptions=state.labels.map(x=>`<option value="${x.key}" ${x.key===segment.label?'selected':''}>${x.name_zh} / ${x.key}</option>`).join('');
    row.innerHTML=`<div class="rowTop"><select data-field="label">${labelOptions}</select><input data-field="start_s" type="number" step="0.001" value="${(+segment.start_s).toFixed(3)}"><input data-field="end_s" type="number" step="0.001" value="${(+segment.end_s).toFixed(3)}"><button class="delete">删除</button></div><div class="rowMeta">单击此处跳到入点</div>`;
    row.querySelectorAll('[data-field]').forEach(input=>input.addEventListener('change',()=>{segment[input.dataset.field]=input.value;renderTimeline();}));
    row.querySelector('.delete').onclick=()=>{segments.splice(index,1);render();};
    row.querySelector('.rowMeta').onclick=()=>{video.currentTime=+segment.start_s;}; $('list').appendChild(row);
  }); renderTimeline();
}
function renderTimeline(){
  $('segmentsTrack').innerHTML=''; const duration=state.duration_s||video.duration||1;
  segments.forEach((s,i)=>{const el=document.createElement('div');el.className='trackSegment';el.style.left=`${100*(+s.start_s)/duration}%`;el.style.width=`${Math.max(.3,100*(+s.end_s-+s.start_s)/duration)}%`;el.style.background=colors[state.labels.findIndex(x=>x.key===s.label)%colors.length];el.textContent=s.label;el.onclick=()=>video.currentTime=+s.start_s;$('segmentsTrack').appendChild(el);});
}
function addSegment(){
  const start=+$('inTime').value,end=+$('outTime').value;if(!(end>start)){status('出点必须晚于入点',true);return;}
  if(segments.some(s=>start<+s.end_s&&end>+s.start_s)){status('该区间与已有片段重叠',true);return;}
  const id=crypto.randomUUID();segments.push({id,start_s:start,end_s:end,label:selectedLabel(),hand:'unspecified',object:'unspecified',tool:'none',quality:'ok'});
  render();status('片段已添加，记得保存 CSV');
}
async function save(){
  const outgoingSegments=segments.map(({id,...s})=>s);
  try{const response=await fetch(`${apiBase}/save`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({segments:outgoingSegments})});const result=await response.json();if(!response.ok)throw new Error(result.error);status(`本视频已保存 ${result.segment_count} 段；汇总 CSV 现有 ${result.dataset_video_count} 个视频、${result.dataset_segment_count} 段`);}catch(error){status(`保存失败：${error.message}`,true);}
}
function markIn(){ $('inTime').value=video.currentTime.toFixed(3); }
function markOut(){ $('outTime').value=video.currentTime.toFixed(3); }
function step(frames){video.pause();video.currentTime=Math.max(0,Math.min(video.duration,video.currentTime+frames/(state.fps||30)));}
video.addEventListener('timeupdate',()=>{$('seek').value=video.currentTime;$('clock').textContent=`${timeText(video.currentTime)} / ${timeText(video.duration)}`;});
$('seek').oninput=()=>video.currentTime=+$('seek').value;$('play').onclick=()=>video.paused?video.play():video.pause();$('back').onclick=()=>step(-1);$('forward').onclick=()=>step(1);$('markIn').onclick=markIn;$('markOut').onclick=markOut;$('add').onclick=addSegment;$('save').onclick=save;$('rate').onchange=()=>video.playbackRate=+$('rate').value;
document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key.toLowerCase()==='s'){e.preventDefault();save();return;}if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.code==='Space'){e.preventDefault();video.paused?video.play():video.pause();}else if(e.key.toLowerCase()==='i')markIn();else if(e.key.toLowerCase()==='o')markOut();else if(e.key==='Enter')addSegment();else if(e.key==='ArrowLeft')step(-1);else if(e.key==='ArrowRight')step(1);});

fetch(`${apiBase}/state`).then(r=>r.json()).then(data=>{
  state=data;$('videoInfo').textContent=`${data.video_name} · ID ${data.video_id} · ${data.width}×${data.height} · ${data.fps.toFixed(2)} fps · ${timeText(data.duration_s)} · 汇总 CSV ${data.segments_path}`;
  $('stage').style.aspectRatio=`${data.width}/${data.height}`;
  $('label').innerHTML=data.labels.map(x=>`<option value="${x.key}">${x.name_zh} / ${x.key}</option>`).join('');
  segments=data.segments.map(s=>({...s,id:crypto.randomUUID()}));
  $('seek').max=data.duration_s;$('inTime').value='0.000';$('outTime').value=Math.min(2,data.duration_s).toFixed(3);render();
}).catch(error=>status(`初始化失败：${error.message}`,true));
