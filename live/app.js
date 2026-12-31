"use strict";
const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const buttons = Array.from(document.querySelectorAll("[data-view]"));
let photo = null, busy = false, trace = {}, current = "Original", token = 0;
function note(id,text){
  $(id).textContent = text;
  $(id).hidden = !text;
}
function line(parent,text,cls="",tag="p"){
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function controls(){
  $("ask").disabled = busy || !photo || !$("question").value.trim();
  $("question").disabled = busy;
  $("replace").disabled = busy;
  document.querySelectorAll(".chips button").forEach(el=>el.disabled=busy);
  $("limit").textContent = $("question").value.length + " / 1000";
  for (const b of buttons){
    b.disabled = !photo || (b.dataset.view==="Detection" ? !boxes().length :
      b.dataset.view==="Restored" ? !trace.retry : b.dataset.view!=="Original" && !trace.map);
  }
}
function boxes(){
  if (!trace.check) return [];
  const list = [...trace.check.initial,...trace.check.control,...(trace.retry?.checks || [])];
  return list.filter((c,i)=>c.box && list.findIndex(x=>x.word===c.word)===i);
}
function draw(view="Original",focus=-1){
  current = view;
  buttons.forEach(b=>{
    b.classList.toggle("on",b.dataset.view===view);
    b.setAttribute("aria-pressed",String(b.dataset.view===view));
  });
  if (!photo) return;
  const w = photo.width, h = photo.height;
  const scale = Math.max(1, 640/Math.max(w,h));
  canvas.width = Math.round(w*scale);
  canvas.height = Math.round(h*scale);
  ctx.scale(scale,scale);
  ctx.drawImage(photo,0,0);
  const font = Math.max(4,Math.min(w,h)*.037);
  function label(text,x,y,color){
    ctx.font = "bold "+font+"px sans-serif";
    const tw = ctx.measureText(text).width + font*.7;
    x=Math.min(x,w-tw); y=Math.min(y,h-font*1.5);
    ctx.fillStyle = color;
    ctx.fillRect(x,y,tw,font*1.45);
    ctx.fillStyle="white";
    ctx.fillText(text,x+font*.3,y+font*1.06);
  }
  $("legend").textContent = w+" × "+h+" pixels processed · Full image";
  if (view==="Original" || !trace.map) return;
  if(view==="Detection"){
    for(const item of boxes()){
      const [x,y,r,b]=item.box;
      ctx.lineWidth=font*.14;ctx.strokeStyle="#ffac40";ctx.strokeRect(x,y,r-x,b-y);
      label(item.word+" "+item.score.toFixed(3),Math.max(0,x),Math.max(0,y),"#753710");
    }
    $("legend").textContent="Strongest OWL-ViT candidates on the full image. Even weak candidates are shown.";
    return;
  }
  const {regions,ids} = trace.map;
  const scores = regions.map(x=>x.score), low=Math.min(...scores), high=Math.max(...scores);
  const active=view==="Restored" ? trace.retry.ids : ids;
  const heat=view==="Heatmap";
  for(const item of regions){
    const {id,box:[x,y,r,b],score}=item;
    const kept=active.includes(id);
    const t=(score-low)/(high-low||1);
    ctx.fillStyle=heat ? "rgba(255,96,16,"+(0.04+.56*t)+")" : kept ? "transparent":"#808080";
    ctx.fillRect(x,y,r-x,b-y);
    const border=font*.12;
    ctx.strokeStyle=focus===id?"#ffcb35":kept?(ids.includes(id)?"#00debf":"#ffad4c"):"#ffffff85";
    ctx.lineWidth=focus===id?border*2:kept?border:border*.35;
    ctx.strokeRect(x+border/2,y+border/2,r-x-border,b-y-border);
    if(heat || kept) label(String(id),x+border,y+border,kept?"#00594d":"#193839ce");
  }
  $("legend").textContent=focus>=0?"Tile "+focus+" · cosine "+regions[focus].score.toFixed(4)+
    " · pixels ["+regions[focus].box.join(", ")+"]":
    heat ? "Relative CLIP similarity "+low.toFixed(3)+" to "+high.toFixed(3)+" · Teal outlines show selected tiles." :
    active.length+" / 16 tiles visible. Gray pixels still enter the model."+(view==="Restored"?" Orange outlines show restored tiles.":"");
}
function reset(){
  trace={}; note("error",""); note("progress","");
  $("answer").textContent="Your model’s answer will appear here.";
  $("answer").className="empty"; $("export").hidden=true; $("timing").textContent="";
  $("select").textContent="CLIP will rank 16 crops and retain 4–8 tiles.";
  $("link").textContent="Inspect the highest-ranked regions for your question.";
  $("check").textContent="OWL-ViT checks supported object claims only.";
  $("result").textContent="Flagged answers get one retry with four extra tiles.";
  draw(); controls();
}
async function choose(file){
  if(busy || !file) return;
  const id=++token;
  photo=null; $("canvas").hidden=true; $("pick").hidden=false; $("replace").hidden=true;
  reset();
  try{
    if(file.size>25*1024*1024) throw Error("Please select an image smaller than 25 MB.");
    if(!file.type.startsWith("image/") || file.type.includes("svg")) throw Error("Choose a raster image such as JPEG, PNG or WebP.");
    const img=await createImageBitmap(file);
    if(id!==token){img.close();return;}
    const ratio=Math.min(1,1024/Math.max(img.width,img.height));
    const c=document.createElement("canvas");
    c.width=Math.round(img.width*ratio); c.height=Math.round(img.height*ratio);
    if(Math.min(c.width,c.height)<16){img.close();throw Error("The image is too narrow. Choose a larger photo.");}
    const g=c.getContext("2d");
    g.fillStyle="white";g.fillRect(0,0,c.width,c.height);g.drawImage(img,0,0,c.width,c.height);
    img.close();photo=c;
    $("pick").hidden=true; $("canvas").hidden=false; $("replace").hidden=false;
    reset(); $("question").focus();
  }catch(e){
    if(id===token) note("error",e.name==="InvalidStateError"?"Could not open the file. Try JPEG, PNG or WebP.":e.message);
  }
}
function checks(parent,items,heading){
  line(parent,heading,"trace");
  if(!items.length){
    line(parent,"Not assessed · no supported object claim extracted.");
    return;
  }
  for(const c of items){
    const div=line(parent,"","record","div");
    const claim = c.claim==="invalid"?"unclear reply":c.claim==="yes"?"present":"absent";
    line(div,c.word+" · "+claim+" · "+c.score.toFixed(4));
    line(div,c.status,c.status==="Supported"?"pass":"warn");
    line(div,c.reason);
  }
}
function transcript(data){return data.text+(data.truncated?" [length limit reached]":"");}
function update(data){
  const stage=data.stage;
  trace[stage]=data;
  if(stage==="full"){
    $("answer").className="";
    $("answer").textContent=transcript(data);
    note("progress","Ranking 16 regions with CLIP…");
  }else if(stage==="map"){
    $("select").replaceChildren();
    line($("select"),data.ids.length+" / 16 tiles retained","trace");
    line($("select"),"Selected IDs · "+data.ids.join(", "));
    line($("select"),"Top 30% of the score range, limited to 4–8 tiles.","","small");
    $("link").replaceChildren();
    line($("link"),"“"+data.query+"”","trace");
    for(const i of data.ids){
      const b=line($("link"),"#"+i+" · "+data.regions[i].score.toFixed(3),"","button");
      b.onclick=()=>{draw("Heatmap",i);$("canvas").scrollIntoView({block:"nearest"});};
    }
    line($("link"),"Select a tile to see its location.","","small");
    draw("Heatmap");
    note("progress","Asking the same question on the selected view…");
  }else if(stage==="selected"){
    $("result").replaceChildren();
    line($("result"),"Initial · "+data.ids.length+" tiles","trace");
    line($("result"),transcript(data));
    $("check").textContent="Checking eligible object claims on the original image…";
    note("progress","Checking the replies with an independent detector…");
  }else if(stage==="check"){
    $("check").replaceChildren();
    checks($("check"),data.initial,"Initial masked view");
    checks($("check"),data.control,"Full-image control");
    line($("check"),"Only listed object mentions were assessed. Attributes, counts, actions and relations remain unchecked.","","small");
    if(data.retry){
      line($("result"),"Retry triggered · "+data.initial.filter(c=>c.retry).map(c=>c.word+": "+c.reason).join(" · "),"warn");
      note("progress","Restoring four additional regions and asking once more…");
    }else{
      line($("result"),data.initial.length?"No retry · no claim crossed the trigger.":"No retry · no checkable claim in the masked answer.");
      line($("result"),"Final · unchanged","trace");
      line($("result"),transcript(trace.selected));
    }
  }else if(stage==="retry"){
    line($("result"),"Final · "+data.ids.length+" tiles","trace");
    line($("result"),transcript(data));
    line($("result"),"Added "+data.ids.slice(-4).join(", ")+". One retry maximum.");
    checks($("result"),data.checks,"Recheck");
    line($("result"),"A changed reply is not necessarily a correction.","","small");
    draw("Restored");
  }else if(stage==="notice" || stage==="error"){
    note("error",data.text);
    if(!trace.map){$("select").textContent="Not run";$("link").textContent="No region map available.";}
    if(!trace.check) $("check").textContent="Not assessed";
    if(!trace.selected) $("result").textContent="Masked comparison unavailable.";
    else line($("result"),"Recovery incomplete.");
  }
  controls();
}
async function ask(){
  if(busy||!photo||!$("question").value.trim())return;
  busy=true;reset();
  const start=performance.now(), question=$("question").value.trim();
  trace.question=question;
  note("progress","Reading the full image with Qwen3-VL. First load can take a moment…");
  try{
    const response=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question,image:photo.toDataURL("image/png").split(",")[1]})});
    if(!response.ok){
      const err = await response.json().catch(()=>({}));
      throw Error(err.error || "The server rejected this input. Try a smaller image.");
    }
    let buffer="";
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    while(true){
      const {value,done}=await reader.read();
      if(done)break;
      const lines=(buffer+value).split("\n");
      buffer=lines.pop();
      for(const s of lines)if(s)update(JSON.parse(s));
    }
    if(!trace.done&&!trace.error)throw Error("Local server stopped before finishing.");
  }catch(e){update({stage:"error",text:e.message+" Check that the local app is running."});}
  finally{
    note("progress","");busy=false;
    trace.elapsedSeconds=Number(((performance.now()-start)/1000).toFixed(2));
    $("timing").textContent=trace.elapsedSeconds+" s · "+(trace.error||trace.notice?"Partial run":"Complete run");
    $("export").hidden=!trace.full; controls();
  }
}
$("upload").onchange=e=>{choose(e.target.files[0]); e.target.value="";};
$("replace").onclick=$("pick").onclick=()=>$("upload").click();
document.addEventListener("paste",e=>{if(e.clipboardData.files.length){e.preventDefault();choose(e.clipboardData.files[0]);}});
window.addEventListener("dragover",e=>{e.preventDefault();$("zone").classList.add("over");});
window.addEventListener("dragleave",()=>$("zone").classList.remove("over"));
window.addEventListener("drop",e=>{e.preventDefault();$("zone").classList.remove("over");choose(e.dataTransfer.files[0]);});
$("question").oninput=reset;
$("question").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();ask();}};
$("ask").onclick=ask;
buttons.forEach(b=>b.onclick=()=>draw(b.dataset.view));
document.querySelectorAll(".chips button").forEach(b=>b.onclick=()=>{$("question").value=b.textContent;reset();});
$("about").onclick=()=>$("guide").showModal();$("close").onclick=()=>$("guide").close();
$("export").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(trace,null,2)],{type:"application/json"}));
  a.download="EviSlot-"+Date.now()+".json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
reset();
async function health(){
  try{
    const status=await (await fetch("/status")).json();
    $("status").textContent=status.error?"Model unavailable":"Qwen3-VL ready";
    $("status").className=status.error?"bad":"";
    $("scope").textContent="Ask “Is there a …?”, “Do you see a …?” or “Can you see a …?” using one of these nouns. "+status.objects.join(", ")+". Free-form mentions use a smaller subset and skip common negations.";
    if(status.error)note("error",status.error);
  }catch{note("error","Local server unavailable. Restart the app and reload.");}
}
health();
