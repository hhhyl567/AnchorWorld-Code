import {createViewport} from "./viewport.js";
import {createViewer} from "./viewer.js";
import {createGuides,guideOf,prepareGuide,setGuide} from "./guides.js";

const $ = id => document.getElementById(id);
const main = document.querySelector("main");
const app = $("stage");
const pressed = (el,on) => el.setAttribute("aria-pressed",String(on));
const on = el => el.getAttribute("aria-pressed")==="true";
const element = (tag,cls,text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
};
function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns,"svg"), use = document.createElementNS(ns,"use");
  svg.classList.add("icon"); svg.setAttribute("aria-hidden","true");
  use.setAttribute("href","/icons.svg#"+name); svg.append(use);
  return svg;
}
for (const node of document.querySelectorAll("[data-icon]")) {
  if (!node.textContent.trim() && node.title) node.setAttribute("aria-label",node.title);
  node.prepend(icon(node.dataset.icon));
}
function button(cls,title,fn) {
  const el = element("button",cls);
  el.title = title; el.setAttribute("aria-label",title); el.onclick = fn;
  return el;
}
let toastTimer;
function notify(message) {
  $("toast").textContent = message; $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>$("toast").hidden=true,4200);
}
async function api(url,body) {
  const res = await fetch("/api/"+url, body === undefined ? {} : {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) throw Error(data.error || res.statusText);
  return data;
}

// Preset titles and local preview thumbnails.
// Other recipes use a diagram of their actual anchor locations.
const featured = [
  ["site59_3x3_city_lavender_fields_village","Lavender Valley","corners-city-lavender-fields-village"],
  ["site59_3x3_sakura_lavender_forest_village","Sakura Grove","corners-sakura-lavender-forest-village"],
  ["site53_fork_river","River Delta","fork-river"],
  ["site59_3x3_city_forest_fields_village","Forest Town","corners-city-forest-fields-village"],
  ["site55_city_lavender_fields_maple","Maple Fields","corners-city-lavender-fields-maple"],
  ["color52_desert_oasis","Desert Oasis","desert-oasis"],
  ["site_loop_road","Ring Road","loop-road"],
  ["site59_3x3_forest_fields_sakura_lavender","Spring Terraces","corners-forest-fields-sakura-lavender"],
  ["site59_3x3_city_forest_sakura_lavender","Blossom City","corners-city-forest-sakura-lavender"],
  ["site59_3x3_city_sakura_fields_lavender","City Gardens","corners-city-sakura-fields-lavender"],
  ["site53_fork_road","Crossroads","fork-road"],
  ["site53_fork_wall","City Walls","fork-wall"],
  ["site_loop_river","River Loop","loop-river"],
  ["site_loop_wall","Outer Walls","loop-wall"],
  ["site_loop_lava","Lava Ring","loop-lava"],
  ["site53_loop_carpet","Flower Ring","loop-carpet"],
  ["site53_loop_sakura","Sakura Loop","loop-sakura"],
  ["demo50_lava_serpentine","Lava Flow","lava"]
];
for (const [base,title,poster] of featured.slice()) {
  if (base.startsWith("site59_3x3")) featured.push([base.replace("3x3","5x5"),title+" XL",poster.replace("corners-","corners5-")]);
}
const palette = ["#ffc169","#be9aff","#84d7a1","#78bcff","#ff8f92","#67dbda","#f7a9d2","#cfdd78"];
const color = i => palette[i%palette.length];
const human = name => name.replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase());
const clone = value => JSON.parse(JSON.stringify(value));
const small = () => matchMedia("(max-width:730px)").matches;
let presets=[], results=[], cfg, selected=-1, preset, photo="", mode="select", view="preview";
let viewer, result, points=0, loadId=0, dirty=false;
const hidden = new Set(), undo = [], redo = [];
const active = () => cfg.anchors[selected];
const at = (x,y) => cfg.anchors.findIndex(a=>a.position[0]===x && a.position[1]===y);
const pad = () => view==="result" ? viewer : viewport;
const viewport = createViewport($("floor"),$("markers"),{color,noImage(){
  photo=""; changeView("layout"); notify("Preview unavailable. Showing the anchor layout.");
}});
let overlay;
const guides=createGuides({
  feature:$("feature"), routesPanel:$("routes"), note:$("guided"),
  onReady(canvas) { if (overlay?.canvas===canvas) redraw(); },
  onChange(type,name) {
    if (!name || !guideOf(cfg)?.image.endsWith("/"+name)) {
      remember();
      setGuide(cfg,presets,guideOf(preset.config),type,name);
      updateGuide();
      renderAnchors();
    }
    $("scene").classList.remove("open");
    changeView("layout");
  }
});
function updateGuide() {
  overlay=guides.update(cfg,guideOf(preset.config));
}

function showProps(open=false) {
  if (open && small()) $("inspector").classList.add("open");
  tab(false);
}
function tab(activity) {
  pressed($("activityTab"),activity); pressed($("propertiesTab"),!activity);
  $("properties").hidden=activity; $("activity").hidden=!activity;
  if (activity) $("log").scrollTop=$("log").scrollHeight;
}
$("propertiesTab").onclick=()=>tab(false);
$("activityTab").onclick=()=>tab(true);
$("mobileScene").onclick=()=>{
  main.classList.remove("wide"); $("scene").classList.toggle("open"); $("inspector").classList.remove("open");
};
$("mobileInspector").onclick=()=>{
  $("inspector").classList.toggle("open"); $("scene").classList.remove("open");
};
$("closeInspector").onclick=()=>$("inspector").classList.remove("open");
$("closeScene").onclick=()=>{
  $("scene").classList.remove("open");
  if (!matchMedia("(max-width:930px)").matches) {
    main.classList.add("wide"); $("showScene").hidden=false;
  }
};
$("showScene").onclick=()=>{main.classList.remove("wide"); $("showScene").hidden=true;};

function remember() {
  if (!cfg) return;
  undo.push(snapshot());
  if (undo.length>80) undo.shift();
  redo.length=0; dirty=true;
  historyButtons();
}
function snapshot() { return {cfg:clone(cfg),selected,preset,photo,dirty}; }
function historyButtons() {
  $("undo").disabled=!undo.length; $("redo").disabled=!redo.length;
}
function restore(from,to) {
  if (!from.length) return;
  to.push(snapshot());
  ({cfg,selected,preset,photo,dirty}=from.pop());
  hidden.clear();
  renderAll(); historyButtons(); showProps();
  changeView(photo && view!=="layout"?"preview":"layout");
}
$("undo").onclick=()=>restore(undo,redo);
$("redo").onclick=()=>restore(redo,undo);
function loadCase(item) {
  remember();
  result=null;
  preset=item; cfg=clone(item.config); selected=cfg.anchors.length ? 0 : -1;
  cfg.anchorworld ??= {}; cfg.morphing ??= {};
  prepareGuide(cfg);
  photo=item.photo || ""; hidden.clear(); dirty=false;
  $("libraryDialog").close(); $("scene").classList.remove("open");
  showProps(); renderAll(); setMode("select"); changeView(photo?"preview":"layout");
  $("properties").scrollTop=0;
}
$("new").onclick=()=>{
  const {anchorworld,morphing}=presets[0].config;
  const config={grid:{w:3,h:3},name:"untitled",anchors:[],anchorworld,morphing};
  loadCase({config,title:"Untitled world"}); setMode("place");
};

function renderAll() {
  $("worldName").textContent=preset.title;
  $("choose").title=preset.file || cfg.name;
  $("name").value=cfg.name;
  $("gw").value=cfg.grid.w; $("gh").value=cfg.grid.h;
  $("sigma").value=cfg.anchorworld.sigma??48;
  $("seed").value=cfg.morphing.seed??42;
  $("ssSteps").value=cfg.morphing.sparse_structure_steps??25;
  $("slatSteps").value=cfg.morphing.slat_steps??25;
  $("cfg").value=cfg.morphing.cfg_strength??7.5;
  updateGuide();
  band(); renderAnchors(); renderEditor(); showShelf(false); command();
}
function renderAnchors() {
  const list=$("anchors"), marks=$("markers"), map=$("map");
  list.replaceChildren(); marks.replaceChildren(); map.replaceChildren();
  const {w,h}=cfg.grid;
  $("count").textContent=cfg.anchors.length; $("dims").textContent=w+" × "+h;
  $("add").disabled=cfg.anchors.length>=w*h;
  $("ax").max=w-1; $("ay").max=h-1;
  if (!cfg.anchors.length) list.append(element("p","empty","Click a grid cell to place your first anchor."));
  cfg.anchors.forEach((a,i)=>{
    const name=human(a.id)||"Untitled";
    const row=element("div","anchor"+(selected===i?" selected":""));
    row.style.setProperty("--pin",color(i));
    const pick=button("pick",a.id,()=>{select(i); $("scene").classList.remove("open");});
    pick.append(icon("pin"),element("span","",name),element("code","","("+a.position.join(", ")+")"));
    const eye=button("eye",(hidden.has(i)?"Show ":"Hide ")+name,()=>{
      if(hidden.has(i)) hidden.delete(i); else hidden.add(i);
      if(!on($("pins"))) pressed($("pins"),true);
      renderAnchors();
    });
    eye.append(icon(hidden.has(i)||!on($("pins"))?"hidden":"eye"));
    row.append(pick,eye); list.append(row);
    const mark=button("marker"+(selected===i?" selected":""),name,()=>select(i));
    mark.style.setProperty("--pin",color(i)); mark.dataset.index=i;
    mark.hidden=hidden.has(i) || !on($("pins"));
    mark.append(icon("pin"),element("span","",name)); marks.append(mark);
  });
  map.style.setProperty("--ratio",overlay ? overlay.w/overlay.h : w/h);
  const tracks=n=>{
    if(!overlay || n===1) return "repeat("+n+",1fr)";
    const edge=(overlay.size+overlay.stride)/2;
    return Array.from({length:n},(_,i)=>(i===0||i===n-1?edge:overlay.stride)+"fr").join(" ");
  };
  map.style.gridTemplateColumns=tracks(w); map.style.gridTemplateRows=tracks(h);
  map.classList.toggle("dense",Math.max(w,h)>6);
  for (let y=0;y<h;y++) for (let x=0;x<w;x++) {
    const i=at(x,y), title=(i<0?"Add anchor":human(cfg.anchors[i].id))+" at "+x+", "+y;
    const cell=button("cell",title,()=>i<0?add(x,y):select(i));
    cell.dataset.x=x; cell.dataset.y=y;
    if(i>=0) {
      cell.dataset.index=i; cell.classList.add("has");
      cell.classList.toggle("active",i===selected);
      cell.style.setProperty("--pin",color(i)); cell.append(element("span","dot"));
    } else cell.append(icon("plus"));
    map.append(cell);
  }
  if (overlay) map.append(overlay.canvas);
  redraw();
}
function renderEditor() {
  const a=active();
  $("anchorEditor").hidden=!a; $("emptyAnchor").hidden=!!a;
  if (!a) return;
  $("pinColor").style.setProperty("--pin",color(selected));
  $("aid").value=a.id; $("prompt").value=a.prompt||"";
  $("ax").value=a.position[0]; $("ay").value=a.position[1];
  $("imageNote").hidden=!a.image;
  $("imageNote").textContent=a.image?"Image · "+a.image.split("/").pop():"";
}
function select(i) {
  if(view==="result") changeView(photo?"preview":"layout");
  selected=i; showProps(true); renderEditor(); renderAnchors();
  $("properties").scrollTop=0;
}
function add(x,y) {
  if (at(x,y)>=0) return select(at(x,y));
  remember();
  let n=cfg.anchors.length+1;
  while(cfg.anchors.some(a=>a.id==="anchor"+n)) n++;
  cfg.anchors.push({id:"anchor"+n,position:[x,y],prompt:""});
  pressed($("pins"),true); setMode("select");
  $("scene").classList.remove("open"); select(cfg.anchors.length-1); $("prompt").focus();
}
function move(i,x,y) {
  if (x<0 || y<0 || x>=cfg.grid.w || y>=cfg.grid.h || !Number.isInteger(x) || !Number.isInteger(y)) {
    renderEditor(); return notify("Choose a position inside the grid.");
  }
  const target=at(x,y);
  if(target===i) return;
  remember();
  if(target>=0) cfg.anchors[target].position=cfg.anchors[i].position;
  cfg.anchors[i].position=[x,y]; selected=i; renderEditor(); renderAnchors();
}
function updateLinks(old,id) {
  const edges=cfg.evaluation?.transition_edges;
  if(edges) cfg.evaluation.transition_edges=edges.filter(e=>id || !e.includes(old)).map(e=>e.map(v=>v===old?id:v));
  const thin=cfg.morphing.thin_ground;
  if(thin?.anchor_ids) thin.anchor_ids=thin.anchor_ids.map(v=>v===old?id:v).filter(Boolean);
}
$("add").onclick=()=>{
  const empty=$("map").querySelector(".cell:not(.has)");
  if (view==="result") changeView("layout");
  empty?.click();
};
$("remove").onclick=()=>{
  if(!active())return;
  remember(); updateLinks(active().id,null); cfg.anchors.splice(selected,1);
  selected=Math.min(selected,cfg.anchors.length-1); hidden.clear();
  renderEditor(); renderAnchors();
};
$("aid").onchange=e=>{
  const id=e.target.value.trim(), a=active();
  if (!/^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,79}$/.test(id) || cfg.anchors.some(b=>b!==a && b.id===id)) {
    e.target.value=a.id; return notify("Choose a unique ID using letters, digits, hyphens or underscores.");
  }
  if (a.id!==id) {remember(); updateLinks(a.id,id); a.label=a.id=id; renderAnchors();}
  e.target.value=id;
};
$("prompt").onchange=e=>{if(active() && active().prompt!==e.target.value){remember();active().prompt=e.target.value; redraw();}};
for(const key of ["ax","ay"]) $(key).onchange=()=>move(selected,$("ax").valueAsNumber,$("ay").valueAsNumber);
for (const key of ["gw","gh"]) $(key).onchange=()=>{
  const w=$("gw").valueAsNumber, h=$("gh").valueAsNumber;
  const positions=cfg.anchors.map(a=>a.position.map((v,k)=>{
    const before=k?cfg.grid.h:cfg.grid.w, after=k?h:w;
    return before>1 ? Math.round(v*(after-1)/(before-1)) : 0;
  }));
  if(![w,h].every(n=>Number.isInteger(n)&&n>=1&&n<=16) || new Set(positions.map(p=>p.join())).size!==positions.length){
    $("gw").value=cfg.grid.w; $("gh").value=cfg.grid.h;
    return notify("Use a 1–16 grid that keeps each anchor in a separate cell.");
  }
  remember(); Object.assign(cfg.grid,{w,h}); cfg.anchors.forEach((a,i)=>a.position=positions[i]);
  photo=""; updateGuide(); renderAnchors(); renderEditor(); changeView("layout");
};
const fields={seed:"seed",ssSteps:"sparse_structure_steps",slatSteps:"slat_steps",cfg:"cfg_strength",sigma:"sigma"};
function band(){
  const el=$("band"); el.max=Math.max(160,+$("sigma").value); el.value=$("sigma").value;
  el.style.setProperty("--pct",100*(el.value-1)/(el.max-1)+"%");
}
for (const [id,key] of Object.entries(fields)) {
  $(id).onchange=()=>{
    const el=$(id), obj=id==="sigma"?cfg.anchorworld:cfg.morphing;
    if(!el.value||!el.checkValidity()) {
      notify("Enter a valid "+el.labels[0].textContent.trim()+" value.");
      el.value=obj[key]; return;
    }
    if (obj[key]!==+el.value) { remember(); obj[key]=+el.value; }
    band(); command(); redraw();
  };
}
$("band").oninput=()=>{$("sigma").value=$("band").value; band();};
$("band").onchange=()=>$("sigma").onchange();
$("dice").onclick=()=>{$("seed").value=crypto.getRandomValues(new Uint32Array(1))[0]; $("seed").onchange();};
$("name").onchange=()=>{
  const name=$("name").value.trim().replace(/[^a-z0-9_.-]+/gi,"_").replace(/^[._]+|[._]+$/g,"")||"world";
  if (cfg.name!==name) {remember();cfg.name=name;}
  $("name").value=name;command();
};

// Viewport tools
function setMode(tool) {
  mode=tool; app.dataset.mode=tool;
  if (mode==="place") {
    if (view==="result") changeView("layout");
    pressed($("pins"),true);
    renderAnchors();
  }
  for(const btn of document.querySelectorAll("[data-mode]")) pressed(btn,btn.dataset.mode===tool);
  redraw();
}
function redraw() {
  if(!cfg) return;
  const isResult=view==="result";
  $("preview").hidden=!photo; $("result").hidden=!result;
  for(const key of ["layout","preview","result"]) pressed($(key),view===key);
  $("floor").hidden=$("markers").hidden=isResult; $("gl").hidden=!isResult;
  $("compass").hidden=view!=="preview";
  $("spin").hidden=$("viewTop").hidden=!isResult;
  $("pins").disabled=isResult;
  app.classList.toggle("showing-result",isResult);
  if(!isResult){
    viewport.update({anchors:cfg.anchors,grid:cfg.grid,photo,overlay,gridOn:on($("grid"))},view==="layout");
  } else viewer?.grid(on($("grid")));
  $("source").textContent=isResult ? (result.dry_run?"Dry run":"3D result")+" · "+points.toLocaleString()+" points"
    : view==="layout"?(overlay?human(overlay.label)+" guide":"Anchor layout"):dirty?"Preset reference":"Preset preview";
  $("gesture").textContent=isResult?"Drag to orbit · Scroll to zoom"
    : mode==="place"?"Click a cell to add an anchor":mode==="pan"?"Drag to pan · Scroll to zoom":"Drag pins to move · Scroll to zoom";
  zoomLabel();
}
function zoomLabel() { $("zoom").textContent=Math.round((pad()?.zoom||1)*100)+"%"; }
function changeView(next) {
  view=next; viewport.hover(null);
  if (view!=="result") {
    ++loadId; $("vmsg").hidden=true;
    if(on($("spin"))) $("spin").click();
    viewport.reset();
  }
  redraw();
}
$("layout").onclick=()=>changeView("layout");
$("preview").onclick=()=>changeView("preview");
$("result").onclick=()=>{setMode("select");changeView("result");};
$("viewTop").onclick=()=>viewer.top();
$("spin").onclick=()=>{pressed($("spin"),!on($("spin")));viewer.spin(on($("spin")));};
for(const btn of document.querySelectorAll("[data-mode]")) btn.onclick=()=>setMode(btn.dataset.mode);
for(const id of ["grid","pins"]) $(id).onclick=()=>{pressed($(id),!on($(id)));renderAnchors();};
function zoom(factor,e) {pad()?.scale(factor,e); zoomLabel();}
$("minus").onclick=()=>zoom(1/1.2); $("plus").onclick=()=>zoom(1.2);
$("zoom").onclick=()=>zoom(1/pad().zoom);
$("fit").onclick=()=>{pad()?.reset(); zoomLabel();};
app.addEventListener("wheel",e=>{
  e.preventDefault(); zoom(Math.exp(-e.deltaY*.0015),e);
},{passive:false});
let drag=null;
function cellAt(e) {
  const smallCell=document.elementFromPoint(e.clientX,e.clientY)?.closest(".cell");
  if (smallCell) return {x:+smallCell.dataset.x,y:+smallCell.dataset.y,node:smallCell};
  return view==="result"?null:viewport.hit(e);
}
function startDrag(e) {
  if(!cfg || e.button>1 || e.target.closest(".float"))return;
  const source=e.target.closest("[data-index]");
  const mini=e.target.closest("#map");
  if (mini && !source) return;
  const pan=!mini && (mode==="pan" || e.button===1 || e.shiftKey);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,from:!pan&&source?+source.dataset.index:-1,pan,mini};
  if(!source && !mini) app.setPointerCapture(e.pointerId);
}
app.onpointerdown=startDrag; $("map").onpointerdown=startDrag;
document.addEventListener("pointermove",e=>{
  if(!drag) {
    viewport.hover(view!=="result" && app.contains(e.target) && !e.target.closest("button") && mode==="place"?viewport.hit(e):null);
    return;
  }
  if(e.pointerId!==drag.id) return;
  const x=e.clientX-drag.x,y=e.clientY-drag.y;
  if(!drag.moved && Math.hypot(x,y)<4) return;
  drag.x=e.clientX; drag.y=e.clientY; drag.moved=true;
  app.classList.add("dragging");
  if(drag.from>=0) {
    const cell=cellAt(e);
    document.querySelector(".cell.drag")?.classList.remove("drag");
    cell?.node?.classList.add("drag");
    viewport.hover(cell?.node?null:cell);
  } else if(view==="result" && !drag.pan) {
    if(on($("spin"))) $("spin").click();
    viewer.orbit(x,y);
  } else pad().pan(x,y);
});
function endDrag(e) {
  if(!drag || e.pointerId!==drag.id) return;
  const d=drag; drag=null;
  app.classList.remove("dragging"); viewport.hover(null);
  document.querySelector(".cell.drag")?.classList.remove("drag");
  if(e.type==="pointercancel")return;
  const cell=cellAt(e);
  if(d.moved && d.from>=0 && cell) {
    move(d.from,cell.x,cell.y);
  } else if(!d.moved && d.from<0 && !d.pan && cell && !cell.node) {
    const i=at(cell.x,cell.y);
    if(i>=0) select(i);
    else if(mode==="place" || view==="layout") add(cell.x,cell.y);
  }
}
document.addEventListener("pointerup",endDrag);
document.addEventListener("pointercancel",endDrag);

// Library and portable configs
function presetTile(item) {
  const btn=button("tile",item.file,()=>loadCase(item));
  const {w,h}=item.config.grid;
  if(item.photo){
    const img=element("img"); img.alt=""; img.loading="lazy"; img.src=item.photo; img.draggable=false; btn.append(img);
  } else {
    const diagram=element("div","diagram");
    item.config.anchors.forEach((a,i)=>{
      const dot=element("span","dot");
      dot.style.setProperty("--pin",color(i));
      dot.style.left=100*(a.position[0]+.5)/w+"%"; dot.style.top=100*(a.position[1]+.5)/h+"%";
      diagram.append(dot);
    });
    btn.append(diagram);
  }
  btn.append(element("span","tag",w+"×"+h),element("span","caption",item.title));
  if(item===preset) {
    btn.classList.add("selected");
    const check=element("span","checkmark"); check.append(icon("check")); btn.append(check);
  }
  return btn;
}
function renderShelf() {
  const shelf=$("shelf"), runs=on($("resultsTab"));
  const scroll=shelf.scrollLeft; shelf.replaceChildren();
  $("nresults").textContent=results.length;
  $("browse").hidden=runs;
  if(!runs) {
    for (const item of presets) shelf.append(presetTile(item));
  } else if(!results.length) {
    shelf.append(element("p","empty","No results yet. Start a run to save a world here."));
  } else {
    for(const item of results){
      const card=button("tile runTile",item.run,()=>openResult(item,true));
      card.classList.toggle("selected",item.run===result?.run);
      card.append(icon("cube"),element("span","",item.run),element("small","",(item.dry_run?"Dry run":"3D world")+" · "+new Date(item.mtime*1000).toLocaleDateString()));
      shelf.append(card);
    }
  }
  shelf.scrollLeft=scroll;
  requestAnimationFrame(shelfButtons);
}
function shelfButtons() {
  const el=$("shelf");
  $("prev").disabled=el.scrollLeft<2; $("next").disabled=el.scrollLeft+el.clientWidth>=el.scrollWidth-2;
}
function showShelf(runs) {
  const changed=on($("resultsTab"))!==runs;
  pressed($("presetTab"),!runs);pressed($("resultsTab"),runs);
  renderShelf();
  if(changed) $("shelf").scrollLeft=0;
  $("shelf").querySelector(".selected")?.scrollIntoView({block:"nearest",inline:"nearest",behavior:"instant"});
}
new ResizeObserver(shelfButtons).observe($("shelf"));
$("shelf").onscroll=shelfButtons;
$("prev").onclick=()=>$("shelf").scrollBy({left:-$("shelf").clientWidth*.85});
$("next").onclick=()=>$("shelf").scrollBy({left:$("shelf").clientWidth*.85});
$("collapse").onclick=()=>main.classList.toggle("fold");
$("presetTab").onclick=()=>{main.classList.remove("fold"); showShelf(false);};
$("resultsTab").onclick=async()=>{
  main.classList.remove("fold"); showShelf(true);
  try {results=await api("results");renderShelf();} catch(e){notify(e.message);}
};
function catalog() {
  const q=$("search").value.trim().toLowerCase();
  const matches=presets.filter(p=>{
    const guide=guideOf(p.config);
    return (!on($("onlyGuided")) || guide) &&
      [p.title,p.file,guide?.image,guide?.classes?.[0]?.name,...p.config.anchors.map(a=>a.id)].join(" ").toLowerCase().includes(q);
  });
  $("catalog").replaceChildren(...matches.map(presetTile));
  if (!matches.length) $("catalog").append(element("p","empty","No matching presets."));
}
$("browse").onclick=$("choose").onclick=()=>{
  pressed($("onlyGuided"),false);
  $("search").value=""; catalog(); $("libraryDialog").showModal(); $("search").focus();
};
$("onlyGuided").onclick=()=>{pressed($("onlyGuided"),!on($("onlyGuided")));catalog();};
$("search").oninput=catalog;
$("close").onclick=()=>$("libraryDialog").close();
$("libraryDialog").onclick=e=>{if(e.target===$("libraryDialog")) $("libraryDialog").close();};
$("import").onclick=()=>$("file").click();
$("file").onchange=async e=>{
  const file=e.target.files[0]; if(!file)return;
  try {
    if(file.size>2e6) throw Error("Choose a JSON config smaller than 2 MB.");
    const config=JSON.parse(await file.text());
    const {w,h}=config.grid || {};
    if (![w,h].every(n=>Number.isInteger(n)&&n>0&&n<=16) || !Array.isArray(config.anchors)
      || config.anchors.some(a=>typeof a?.id!=="string" || !Array.isArray(a.position) || a.position.length!==2
        || a.position.some((n,k)=>!Number.isInteger(n)||n<0||n>=(k?h:w)))
      || new Set(config.anchors.map(a=>a.position.join())).size!==config.anchors.length
      || [config.anchorworld,config.morphing].some(v=>v!=null&&(typeof v!=="object"||Array.isArray(v)))) {
      throw Error("Expected a 1–16 grid and one anchor per occupied cell.");
    }
    config.name=String(config.name || file.name.replace(/\.json$/i,""));
    loadCase({config,title:human(config.name),file:file.name});
  }catch(err){notify("Could not import. "+err.message);}
  e.target.value="";
};
function downloads(show) {
  $("downloads").hidden=!show; $("export").setAttribute("aria-expanded",String(show));
  const files=$("files"); files.replaceChildren();
  if(view==="result" && result) for(const name of result.files){
    const link=element("a","",name.endsWith(".json")?"Run config (.json)":"Scene (."+name.split(".").pop()+")");
    link.href="/api/file?"+new URLSearchParams({run:result.run,name}); link.download=name;
    link.prepend(icon("download")); link.onclick=()=>downloads(false); files.append(link);
  }
}
$("export").onclick=()=>downloads($("downloads").hidden);
document.addEventListener("click",e=>{if(!e.target.closest(".export"))downloads(false);});
$("saveConfig").onclick=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify(cfg,null,2)],{type:"application/json"}));
  const a=element("a"); a.href=url; a.download=cfg.name+".json"; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000); downloads(false);
};
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"){downloads(false);$("scene").classList.remove("open");$("inspector").classList.remove("open");}
  if(!cfg || $("libraryDialog").open || e.target.matches("input,textarea,select,[contenteditable]"))return;
  if(e.ctrlKey || e.metaKey) {
    if(e.key.toLowerCase()==="z"){e.preventDefault();$(e.shiftKey?"redo":"undo").click();}
    return;
  }
  const key=e.key.toLowerCase();
  const tools={v:"select",a:"place",h:"pan",escape:"select"};
  if(tools[key]) setMode(tools[key]);
  const buttons={g:"grid",l:"pins",f:"fit",delete:"remove",backspace:"remove"};
  if (buttons[key] && (!["delete","backspace"].includes(key)||view!=="result")) $(buttons[key]).click();
});

// Job lifecycle and result viewer
let busy=false, logNext=0, lastRun="", missing=[], cuda=null;
function command() {
  if(!cfg || busy) return;
  $("cmd").textContent="python -m pipeline.build_anchorworld --config outputs/"+cfg.name+"/ui_config.json --out outputs/"+cfg.name+" --seed "+$("seed").value+($("dry").checked?" --dry_run":"");
}
function setBusy(value) {
  busy=value; $("run").hidden=value; $("stop").hidden=!value; $("stop").disabled=false;
  $("dry").disabled=value; $("live").classList.toggle("on",value);
}
function status(text,error=false,percent=null) {
  $("running").hidden=false; $("status").textContent=text;
  $("running").classList.toggle("bad",error);
  $("progress").hidden=!busy;
  if(percent===null) $("progress").removeAttribute("value"); else $("progress").value=percent;
}
function setupDry() {
  const dry=$("dry").checked;
  $("run").lastChild.textContent=dry?"Start dry run":"Generate world";
  $("dryInfo").textContent=dry?"Use placeholder points":cuda===false?"CUDA unavailable":missing.length?"Models not found":"No GPU needed";
  $("dryInfo").title=missing.length?"Missing model folders: "+missing.join(", "):cuda===false?"CUDA unavailable. Restart the server with a GPU for generation.":"Dry runs use synthetic points without GPU inference.";
  command();
}
$("dry").onchange=setupDry;
$("run").onclick=async()=>{
  if(busy || !cfg) return;
  if(!cfg.anchors.length){notify("Place at least one anchor to start."); return;}
  const empty=cfg.anchors.findIndex(a=>!a.image && !a.prompt?.trim());
  if(empty>=0){select(empty); $("prompt").focus(); notify("Describe the selected anchor before running."); return;}
  if (!$("dry").checked && missing.length) {
    status("Missing models. Check ANCHORWORLD_MODEL_DIR or enable Dry run.",true);
    return;
  }
  if (!$("dry").checked && cuda===false) {
    status("CUDA is unavailable. Start the server on a GPU or enable Dry run.",true);
    return;
  }
  setBusy(true); status("Starting…"); $("log").textContent=""; logNext=0;
  try {
    const start=await api("run",{config:cfg,name:cfg.name,seed:$("seed").value,dry_run:$("dry").checked});
    lastRun=start.run; tab(true); $("activityInfo").textContent=lastRun; poll();
  } catch(e) {
    setBusy(false); status(e.message,true);
    if(e.message.includes("already in progress")) poll();
  }
};
$("stop").onclick=async()=>{
  $("stop").disabled=true;
  try{await api("stop",{});}catch(e){$("stop").disabled=false; notify(e.message);}
};
async function poll(initial=false) {
  try {
    const j=await api("job?since="+logNext);
    if(j.status==="idle" || (initial && j.status!=="running")){ setBusy(false); return; }
    if(j.run!==lastRun && logNext){logNext=0; $("log").textContent=""; return poll();}
    lastRun=j.run; logNext=j.next; $("cmd").textContent=j.cmd;
    $("activityInfo").textContent=(j.dry_run?"Dry run · ":"")+j.run;
    const log=$("log"), atEnd=log.scrollHeight-log.scrollTop-log.clientHeight<35;
    if(j.lines?.length) {
      log.textContent=(log.textContent+j.lines.join("\n")+"\n").slice(-180000);
      if(atEnd) log.scrollTop=log.scrollHeight;
    }
    const elapsed=Math.round(j.elapsed)+"s";
    setBusy(j.status==="running");
    if(busy){
      const step=j.step || (j.windows_done?[j.windows_done,j.windows_total]:null);
      status(human(j.stage)+(step?" · "+step.join("/"):"")+" · "+elapsed,false,step?step[0]/step[1]*100:null);
      setTimeout(()=>poll(),900);
    }else if(j.status==="done"){
      status((j.dry_run?"Dry run":"Generation")+" complete · "+elapsed);
      results=await api("results");
      const item=results.find(row=>row.run===j.result);
      if(item) { showShelf(true); openResult(item,true); }
    }else status((j.status==="stopped"?"Stopped":"Failed · See Activity")+" · "+elapsed,true);
  }catch(e){
    if(busy) {status("Reconnecting to the run…",true);setTimeout(()=>poll(),2500);}
    else status(e.message,true);
  }
}
async function openResult(item,restoreConfig=false) {
  const request=++loadId;
  const configName=item.files.find(name=>name.endsWith(".json"));
  $("vmsg").hidden=false; $("vmsg").textContent="Loading "+item.run+"…";
  try {
    const [res,config]=await Promise.all([
      fetch("/api/points?"+new URLSearchParams({run:item.run})),
      restoreConfig && configName
        ? fetch("/api/file?"+new URLSearchParams({run:item.run,name:configName}))
            .then(r=>r.ok?r.json():null).catch(()=>null)
        : null
    ]);
    if(!res.ok) throw Error((await res.json()).error);
    const buffer=await res.arrayBuffer();
    if(request!==loadId) return;
    viewer??=createViewer($("gl"));
    points=viewer.open(buffer);
    if(config?.grid && Array.isArray(config.anchors)) {
      config.name ||= item.run;
      const match=presets.find(p=>p.config.name===config.name && JSON.stringify(p.config.anchors)===JSON.stringify(config.anchors)
        && p.config.grid.w===config.grid.w && p.config.grid.h===config.grid.h);
      loadCase({...match,config,title:match?.title || human(config.name || item.run)});
    } else if(restoreConfig) {
      notify("No saved config for this world. The editor still has your previous layout.");
    }
    result=item; $("result").title=item.run;
    setMode("select"); changeView("result"); viewer.reset(); zoomLabel();
    $("vmsg").hidden=true; $("inspector").classList.remove("open");
    showShelf(true);
  }catch(e){
    if(request!==loadId)return;
    $("vmsg").hidden=true; notify(e.message);
  }
}

async function boot() {
  $("run").disabled=true; $("dry").disabled=true;
  const setup=api("setup").catch(()=>({missing:[],cuda:null}));
  const [rows,history]=await Promise.all([api("configs"),api("results")]);
  results=history;
  const index=new Map(featured.map(([file,title,image],order)=>[file,{title,photo:"/previews/"+image+".jpg",order}]));
  presets=rows.map(p=>{
    const name=p.file.replace(/\.json$/,"");
    return {...p,order:999,title:human(name),...index.get(name)};
  }).sort((a,b)=>a.order-b.order);
  if(!presets.length)throw Error("No presets found in configs/.");
  const query=new URLSearchParams(location.search);
  loadCase(presets.find(p=>p.file===query.get("preset")+".json") || presets[0]);
  if (query.get("view")==="layout") changeView("layout");
  const saved=results.find(item=>item.run===query.get("run"));
  if (saved) openResult(saved,true);
  ({missing,cuda}=await setup);
  $("dry").checked=missing.length>0 || cuda===false; setupDry();
  await poll(true);
  $("run").disabled=false;
}
boot().catch(e=>{ $("vmsg").hidden=false; $("vmsg").textContent=e.message; });
