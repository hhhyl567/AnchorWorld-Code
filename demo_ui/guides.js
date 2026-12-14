// Each route is a single world-space mask, shared by all sampling windows.
const routes = [
  ["Fork", "meander_fork_v1.png"],
  ["Loop", "meander_loop_v1.png"],
  ["S-curve", "serpentine_cross_v1.png"]
];
const asset = name => "assets/topology_maps/" + name;
const templates = ["river", "road", "wall"];
export const guideOf = cfg => cfg.filaments || cfg.anchorworld?.filaments;
const filename = g => String(g?.image || "").split("/").pop();
const kind = g => g?.classes?.[0]?.name;
const supported = g => g?.classes?.length === 1 && g.classes[0]?.color === "black"
  && routes.some(([,name]) => asset(name)===g.image || g.image?.endsWith?.("/"+asset(name)));

export function prepareGuide(cfg) {
  const guide = guideOf(cfg);
  if (!supported(guide)) return;
  // Restore bundled paths when opening a run saved on another machine.
  guide.image = asset(filename(guide));
  // Research recipes may reuse a fixed terrain. Edits must recompute it.
  if (guide.geo) delete guide.geo.env_coords_cache;
}

export function createGuides({feature, routesPanel, note, onChange, onReady}) {
  const buttons = routes.map(([title,name]) => {
    const button = document.createElement("button"), img = new Image();
    img.src = "/guides/" + name;
    img.alt = ""; img.draggable = false;
    button.append(img, title);
    button.title = "Show " + title + " in Layout";
    button.onclick = () => onChange(feature.value, name);
    routesPanel.append(button);
    return button;
  });
  feature.onchange = () => onChange(feature.value);

  function update(cfg, original) {
    const guide = guideOf(cfg);
    const custom = feature.querySelector("[value=original]");
    custom.hidden = !original || templates.includes(kind(original));
    custom.textContent = kind(original) || "Original";
    const unavailable = cfg.topology || cfg.anchorworld.topology || (guide && !supported(guide))
      || cfg.anchorworld.cond_mode !== "text" || cfg.anchorworld.fusion_mode !== "latent";
    feature.hidden = !!unavailable;
    note.hidden = !unavailable;
    note.textContent = unavailable ? "Config only · " + (filename(guide || cfg.topology || cfg.anchorworld.topology) || "Custom mode") : "";
    feature.value = !guide ? "" : templates.includes(kind(guide)) ? kind(guide) : "original";
    routesPanel.hidden = !!unavailable || !guide;
    buttons.forEach((button,i) => button.setAttribute("aria-pressed", String(filename(guide)===routes[i][1])));
    if (!guide || unavailable) return null;
    return overlay(cfg,guide);
  }

  // The pipeline uses a square field on the larger real-world dimension.
  // Crop the shorter axis and invert map rows only when the recipe requests it.
  function overlay(cfg,guide) {
    const size = cfg.anchorworld.window_size ?? 64;
    const stride = Math.max(1,Math.round(size*(1-(cfg.anchorworld.overlap_ratio ?? .5))));
    const span = n => (n-1)*stride + size;
    const w = span(cfg.grid.w), h = span(cfg.grid.h), extent = Math.max(w,h);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(1024*w/extent);
    canvas.height = Math.round(1024*h/extent);
    const img = new Image();
    img.onload = () => {
      const ctx = canvas.getContext("2d");
      if (guide.flip_y ?? true) { ctx.translate(0,1024); ctx.scale(1,-1); }
      ctx.drawImage(img,0,0,1024,1024);
      const pixels = ctx.getImageData(0,0,canvas.width,canvas.height);
      const colors = {river:[91,202,255],wall:[210,192,255],lava:[255,110,74]};
      const [r,g,b] = colors[kind(guide)] || [255,198,108];
      const rgba = pixels.data;
      for(let i=0;i<rgba.length;i+=4) {
        rgba[i+3] = 255-rgba[i];
        rgba[i]=r; rgba[i+1]=g; rgba[i+2]=b;
      }
      ctx.putImageData(pixels,0,0);
      onReady(canvas);
    };
    img.onerror = () => { note.hidden=false; note.textContent="Guide image unavailable"; };
    img.src = "/guides/" + filename(guide);
    canvas.setAttribute("aria-label", kind(guide)+" · "+filename(guide));
    return {canvas,w,h,size,stride,label:kind(guide)};
  }
  return {update};
}

// Reuse the complete settings from matching recipes. Changing the path alone
// keeps the class, conditioning and geometric parameters of the current world.
export function setGuide(cfg, presets, original, type, name) {
  const current = guideOf(cfg);
  const parent = cfg.anchorworld.filaments ? cfg.anchorworld : cfg;
  if (!type) { delete parent.filaments; return; }
  const source = name ? current : type==="original" ? original
    : presets.find(p => p.file==="site53_fork_"+type+".json").config.filaments;
  const guide = parent.filaments = structuredClone(source);
  guide.image = asset(name || filename(current) || filename(source));
  prepareGuide(cfg);
}
