// The preset thumbnails use an oblique camera.
// Project the editable lattice into its ground plane; layout mode is orthographic.
export function createViewport(canvas, markers, hooks) {
  const ctx = canvas.getContext("2d");
  let w, h, frame, data, image, hovered, layout = false;
  let zoom = 1, dx = 0, dy = 0;
  let cells = [];

  function project(u, v) {
    const {left, top, width, height} = frame;
    if (layout) return [left + width * u, top + height * v];
    const depth = u - v, scale = 1 / (1 - .305 * depth);
    return [left + width * (.5 + .49 * (u + v - 1) * scale),
            top + height * (.36 + .402 * depth * scale)];
  }

  function fit() {
    const {grid,overlay} = data;
    const plane = overlay || grid;
    const aspect = layout ? plane.w / plane.h : 960 / 616;
    const width = Math.min(w * (layout ? .78 : .88), Math.max(h - 96, h * .64) * aspect) * zoom;
    frame = {width, height:width / aspect, left:(w-width)/2 + dx, top:(h-width/aspect)/2 + dy + 5};
  }

  function segment(a, b) {
    ctx.moveTo(...a);
    ctx.lineTo(...b);
  }

  function floor() {
    const {width, height} = frame;
    ctx.beginPath();
    if (layout) {
      const step = Math.max(14, width / data.grid.w / 3);
      for (let x = frame.left % step; x < w; x += step) segment([x,0],[x,h]);
      for (let y = frame.top % step; y < h; y += step) segment([0,y],[w,y]);
    } else {
      // Each line is extended toward the same vanishing point as the poster.
      const lines = Math.min(56, Math.ceil(Math.max(w/width, h/height)*12));
      for (let i = -lines; i <= lines; i++) {
        const k = i / 9;
        segment(project(k,k+8), project(k,k-3.18));
        segment(project(k-8,k), project(k+3.18,k));
      }
    }
    ctx.strokeStyle = "rgba(192,201,220,.125)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalCompositeOperation = "destination-in";
    const fade = ctx.createRadialGradient(w/2,h*.54,0,w/2,h*.54,Math.max(w,h)*.73);
    fade.addColorStop(0, "#fff"); fade.addColorStop(.54, "#fffc"); fade.addColorStop(1, "#fff0");
    ctx.fillStyle = fade;
    ctx.fillRect(0,0,w,h);
    ctx.globalCompositeOperation = "source-over";
  }

  function polygon(points, fill, stroke, thickness = 1) {
    ctx.beginPath();
    points.forEach(p => ctx.lineTo(...p));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = thickness; ctx.stroke(); }
  }

  function draw() {
    if (!data || !w || !h) return;
    fit();
    ctx.clearRect(0,0,w,h);
    if (data.gridOn) floor();
    const {left,top,width,height} = frame;
    if (!layout && image) {
      ctx.save();
      ctx.shadowBlur = 25; ctx.shadowOffsetY = 18; ctx.shadowColor = "#050609a0";
      ctx.drawImage(image,left,top,width,height);
      ctx.restore();
    }
    const {w:cols,h:rows} = data.grid;
    const guide = layout && data.overlay;
    // Window centers are one stride apart. The outer cells extend to the
    // edge of the unpadded world, so a mask and its pins share coordinates.
    function axis(i,n,span) {
      if (!guide) return i/n;
      if (i===0 || i===n) return i/n;
      return ((i-.5)*guide.stride + (guide.size-1)/2)/span;
    }
    cells = [];
    for (let y=0; y<rows; y++) for (let x=0; x<cols; x++) {
      const p = (a,b) => project(axis(x+a,cols,guide?.w),axis(y+b,rows,guide?.h));
      const pos = p(.5,.5), points = [p(0,0),p(1,0),p(1,1),p(0,1)];
      cells.push({pos,points,x,y});
      const index = data.anchors.findIndex(a=>a.position[0] === x && a.position[1] === y);
      const hot = hovered?.x === x && hovered?.y === y;
      if (layout) {
        const color = index < 0 ? "#262a32" : hooks.color(index);
        polygon(points, index < 0 ? color : color+"30", data.gridOn ? "#555a65" : "#343841");
        if (index < 0 && Math.min(width/cols,height/rows) > 24) {
          ctx.strokeStyle = "#616675"; ctx.beginPath();
          segment([pos[0]-4,pos[1]], [pos[0]+4,pos[1]]);
          segment([pos[0],pos[1]-4], [pos[0],pos[1]+4]); ctx.stroke();
        }
      }
      if (hot) polygon(points,"#ffce7c29","#ffd381",1.8);
    }
    if (guide) {
      ctx.save();
      ctx.globalAlpha=.86;
      ctx.drawImage(guide.canvas,left,top,width,height);
      ctx.restore();
    }
    markers.childNodes.forEach((node,i) => {
      const [x,y] = data.anchors[i].position;
      const cell = cells[y*cols+x];
      if (!cell) return;
      node.style.left = cell.pos[0]+"px";
      node.style.top = cell.pos[1]+"px";
      node.classList.toggle("small", width/cols < 84 || height/rows < 54 || cell.pos[1] < 66);
    });
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }
  function hit(event) {
    const [x,y] = point(event);
    return cells.find(({points}) => {
      const sides = points.map(([a,b],i) => {
        const [c,d] = points[(i+1)%4];
        return (c-a)*(y-b)-(d-b)*(x-a);
      });
      return sides.every(s => s>=0) || sides.every(s => s<=0);
    });
  }

  new ResizeObserver(() => {
    w = canvas.clientWidth; h = canvas.clientHeight;
    const scale = Math.min(devicePixelRatio,2);
    canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale);
    ctx.setTransform(scale,0,0,scale,0,0); draw();
  }).observe(canvas);

  let source = "";
  function poster(url) {
    if (source === url) return;
    source = url;
    image = null;
    if (!url) return;
    const img = new Image();
    img.onload = () => {
      if (source !== url) return;
      // Composite only the white studio backdrop away at display time.
      const buffer = document.createElement("canvas");
      buffer.width = img.naturalWidth; buffer.height = img.naturalHeight;
      const c = buffer.getContext("2d");
      c.drawImage(img,0,0);
      const pixels = c.getImageData(0,0,buffer.width,buffer.height);
      const rgba = pixels.data;
      for (let i=0;i<rgba.length;i+=4) {
        const value = Math.min(rgba[i],rgba[i+1],rgba[i+2]);
        if (value > 227) rgba[i+3] = (251-value)*11;
      }
      c.putImageData(pixels,0,0);
      image = buffer; draw();
    };
    img.onerror = () => { if (source === url) hooks.noImage(); };
    img.src = url;
  }

  return {
    hit,
    update(model, useLayout) {
      data = model; layout = useLayout;
      poster(model.photo);
      draw();
    },
    hover(cell) {
      if (cell?.x === hovered?.x && cell?.y === hovered?.y) return;
      hovered = cell; draw();
    },
    reset() { dx = dy = 0; zoom = 1; hovered = null; draw(); },
    pan(x,y) { dx += x; dy += y; draw(); },
    scale(factor,event) {
      const next = Math.max(.35, Math.min(4, zoom*factor));
      const [x,y] = event ? point(event) : [w/2,h/2];
      dx += (x-w/2-dx)*(1-next/zoom); dy += (y-h/2-dy)*(1-next/zoom);
      zoom = next; draw();
    },
    get zoom() { return zoom; }
  };
}
