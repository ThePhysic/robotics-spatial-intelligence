const byId = id => document.getElementById(id);
const slider = byId('time');
const play = byId('play');
const camera = byId('frame');
const canvas = byId('map');
const recorded = document.documentElement.dataset.source === 'static';
let source, first, last, active = 0, revision = 0, timer, shownImage;
let eventButtons = [];

async function json(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Recording data unavailable');
  return response.json();
}

function seconds(ns) {
  return (Number(ns) / 1e9).toFixed(1) + ' s';
}

function imageAt(path) {
  if (path === shownImage) return;
  shownImage = path;
  camera.hidden = true;
  const message = byId('missing');
  message.hidden = false;
  message.textContent = path ? 'Loading observation…' : 'Camera observation missing';
  if (!path) {
    camera.removeAttribute('src');
    return;
  }
  const pending = new Image();
  pending.onload = () => {
    if (shownImage !== path) return;
    camera.src = path;
    camera.hidden = false;
    message.hidden = true;
  };
  pending.onerror = () => {
    if (shownImage === path) {
      shownImage = undefined;
      message.textContent = 'Could not load this observation';
    }
  };
  pending.src = path;
}

function draw(history, extent) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!extent.length) return;
  const xs = extent.map(point => point[0]);
  const zs = extent.map(point => point[1]);
  const x = Math.min(...xs), z = Math.min(...zs);
  const scale = Math.min(556 / Math.max(.2, Math.max(...xs) - x),
                         396 / Math.max(.2, Math.max(...zs) - z));
  const project = point => [42 + (point[0] - x) * scale, 438 - (point[1] - z) * scale];
  ctx.strokeStyle = '#263645';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 40; x < 640; x += 40) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 480);
  }
  for (let y = 40; y < 480; y += 40) {
    ctx.moveTo(0, y);
    ctx.lineTo(640, y);
  }
  ctx.stroke();
  ctx.strokeStyle = ctx.fillStyle = '#75e2c1';
  ctx.lineWidth = 3;
  ctx.beginPath();
  let connected = false;
  for (const point of history) {
    if (!point) {
      connected = false;
      continue;
    }
    const [px, py] = project(point);
    if (recorded && connected) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
    connected = true;
    ctx.fillRect(px - 1, py - 1, 3, 3);
  }
  ctx.stroke();
  if (history.at(-1)) {
    ctx.beginPath();
    ctx.arc(...project(history.at(-1)), 6, 0, Math.PI * 2);
    ctx.fill();
  }
}

function update(sample, detail) {
  imageAt(sample.image);
  byId('status').textContent = sample.state?.state ?? 'No tracking state';
  byId('event-detail').textContent = detail ?? '';
  const capture = sample.capture ?? '—';
  byId('timing').title = capture + ' ns' + (sample.delivery ? ' / ' + sample.delivery + ' ns' : '');
  const timing = recorded && sample.image
    ? seconds(capture) + ' / +' + (Number(BigInt(sample.delivery) - BigInt(capture)) / 1e6).toFixed(2) + ' ms'
    : recorded ? seconds(capture) + ' / —' : capture + ' ns';
  byId('timing').textContent = timing;
  byId('inliers').textContent = sample.state?.inliers ?? '—';
  byId('processing').textContent = Number.isFinite(sample.state?.processing_ms)
    ? sample.state.processing_ms.toFixed(1) + ' ms' : '—';
  byId('accel').textContent = Number.isFinite(sample.accel_z)
    ? sample.accel_z.toFixed(3) + ' m/s²' : '—';
}

async function display() {
  const request = ++revision;
  try {
    if (recorded) {
      const index = Number(slider.value);
      const sample = source.frames[index];
      byId('stamp').textContent = seconds(sample.capture);
      let detail;
      for (const [event, button] of eventButtons) {
        const selected = event.capture === sample.capture;
        button.setAttribute('aria-current', String(selected));
        if (selected) detail = event.matched
          ? 'Verified match to the keyframe at ' + seconds(event.matched)
          : event.label;
      }
      update(sample, detail);
      draw(source.positions.slice(0, index + 1), source.extent);
    } else {
      const t = first + (last - first) * BigInt(slider.value) / 10000n;
      const sample = await json('./state?t=' + t);
      if (request !== revision) return;
      sample.image = sample.missing ? null : './image?seq=' + sample.image_seq;
      byId('stamp').textContent = seconds(t - first);
      update(sample, [sample.marker?.kind, sample.marker?.detail].filter(Boolean).join(' · '));
      draw(sample.trajectory, sample.trajectory);
    }
    slider.setAttribute('aria-valuetext', byId('stamp').textContent);
  } catch (error) {
    if (request === revision) byId('status').textContent = error.message;
  }
}

function stop() {
  ++active;
  clearTimeout(timer);
  play.textContent = 'Play';
}

slider.oninput = () => { stop(); display(); };
play.onclick = () => {
  if (play.textContent === 'Pause') { stop(); return; }
  if (slider.value === slider.max) slider.value = 0;
  play.textContent = 'Pause';
  const start = performance.now(), base = Number(slider.value), run = ++active;
  async function tick() {
    const elapsed = (performance.now() - start) * 1e6;
    if (recorded) {
      const target = Number(source.frames[base].capture) + elapsed;
      let index = Number(slider.value);
      while (index < source.frames.length - 1 && Number(source.frames[index + 1].capture) <= target) {
        index++;
      }
      slider.value = index;
    } else {
      slider.value = Math.min(10000, base + Math.floor(elapsed * 10000 / Number(last - first || 1n)));
    }
    await display();
    if (run !== active) return;
    if (slider.value === slider.max) stop();
    else timer = setTimeout(tick, recorded ? 45 : 250);
  }
  tick();
};

async function init() {
  if (recorded) {
    source = await json('./recording.json');
    source.positions = source.frames.map(frame => frame.position);
    source.extent = source.positions.filter(Boolean);
    slider.max = String(source.frames.length - 1);
    eventButtons = source.events.map(event => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = event.label + ' · ' + seconds(event.capture);
      button.onclick = () => {
        stop();
        slider.value = source.frames.findIndex(frame => frame.capture === event.capture);
        display();
      };
      byId('events').append(button);
      return [event, button];
    });
  } else {
    const info = await json('./info');
    first = BigInt(info.start);
    last = BigInt(info.end);
  }
  slider.disabled = play.disabled = false;
  await display();
}

init().catch(error => {
  byId('status').textContent = byId('missing').textContent = error.message;
});
