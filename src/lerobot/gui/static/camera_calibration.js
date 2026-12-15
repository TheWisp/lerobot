// Camera Calibration section of Robot Setup. One row says what to do and offers one
// button; the worker that owns the robot decides both (see robots/arm_calibration/worker.py).

const CameraCalibration = (() => {
  let poll = null;
  let lastState = null;
  let statusFor = null;

  const API = '/api/robot/calibration';
  const BUTTONS = {
    start: 'Start', touch: 'Touch', verify: 'Verify', save: 'Save', touch_more: 'Touch more',
    close_gripper: 'Close gripper', resume: 'Resume', release: 'Release', end: 'Done',
  };

  function rgbdCameras() {
    const cams = currentProfile?.data?.cameras || {};
    return Object.entries(cams).filter(([, c]) => c.type === 'zed' || c.type === 'intelrealsense').map(([n]) => n);
  }

  function render() {
    const cams = rgbdCameras();
    let html = '<div class="rest-position-section" id="calib-section"><h3>Camera Calibration</h3>';
    if (!cams.length) {
      html += '<div class="rest-position-empty">Add a depth camera (ZED or RealSense) to this profile first.</div></div>';
      return html;
    }
    html += '<div class="calib-bar">';
    html += `<label>Camera <select id="calib-camera">${cams.map((c) => `<option>${esc(c)}</option>`).join('')}</select></label>`;
    html += '<span id="calib-arms"></span>';
    html += `<a class="calib-link" href="${API}/tags.pdf" target="_blank" rel="noopener">Print tags (PDF)</a>`;
    html += '<span id="calib-status" class="calib-status"></span>';
    html += '</div>';
    html += '<div class="calib-views" id="calib-views" style="display:none">';
    html += '<div class="calib-3d" id="calib-3d"></div>';
    html += '<img id="calib-image" class="calib-image" alt="fixed camera, live">';
    html += '</div>';
    html += '<div class="calib-row"><div><div id="calib-row-text">Print the tags and put them where the camera sees them and the arm reaches them, spread out. Starting takes the robot and the camera.</div>';
    html += '<div id="calib-row-detail" class="calib-detail"></div></div>';
    html += '<button class="btn-small" id="calib-row-btn" onclick="CameraCalibration.press()">Start</button></div>';
    html += '<details class="calib-details"><summary>show details</summary><div id="calib-touches"></div>';
    html += '<div class="calib-detail-actions">';
    html += '<button class="btn-small secondary" onclick="CameraCalibration.send({cmd:\'verify\'})">Verify now</button>';
    html += '<button class="btn-small secondary" onclick="CameraCalibration.send({cmd:\'save\'})">Save anyway</button>';
    html += '<button class="btn-small secondary" onclick="CameraCalibration.send({cmd:\'refit_arm\'})">Refit the arm (tool point and zeros)</button>';
    html += '<button class="btn-small secondary" onclick="CameraCalibration.send({cmd:\'end\'})">End</button>';
    html += '<button class="btn-small danger" onclick="CameraCalibration.stop()">Stop without moving</button>';
    html += '</div></details>';
    html += '</div>';
    return html;
  }

  async function init() {
    if (!document.getElementById('calib-row-btn')) return; // No depth camera: render() drew only a note.
    const img = document.getElementById('calib-image');
    if (img) img.addEventListener('click', pickCorner);
    const select = document.getElementById('calib-camera');
    if (select) select.addEventListener('change', refreshStatus);
    await refreshStatus();
    if (!poll) poll = setInterval(tick, 300);
    tick();
  }

  async function refreshStatus() {
    const camera = document.getElementById('calib-camera')?.value;
    if (!currentProfile || !camera) return;
    statusFor = `${currentProfile.name}/${camera}`;
    try {
      const r = await fetch(`${API}/status?profile=${encodeURIComponent(currentProfile.name)}&camera=${encodeURIComponent(camera)}`);
      const d = await r.json();
      const el = document.getElementById('calib-status');
      if (el && d.arms) {
        el.textContent = d.arms.map((a) => {
          const miss = a.revisit && a.revisit.median_m != null ? `, miss ${(a.revisit.median_m * 1000).toFixed(1)} mm` : '';
          return `${a.name || 'arm'}: ${a.status}${miss}`;
        }).join(' · ');
      } else if (el) {
        el.textContent = d.detail || '';
      }
    } catch (e) { /* status is informational */ }
  }

  async function tick() {
    if (!document.getElementById('calib-row-btn')) { clearInterval(poll); poll = null; return; }
    let st;
    try { st = await (await fetch(`${API}/state`)).json(); } catch (e) { return; }
    lastState = st;
    const views = document.getElementById('calib-views');
    const text = document.getElementById('calib-row-text');
    const detail = document.getElementById('calib-row-detail');
    const btn = document.getElementById('calib-row-btn');
    if (!st.running) {
      if (views) views.style.display = 'none';
      if (st.failure || st.output) {
        text.textContent = 'The session stopped.';
        detail.textContent = st.failure || (st.output || '').split('\n').slice(-3).join(' ');
      }
      btn.textContent = 'Start';
      btn.dataset.action = 'start';
      btn.disabled = false;
      document.getElementById('calib-arms').innerHTML = '';
      return;
    }
    if (views.style.display === 'none') {
      views.style.display = 'flex';
      document.getElementById('calib-3d').innerHTML = '<iframe src="/static/urdf_viz.html?mode=calibration&v=11" title="3D robot view, drag the handle to move the arm"></iframe>';
    }
    document.getElementById('calib-image').src = `${API}/frame.jpg?t=${Date.now()}`;
    const row = st.row || {};
    text.textContent = row.text || '';
    detail.textContent = [row.detail, st.message].filter(Boolean).join(' · ');
    const action = row.button || null;
    btn.dataset.action = action || '';
    btn.textContent = action ? (action.startsWith('arm:') ? `Calibrate ${action.slice(4)}` : BUTTONS[action] || action) : '—';
    btn.disabled = !action;
    const arms = (st.arms || []).filter((a) => a.name);
    document.getElementById('calib-arms').innerHTML = arms.length > 1
      ? 'Arm ' + arms.map((a) => `<button class="btn-small ${a.name === st.picked ? '' : 'secondary'}" onclick="CameraCalibration.send({cmd:'arm',name:'${a.name}'})">${esc(a.name)}</button>`).join('')
      : '';
    const list = document.getElementById('calib-touches');
    if (list) {
      list.innerHTML = (st.touches || []).map((t, i) => {
        const miss = t.miss_m != null ? ` · miss ${(t.miss_m * 1000).toFixed(1)} mm` : '';
        const wait = t.confirmed ? '' : ' · unconfirmed';
        return `<div class="calib-touch">${i + 1}. ${t.kind} · tag ${t.tag} corner ${t.corner}${miss}${wait} <button class="btn-small secondary" onclick="CameraCalibration.send({cmd:'remove_touch',index:${i}})">remove</button></div>`;
      }).join('');
    }
  }

  async function send(body) {
    try {
      const r = await fetch(`${API}/command`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (!r.ok) showToast('Calibration', (await r.json()).detail || 'Command refused', 'error');
    } catch (e) { showToast('Calibration', String(e), 'error'); }
  }

  async function press() {
    const action = document.getElementById('calib-row-btn').dataset.action || 'start';
    if (action === 'start') {
      const camera = document.getElementById('calib-camera').value;
      const r = await fetch(`${API}/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile: currentProfile.name, camera }) });
      if (!r.ok) showToast('Calibration', (await r.json()).detail || 'Could not start', 'error');
      return;
    }
    if (action.startsWith('arm:')) return send({ cmd: 'arm', name: action.slice(4) });
    await send({ cmd: action });
    if (action === 'save') setTimeout(refreshStatus, 800);
  }

  async function stop() {
    await fetch(`${API}/stop`, { method: 'POST' });
  }

  // A click on the image picks the nearest tag corner.
  function pickCorner(e) {
    const img = e.currentTarget;
    if (!lastState || !lastState.tags || !img.naturalWidth) return;
    const rect = img.getBoundingClientRect();
    const x = (e.clientX - rect.left) * img.naturalWidth / rect.width;
    const y = (e.clientY - rect.top) * img.naturalHeight / rect.height;
    let best = null;
    for (const tag of lastState.tags) {
      if (!tag.measured) continue;
      tag.corners_px.forEach((c, k) => {
        const d = Math.hypot(c[0] - x, c[1] - y);
        if (!best || d < best.d) best = { d, tag: tag.uid, corner: k };
      });
    }
    if (best && best.d < 40) send({ cmd: 'pick', tag: best.tag, corner: best.corner });
  }

  return { render, init, send, press, stop };
})();
