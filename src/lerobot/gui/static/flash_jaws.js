// Run tab's Gripper panel: live jaw calls for the running teleop or record session (/api/run/flash/jaws).
// One row per gripper: its state, the numbers behind it, and the last seconds of its gap drawn against its level.
// Also the label FLASH puts on its wrist camera view (showFlashJawLabel).
function flashGripperName(key) {
    return key.replace(/\.pos$/, '').replace(/_/g, ' ');
}

// A wrist camera tile's gripper label: each of `grippers` ([{key, state}]) with its state, or else `reason`.
// Every gripper goes on every wrist tile, since nothing records which gripper a camera rides on. Rewritten only
// when it changes, so a player may call it every frame.
function showFlashJawLabel(tile, grippers, reason) {
    let element = tile.querySelector(':scope > .flash-jaw-label');
    const parts = grippers?.length ? grippers.map(g => [flashGripperName(g.key), g.state ?? '–']) : null;
    const text = parts ? JSON.stringify(parts) : reason || '';
    if (!text) { element?.remove(); return; }
    if (element?.dataset.text === text) return;
    if (!element) {
        element = document.createElement('div');
        element.className = 'flash-jaw-label';
        tile.append(element);
    }
    element.dataset.text = text;
    element.title = parts ? '' : reason;
    element.classList.toggle('reason', !parts);
    element.replaceChildren(...(parts ? parts.flatMap(([name, state], i) => {
        const value = document.createElement('span');
        value.className = 'flash-jaw-state';
        value.dataset.state = state;
        value.textContent = state;
        return [...(i ? [' · '] : []), `${name}: `, value];
    }) : [reason]));
}

const flashJaws = (() => {
    const POLL_MS = 100;
    const COLORS = { touching: '#e74c3c', free: '#4fc3f7', moving: '#666', level: '#f1c40f', band: 'rgba(79,195,247,0.12)', zero: '#222' };
    let active = false;
    let session = 0;  // Counts starts and stops: a poll loop runs only while its start is the latest.
    let since = 0;
    let historyS = 10;
    const rows = new Map();

    const panel = () => document.getElementById('flash-jaws-rows');

    function showTab(show) {
        const tab = document.getElementById('run-bottom-tab-gripper');
        if (tab) tab.style.display = show ? '' : 'none';
        if (!show && tab?.classList.contains('active')) _switchBottomTab('output');
    }

    function start() {
        if (active) return;
        active = true;
        since = 0;
        rows.clear();
        panel()?.replaceChildren();
        loop(++session);
    }

    function stop() {
        active = false;
        session++;
        showTab(false);
    }

    // One request at a time: the next goes out once the last is answered, so a slow link never gets two answers
    // carrying the same frames.
    async function loop(own) {
        while (own === session) {
            const began = performance.now();
            await poll(own);
            await new Promise(resolve => setTimeout(resolve, Math.max(0, POLL_MS - (performance.now() - began))));
        }
    }

    const label = flashGripperName;

    function number(value) {
        return value == null ? '–' : value.toFixed(2);
    }

    function row(key) {
        let entry = rows.get(key);
        if (entry) return entry;
        const element = document.createElement('div');
        element.className = 'jaw-row';
        element.innerHTML = `<div class="jaw-head"><span class="jaw-name"></span><span class="jaw-state"></span>`
            + `<span class="jaw-numbers"></span></div><canvas class="jaw-strip"></canvas>`;
        element.querySelector('.jaw-name').textContent = label(key);
        panel().appendChild(element);
        entry = { element, frames: [], latest: null };
        rows.set(key, entry);
        return entry;
    }

    function message(text) {
        rows.clear();
        const note = document.createElement('div');
        note.className = 'latency-empty';
        note.textContent = text;
        panel()?.replaceChildren(note);
    }

    async function poll(own) {
        let data;
        try {
            const res = await fetch(`/api/run/flash/jaws?since=${since}`);
            if (!res.ok) return;
            data = await res.json();
        } catch (e) { return; }
        if (own !== session) return;
        if (!data.available && !data.reason) { stop(); return; }  // Nothing to show for this run.
        showTab(true);
        if (!data.available) { message(data.reason); return; }
        if (!rows.size) panel().replaceChildren();
        historyS = data.history_s;
        for (const gripper of data.grippers) {
            const entry = row(gripper.key);
            entry.latest = gripper;
            entry.frames.push(...gripper.frames);
            if (entry.frames.length) since = Math.max(since, entry.frames[entry.frames.length - 1][0]);
        }
        for (const entry of rows.values()) {
            entry.frames = entry.frames.filter(frame => frame[0] > since - historyS);
            render(entry, data.error);
        }
    }

    function render(entry, error) {
        const g = entry.latest;
        const state = entry.element.querySelector('.jaw-state');
        // Once the calls have stopped, the last one is no longer the gripper's state.
        state.textContent = error ? '–' : g.state ?? 'waiting';
        state.className = `jaw-state ${error ? '' : g.state ?? ''}`;
        entry.element.querySelector('.jaw-numbers').textContent = error
            || `gap ${number(g.gap)} · level ${number(g.level)} · `
            + `free gap ${number(g.free_band[0])} to ${number(g.free_band[1])}`;
        if (document.getElementById('run-bottom-panel-gripper')?.style.display !== 'none') draw(entry);
    }

    function draw(entry) {
        const canvas = entry.element.querySelector('canvas');
        const ratio = window.devicePixelRatio || 1;
        const width = canvas.clientWidth, height = canvas.clientHeight;
        if (!width || !height) return;
        canvas.width = width * ratio;
        canvas.height = height * ratio;
        const ctx = canvas.getContext('2d');
        ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
        ctx.clearRect(0, 0, width, height);
        const { level, free_band: band } = entry.latest;
        const gaps = entry.frames.map(frame => frame[1]);
        let low = Math.min(0, ...gaps, band[0]);
        let high = Math.max(level, ...gaps);
        const pad = 0.1 * (high - low || 1);
        low -= pad;
        high += pad;
        const y = gap => height - ((gap - low) / (high - low)) * height;
        const x = t => ((t - (since - historyS)) / historyS) * width;
        ctx.fillStyle = COLORS.band;
        ctx.fillRect(0, y(band[1]), width, y(band[0]) - y(band[1]));
        ctx.strokeStyle = COLORS.zero;
        ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(width, y(0)); ctx.stroke();
        ctx.strokeStyle = COLORS.level;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(0, y(level)); ctx.lineTo(width, y(level)); ctx.stroke();
        ctx.setLineDash([]);
        ctx.lineWidth = 2;
        for (let i = 1; i < entry.frames.length; i++) {
            const [t0, g0] = entry.frames[i - 1], [t1, g1, s1] = entry.frames[i];
            ctx.strokeStyle = COLORS[s1];
            ctx.beginPath(); ctx.moveTo(x(t0), y(g0)); ctx.lineTo(x(t1), y(g1)); ctx.stroke();
        }
        ctx.lineWidth = 1;
    }

    return { start, stop };
})();
