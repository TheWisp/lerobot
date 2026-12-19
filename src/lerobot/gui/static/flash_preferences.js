// A panel chooses the lifetime. Controls supply their own names, types, choices
// and defaults. Restoring a value must never dispatch a command to the robot.
const flashPreferences = (() => {
    const scope = '[data-preferences]';
    const selector = 'input:not([type=hidden]):not([type=file]):not([type=password]),select,textarea,' +
        '[role=group][data-mode],button[aria-pressed]:not([data-mode])';
    const key = field => field.dataset.key || field.name || field.id;
    const fields = panel => panel.matches(selector) ? [panel] :
        Array.from(panel.querySelectorAll(selector)).filter(field => key(field) && field.closest(scope) === panel);
    const modes = field => Array.from(field.querySelectorAll('button[data-mode]'));
    function optionValue(field, option) {
        if (field.dataset.type === 'number') return Number(option.value);
        return option.dataset.value === undefined ? option.value : JSON.parse(option.dataset.value);
    }

    function value(field) {
        if (field.matches('[role=group]')) return field.dataset.mode;
        if (field.matches('button')) return field.ariaPressed === 'true';
        if (field.type === 'checkbox') return field.checked;
        if (field.type === 'radio' && !field.checked) return undefined;
        if (field.type === 'number' || field.type === 'range')
            return field.value === '' ? null : field.valueAsNumber / (field.dataset.scale || 1);
        if (field.matches('select')) {
            const option = field.selectedOptions[0];
            if (!option) return undefined;
            return optionValue(field, option);
        }
        return field.value;
    }

    function restoreField(field, saved) {
        if (saved === undefined) return;
        if (field.matches('[role=group]')) {
            const buttons = modes(field);
            if (!buttons.some(button => button.dataset.mode === saved)) return;
            field.dataset.mode = saved;
            for (const button of buttons) button.ariaPressed = String(button.dataset.mode === saved);
        } else if (field.matches('button')) {
            if (typeof saved === 'boolean') field.ariaPressed = String(saved);
        } else if (field.type === 'checkbox') {
            if (typeof saved === 'boolean') field.checked = saved;
        } else if (field.type === 'radio') {
            field.checked = field.value === saved;
        } else if (field.matches('select')) {
            const option = Array.from(field.options).find(o => optionValue(field, o) === saved);
            if (option) field.value = option.value;
        } else if (field.type === 'number' || field.type === 'range') {
            if (saved !== null && !Number.isFinite(saved)) return;
            const before = field.value;
            field.value = saved == null ? '' : Number((saved * (field.dataset.scale || 1)).toPrecision(10));
            if (!field.validity.valid) field.value = before;
        } else if (typeof saved === 'string') field.value = saved;
    }

    // Setup fields can bind to nested paths in the existing typed configuration.
    // Only follow own properties, never build paths through inherited objects.
    function restore(panel, settings, fallback) {
        for (const field of fields(panel)) {
            const saved = key(field).split('.').reduce((obj, part) =>
                obj && Object.hasOwn(obj, part) ? obj[part] : undefined, settings);
            restoreField(field, saved === undefined ? fallback : saved);
        }
    }
    function collect(panel, settings = {}, {enabledOnly = false} = {}) {
        for (const field of fields(panel)) {
            if (enabledOnly && (field.disabled || field.closest('[hidden]'))) continue;
            if (field.validity && !field.validity.valid) {
                field.reportValidity();
                throw new Error(field.validationMessage);
            }
            const next = value(field);
            if (next === undefined) continue;
            const path = key(field).split('.');
            if (path.includes('__proto__')) continue;
            const name = path.pop();
            let parent = settings;
            for (const part of path) {
                if (!Object.hasOwn(parent, part) || parent[part] == null) parent[part] = {};
                parent = parent[part];
            }
            parent[name] = next;
        }
        return settings;
    }

    function read(field, fallback, context = '') {
        try {
            const raw = localStorage.getItem(storageKey(field, context));
            if (raw === null) return fallback;
            const saved = JSON.parse(raw);
            if (fallback != null && typeof saved !== typeof fallback && !(saved === null && field.type === 'number')) return fallback;
            if (field.matches('[role=group]') && !modes(field).some(b => b.dataset.mode === saved)) return fallback;
            if (field.matches('select') && !Array.from(field.options).some(o => optionValue(field, o) === saved)) return fallback;
            return saved;
        } catch { return fallback; }
    }
    function storageKey(field, context) {
        // Keep named form controls scoped to FLASH even if other tabs use the same name.
        return field.dataset.key || 'flash.' + context + key(field);
    }
    function save(field, next, context = '') {
        try { localStorage.setItem(storageKey(field, context), JSON.stringify(next)); }
        catch (error) { console.warn('Could not remember FLASH view', key(field), error); }
    }

    let server, write;
    function load(field, panel) {
        if (panel.dataset.preferences === 'view') restoreField(field, read(field, value(field)));
        else if (server) {
            const values = panel.dataset.group ? server[panel.dataset.group] : server;
            restoreField(field, values?.[key(field)]);
        }
    }
    function connect(settings, onChange) {
        server = settings;
        write = onChange;
        for (const panel of document.querySelectorAll('[data-preferences="auto"]'))
            for (const field of fields(panel)) load(field, panel);
    }
    function remember(field, panel, next) {
        if (next === undefined || key(field) === '__proto__' || field.disabled || field.validity?.valid === false) return;
        if (panel.dataset.preferences === 'view') save(field, next);
        else if (write) {
            const group = panel.dataset.group;
            const update = group ? {[group]: collect(panel)} : {[key(field)]: next};
            Object.assign(server, update);
            write(update);
        }
    }
    const managed = '[data-preferences="view"],[data-preferences="auto"]';
    const bound = new WeakSet();
    function bind(field) {
        const panel = field.closest(scope);
        if (!panel?.matches(managed) || bound.has(field) || !key(field)) return;
        bound.add(field);
        load(field, panel);
        if (field.matches('[role=group]')) {
            field.addEventListener('click', event => {
                const button = event.target.closest('button[data-mode]');
                if (button) remember(field, panel, button.dataset.mode);
            });
        } else {
            const event = field.matches('button') ? 'click' : field.type === 'number' ? 'input' : 'change';
            field.addEventListener(event, () => remember(field, panel, value(field)));
        }
    }
    // Bind at the home panel so a toolbar still works when moved into a popover.
    for (const panel of document.querySelectorAll(managed)) {
        fields(panel).forEach(bind);
        new MutationObserver(records => {
            for (const {target, addedNodes} of records) {
                if (target.matches('select') && bound.has(target)) load(target, panel);
                for (const node of addedNodes) {
                    if (node.nodeType !== Node.ELEMENT_NODE) continue;
                    if (node.matches(selector)) bind(node);
                    node.querySelectorAll(selector).forEach(bind);
                }
            }
        }).observe(panel, {childList: true, subtree: true});
    }
    return {read, save, restore, collect, connect, fields, value};
})();
