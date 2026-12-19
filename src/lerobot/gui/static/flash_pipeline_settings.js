/* Same labeled numeric/switch controls as the training form; used by both FLASH sources. */
function createFlashPipelineForm(form, fields, values, context) {
    form.replaceChildren(); form.classList.add('flash-pipeline-form');
    for(const section of [...new Set(fields.map(f=>f.section))]) {
        const group=document.createElement('section'), title=document.createElement('h3');
        title.textContent=section; group.append(title);
        const grid=document.createElement('div');grid.className='training-field-row';group.append(grid);
        for(const field of fields.filter(f=>f.section===section)) {
            const label=document.createElement('label');label.className='training-field';
            const text=document.createElement('span');text.className='training-field-label';text.textContent=field.label;
            const input=document.createElement('input');input.name=field.key;input.setAttribute('aria-label',field.label);
            input.type=field.type==='bool'?'checkbox':'number';
            if(field.type==='bool') label.classList.add('training-field-bool');
            else {
                if(field.scale)input.dataset.scale=field.scale;
                input.required=!field.nullable;
                for(const key of ['min','max','step'])if(field[key]!==undefined)input[key]=field[key];
                if(field.type==='float')input.step='any';
            }
            flashPreferences.restore(input,values,field.default);
            const hint=document.createElement('span');hint.className='training-field-hint';hint.textContent=field.description;
            label.append(text,input,hint);grid.append(label);
        }
        form.append(group);
    }
    const update=()=>{
        const current=context();
        for(const field of fields) {
            const input=form.elements.namedItem(field.key);
            const applicable=(!field.live_only || current.live) && field.exclude_matcher!==current.matcher &&
                (!field.image_backend || field.image_backend===current.matching);
            input.disabled=!!current.running || !applicable;
            input.closest('label').hidden=!applicable;
        }
    };
    update();
    return {update, read:()=>flashPreferences.collect(form,structuredClone(values),{enabledOnly:true})};
}
