/* Demo authoring only: Run owns hardware, ChunkPlayer owns episode playback. */
const flashEditor = {visible:false, generation:0, dataset:null, document:null, source:null,
    player:null, frame:0, dirty:false, picking:null, reference:'world', endReference:null, arms:null, rangeStart:null, busy:false, recording:null, mode:'live', library:{demos:[]}, rollouts:[], entry:null, view:'2d'};
const editorElement = id => document.getElementById('flash-editor-'+id);
flashEditor.match = {generation:0, data:null, index:0, request:null, active:false, loading:false, failed:false, image:null, landmarks:[], images:{}};

async function clearFlashDemoMatch({keepTracking=false}={}){
    window.FlashStagePreview?.reset();
    const match=flashEditor.match;match.generation++;match.request=null;match.active=false;match.loading=false;match.preparing=false;
    clearTimeout(match.timer);match.failed=false;match.image=null;match.landmarks=[];match.images={};match.referenceFrame=null;
    match.bounds=null;
    flashLive.overlay=null;flashLive.packet=null;flashLive.processed=null;
    liveElement('objects').textContent='';
    if(flashEditor.mode==='live'&&match.data)editorStatus('Matching follows the selected stage.');
    renderFlashPreviewStage();void drawFlashLive();
    if(keepTracking)return;
    try{await editorRequest('/api/run/flash/editor/preview/match',{request_id:crypto.randomUUID()});}
    catch(error){console.debug('[FLASH preview] clear:',error.message);}
}
async function selectFlashPreviewDemo(){
    const match=flashEditor.match,id=editorElement('apply-demo').value;
    match.data=null;match.index=0;
    const clear=clearFlashDemoMatch({keepTracking:!!id&&flashEditor.setup?.live_tracking_method==='mose3'}),generation=match.generation;
    match.loading=!!id;renderFlashEditor();
    await clear;
    if(!id||generation!==match.generation)return;
    try{
        const data=await editorRequest('/api/run/flash/editor/preview/stages?'+new URLSearchParams({demo_id:id}));
        if(generation!==match.generation||editorElement('apply-demo').value!==id)return;
        setFlashPreviewData(data);
    }catch(error){if(generation===match.generation)editorStatus(error.message);}
    finally{if(generation===match.generation){match.loading=false;scheduleFlashDemoMatch();renderFlashEditor();}}
}
// The selected range determines the clip. Its reference_index points to the
// original shared match used by Apply, even when one arm starts much later.
function flashPreviewStages(){
    const {data,arm}=flashEditor.match;
    return data?.tracks?.[arm]||data?.stages||[];
}
function flashPreviewStage(){return flashPreviewStages()[flashEditor.match.index];}
function setFlashPreviewData(data){
    const arms=Object.keys(data.tracks||{});
    const arm=arms.find(name=>data.tracks[name].length)||arms[0];
    Object.assign(flashEditor.match,{data,arm,selections:{},demoFrame:null,
        index:arm?0:Math.max(0,data.stages.findIndex(stage=>stage.reference!=='world'))});
}
function sameFlashWindow(a,b){return a&&b&&a.start===b.start&&a.end===b.end;}
function flashPreviewWindows(){
    const {index,demoFrame}=flashEditor.match,stages=flashPreviewStages(),windows=[];
    stages.forEach((stage,i)=>{
        if(!sameFlashWindow(stages[i-1],stage))windows.push([]);
        windows.at(-1).push(i);
    });
    const current=windows.findIndex(indices=>indices.includes(index));
    const next=current<0?windows.findIndex(indices=>stages[indices[0]].start>demoFrame):current+1;
    const prev=current<0?(next<0?windows.length:next)-1:current-1;
    return {windows,current,prev:windows[prev],next:windows[next]};
}
function stepFlashPreviewStage(delta){
    const {prev,next}=flashPreviewWindows(),target=delta<0?prev:next;
    if(target)return selectFlashPreviewReference(target[0]);
}
function flashStageAtFrame(frame){
    return flashPreviewStages().findIndex(s=>s.start<=frame&&frame<=s.end);
}
async function selectFlashPreviewReference(index,arm=flashEditor.match.arm){
    const match=flashEditor.match;
    if(arm!==match.arm){
        match.selections[match.arm]=match.index;
        match.arm=arm;
        index=match.demoFrame==null?(match.selections[arm]??0):flashStageAtFrame(match.demoFrame);
    }else if(match.index===index)return;
    match.index=index;
    if(flashEditor.mode==='rollout'){await window.FlashStagePreview?.selectRecordedStage();return;}
    const stage=flashPreviewStage();
    const keepTracking=!!stage&&stage.reference!=='world'&&flashEditor.setup?.live_tracking_method==='mose3';
    const clear=clearFlashDemoMatch({keepTracking}),generation=match.generation;await clear;
    if(generation===match.generation)scheduleFlashDemoMatch();
}
function scheduleFlashDemoMatch(){
    const match=flashEditor.match;clearTimeout(match.timer);
    const stage=flashPreviewStage();
    if(flashEditor.mode!=='live'||!stage||flashEditor.setup?.live_tracking_method!=='mose3')return;
    if(stage.reference==='world'){editorStatus('World-relative stage · camera stays live.');return;}
    if(!flashEditor.previewRunning&&(!flashEditor.setup.robot||!flashEditor.setup.camera)){
        editorStatus('Select a robot and camera in Settings for live matching.');return;
    }
    // Lock Apply before the debounced request. A worker status poll can still
    // describe the previous demo until this selection reaches the worker.
    match.request=null;match.preparing=true;
    renderFlashEditor();
    const generation=match.generation;
    match.timer=setTimeout(()=>{if(generation===match.generation)void startFlashDemoMatch();},150);
}
function flashPreviewChoices(id,choices,active,label,choose,blocked){
    const group=editorElement(id);
    group.hidden=choices.length<2;
    if(group.hidden)return;
    if(group.children.length!==choices.length)group.replaceChildren(...choices.map(()=>editorButton('',null)));
    choices.forEach((choice,i)=>{
        const button=group.children[i];
        button.textContent=label(choice);
        button.title='Preview '+button.textContent;
        button.setAttribute('aria-pressed',String(choice===active));
        button.disabled=blocked;
        button.onclick=()=>{if(choice!==active)return choose(choice);};
    });
}
function renderFlashPreviewStage(){
    const match=flashEditor.match,data=match.data,stage=flashPreviewStage();
    const selected=!!editorElement('apply-demo').value;
    const blocked=flashEditor.busy||!!flashEditor.recording||!!flashEditor.execution?.running;
    editorElement('apply-demo').disabled=blocked;
    editorElement('preview-stage').hidden=!selected;
    editorElement('match-demo').hidden=!selected||!match.failed;
    const {windows,current,prev,next}=flashPreviewWindows(),indices=windows[current]||[];
    flashPreviewChoices('stage-arms',Object.keys(data?.tracks||{}),match.arm,flashArmName,
        arm=>selectFlashPreviewReference(0,arm),blocked);
    flashPreviewChoices('stage-objects',indices,match.index,i=>flashPreviewStages()[i].name,
        i=>selectFlashPreviewReference(i),blocked);
    const time=frame=>(frame/(data?.fps||30)).toFixed(1)+'s';
    editorElement('stage-count').textContent=stage?`Stage ${current+1}/${windows.length} · ${time(stage.start)}${stage.end===stage.start?'':'–'+time(stage.end)}`:'';
    const empty=match.demoFrame!=null&&data?.tracks?.[match.arm]?'No marked stage':'No marked keyframes or ranges';
    editorElement('stage-name').textContent=match.loading&&!data?'Loading stages…':stage?flashStageTitle(stage):empty;
    editorElement('stage-name').hidden=indices.length>1&&!match.arm;
    editorElement('stage-label').title=stage?`Frames ${stage.start}–${stage.end} · ${flashStageTitle(stage)}`:'';
    editorElement('stage-prev').disabled=blocked||!prev;
    editorElement('stage-next').disabled=blocked||!next;
    editorElement('match-demo').textContent='Retry matching';
    editorElement('match-demo').disabled=blocked||!stage||stage.reference==='world'||flashEditor.setup?.live_tracking_method!=='mose3';
    editorElement('match-demo').title=stage?.reference==='world'?'World-relative stage: no object matching needed':flashEditor.setup?.live_tracking_method!=='mose3'?'Select MoSE3 in Settings':'Track this stage’s demo points in the live camera';
    editorElement('workspace').classList.toggle('flash-editor-demo-match',flashEditor.mode==='live'&&selected&&!flashEditor.execution?.running);
    window.FlashStagePreview?.render();
}
async function startFlashDemoMatch(){
    const match=flashEditor.match;
    const data=match.data,stage=flashPreviewStage();if(!stage||stage.reference==='world')return;
    if(flashEditor.busy||flashEditor.recording||flashEditor.execution?.running)return;
    const generation=++match.generation;
    const request=crypto.randomUUID();match.request=request;match.loading=true;match.preparing=true;match.failed=false;renderFlashEditor();
    editorStatus('Preparing demo preview…');
    try{
        if(!flashEditor.previewRunning||!flashLive.visible)await startFlashEditorPreview();
        if(generation!==match.generation)return;
        stopFlashHistoryPlayback();flashLive.historyActive=false;flashLive.streamMode='processed';syncFlashLiveControls();
        const response=await editorRequest('/api/run/flash/editor/preview/match',{
            request_id:request,demo_id:data.demo_id,closed_loop:editorElement('closed-loop').checked,
            stage:stage.reference_index??match.index,revision:data.revision});
        if(generation!==match.generation)return;
        match.images=response.images||{[response.context.reference_frame]:response.image};
        await showFlashDemoReference(response.context.reference_frame);
        if(generation!==match.generation)return;
        match.active=true;
        editorElement('match-status').textContent='Finding matching points…';
        drawFlashDemoReference();editorStatus('');
    }catch(error){if(generation===match.generation){match.active=false;match.failed=true;match.preparing=false;match.request=null;editorStatus(error.message);}}
    finally{if(generation===match.generation){match.loading=false;renderFlashEditor();}}
}
async function showFlashDemoReference(frame){
    const match=flashEditor.match,encoded=match.images[frame];
    if(!encoded||match.referenceFrame===frame)return;
    const generation=match.generation;match.referenceFrame=frame;
    const image=new Image();image.src=encoded.image;await image.decode();
    if(generation!==match.generation||match.referenceFrame!==frame)return;
    match.image=image;
    const stage=flashPreviewStage(),outside=frame<stage.start||frame>stage.end;
    editorElement('match-caption').textContent=`${stage.name} · frame ${frame} · ${(frame/match.data.fps).toFixed(2)}s${outside?' · object reference outside this stage':''}`;
    drawFlashDemoReference();renderFlashPreviewStage();
}
function drawFlashDemoReference(){
    if(window.FlashStagePreview){window.FlashStagePreview.drawReference();return;}
    const match=flashEditor.match;if(!match.image)return;
    const canvas=editorElement('match-image');canvas.width=match.image.naturalWidth;canvas.height=match.image.naturalHeight;
    const ctx=canvas.getContext('2d');ctx.drawImage(match.image,0,0);
    drawFlashAnchors(ctx,match.landmarks,'');
}
function receiveFlashDemoMatch(packet){
    const match=flashEditor.match,context=packet.demo_preview;
    if(!context||context.request_id!==match.request)return;
    if(!match.arm&&flashEditor.execution?.running&&Number.isInteger(context.stage_index)&&match.data?.stages[context.stage_index]){
        match.index=context.stage_index;renderFlashPreviewStage();
    }
    // Apply can report the other arm's reference while tracking both objects.
    const stage=flashPreviewStage();
    if(!match.arm||context.stage_index===stage?.reference_index){
        void showFlashDemoReference(context.reference_frame);
        match.landmarks=context.landmarks||[];match.bounds=context.bounds_xyxy;drawFlashDemoReference();
    }
    const object=packet.objects?.[stage?.reference]??packet.objects?.object;
    editorElement('match-status').textContent=object?.status==='depth_supported'?'Tracking · RGB-D support':object?.reason||'Finding matching points…';
}
async function editorRequest(url, body, method='POST') {
    const signal=AbortSignal.timeout(url.endsWith('/prepare')||url.endsWith('/preview/match')?120000:30000);
    const response=await fetch(url, body===undefined?{signal}:{signal,method,keepalive:method==='PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const value=await response.json();
    if(!response.ok)throw new Error(typeof value.detail==='string'?value.detail:JSON.stringify(value.detail||value));
    return value;
}
function editorStatus(text) {editorElement('status').textContent=text;}
// Setup and the live toolbar save independently. Never PUT a stale copy of
// the autosaved controls when changing a camera or a tracking option.
function putFlashSetup({preferences,...setup}){
    return editorRequest('/api/run/flash/editor/settings',setup,'PUT');
}
async function flushFlashPreferences(){
    const changes=flashEditor.pendingPreferences;
    if(!changes)return;
    flashEditor.pendingPreferences=null;
    const status=editorElement('control-status');
    try{
        await editorRequest('/api/run/flash/editor/settings',changes,'PATCH');
        if(!flashEditor.pendingPreferences)status.textContent='Saved';
    }catch(error){
        status.textContent='Could not save changes';
        editorStatus('Could not save FLASH preferences: '+error.message);
    }
}
function saveFlashPreferences(changes){
    editorElement('control-status').textContent='Saving…';
    // Merge edits made during a write, including an explicit clear of the override.
    flashEditor.pendingPreferences={...flashEditor.pendingPreferences,...changes};
    flashEditor.preferenceSave=(flashEditor.preferenceSave||Promise.resolve()).then(flushFlashPreferences);
    return flashEditor.preferenceSave;
}
// A reload can discard callbacks still waiting for the previous PATCH.
window.addEventListener('pagehide',flushFlashPreferences);
async function editFlashDemoProfile(kind){
    editorElement('settings-dialog').close();
    switchTab('robot');
    await robotTabInit();
    const name=editorElement(kind).value;
    if(name)await selectProfile(kind,name);
}
function flashDemoSelection(doc){return JSON.stringify([doc.source,doc.camera,doc.reference_frame,doc.objects]);}
function editorChanged() {flashEditor.dirty=true;editorElement('save-state').textContent='Unsaved';renderFlashEditor();}
async function showFlashEditor() {
    document.getElementById('flash-experiment-video').pause();
    document.getElementById('flash-examples-workspace').hidden=true;
    editorElement('workspace').hidden=false;
    for(const id of ['examples','editor'])document.getElementById('flash-source-'+id).setAttribute('aria-pressed',String(id==='editor'));
    flashEditor.visible=true;
    history.replaceState(null,'','#/flash/editor');
    // Return the existing Run viewer before waiting for settings, library or log requests.
    if(flashEditor.recording)mountFlashDemoViewer();
    const generation=flashEditor.generation;
    try {
        await loadFlashEditorSettings({refresh:true});
        if(!flashEditor.visible||generation!==flashEditor.generation)return;
        await pollFlashDemo();
        if(!flashEditor.visible||generation!==flashEditor.generation)return;
        if(flashEditor.mode==='demo'&&flashEditor.dataset)void pollFlashDemoTracking(true);
        else if(flashEditor.mode==='live'&&!flashLive.visible&&!flashEditor.recording&&!flashEditor.execution?.running)mountFlashEditorPreview();
    }catch(error){editorStatus(error.message);}
    renderFlashEditor();
}
// The sidebar is clickable as soon as the editor appears. An early click
// joins the same form load so startup cannot overwrite the user's edits.
function loadFlashEditorSettings({refresh=false}={}){
    if(flashEditor.settingsLoad)return flashEditor.settingsLoad;
    const pending=populateFlashEditorSettings(refresh).finally(()=>{
        if(flashEditor.settingsLoad===pending)flashEditor.settingsLoad=null;
    });
    flashEditor.settingsLoad=pending;
    return pending;
}
async function populateFlashEditorSettings(refresh){
    const generation=flashEditor.generation;
    if(refresh){
        // A second visit can join this load while camera discovery is still
        // running. Only the caller starting a fresh load should lock controls.
        flashEditor.controlsReady=false;
        for(const id of ['apply','run-demo'])editorElement(id).disabled=true;
        for(const field of flashPreferences.fields(editorElement('control-panel')))field.disabled=true;
        await flashEditor.preferenceSave;
    }
    const [setup,defaults,robots,teleops]=await Promise.all([
        refresh||!flashEditor.setup?editorRequest('/api/run/flash/editor/settings'):flashEditor.setup,
        refresh||!flashEditor.defaults?liveRequest('shared-defaults'):flashEditor.defaults,
        editorRequest('/api/robot/profiles'),editorRequest('/api/robot/teleop-profiles')]);
    if(!flashEditor.visible||generation!==flashEditor.generation)return;
    if(refresh||!flashEditor.controlsReady){
        flashPreferences.connect(setup.preferences??={},saveFlashPreferences);
        flashEditor.controlsReady=true;
    }
    flashEditor.setup=setup;flashEditor.defaults=defaults;
    for(const [id,profiles] of [['robot',robots],['teleop',teleops]]){
        editorElement(id).replaceChildren(new Option('Select '+(id==='robot'?'robot':'teleoperator'),''),
            ...profiles.map(p=>new Option(`${p.name} (${p.type})`,p.name)));
    }
    editorElement('queue-actions').disabled=!!flashEditor.runActive;
    editorElement('matcher').replaceChildren(...Object.entries(flashEditor.defaults.matchers).map(([value,label])=>new Option(label,value)));
    // During playback the live toolbar is hidden. Keep both inputs available
    // for preparing a surface demo without switching to Live or opening a camera.
    const playback=flashEditor.mode!=='live'||flashLive.historyActive;
    editorElement('surface-options').hidden=!playback;
    if(playback){
        for(const [id,source] of [['matching','matching'],['depth-source','geometry-source']]){
            editorElement(id).replaceChildren(...Array.from(liveElement(source).options,o=>o.cloneNode(true)));
        }
    }
    const matching=playback?editorElement('matching'):liveElement('matching');
    flashPreferences.restore(editorElement('settings-dialog'),setup);
    if(!playback)flashPreferences.restore(liveElement('tracking-controls'),setup);
    flashEditor.settingsForm=createFlashPipelineForm(editorElement('settings-form'),flashEditor.defaults.fields,setup.pipeline_settings,()=>({
        matcher:editorElement('matcher').value,matching:matching.value,live:true,running:!!flashEditor.runActive
    }));
    await checkFlashDemoGeometry();
}
async function openFlashEditorSettings(){
    const generation=flashEditor.generation;
    try{
        await loadFlashEditorSettings();
        const dialog=editorElement('settings-dialog');
        if(!flashEditor.visible||generation!==flashEditor.generation||dialog.open)return;
        editorElement('settings-status').textContent='';dialog.showModal();
        flashEditor.accelerationCheck=null;flashEditor.accelerationSupported=false;
        updateFlashMoSE3Acceleration();
    }catch(error){
        if(flashEditor.visible&&generation===flashEditor.generation)editorStatus(error.message);
    }
}
async function updateFlashMoSE3Acceleration(){
    const section=editorElement('mose3-options'),input=editorElement('mose3-acceleration');
    section.hidden=editorElement('tracking-method').value!=='mose3';
    if(section.hidden||!editorElement('advanced').open||!editorElement('settings-dialog').open)return;
    if(flashEditor.accelerationCheck)return;
    const hint=editorElement('acceleration-hint');
    hint.textContent='Checking the tracking GPU…';
    input.disabled=true;
    const check=flashEditor.accelerationCheck=liveRequest('mose3-acceleration',{});
    try{
        const {supported}=await check;
        if(check!==flashEditor.accelerationCheck)return;
        flashEditor.accelerationSupported=supported;
        input.disabled=!supported||flashEditor.runActive||flashEditor.previewRunning;
        if(!supported)input.checked=false;
        hint.textContent=supported?
            'Speed up live tracking and Apply with BF16 weights and fused position encoding when available.':
            'Unavailable. The tracking environment needs a CUDA GPU with native BF16 support.';
    }catch{
        if(check===flashEditor.accelerationCheck)hint.textContent='Could not check the tracking GPU. Reopen Settings to retry.';
    }
}
async function saveFlashEditorSettings(){
    try{
        if(flashEditor.runActive||flashEditor.previewRunning)return;
        const setup={...flashEditor.setup,pipeline_settings:flashEditor.settingsForm.read()};
        flashPreferences.collect(editorElement('settings-dialog'),setup,{enabledOnly:true});
        flashEditor.setup=await putFlashSetup(setup);
        editorElement('settings-dialog').close();
        if(flashLive.visible)loadFlashTrackingControls();
        editorStatus('Setup saved.');renderFlashEditor();
        if(flashEditor.mode==='demo')void pollFlashDemoTracking(true);
    }catch(error){editorElement('settings-status').textContent=error.message;}
}
async function checkFlashDemoGeometry(){
    const name=editorElement('robot').value;
    flashEditor.geometryReady=false;
    editorElement('geometry').textContent=name?'Checking camera calibration…':'Select a calibrated robot.';
    editorElement('setup-camera').replaceChildren();
    if(!name)return;
    try{
        const profile=await _getProfileData('robot',name);
        const status=await editorRequest('/api/run/flash/editor/robot-geometry',profile);
        if(name!==editorElement('robot').value)return;
        flashEditor.geometryReady=status.ready;
        editorElement('geometry').textContent=status.ready?`Calibrated: ${status.cameras.join(', ')}`:status.reason;
        editorElement('setup-camera').replaceChildren(...(status.cameras||[]).map(c=>new Option(c,c)));
        flashPreferences.restore(editorElement('setup-camera'),flashEditor.setup);
    }catch(error){editorElement('geometry').textContent=error.message;}
    renderFlashEditor();
}
function hideFlashEditor() {
    flashEditor.visible=false;flashEditor.generation++;flashEditor.settingsLoad=null;
    editorElement('workspace').hidden=true;
    flashEditor.player?.pause();
    clearTimeout(flashEditor.trackingTimer);
    restoreFlashDemoViewer();detachFlashEditorPreview();
}
function detachFlashEditorPreview(){
    if(!flashLive.visible)return;
    window.FlashStagePreview?.unmount();
    if(flashEditor.match.request)void clearFlashDemoMatch();
    flashLive.acceptPacket=null;flashLive.onPacket=null;flashLive.onState=null;flashLive.keepCameraLive=false;
    clearFlashRolloutCameras();
    liveElement('resolution-overlay').hidden=true;
    setFlashLiveTrajectory(null);
    flashLive.visible=false;flashLive.generation++;clearTimeout(flashLive.timer);
    stopFlashHistoryPlayback();closeFlashEpisode();
    flashLive.historyRequest=(flashLive.historyRequest||0)+1;
    flashLive.viewer?.dispose();flashLive.viewer=null;
    flashLive.bitmap?.close();flashLive.bitmap=null;
    liveElement('history-menu').open=false;
    editorElement('preview-host').hidden=true;
    editorElement('preview-layout').hidden=true;
}
async function stopFlashEditorPreview({keepMounted=false}={}){
    await clearFlashDemoMatch();
    await editorRequest('/api/run/flash/editor/preview/stop',{});
    flashEditor.previewRunning=false;flashLive.running=false;
    if(!keepMounted)detachFlashEditorPreview();
    else if(flashLive.visible)updateFlashLiveMode();
}
function loadFlashTrackingControls(){
    flashPreferences.restore(liveElement('tracking-controls'),flashEditor.setup);
    updateFlashLiveMode();
}
function mountFlashEditorPreview(){
    clearTimeout(flashLive.timer);
    flashLive.generation++;
    clearFlashRolloutCameras();
    setFlashLiveTrajectory(null);
    flashLive.visible=true;
    editorElement('preview-host').hidden=false;editorElement('empty').hidden=true;
    editorElement('preview-layout').hidden=false;
    flashLive.keepCameraLive=true;
    flashLive.acceptPacket=packet=>flashEditor.execution?.running||
        (!packet.demo_preview&&(packet.preview_model||packet.processed_input))||
        (flashEditor.match.request?packet.demo_preview?.request_id===flashEditor.match.request:!packet.demo_preview);
    flashLive.onPacket=receiveFlashDemoMatch;
    flashLive.onState=data=>{
        window.FlashStagePreview?.status(data);
        const match=flashEditor.match,state=data.estimate;
        if(!data.running&&match.preparing&&!match.loading){match.preparing=false;renderFlashEditor();}
        if(match.request&&state?.demo_preview?.request_id===match.request){
            const preparing=data.running&&(state.status==='loading_models'||state.status==='waiting_for_frame');
            if(preparing!==match.preparing){match.preparing=preparing;renderFlashEditor();}
            if(state.status==='error'){match.active=false;match.loading=false;match.failed=true;editorElement('match-status').textContent=state.message;editorStatus(state.message);renderFlashPreviewStage();}
            else if(state.status==='loading_models')editorElement('match-status').textContent=state.message;
        }else if(match.active&&match.landmarks.length&&state?.status==='tracking'){
            match.active=false;match.failed=true;
            const message='Tracking selection changed. Retry this stage.';
            editorElement('match-status').textContent=message;editorStatus(message);renderFlashPreviewStage();
        }
    };
    flashLive.capabilities=null;
    loadFlashTrackingControls();
    followFlashLive();
    window.FlashStagePreview?.mount();
    void pollFlashLive();
}
async function startFlashEditorPreview(){
    if(flashEditor.busy||flashEditor.recording||flashLive.optionsPending)return;
    if(!flashEditor.setup.robot||!flashEditor.setup.camera){await openFlashEditorSettings();return;}
    flashEditor.busy=true;renderFlashEditor();
    try{
        await editorRequest('/api/run/flash/editor/preview',{});
        mountFlashEditorPreview();editorStatus('');
    }catch(error){editorStatus(error.message);}
    finally{
        flashEditor.busy=false;await pollFlashDemo();
        if(flashEditor.previewRunning&&!flashEditor.match.request)scheduleFlashDemoMatch();
    }
}
async function selectFlashEditorLive(){
    if(flashEditor.dirty && !(await saveFlashDemo()))return;
    const fromRollout=flashEditor.mode==='rollout';
    if(fromRollout)window.FlashStagePreview?.unmount();
    flashEditor.player?.pause();flashEditor.mode='live';flashEditor.entry=null;renderFlashEditor();
    if(fromRollout)await selectFlashPreviewDemo();
    if(flashEditor.execution?.running){if(flashEditor.execution.operation!=='rest')mountFlashEditorPreview();}
    else if(!flashEditor.recording){
        // Leave recorded footage before trying the camera. A missing profile or
        // busy device must still leave the editor's saved clips accessible.
        if(!flashLive.visible||flashLive.historyActive)mountFlashEditorPreview();
        await startFlashEditorPreview();
    }
}
async function refreshFlashDemoLibrary(){
    [flashEditor.library,flashEditor.rollouts]=await Promise.all([
        editorRequest('/api/run/flash/editor/library'),editorRequest('/api/run/flash/editor/rollouts')]);
    renderFlashDemoLibrary();
}
function renderFlashDemoLibrary(){
    const library=flashEditor.library;
    const key=JSON.stringify([library,flashEditor.rollouts,flashEditor.mode,flashEditor.entry?.id,!!flashEditor.recording,flashEditor.busy,!!flashEditor.trackingPid,!!flashEditor.execution?.running]);
    if(flashEditor.libraryRenderKey===key)return;
    flashEditor.libraryRenderKey=key;
    editorElement('live').setAttribute('aria-current',flashEditor.mode==='live'?'page':'false');
    editorElement('demos').replaceChildren();
    for(const entry of library.demos){
        const open=flashEditor.entry?.id===entry.id&&flashEditor.mode==='demo';
        const row=document.createElement('div');row.className='flash-demo-row';
        const button=editorButton(entry.name,()=>openFlashDemoEntry(entry));button.className='flash-demo-nav';
        button.setAttribute('aria-current',open?'page':'false');
        button.disabled=!!flashEditor.recording;
        const date=document.createElement('small');date.textContent=new Date(entry.created_at*1000).toLocaleString();button.append(date);
        // The server refuses any demo still in use; this only greys out what the page already knows.
        const remove=editorButton('×',()=>deleteFlashDemo(entry));remove.className='flash-demo-delete';
        remove.setAttribute('aria-label','Delete '+entry.name);remove.title='Delete demo';
        remove.disabled=flashEditor.busy||!!flashEditor.recording||!!flashEditor.execution?.running||(open&&!!flashEditor.trackingPid);
        row.append(button,remove);editorElement('demos').append(row);
    }
    if(!library.demos.length){const hint=document.createElement('p');hint.textContent='Record with teleop, then choose Finish recording to save your demo here.';editorElement('demos').append(hint);}
    editorElement('rollouts').replaceChildren();
    for(const entry of flashEditor.rollouts){
        const row=document.createElement('div');row.className='flash-demo-row';
        const button=editorButton(entry.name,()=>openFlashRollout(entry));button.className='flash-demo-nav';
        button.setAttribute('aria-current',flashEditor.entry?.id===entry.id&&flashEditor.mode==='rollout'?'page':'false');
        button.disabled=!!flashEditor.recording;
        const date=document.createElement('small');date.textContent=`${new Date(entry.created_at*1000).toLocaleString()}${entry.size_bytes!=null?' · '+formatFlashRolloutSize(entry.size_bytes):''}`;
        const remove=editorButton('×',()=>deleteFlashRollout(entry));remove.className='flash-demo-delete';
        remove.setAttribute('aria-label','Delete rollout '+entry.name);remove.title='Delete rollout';
        remove.disabled=flashEditor.busy||entry.state==='running';
        button.append(date);row.append(button,remove);editorElement('rollouts').append(row);
    }
    if(!flashEditor.rollouts.length){const hint=document.createElement('p');hint.textContent='Applied runs are saved here automatically.';editorElement('rollouts').append(hint);}
    const selected=editorElement('apply-demo').value;
    editorElement('apply-demo').replaceChildren(new Option('Choose a demo',''),...library.demos.map(d=>new Option(d.name,d.id)));
    editorElement('apply-demo').value=selected;
    if(selected&&!editorElement('apply-demo').value){
        flashEditor.match.data=null;void clearFlashDemoMatch();
    }
}
async function openFlashDemoEntry(entry){
    if(!entry||flashEditor.recording)return;
    if(flashEditor.dirty && !(await saveFlashDemo()))return;
    try{
        if(flashEditor.execution?.running)detachFlashEditorPreview();else await stopFlashEditorPreview();
        if(await openFlashEditorDataset(entry.root,entry.episode)){
            flashEditor.entry=entry;
            if(flashEditor.document.name==='Untitled demo')flashEditor.document.name=entry.name;
            editorElement('name').value=flashEditor.document.name;renderFlashEditor();
        }
    }catch(error){editorStatus(error.message);}
}
async function keepFlashDemo(){
    if(!(await saveFlashDemo()))return;
    if(flashEditor.setup?.live_tracking_method==='mose3')void pollFlashDemoTracking(true);
    try{
        if(flashEditor.entry){
            flashEditor.library=await editorRequest('/api/run/flash/editor/library/save',{
                id:flashEditor.entry.id,name:flashEditor.document.name||'Untitled demo'});
            flashEditor.entry=flashEditor.library.demos.find(d=>d.id===flashEditor.entry.id);
            renderFlashEditor();
        }
    }catch(error){editorStatus(error.message);}
}
function restoreFlashDemoViewer(){
    clearTimeout(flashEditor.recordingJawsTimer);
    if(flashEditor.viewerHome){
        const viewer=document.getElementById('rerun-viewer');
        for(const label of viewer.querySelectorAll('.flash-jaw-label'))label.remove();
        flashEditor.viewerHome.replaceWith(viewer);
        flashEditor.viewerHome=null;
    }
}
// While a demo is recorded, each wrist camera's tile in the Run viewer carries the gripper's latest state.
async function pollFlashRecordingJaws(){
    clearTimeout(flashEditor.recordingJawsTimer);
    if(!flashEditor.viewerHome)return;
    try{
        const data=await editorRequest('/api/run/flash/editor/jaws/recording');
        if(flashEditor.viewerHome)for(const cell of document.querySelectorAll('#rerun-viewer [data-cam-cell]')){
            const wrist=data.cameras.includes(cell.dataset.camCell);
            showFlashJawLabel(cell,wrist?data.grippers:null,wrist?data.reason:null);
        }
    }catch(error){console.debug('[FLASH editor] gripper states:',error.message);}
    if(flashEditor.viewerHome)flashEditor.recordingJawsTimer=setTimeout(pollFlashRecordingJaws,100);
}
async function showFlashDemoViewer(){
    if(flashEditor.viewerHome||!flashEditor.visible)return;
    await runTabInit();
    mountFlashDemoViewer();
}
function mountFlashDemoViewer(){
    if(!flashEditor.visible||flashEditor.viewerHome||!flashEditor.recording)return;
    const viewer=document.getElementById('rerun-viewer');
    flashEditor.viewerHome=document.createComment('shared Run viewer');viewer.replaceWith(flashEditor.viewerHome);
    editorElement('live-host').append(viewer);editorElement('live-host').hidden=false;editorElement('image-host').hidden=true;
    startObsStreamViewer();void pollFlashRecordingJaws();
}
function formatFlashRolloutSize(bytes){
    return bytes>=1e9?`${(bytes/1e9).toFixed(2)} GB`:`${(bytes/1e6).toFixed(1)} MB`;
}
async function deleteFlashRollout(entry){
    if(!entry||flashEditor.busy||entry.state==='running')return;
    if(!await Dialogs.confirm(`Delete this rollout and its camera recordings${entry.size_bytes!=null?' ('+formatFlashRolloutSize(entry.size_bytes)+')':''}? The source demo stays.`,{
        title:'Delete rollout?',confirmLabel:'Delete',danger:true}))return;
    flashEditor.busy=true;renderFlashEditor();
    try{
        await editorRequest(`/api/run/flash/editor/rollouts/${entry.id}/delete`,{});
        if(flashEditor.mode==='rollout'&&flashEditor.entry?.id===entry.id){
            stopFlashHistoryPlayback();detachFlashEditorPreview();
            flashEditor.mode='live';flashEditor.entry=null;
        }
        await refreshFlashDemoLibrary();editorStatus('Rollout deleted.');
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.busy=false;renderFlashEditor();}
}
async function deleteFlashDemo(entry){
    if(!entry||flashEditor.busy||flashEditor.recording)return;
    if(!await Dialogs.confirm(`"${entry.name}" and its tracking are deleted from disk. Rollouts made from it stay.`,{
        title:'Delete demo?',confirmLabel:'Delete',danger:true}))return;
    flashEditor.busy=true;renderFlashEditor();
    // Removing files can wait behind a copy running in the Data tab.
    editorStatus(`Deleting ${entry.name}…`);
    try{
        flashEditor.library=await editorRequest('/api/run/flash/editor/library/delete',{id:entry.id});
        if(flashEditor.mode==='demo'&&flashEditor.entry?.id===entry.id){
            flashEditor.player?.close();flashEditor.player=null;
            // Unsaved edits belong to the deleted demo; never write them back.
            Object.assign(flashEditor,{mode:'live',entry:null,document:null,dataset:null,dirty:false});
        }
        editorStatus(`Deleted ${entry.name}.`);
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.busy=false;renderFlashEditor();}
}
function flashEditorName() {if(flashEditor.document){flashEditor.document.name=editorElement('name').value.trim()||'Untitled demo';editorChanged();}}
async function renameFlashDemo(){flashEditorName();await keepFlashDemo();}
async function openFlashEditorDataset(path,episode=0) {
    if(flashEditor.dirty && !(await saveFlashDemo()))return;
    const generation=++flashEditor.generation;
    try {
        editorStatus('Opening recording…');
        const dataset=await editorRequest('/api/datasets',{local_path:path});
        if(generation!==flashEditor.generation)return;
        flashEditor.dataset=dataset;
        return await selectFlashEditorEpisode(episode);
    }catch(error){editorStatus(error.message);return false;}
}
async function selectFlashEditorEpisode(episode=0) {
    if(!flashEditor.dataset)return false;
    const generation=++flashEditor.generation;
    try {
        const data=await editorRequest(`/api/run/flash/editor/document?dataset_id=${encodeURIComponent(flashEditor.dataset.id)}&episode=${episode}`);
        if(generation!==flashEditor.generation)return false;
        flashEditor.viewer?.dispose();flashEditor.viewer=null;
        Object.assign(flashEditor,{mode:'demo',document:data.document,source:data.source,episode,dirty:false,frame:data.document.keyframes[0]?.frame||0,picking:null,reference:'world',endReference:null,arms:null,rangeStart:null,overlay:null,view:'2d',displayResult:null,displaySchema:false,depthColorRange:null});
        // Show unmarked lead-in, gaps and trailing frames when authoring arm tracks.
        editorElement('full-recording').checked=flashPreferences.read(editorElement('full-recording'),data.source.arm_names?.length>1||data.document.keyframes.length<2);
        const preferredCamera='observation.images.'+flashEditor.setup?.camera;
        if(!data.document.revision && data.source.cameras[preferredCamera])data.document.camera=preferredCamera;
        editorElement('name').value=data.document.name==='Untitled demo'?'':data.document.name;
        const shape=data.source.cameras[data.document.camera]?.shape;
        const resolution=editorElement('resolution');
        resolution.textContent=shape?.[1]&&shape?.[0]?`${shape[1]} × ${shape[0]}`:'';
        resolution.hidden=!resolution.textContent;
        editorElement('save-state').textContent='';
        if(flashDemoHasDepth())await chooseFlashDemoView();
        if(generation!==flashEditor.generation)return false;
        renderFlashEditor();const playable=openFlashDemoPlayer();
        void loadFlashDemoTrajectory();
        void pollFlashDemoTracking(true);
        if(playable)editorStatus(data.source.has_robot?'Select up to three objects, then mark keyframes.':'This replay contains no robot actions.');
        return true;
    }catch(error){editorStatus(error.message);return false;}
}
function openFlashDemoPlayer() {
    restoreFlashDemoViewer();
    flashEditor.player?.close();
    flashEditor.player=null;
    flashEditor.overlay=null;
    const dataset=flashEditor.dataset, source=flashEditor.source, camera=flashEditor.document.camera;
    const canvas=editorElement('image');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    editorElement('play').disabled=true;editorElement('position').disabled=true;
    editorElement('image-host').hidden=false;editorElement('live-host').hidden=true;
    editorElement('cameras').replaceChildren();editorElement('cameras').hidden=editorElement('cameras-divider').hidden=true;
    if(!camera){editorStatus('This episode has no camera frames. Add a camera in Robot Setup before recording a demo.');return false;}
    if(source.cameras[camera].dtype!=='video'){
        editorStatus('This camera was stored as individual images. Record with video enabled to use the shared episode player.');return false;
    }
    // Objects are picked and tracked on one camera; the others (a wrist camera) play beside it.
    const tiles=new Map([[camera,canvas]]),figures=new Map();flashEditor.jaws=null;
    for(const [key,feature] of Object.entries(source.cameras)){
        if(key===camera||feature.dtype!=='video')continue;
        const tile=document.createElement('figure');tile.className='flash-editor-camera-tile';
        const view=document.createElement('canvas');[view.height,view.width]=feature.shape;
        tile.style.aspectRatio=`${view.width} / ${view.height}`;
        const name=key.replace(/^observation\.images\./,'');view.setAttribute('aria-label',`${name} camera`);
        const caption=document.createElement('figcaption');caption.textContent=name;
        tile.append(view,caption);editorElement('cameras').append(tile);tiles.set(key,view);figures.set(name,tile);
    }
    editorElement('cameras').hidden=editorElement('cameras-divider').hidden=tiles.size<2;
    flashEditor.fitCameras?.();
    const selection=flashDemoSelection(flashEditor.document), scene=flashEditor.view!=='2d';
    const player=ChunkPlayer.create({datasetId:dataset.id,fps:source.fps,length:source.length,cameras:[...tiles.keys()],profile:'native',
        loadFrameData:(start,count,signal,episode)=>loadFlashDemoDisplay(dataset.id,episode,start,count,scene,signal),
        tiles:key=>tiles.get(key)||null,onPaint:(frame,episode,evidence)=>{
            if(flashEditor.player!==player)return;
            flashEditor.frame=frame;flashEditor.overlay=evidence;flashEditor.overlaySelection=selection;flashEditor.overlayCamera=camera;editorElement('position').value=frame;
            editorElement('time').textContent=`Frame ${frame} · ${source.length} frames · ${(frame/source.fps).toFixed(2)} s`;
            showFlashDemoKeyframe();drawFlashDemoMarks();drawFlashDemoJaws();
        },onHold:held=>{
            if(flashEditor.player!==player)return;
            if(held){
                if(editorElement('status').textContent!=='Buffering recording…')
                    flashEditor.beforeBuffer=editorElement('status').textContent;
                editorStatus('Buffering recording…');
            }else if(editorElement('status').textContent==='Buffering recording…'){
                editorStatus(flashEditor.beforeBuffer||'');
            }
        },
        onLog:message=>console.debug('[FLASH editor]',message)});
    flashEditor.player=player;void loadFlashDemoJaws(player,figures);
    editorElement('position').disabled=false;editorElement('play').disabled=false;
    editorElement('image-host').hidden=false;editorElement('live-host').hidden=true;
    player.open(flashEditor.episode);updateFlashDemoPlaybackRange();player.seek(flashEditor.frame);
    return true;
}
async function loadFlashDemoJaws(player,figures){
    const query=new URLSearchParams({dataset_id:flashEditor.dataset.id,episode:flashEditor.episode});
    try{
        const data=await editorRequest('/api/run/flash/editor/jaws/episode?'+query);
        if(flashEditor.player!==player)return;
        flashEditor.jaws={...data,tiles:[...figures].filter(([name])=>data.cameras.includes(name)).map(([,tile])=>tile)};
        drawFlashDemoJaws();
    }catch(error){console.debug('[FLASH editor] gripper states:',error.message);}
}
function drawFlashDemoJaws(){
    const jaws=flashEditor.jaws;if(!jaws)return;
    const grippers=jaws.grippers.map(g=>({key:g.key,state:g.states[flashEditor.frame]}));
    for(const tile of jaws.tiles)showFlashJawLabel(tile,grippers,jaws.reason);
}
function updateFlashDemoPlaybackRange(){
    const keys=flashEditor.document?.keyframes,source=flashEditor.source;
    if(!keys||!source)return;
    const full=editorElement('full-recording');
    // A single keyframe defines a pose, not a playable time span. Keep the
    // whole recording available, including after removing a marked range.
    full.disabled=keys.length<2||keys[0].frame===keys.at(-1).frame;
    if(full.disabled)full.checked=true;
    const start=keys.length&&!full.checked?keys[0].frame:0;
    const end=keys.length&&!full.checked?keys.at(-1).frame:source.length-1;
    const slider=editorElement('position');slider.min=start;slider.max=end;
    editorElement('valid-span').textContent=keys.length?`Demo: ${(keys[0].frame/source.fps).toFixed(2)}–${(keys.at(-1).frame/source.fps).toFixed(2)} s`:'';
    flashEditor.player?.setRange(start,end+1);
    if(flashEditor.frame<start||flashEditor.frame>end){
        flashEditor.frame=Math.max(start,Math.min(end,flashEditor.frame));
        seekFlashDemo(flashEditor.frame);
    }
    renderFlashLanes(start,end);
    drawFlashDemoTrajectory();
}
async function loadFlashDemoTrajectory(){
    const token=flashEditor.trajectoryRequest=(flashEditor.trajectoryRequest||0)+1;
    const {dataset,episode,document:doc}=flashEditor,camera=doc.camera;
    flashEditor.trajectory?.dispose();flashEditor.trajectory=null;
    const control=editorElement('trajectory'),label=editorElement('trajectory-tools');
    control.disabled=true;label.title='Loading recorded actions…';
    try{
        const query=new URLSearchParams({dataset_id:dataset.id,episode,camera});
        const data=await editorRequest('/api/run/flash/editor/trajectory?'+query);
        if(token!==flashEditor.trajectoryRequest||flashEditor.dataset!==dataset||flashEditor.document?.camera!==camera)return;
        control.disabled=!data.points.length;
        label.title=data.points.length?'Demonstrated tool path; waypoint times are relative to playback':'No recorded actions';
        flashEditor.trajectory=new FlashTrajectory(editorElement('image-host'),data,time=>seekFlashDemo(Math.round(time*flashEditor.source.fps)));
        drawFlashDemoTrajectory();
    }catch(error){if(token===flashEditor.trajectoryRequest)label.title=error.message;}
}
function drawFlashDemoTrajectory(){
    const trajectory=flashEditor.trajectory;if(!trajectory||!flashEditor.source)return;
    const slider=editorElement('position');
    trajectory.render({enabled:editorElement('trajectory').checked&&!flashEditor.picking&&
        (flashEditor.view!=='3d'||!!flashEditor.overlay?.depth),view:flashEditor.view,
        camera:flashEditor.overlay?.camera||trajectory.data.camera,time:flashEditor.frame/flashEditor.source.fps,
        timeRange:[Number(slider.min)/flashEditor.source.fps,Number(slider.max)/flashEditor.source.fps],viewer:flashEditor.viewer});
}
async function loadFlashDemoDisplay(dataset,episode,start,count,scene,signal){
    const query=new URLSearchParams({dataset_id:dataset,episode,start,count,scene});
    const response=await fetch('/api/run/flash/editor/display?'+query,{signal});
    if(!response.ok){const error=await response.json();throw new Error(error.detail||'Cannot load demo display');}
    if(response.headers.get('Content-Type')?.includes('application/json'))return response.json();
    const buffer=await response.arrayBuffer(), view=new DataView(buffer), rows=[];
    let offset=0;
    while(offset<buffer.byteLength){
        const length=view.getUint32(offset,true);offset+=4;
        if(!length){rows.push(null);continue;}
        const stream=new Blob([buffer.slice(offset,offset+length)]).stream().pipeThrough(new DecompressionStream('gzip'));
        offset+=length;
        const bytes=await new Response(stream).arrayBuffer();
        const headerLength=new DataView(bytes).getUint32(0,true), payload=4+headerLength;
        const packet=JSON.parse(new TextDecoder().decode(bytes.slice(4,payload)));
        packet.depth=new Float32Array(bytes.slice(payload,payload+packet.depth_bytes));
        packet.frame=start+rows.length;
        rows.push(packet);
    }
    if(rows.length!==count)throw new Error('Incomplete demo display chunk');
    return rows;
}
// Recorded depth shows before tracking; tracking's processed depth replaces it where saved.
function flashDemoHasDepth(){return !!flashEditor.displaySchema||!!flashEditor.source?.depth_cameras?.includes(flashEditor.document?.camera);}
async function chooseFlashDemoView(view=flashPreferences.read(editorElement('view'),editorElement('view').dataset.mode)){
    const generation=flashEditor.generation;
    if(view==='3d'&&!flashEditor.viewer){
        const module=await import('/static/rgbd_scene.js?v=14');
        if(generation!==flashEditor.generation)return;
        flashEditor.viewer=module.createRgbdScene(editorElement('scene'));
        flashEditor.viewer.setOverlayRenderer(drawFlashDemoTrajectory);
    }
    flashEditor.view=view;
}
async function setFlashDemoView(view){
    if(view!=='2d'&&!flashDemoHasDepth())return;
    flashEditor.player?.pause();editorElement('play').textContent='Play';
    const generation=flashEditor.generation;
    await chooseFlashDemoView(view);
    if(generation!==flashEditor.generation)return;
    flashEditor.overlay=null;
    drawFlashDemoMarks();openFlashDemoPlayer();
}
function playFlashDemo(){const p=flashEditor.player;if(!p)return;const playing=p.state().playing;playing?p.pause():p.play();editorElement('play').textContent=playing?'Play':'Pause';}
function seekFlashDemo(frame){flashEditor.player?.pause();editorElement('play').textContent='Play';flashEditor.player?.seek(frame);}
function setFlashDemoReference(){
    if(flashEditor.document.objects.length){editorStatus('Remove the selected objects before changing their image.');return;}
    flashEditor.document.reference_frame=flashEditor.frame;editorChanged();
}
function addFlashDemoObject(){
    const doc=flashEditor.document;if(!doc||doc.objects.length>=3)return;
    const name=editorElement('object-name').value.trim();
    if(!name||name.includes('.')||doc.objects.some(o=>o.name===name)){editorStatus('Use a distinct object name without periods.');return;}
    if(!doc.objects.length)doc.reference_frame=flashEditor.frame;
    const id=[1,2,3].map(n=>'object_'+n).find(id=>!doc.objects.some(o=>o.id===id));
    doc.objects.push({id,name,point:null});editorElement('object-name').value='';editorChanged();
}
function pickFlashDemoObject(event){
    const doc=flashEditor.document, object=doc?.objects.find(o=>o.id===flashEditor.picking);
    if(!object||flashEditor.frame!==doc.reference_frame)return;
    const canvas=editorElement('image'),rect=canvas.getBoundingClientRect();
    object.point=[(event.clientX-rect.left)*canvas.width/rect.width,(event.clientY-rect.top)*canvas.height/rect.height];
    flashEditor.picking=null;canvas.style.cursor='';editorChanged();drawFlashDemoMarks();
}
function flashArmName(name){return name[0].toUpperCase()+name.slice(1);}
function flashArmLabel(key){return key.arms.length===2?'Both arms':key.arms.map(flashArmName).join(' + ');}
function flashArmSuffix(key){return key.arms?.length?' · '+flashArmLabel(key):'';}
function flashStageTitle(stage){
    const name=stage.label||stage.name;
    return stage.arms?.length?flashArmLabel(stage)+' · '+name:name;
}
function flashArmOptions(){
    const names=flashEditor.source?.arm_names||[];
    if(names.length<2)return [];
    return [...names.map(name=>({label:flashArmName(name),arms:[name]})),
        {label:names.length===2?'Both':'All',arms:names}];
}
function newFlashKeyframe(){
    const {frame,reference,arms,source}=flashEditor;
    const selected=source.arm_names?.length>1?(arms||source.arm_names):null;
    return {frame,reference,arms:selected,label:''};
}
function sameFlashArms(a,b){return JSON.stringify(a.arms??null)===JSON.stringify(b.arms??null);}
function renderFlashArmChoice(busy){
    const options=flashArmOptions(),group=editorElement('arms');
    const hidden=!options.length||(flashEditor.reference==='world'&&!flashEditor.arms&&!flashEditor.endReference);
    editorElement('arm-choice').hidden=hidden;
    group.replaceChildren();
    if(hidden)return;
    const key=newFlashKeyframe();
    for(const option of options){
        const button=editorButton(option.label,()=>{flashEditor.arms=option.arms;renderFlashEditor();});
        button.disabled=busy;
        button.setAttribute('aria-pressed',String(sameFlashArms(key,option)));
        group.append(button);
    }
    const other=flashEditor.source.arm_names.filter(name=>!key.arms.includes(name));
    editorElement('arm-hint').textContent=other.length===1?`${flashArmName(other[0])} arm can have a separate range.`:other.length?'Other arms can have separate ranges.':'';
}
function flashRangeArmSelect(range,busy){
    const select=document.createElement('select');
    select.setAttribute('aria-label',`Arms following ${flashDemoReferenceName(range.reference)} at frame ${range.start}`);
    select.title='Assign this range to one or more arms.';
    select.disabled=busy;
    const options=flashArmOptions();
    for(const choice of options)select.add(new Option(choice.label,choice.label,false,sameFlashArms(range,choice)));
    select.onchange=()=>{
        const arms=options[select.selectedIndex].arms;
        const conflict=flashRangeConflict(range,arms);
        if(conflict){
            select.value=options.find(option=>sameFlashArms(range,option)).label;
            editorStatus(`Frame ${conflict.frame} already has a range for that arm.`);return;
        }
        for(const key of range.keys)key.arms=arms;
        editorChanged();
    };
    return select;
}
function shareFlashArm(a,b){
    return !a||!b||a.some(name=>b.includes(name));
}
function flashRangeConflict(range,arms){
    const own=new Set(range.keys);
    return flashEditor.document.keyframes.find(key=>key.frame>=range.start&&key.frame<=range.end&&
        !own.has(key)&&shareFlashArm(arms,key.arms));
}
function markFlashDemoKeyframe(){
    const doc=flashEditor.document;if(!doc)return;
    flashEditor.player?.pause();
    if(doc.keyframes.some(k=>k.frame===flashEditor.frame&&shareFlashArm(k.arms,flashEditor.arms))){editorStatus('This image is already a keyframe.');return;}
    doc.keyframes.push(newFlashKeyframe());
    doc.keyframes.sort((a,b)=>a.frame-b.frame);editorChanged();
}
function startFlashDemoRange(){
    if(!flashEditor.document)return;
    flashEditor.player?.pause();
    flashEditor.rangeStart=newFlashKeyframe();
    renderFlashEditor();
}
function finishFlashDemoRange(){
    const doc=flashEditor.document,start=flashEditor.rangeStart,end=flashEditor.frame;
    if(!doc||!start)return;
    flashEditor.player?.pause();
    if(end<start.frame){editorStatus('Choose an end frame at or after the range start.');return;}
    const destination=flashEditor.endReference;
    if(destination&&end===start.frame){editorStatus('A change of reference needs at least two frames.');return;}
    const existing=new Map(doc.keyframes.filter(k=>shareFlashArm(k.arms,start.arms)).map(k=>[k.frame,k]));
    for(let frame=start.frame;frame<=end;frame++){
        if(existing.has(frame)&&existing.get(frame).reference!==start.reference){
            editorStatus(`Frame ${frame} uses another reference: ${flashDemoReferenceName(existing.get(frame).reference)}. This range uses ${flashDemoReferenceName(start.reference)}. Choose the matching reference and mark the start again, or remove that keyframe.`);return;
        }
        if(existing.has(frame)&&(existing.get(frame).end_reference||null)!==destination){
            editorStatus(`Frame ${frame} uses a different end reference.`);return;
        }
        if(existing.has(frame)&&!sameFlashArms(existing.get(frame),start)){
            editorStatus(`Frame ${frame} uses a different arm selection. Edit the existing stage or choose a matching start.`);return;
        }
    }
    for(let frame=start.frame;frame<=end;frame++){
        if(!existing.has(frame))doc.keyframes.push({...start,frame,end_reference:destination});
    }
    doc.keyframes.sort((a,b)=>a.frame-b.frame);flashEditor.rangeStart=null;editorChanged();
    editorStatus(`Marked every frame from ${start.frame} through ${end}.`);
}
function flashDemoKeyRanges(keys){
    const ranges=[],latest=new Map();
    for(const key of keys){
        const group=JSON.stringify(key.arms||null),last=latest.get(group);
        const destination=key.end_reference||null;
        if(last&&last.end+1===key.frame&&last.reference===key.reference&&last.end_reference===destination){
            last.end=key.frame;last.keys.push(key);
        }else{
            const range={start:key.frame,end:key.frame,reference:key.reference,end_reference:destination,arms:key.arms,keys:[key]};
            latest.set(group,range);ranges.push(range);
        }
    }
    return ranges;
}
function flashObjectColor(id){return ['#ffb45b','#69d4ee','#ad9fff'][Number(id.at(-1))-1]||'#bacade';}
function flashDemoReferenceName(reference){
    return reference==='world'?'World (fixed workspace)':flashEditor.document.objects.find(o=>o.id===reference)?.name||reference;
}
function flashRangeTitle(key,short=false){
    const name=id=>id==='world'&&(short||key.end_reference)?'World':flashDemoReferenceName(id);
    return key.end_reference?name(key.reference)+' → '+name(key.end_reference):name(key.reference);
}
function removeFlashRange(range){
    const members=new Set(range.keys),doc=flashEditor.document;
    doc.keyframes=doc.keyframes.filter(key=>!members.has(key));
    editorChanged();
}
function editFlashRange(range){
    flashEditor.player?.pause();editorElement('play').textContent='Play';
    const dialog=editorElement('range-dialog'),form=dialog.querySelector('form'),error=form.querySelector('p');
    const {first,last,source,destination}=form.elements,doc=flashEditor.document;
    const adding=!range.keys.length;
    form.querySelector('button[type=submit]').textContent=adding?'Add to track':'Update range';
    editorElement('range-title').textContent=(adding?'Add keyframe or range · ':'Edit range · ')+(range.arms?flashArmLabel(range):'Both arms');
    first.max=last.max=flashEditor.source.length-1;
    first.value=range.start;last.value=range.end;
    source.replaceChildren();destination.replaceChildren(new Option('Same as start',''));
    for(const choice of [{id:'world',name:'World'},...doc.objects]){
        source.add(new Option(choice.name,choice.id));destination.append(new Option(choice.name,choice.id));
    }
    source.value=range.reference;destination.value=range.end_reference||'';
    error.hidden=true;
    form.onsubmit=event=>{
        event.preventDefault();
        const start=first.valueAsNumber,end=last.valueAsNumber;
        const end_reference=destination.value&&destination.value!==source.value?destination.value:null;
        const conflict=flashRangeConflict({...range,start,end},range.arms);
        error.hidden=false;
        if(start>end){error.textContent='The last frame must follow the first.';return;}
        if(start===end&&end_reference){error.textContent='A change of reference needs at least two frames.';return;}
        if(conflict){error.textContent=`Frame ${conflict.frame} already has a range for that arm.`;return;}
        const previous=new Map(range.keys.map(k=>[k.frame,k]));
        const members=new Set(range.keys);
        doc.keyframes=doc.keyframes.filter(k=>!members.has(k));
        for(let frame=start;frame<=end;frame++){
            doc.keyframes.push({frame,arms:range.arms,reference:source.value,end_reference,label:previous.get(frame)?.label||''});
        }
        doc.keyframes.sort((a,b)=>a.frame-b.frame);
        dialog.close();editorChanged();seekFlashDemo(start);
    };
    dialog.showModal();
}
function updateFlashLaneCursor(frame=flashEditor.frame){
    if(editorElement('arm-stack').hidden)return;
    const slider=editorElement('position'),span=Number(slider.max)-Number(slider.min);
    editorElement('timeline').style.setProperty('--cursor',100*(frame-Number(slider.min))/Math.max(1,span)+'%');
}
function startFlashTrackSelection(event,start,end,disabled,create){
    const track=event.currentTarget;
    if(event.target!==track||event.button!==0||!event.isPrimary)return;
    const span=Math.max(1,end-start);
    const rect=track.getBoundingClientRect();
    const frame=e=>start+Math.round((end-start)*Math.max(0,Math.min(1,(e.clientX-rect.left)/rect.width)));
    const first=frame(event);
    track.setPointerCapture(event.pointerId);
    const lanes=editorElement('lanes');
    const bands=Array.from(lanes.children,row=>{
        const band=document.createElement('div');band.className='row-selection';
        row.lastChild.append(band);
        return band;
    });
    track.onpointermove=e=>{
        const last=frame(e);
        for(const band of bands){
            band.style.left=100*(Math.min(first,last)-start)/span+'%';
            band.style.width=100*Math.abs(first-last)/span+'%';
        }
    };
    track.onpointerup=e=>{
        const last=frame(e);
        if(disabled||first===last||Math.abs(e.clientX-event.clientX)<4)seekFlashDemo(first);
        else create(Math.min(first,last),Math.max(first,last));
    };
    track.onlostpointercapture=()=>{bands.forEach(band=>band.remove());track.onpointermove=track.onpointerup=null;};
}
function renderFlashLanes(start,end){
    const host=editorElement('lanes'),names=flashEditor.source.arm_names||[];
    const stack=editorElement('arm-stack'),slider=editorElement('position'),transport=editorElement('transport');
    const multi=names.length>1;
    // Keep the same keyboard-accessible slider and player in either layout.
    stack.hidden=!multi;
    transport.className=multi?'controls-bar':'flash-viewer-transport';
    if(multi&&slider.parentElement===transport)editorElement('scrubber').append(slider);
    if(!multi&&slider.parentElement===editorElement('scrubber'))transport.insertBefore(slider,editorElement('time'));
    host.replaceChildren();
    if(!multi)return;
    const span=Math.max(1,end-start),position=frame=>100*(frame-start)/span+'%';
    const ranges=flashDemoKeyRanges(flashEditor.document.keyframes);
    const disabled=flashEditor.busy||!!flashEditor.rangeStart;
    for(const arm of names){
        const row=document.createElement('div');row.className='feature-row';
        const header=document.createElement('div');header.className='row-label';
        const label=editorButton(flashArmName(arm),()=>{flashEditor.arms=[arm];renderFlashEditor();});
        label.className='row-name';
        label.setAttribute('aria-label','Select '+arm+' arm');
        label.setAttribute('aria-pressed',String(!flashEditor.arms||flashEditor.arms.includes(arm)));
        const create=(first,last)=>editFlashRange({start:first,end:last,arms:[arm],keys:[],
            reference:flashEditor.reference,end_reference:flashEditor.endReference});
        const add=editorButton('+',()=>create(flashEditor.frame,flashEditor.frame));
        add.title='Add a keyframe or range on the '+arm+' arm at the playhead';
        add.setAttribute('aria-label',add.title);
        label.disabled=add.disabled=disabled;
        header.append(label,add);
        const track=document.createElement('div');track.className='row-track flash-arm-track';
        track.title='Click to seek or drag across empty space to add a range';
        track.onpointerdown=event=>startFlashTrackSelection(event,start,end,disabled,create);
        for(const range of ranges){
            if(range.arms&&!range.arms.includes(arm))continue;
            const segment=document.createElement('div'),single=range.start===range.end;
            segment.className=single?'flash-arm-segment is-key':'flash-arm-segment';
            segment.style.left=position(single?range.start:Math.max(start,range.start-.5));
            if(!single)segment.style.right=100*(end-Math.min(end,range.end+.5))/span+'%';
            segment.style.setProperty('--tint',flashObjectColor(range.reference));
            const shared=!range.arms||range.arms.length>1;
            const clip=editorButton((shared?'Both · ':'')+flashRangeTitle(range,true),()=>editFlashRange(range));
            const who=range.arms?.length?flashArmLabel(range):'Both arms';
            const description=who+' · '+flashRangeTitle(range,true)+' · '+(single?'Frame '+range.start:'Frames '+range.start+'–'+range.end);
            clip.title='Edit '+description;
            clip.setAttribute('aria-keyshortcuts','Delete');
            clip.setAttribute('aria-label',clip.title);
            clip.onkeydown=event=>{if(event.key==='Delete'){event.preventDefault();event.stopPropagation();removeFlashRange(range);}};
            const remove=document.createElement('input');
            remove.className='mask-seg-kill';remove.type='button';remove.value='×';remove.title='Remove '+description;
            remove.setAttribute('aria-label',remove.title);
            remove.onclick=()=>removeFlashRange(range);
            clip.disabled=remove.disabled=disabled;
            segment.append(clip,remove);track.append(segment);
        }
        row.append(header,track);host.append(row);
    }
    updateFlashLaneCursor();
}
function showFlashDemoKeyframe(){
    const frame=flashEditor.frame,keys=flashEditor.document?.keyframes.filter(k=>k.frame===frame)||[];
    const titles=keys.map(key=>keys.length>1?flashRangeTitle(key,true)+flashArmSuffix(key):'Relative to '+flashRangeTitle(key)+flashArmSuffix(key));
    editorElement('current-key').textContent=keys.length?`Keyframe ${frame} · ${titles.join(' | ')}`:`Frame ${frame} · Not a keyframe`;
    updateFlashLaneCursor();
    for(const row of editorElement('keys').children){
        row.firstChild.setAttribute('aria-current',String(frame>=Number(row.dataset.start)&&frame<=Number(row.dataset.end)));
    }
}
function editorButton(text,callback){const b=document.createElement('button');b.type='button';b.textContent=text;b.onclick=callback;return b;}
function renderFlashEditor({poll=false}={}){
    const doc=flashEditor.document, busy=flashEditor.busy;
    const live=flashEditor.mode==='live', rollout=flashEditor.mode==='rollout';
    if(!rollout&&flashLive.onShownImage)clearFlashRolloutCameras();
    editorElement('execution').hidden=!!flashEditor.recordOutput||(!live&&!flashEditor.execution?.running)||(!flashEditor.execution?.running&&flashEditor.execution?.returncode===undefined);
    editorElement('workspace').classList.toggle('flash-editor-rollout',rollout);
    editorElement('live-actions').hidden=!live;editorElement('demo-actions').hidden=live||rollout;
    editorElement('apply-actions').hidden=rollout;
    editorElement('apply').hidden=!live;
    editorElement('run-demo').hidden=live;
    editorElement('edit-view').hidden=live||rollout||!doc;
    editorElement('run-log').hidden=!rollout&&!live;
    editorElement('diagnostics').hidden=!rollout;
    if(!rollout)flashEditor.showPoseFrame=null;
    editorElement('output-divider').hidden=editorElement('run-log').hidden||!editorElement('run-log').open;
    editorElement('live-host').hidden=!live||!flashEditor.recording;
    editorElement('preview-host').hidden=(!live&&!rollout)||!flashLive.visible||!!flashEditor.recording;
    editorElement('preview-layout').hidden=editorElement('preview-host').hidden;
    editorElement('empty').hidden=!live||!!flashEditor.recording||!!flashLive.visible;
    editorElement('title').textContent=live?'Live':flashEditor.entry?.name||'Demo';
    editorElement('record').disabled=busy||!!flashEditor.recording||(!flashEditor.setup?.robot)||(!flashEditor.setup?.teleop)||!!flashEditor.trackingPid;
    editorElement('start').hidden=!!flashEditor.previewRunning||!!flashEditor.recording||!!flashEditor.execution?.running;
    editorElement('start').disabled=busy||!!flashEditor.trackingPid||!!flashLive.optionsPending;
    editorElement('apply').disabled=busy||!!flashLive.optionsPending||!flashEditor.controlsReady||(live&&(flashEditor.match.loading||flashEditor.match.preparing))||!!flashEditor.recording||!!flashEditor.trackingPid||!!flashEditor.execution?.running;
    editorElement('rest').disabled=busy||!flashEditor.setup?.robot||!!flashEditor.recording||!!flashEditor.trackingPid||!!flashEditor.execution?.running|| (!!flashEditor.runActive&&!flashEditor.previewRunning);
    const stopLabel=flashEditor.rebuildPid?'Cancel tracking':flashEditor.recording?'Finish recording':
        flashEditor.execution?.running?(flashEditor.execution.mode==='robot'?'Stop robot':flashEditor.execution.mode==='simulation'?'Stop test run':'Stop run'):
        flashEditor.previewRunning?'Stop camera':null;
    editorElement('stop').hidden=!stopLabel;
    editorElement('stop').disabled=!stopLabel;
    if(stopLabel)editorElement('stop').textContent=stopLabel;
    const locked=editorElement('apply').disabled;
    for(const field of editorElement('control-panel').querySelectorAll('input,select,textarea'))field.disabled=locked;
    editorElement('smoothing').disabled=locked||!editorElement('closed-loop').checked;
    editorElement('control-queue').placeholder=flashEditor.setup?.queue_actions??'';
    if(rollout)editorElement('control-options').open=false;
    editorElement('run-demo').disabled=editorElement('apply').disabled||!doc?.keyframes.length||!flashEditor.library.demos.some(d=>d.id===flashEditor.entry?.id);
    editorElement('run-demo').title='Apply this demo directly to the robot';
    if(flashEditor.execution?.running)editorElement('record').disabled=true;
    editorElement('save').disabled=!doc||busy||!flashEditor.dirty;
    editorElement('save').textContent='Save changes';
    renderFlashDemoLibrary();
    renderFlashPreviewStage();
    editorElement('add-object').disabled=!doc||!flashEditor.player||doc.objects.length>=3||busy;
    const recordedMoSE3=flashEditor.setup?.live_tracking_method==='mose3';
    editorElement('track').textContent=recordedMoSE3?'Track objects':'Track surface';
    editorElement('track').disabled=!doc||!doc.objects.length||busy||!!flashEditor.trackingPid;
    editorElement('mark').title=flashEditor.endReference?'A change of reference needs a range. Use Mark start and Mark end.':'';
    editorElement('mark').disabled=!doc||!flashEditor.player||busy||!!flashEditor.endReference||!!flashEditor.rangeStart;
    editorElement('range-start').disabled=!doc||!flashEditor.player||busy||!!flashEditor.rangeStart;
    editorElement('range-end').disabled=!doc||!flashEditor.player||busy||!flashEditor.rangeStart;
    editorElement('range-cancel').hidden=!flashEditor.rangeStart;
    editorElement('range-hint').textContent=flashEditor.rangeStart?`Start: frame ${flashEditor.rangeStart.frame} · Relative to ${flashDemoReferenceName(flashEditor.rangeStart.reference)}${flashArmSuffix(flashEditor.rangeStart)}. Seek to the end, then mark it.`:flashEditor.source?.arm_names?.length>1?
        'Click a range to edit it. Drag in empty space to add one.':'Both endpoints included. Every frame is retained.';
    editorElement('reference').disabled=!doc||!flashEditor.player||!!doc.objects.length;
    // Preserve a range drag and native controls across worker status polls.
    if(poll&&doc&&!busy&&(document.activeElement?.matches('#flash-editor-keys select,#flash-editor-end-reference')||
        editorElement('lanes').matches(':hover,:focus-within')))return;
    editorElement('objects').replaceChildren();editorElement('keys').replaceChildren();editorElement('references').replaceChildren();
    if(!doc)return;

    updateFlashDemoPlaybackRange();

    editorElement('object-count').textContent=doc.objects.length+' / 3';
    editorElement('reference-hint').textContent=`Object image: frame ${doc.reference_frame}. Names detect objects; Pick selects an instance.`;
    for(const object of doc.objects){
        const row=document.createElement('div');row.className='flash-editor-object';
        const name=document.createElement('span');name.textContent=object.name;name.style.color=flashObjectColor(object.id);
        const state=document.createElement('small');state.dataset.objectState=object.id;name.append(state);
        const pick=editorButton(object.point?'Picked':'Pick',async()=>{if(flashEditor.view!=='2d')await setFlashDemoView('2d');flashEditor.picking=object.id;editorElement('full-recording').checked=true;updateFlashDemoPlaybackRange();seekFlashDemo(doc.reference_frame);editorElement('image').style.cursor='crosshair';editorStatus('Click '+object.name+' on the object image.');});
        const remove=editorButton('×',()=>{doc.objects=doc.objects.filter(o=>o!==object);if(flashEditor.reference===object.id)flashEditor.reference='world';if(flashEditor.endReference===object.id)flashEditor.endReference=null;editorChanged();});
        remove.setAttribute('aria-label','Remove '+object.name);remove.disabled=flashEditor.rangeStart?.reference===object.id||doc.keyframes.some(k=>k.reference===object.id||k.end_reference===object.id);
        remove.title=remove.disabled?'Remove its keyframes first':'Remove object';row.append(name,pick,remove);editorElement('objects').append(row);
    }
    const destination=editorElement('end-reference');
    destination.replaceChildren(new Option('Same as start',''));
    destination.disabled=busy||!doc.objects.length;
    for(const choice of [{id:'world',name:'World'},...doc.objects]){
        if(choice.id!==flashEditor.reference)destination.append(new Option(choice.name,choice.id));
        const button=editorButton(choice.name,()=>{flashEditor.reference=choice.id;flashEditor.endReference=null;renderFlashEditor();});
        button.disabled=busy||!!flashEditor.rangeStart;
        button.setAttribute('aria-pressed',String(flashEditor.reference===choice.id));editorElement('references').append(button);
    }
    destination.value=flashEditor.endReference||'';
    renderFlashArmChoice(busy||!!flashEditor.rangeStart);
    editorElement('key-count').textContent=`${new Set(doc.keyframes.map(key=>key.frame)).size} frames`;
    for(const range of flashDemoKeyRanges(doc.keyframes)){
        const row=document.createElement('div');row.className='flash-editor-key';
        row.dataset.start=range.start;row.dataset.end=range.end;
        const name=flashRangeTitle(range);
        const first=(range.start/flashEditor.source.fps).toFixed(2),last=(range.end/flashEditor.source.fps).toFixed(2);
        const span=range.start===range.end?`${first} s`:`${first}–${last} s`;
        const seek=editorButton(span,()=>seekFlashDemo(range.start));
        const reference=document.createElement('strong');reference.textContent=`Relative to ${name}`;
        const count=document.createElement('small');
        count.textContent=range.start===range.end?`Keyframe ${range.start}`:`Frames ${range.start}–${range.end}`;
        if(range.start!==range.end&&!range.arms?.length)count.textContent+=` · ${range.end-range.start+1} keyframes`;
        seek.append(reference,count);
        const remove=editorButton('×',()=>removeFlashRange(range));
        remove.disabled=busy||!!flashEditor.rangeStart;
        remove.setAttribute('aria-label',range.start===range.end?'Remove keyframe '+range.start:`Remove keyframes ${range.start} through ${range.end}`);
        row.append(seek);
        if(range.arms?.length)row.append(flashRangeArmSelect(range,busy));
        row.append(remove);editorElement('keys').append(row);
    }
    showFlashDemoKeyframe();drawFlashDemoMarks();
}
function drawFlashDemoMarks(){
    const canvas=editorElement('image'),marks=editorElement('marks'),doc=flashEditor.document;
    const view=flashEditor.view, scene=editorElement('scene'), depthCanvas=editorElement('depth');
    drawFlashDemoTrajectory();
    for(const mode of ['2d','3d','depth']){
        const button=editorElement('view-'+mode);
        button.setAttribute('aria-pressed',String(view===mode));button.disabled=mode!=='2d'&&!flashDemoHasDepth();
        button.title=button.disabled?'This camera recorded no depth':'';
    }
    canvas.hidden=marks.hidden=view!=='2d';scene.hidden=view!=='3d';depthCanvas.hidden=view!=='depth';
    editorElement('scene-host').hidden=view!=='3d';
    editorElement('reset-view').hidden=view!=='3d';editorElement('depth-info').hidden=view!=='depth';
    const mose3=flashEditor.setup?.live_tracking_method==='mose3';
    editorElement('outline').closest('label').hidden=mose3||view!=='2d';
    editorElement('groups').closest('.flash-group-control').hidden=mose3;
    editorElement('pose').closest('label').hidden=view==='depth';
    for(const id of ['surface','rejected'])editorElement(id).closest('label').hidden=mose3||view==='depth';
    if(marks.width!==canvas.width||marks.height!==canvas.height){marks.width=canvas.width;marks.height=canvas.height;}
    const host=editorElement('image-host').getBoundingClientRect();
    if(host.width && host.height && canvas.width && canvas.height){
        const scale=Math.min(host.width/canvas.width,host.height/canvas.height);
        canvas.style.width=(canvas.width*scale)+'px';canvas.style.height=(canvas.height*scale)+'px';
    }
    const rect=canvas.getBoundingClientRect();
    Object.assign(marks.style,{width:rect.width+'px',height:rect.height+'px',left:(rect.left-host.left)+'px',top:(rect.top-host.top)+'px'});
    const ctx=marks.getContext('2d');ctx.clearRect(0,0,marks.width,marks.height);
    // Tracking's results belong to the objects they were tracked for. A frame that carries only the
    // recorded depth depends on the camera alone, so choosing objects does not blank Depth or 3D.
    const current=flashEditor.overlay?.frame===flashEditor.frame?flashEditor.overlay:null;
    const recordedOnly=current&&!Object.keys(current.objects||{}).length&&flashEditor.overlayCamera===doc?.camera;
    const overlay=doc&&current&&(flashEditor.overlaySelection===flashDemoSelection(doc)||recordedOnly)?current:null;
    const groups=overlay?flashSceneGroups(overlay.scene_group_tracks,overlay.objects,
        flashGroupMode('flash-editor-groups')):[];
    for(const state of editorElement('objects').querySelectorAll('[data-object-state]')){
        const evidence=overlay?.objects[state.dataset.objectState];
        const label={observed_candidate:'observed',external_depth:'RGB-D fit',metric_prediction:'predicted',native:'MoSE3'};
        state.textContent=evidence?' · '+(label[evidence.status]||evidence.status):'';
        state.title=evidence?.reason||'';
    }
    if(view==='depth'){
        if(overlay?.depth)drawFlashDepth(depthCanvas.getContext('2d'),overlay,depthCanvas,{state:flashEditor,info:editorElement('depth-info'),highlight:false});
        else {depthCanvas.getContext('2d').clearRect(0,0,depthCanvas.width,depthCanvas.height);editorElement('depth-info').textContent='No depth on this frame';}
        return;
    }
    if(view==='3d'){
        scene.hidden=editorElement('scene-host').hidden=!overlay?.depth;
        if(!overlay?.depth||!flashEditor.viewer)return;
        const descriptions=[];
        for(const object of doc.objects){
            const evidence=overlay.objects[object.id];if(!evidence)continue;
            const color=['#ffb45b','#69d4ee','#ad9fff'][Number(object.id.at(-1))-1];
            if(evidence.anchors){
                if(!editorElement('pose').checked)continue;
                for(const anchor of evidence.anchors)if(anchor.camera_pose)descriptions.push({
                    layer:'estimate',points:[[0,0,0]],pose:anchor.camera_pose,surface:false,
                    axisPoints:[[0,0,0],[0.025,0,0],[0,0.025,0],[0,0,0.025]],
                    color:parseInt(color.slice(1),16),label:anchor.label});
                continue;
            }
            descriptions.push({layer:'estimate',points:evidence.surface||[],surface:editorElement('surface').checked,pose:evidence.pose,
                axisPoints:evidence.axis_points,color:parseInt(color.slice(1),16),label:object.name});
            if(editorElement('rejected').checked)for(const [kind,pose] of Object.entries(flashRejectedPoses(evidence))){
                if(pose)descriptions.push({layer:kind==='fit'?'rejectedFit':'rejectedPrediction',points:evidence.surface_used||[],pose,
                    axes:false,color:kind==='fit'?0xff52d7:0x49bcff,label:`${object.name} (rejected ${kind})`});
            }
        }
        descriptions.push(...flashGroupSceneDescriptions(groups));
        flashEditor.viewer.update(overlay.depth,canvas,overlay.camera,descriptions);
        flashEditor.viewer.setOptions({scene:true,estimate:editorElement('surface').checked||editorElement('pose').checked,
            axes:editorElement('pose').checked,rejectedFit:editorElement('rejected').checked,
            rejectedPrediction:editorElement('rejected').checked,groups:flashGroupMode('flash-editor-groups')!=='none'});
        return;
    }
    if(overlay){
        const intrinsics=overlay.camera?.intrinsics||overlay.intrinsics;
        for(const object of doc.objects){
            const evidence=overlay.objects[object.id];if(!evidence)continue;
            const color=['#ffb45b','#69d4ee','#ad9fff'][Number(object.id.at(-1))-1];
            if(evidence.anchors){
                if(editorElement('pose').checked)drawFlashAnchors(ctx,evidence.anchors,object.name,{intrinsics,pixelSize:canvas.width/(rect.width||canvas.width)});
                continue;
            }
            ctx.fillStyle=color;ctx.globalAlpha=.2;
            for(const [start,length] of editorElement('outline').checked?overlay.masks_rle?.[object.id]||[]:[]){
                let index=start,left=length;
                while(left>0){const x=index%marks.width,y=Math.floor(index/marks.width),count=Math.min(left,marks.width-x);ctx.fillRect(x,y,count,1);index+=count;left-=count;}
            }
            ctx.globalAlpha=1;
            if(editorElement('outline').checked){
                ctx.strokeStyle=color;ctx.lineWidth=2;
                for(const contour of evidence.contours||[]){ctx.beginPath();contour.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.stroke();}
            }
            drawFlashObjectPose(ctx,evidence,intrinsics,object.name,{color,surface:editorElement('surface').checked,pose:editorElement('pose').checked});
            if(editorElement('rejected').checked)drawFlashRejectedPoses(ctx,evidence,intrinsics,object.name);
        }
        drawFlashGroups2D(ctx,groups);
    }
    if(!doc||flashEditor.frame!==doc.reference_frame)return;
    for(const object of doc.objects){if(!object.point)continue;const [x,y]=object.point;
        ctx.strokeStyle=ctx.fillStyle=['#ffb45b','#69d4ee','#ad9fff'][Number(object.id.at(-1))-1];
        ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,7,0,2*Math.PI);ctx.stroke();ctx.font='16px sans-serif';ctx.fillText(object.name,x+12,y-8);
    }
}
async function saveFlashDemo(){
    if(!flashEditor.document||flashEditor.busy)return false;
    flashEditor.busy=true;renderFlashEditor();
    // Keep the submitted snapshot separate: typing during a save must not be overwritten.
    const submitted=JSON.stringify(flashEditor.document),generation=flashEditor.generation;
    try{
        const saved=await editorRequest('/api/run/flash/editor/document',{dataset_id:flashEditor.dataset.id,episode:flashEditor.episode,document:JSON.parse(submitted)},'PUT');
        if(generation!==flashEditor.generation)return false;
        const changed=JSON.stringify(flashEditor.document)!==submitted;
        if(!changed)flashEditor.document=saved;else flashEditor.document.revision=saved.revision;
        flashEditor.dirty=changed;editorElement('save-state').textContent=changed?'Unsaved':'Saved';
        return !changed;
    }catch(error){editorStatus(error.message);return false;}
    finally{flashEditor.busy=false;renderFlashEditor();}
}
async function recordFlashDemo(){
    if(flashEditor.busy)return;
    if(flashEditor.dirty && !(await saveFlashDemo()))return;
    if(!flashEditor.setup?.robot||!flashEditor.setup?.teleop){await openFlashEditorSettings();return;}
    flashEditor.busy=true;renderFlashEditor();
    try{
        await stopFlashEditorPreview();
        // The normal recorder becomes the sole hardware owner, including its cameras.
        const response=await editorRequest('/api/run/flash/editor/record-current',{});
        flashEditor.player?.pause();flashEditor.mode='live';
        flashEditor.recording=response;flashEditor.recordOutput=response;
        await showFlashDemoViewer();editorStatus('Recording. Use teleoperation, then choose Finish recording.');
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.busy=false;void pollFlashDemo();}
}
async function stopFlashDemo(){
    editorElement('stop').disabled=true;
    try{
        if(flashEditor.rebuildPid){
            flashEditor.generation++;
            await editorRequest('/api/run/flash/editor/cancel-tracking',{pid:flashEditor.rebuildPid});
            editorStatus('Tracking stopped.');
        }else if(flashEditor.recording){
            editorStatus('Saving demo…');
            await editorRequest('/api/run/flash/editor/stop',{pid:flashEditor.recording.pid});
        }else if(flashEditor.execution?.running){
            await editorRequest('/api/run/flash/editor/execution/stop',{pid:flashEditor.execution.pid});
            editorStatus('Robot operation stopped.');
        }else{await stopFlashEditorPreview({keepMounted:true});editorStatus('Camera stopped.');}
    }catch(error){editorStatus(error.message);}
    await pollFlashDemo();
}
async function returnFlashRobotToRest(){
    if(flashEditor.busy)return;
    if(flashEditor.dirty&&!(await saveFlashDemo()))return;
    flashEditor.busy=true;renderFlashEditor();
    try{
        await editorRequest('/api/run/flash/editor/return-to-rest',{});
        if(flashEditor.mode!=='rollout'){
            flashEditor.player?.pause();detachFlashEditorPreview();
            flashEditor.mode='live';flashEditor.entry=null;
        }
        editorStatus('Resetting robot to its saved starting position. Stop robot cancels the move.');
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.busy=false;await pollFlashDemo();}
}
function flashEditorLogUrl(){
    if(flashEditor.mode==='live'&&flashEditor.recordOutput)return flashEditor.recordOutput.log_url;
    return flashEditor.mode==='rollout'&&flashEditor.entry?
        `/api/run/flash/editor/rollouts/${flashEditor.entry.id}/log`:
        flashEditor.mode==='live'?(flashEditor.execution?.running?flashEditor.execution.log_url:
            flashLive.visible?'/api/run/flash/tracking/log':flashEditor.execution?.log_url):null;
}
async function refreshFlashEditorOutput(){
    const url=flashEditorLogUrl();
    const recording=flashEditor.mode==='live'&&flashEditor.recordOutput;
    if(!url&&flashEditor.mode!=='live')return;
    const changed=flashEditor.logUrl!==url;
    if(changed){
        flashEditor.logUrl=url;
        const label=recording?'Recording output':'Robot output';
        const header=editorElement('run-log').querySelector('.run-terminal-header');
        header.querySelector('span').textContent=label;
        header.querySelector('button').setAttribute('aria-label',recording?'Copy recording log':'Copy robot log');
        editorElement('terminal').setAttribute('aria-label',label);
        editorElement('terminal').textContent='Loading output…';
    }
    if(!url){editorElement('terminal').textContent='No robot output yet.';return;}
    if(recording&&!recording.returncode&&!editorElement('run-log').open)return;
    const failed=recording?recording.returncode:flashEditor.mode==='rollout'?flashEditor.entry?.state==='failed':flashEditor.execution?.state==='failed';
    const failureKey=!recording&&flashLive.cameraError?`${url}:${flashLive.cameraError}`:failed?url:null;
    const newFailure=failureKey&&flashEditor.logFailure!==failureKey;
    if((changed&&!recording&&url!=='/api/run/flash/tracking/log')||newFailure)editorElement('run-log').open=true;
    flashEditor.logFailure=failureKey;
    try{
        const result=await editorRequest(url);
        if(flashEditorLogUrl()!==url)return;
        const terminal=editorElement('terminal');
        const atEnd=terminal.scrollHeight-terminal.scrollTop-terminal.clientHeight<30;
        if(terminal.textContent!==result.text){
            const line=document.createElement('div');line.className='terminal-line';line.textContent=result.text;
            terminal.replaceChildren(line);
        }
        if(atEnd||newFailure)terminal.scrollTop=terminal.scrollHeight;
    }catch(error){if(flashEditorLogUrl()===url)editorElement('terminal').textContent=error.message;}
}
async function pollFlashDemo(){
    clearTimeout(flashEditor.timer);
    try{
        const data=await editorRequest('/api/run/flash/editor/recording'),status=data.run,own=data.recording;
        flashEditor.runActive=!!status.running;
        flashEditor.recording=own?.running?own:null;
        flashEditor.recordOutput=own?.log_url&&(own.running||own.returncode)?own:null;
        const wasExecuting=flashEditor.execution?.running;
        flashEditor.previewRunning=!!data.preview_running;
        flashEditor.execution=await editorRequest('/api/run/flash/editor/execution');
        await refreshFlashDemoLibrary();
        const execution=flashEditor.execution;
        liveElement('panel').classList.toggle('flash-demo-execution',!!execution.running);
        if(execution.running&&execution.rollout&&flashEditor.mode==='live'&&flashLive.visible)showFlashRunCameras(execution.rollout);
        else if(flashEditor.mode==='live'&&flashLive.visible&&flashEditor.previewRunning)showFlashRunCameras(null);
        else stopFlashRunCameras();
        if(editorElement('status').textContent==='Failed to fetch')editorStatus('Connected.');
        const rest=execution.operation==='rest';
        const executionState=execution.state==='complete'?(rest||!execution.running?'complete':'complete — saving final scene'):execution.state;
        editorElement('execution').textContent=execution.reason||`${rest?'Reset robot':execution.mode==='robot'?'Robot':execution.mode==='simulation'?'Test run · no motion':'Run'} · ${executionState||'idle'}${execution.total?` · ${Math.min((execution.keyframe||0)+1,execution.total)} / ${execution.total}`:''}${execution.running&&execution.state==='complete'&&!rest?' · Stopping automatically':''}`;
        if(wasExecuting&&!execution.running&&flashEditor.mode==='live')editorStatus(execution.reason||(rest?'Robot reset ended.': 'Rollout saved. Check placement in the recorded frames.'));
        for(const id of ['robot','teleop','setup-camera','matching','matcher','depth-source','tracking-method','queue-actions','settings-save'])editorElement(id).disabled=!!status.running||!!data.preview_running;
        editorElement('mose3-acceleration').disabled=!flashEditor.accelerationSupported||flashEditor.runActive||flashEditor.previewRunning;
        flashEditor.settingsForm?.update();
        if(own?.running){flashEditor.mode='live';await showFlashDemoViewer();}
        else if(data.preview_running && flashEditor.visible && flashEditor.mode==='live' && !flashLive.visible && !flashEditor.busy)mountFlashEditorPreview();
        if(own && !own.running && flashEditor.completedRecording!==own.id){
            flashEditor.completedRecording=own.id;restoreFlashDemoViewer();
            if(own.returncode===0){await openFlashDemoEntry(flashEditor.library.demos.find(d=>d.id===own.id));}
            else if(own.log_url)editorStatus('Recording failed. '+(own.reason||'See the recording output below.'));
        }
        renderFlashEditor({poll:true});
        await refreshFlashEditorOutput();
    }catch(error){editorStatus(error.message);}
    if(flashEditor.visible||flashEditor.recording)flashEditor.timer=setTimeout(pollFlashDemo,1000);
}
window.addEventListener('resize',drawFlashDemoMarks);

async function runSelectedFlashDemo(){
    if(flashEditor.busy||!flashEditor.entry)return;
    if(flashEditor.dirty&&!(await saveFlashDemo()))return;
    await applyFlashDemo(flashEditor.entry.id);
}
function changeFlashControlMode(){
    editorElement('smoothing').disabled=!editorElement('closed-loop').checked;
    if(flashEditor.previewRunning)scheduleFlashDemoMatch();
}
document.addEventListener('pointerdown',event=>{
    const menu=editorElement('control-options');
    if(menu?.open&&!menu.contains(event.target))menu.open=false;
});
async function applyFlashDemo(id=editorElement('apply-demo').value){
    if(flashEditor.busy||flashLive.optionsPending||editorElement('apply').disabled)return;
    if(!id){editorStatus('Choose a demo to apply.');return;}
    if(flashEditor.dirty&&!(await saveFlashDemo()))return;
    const queue=editorElement('control-queue'),menu=editorElement('control-options');
    if(!queue.validity.valid){menu.open=true;queue.reportValidity();return;}
    const closed_loop=editorElement('closed-loop').checked;
    const smoothing=editorElement('smoothing').checked,queue_actions=queue.value?queue.valueAsNumber:null;
    menu.open=false;
    flashEditor.busy=true;renderFlashEditor();editorStatus('Checking demo tracking…');
    const generation=flashEditor.generation;
    try{
        if(flashEditor.execution?.running)throw new Error('Stop the current run before applying another demo.');
        const setup=await editorRequest('/api/run/flash/editor/settings');
        if(setup.live_tracking_method==='mose3'&&flashMoSE3PoseMode(setup)==='native')
            throw new Error('MoSE3 only has no robot-scale pose. Choose MoSE3 + robot scale or MoSE3 + RGB-D fit to Apply.');
        if(setup.live_tracking_method!=='mose3')await stopFlashEditorPreview();
        const entry=flashEditor.library.demos.find(d=>d.id===id);
        if(!entry)throw new Error('Choose a saved demo.');
        if(setup.live_tracking_method==='mose3'){
            editorStatus('Preparing MoSE3 stage references…');
        }else{
        const dataset=await editorRequest('/api/datasets',{local_path:entry.root});
        const {document:doc}=await editorRequest(`/api/run/flash/editor/document?dataset_id=${encodeURIComponent(dataset.id)}&episode=${entry.episode}`);
        let status=await editorRequest('/api/run/flash/editor/track',{
            dataset_id:dataset.id,episode:entry.episode,revision:doc.revision,ensure_current:true});
        while(['loading','running'].includes(status.state)){
            flashEditor.rebuildPid=status.pid;renderFlashEditor();
            editorElement('cancel-track').hidden=false;
            editorStatus(`Updating demo tracking: ${status.done||0}${status.total?' / '+status.total:''} frames…`);
            await new Promise(resolve=>setTimeout(resolve,1000));
            if(!flashEditor.visible||generation!==flashEditor.generation)throw new Error('Apply cancelled. Click Apply again when ready.');
            status=await editorRequest(`/api/run/flash/editor/tracking?dataset_id=${encodeURIComponent(dataset.id)}&episode=${entry.episode}`);
        }
        if(status.state!=='complete'||status.stale)throw new Error(status.stale_reason||status.reason||'Tracking must complete. Open the demo and Track again.');
        }
        if(!flashEditor.visible||generation!==flashEditor.generation)throw new Error('Apply cancelled. Click Apply again when ready.');
        editorStatus('Preparing demo actions…');
        const prepared=await editorRequest('/api/run/flash/editor/prepare',{id,closed_loop});
        if((prepared.tracking_method||'surface')!==setup.live_tracking_method)throw new Error('The server is using a different tracker. Reload the app before applying.');
        if(!flashEditor.visible||generation!==flashEditor.generation)throw new Error('Apply cancelled. Click Apply again when ready.');
        editorStatus('Starting robot…');
        await editorRequest('/api/run/flash/editor/apply',{plan:prepared.plan,simulate:false,closed_loop,smoothing,queue_actions});
        flashEditor.player?.pause();flashEditor.mode='live';flashEditor.entry=null;renderFlashEditor();
        editorElement('apply-demo').value=id;
        mountFlashEditorPreview();
        editorStatus('Running robot. Rollout is being saved. Stop robot ends execution.');
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.rebuildPid=null;flashEditor.busy=false;renderFlashEditor();void pollFlashDemo();}
}

async function openFlashRollout(entry){
    if(flashEditor.busy||flashEditor.recording||flashLive.optionsPending)return;
    if(flashEditor.dirty&&!(await saveFlashDemo()))return;
    flashEditor.busy=true;
    try{
        if(!flashEditor.execution?.running&&flashEditor.setup?.live_tracking_method!=='mose3')await stopFlashEditorPreview();
        flashEditor.player?.pause();
        flashEditor.mode='rollout';flashEditor.entry=entry;
        flashEditor.showPoseFrame=null;
        editorElement('rollout-poses').hidden=true;
        editorElement('diagnostics-content').textContent='Reading recorded diagnostics…';
        mountFlashEditorPreview();renderFlashEditor();
        const cameras=showFlashRolloutCameras(entry);
        await selectFlashHistory(entry.id);
        await window.FlashStagePreview?.rollout(entry.id);
        editorStatus(`${entry.state==='complete'?'Path complete — check placement':entry.state} · ${new Date(entry.created_at*1000).toLocaleString()}${entry.reason?' · '+entry.reason:''}`);
        const results=await Promise.allSettled([
            editorRequest(`/api/run/flash/editor/rollouts/${entry.id}/trajectory`),
            refreshFlashEditorOutput(),cameras,
            editorRequest(`/api/run/flash/editor/rollouts/${entry.id}/diagnostics`)]);
        if(!flashEditor.visible||!flashLive.visible||flashEditor.mode!=='rollout'||flashEditor.entry?.id!==entry.id)return;
        if(results[3].status==='fulfilled')renderFlashRunDiagnostics(results[3].value);
        else editorElement('diagnostics-content').textContent=results[3].reason.message;
        if(results[0].status==='fulfilled')setFlashLiveTrajectory(results[0].value);
        else {liveElement('trajectory-tools').hidden=false;liveElement('trajectory').disabled=true;
            liveElement('trajectory-tools').title=results[0].reason.message;}
    }catch(error){editorStatus(error.message);}
    finally{flashEditor.busy=false;renderFlashEditor();}
}

function flashPoseSummary(cell,sources,mode){
    const {frames,depth_supported:depth,predicted,no_pose:noPose,unknown,rgbd_fit_fraction:fraction}=sources;
    const parts=[];
    if(fraction!=null)parts.push(`${(fraction*100).toFixed(1)}% RGB-D (${depth}/${frames})`);
    else if(mode==='model'||mode==='native')parts.push('RGB-D fit off');
    else if(mode!=='rgbd')parts.push('Fit mode unknown');
    if(depth&&fraction==null)parts.push(`${depth} RGB-D`);
    cell.textContent=parts.join(' · ')||'No pose data';
    const detail=document.createElement('small');
    detail.textContent=frames?`${predicted} predicted · ${noPose} without a pose`:'';
    if(unknown)detail.textContent+=(frames?' · ':'')+`${unknown} unknown`;
    cell.append(detail);
}
function flashFitRatio(row,label,summary){
    const cell=row.insertCell(),value=document.createTextNode(''),counts=document.createElement('small');
    cell.append(value,counts);
    cell.title=summary?`${label} across ${summary.frames} frame${summary.frames===1?'':'s'}`:label;
    const update=(count,total)=>{
        const known=Number.isInteger(count)&&Number.isInteger(total)&&total>0&&count>=0&&count<=total;
        value.textContent=known?`${(100*count/total).toFixed(1)}%`:'—';
        counts.textContent=known?`${count.toLocaleString()} / ${total.toLocaleString()}`:'';
    };
    update(summary?.count,summary?.total);
    return update;
}
function flashPoseReason(obj,fit){
    const d=obj?.diagnostics;
    if(!fit||d?.inliers==null)return obj?.reason||'';
    const {initial_metric_support:initial,visible_depth_points:usable,inliers}=d;
    const {registration_threshold_m:threshold,registration_min_inliers:minimum}=fit;
    // measured_motion requires both the configured minimum and half the initial
    // support. Explain the recorded decision, never infer acceptance from counts.
    const required=initial!=null&&minimum!=null?Math.max(minimum,Math.ceil(initial/2)):null;
    const agreement=usable===0?'No usable points':`${inliers} agree`+(threshold!=null?` within ${threshold*1000} mm`:'');
    return agreement+(required!=null?` · need ${required}`:'');
}
function showFlashPoseSources(data){
    const table=editorElement('rollout-poses'),body=table.tBodies[0];
    body.replaceChildren();
    table.classList.toggle('fit-off',!data.rgbd_fit);
    const cells=[];
    for(const [role,obj] of Object.entries(data.objects||{})){
        if(!obj.pose_sources)continue;
        const row=body.insertRow(), name=document.createElement('th');
        name.scope='row';name.textContent=obj.name;row.append(name);
        const current=row.insertCell(),source=document.createElement('strong'),reason=document.createElement('small');
        current.append(source,reason);
        const coverage=flashFitRatio(row,'Usable / initially valid');
        const agreement=flashFitRatio(row,'Agreeing / usable');
        flashPoseSummary(row.insertCell(),obj.pose_sources,data.pose_mode);
        flashFitRatio(row,'Total usable / initially valid',obj.coverage);
        flashFitRatio(row,'Total agreeing / usable',obj.agreement);
        cells.push({role,source,reason,coverage,agreement});
    }
    if(!cells.length)return;
    table.hidden=false;
    const labels={
        depth_supported:'RGB-D fit',
        metric_prediction:data.pose_mode==='rgbd'?'Model fallback':'Model prediction',
        lost:'No usable pose',rgb_prediction:'No usable pose',
    };
    // The drawn overlay can persist across captures. Only the displayed packet
    // tells us what was recorded for this particular frame.
    const diagnostics=editorElement('diagnostics');
    flashEditor.showPoseFrame=()=>{
        if(!diagnostics.open)return;
        for(const {role,source,reason,coverage,agreement} of cells){
            const obj=flashLive.packet?.objects?.[role],status=obj?.status;
            source.dataset.source=status||'';
            source.textContent=labels[status]||(obj?'Pose source unknown':'No result recorded');
            reason.textContent=flashPoseReason(obj,data.rgbd_fit);
            const d=obj?.diagnostics;
            coverage(d?.visible_depth_points,d?.initial_metric_support);
            agreement(d?.inliers,d?.visible_depth_points);
        }
    };
    flashEditor.showPoseFrame();
}
function renderFlashRunDiagnostics(data) {
    const root=editorElement('diagnostics-content');root.replaceChildren();
    showFlashPoseSources(data);
    const mm=value=>value==null?'Unavailable':`${value.toFixed(1)} mm`;
    const add=(label,text)=>{const p=document.createElement('p');const b=document.createElement('strong');b.textContent=label+' ';p.append(b,document.createTextNode(text));root.append(p);};
    if(data.tracking_method==='mose3'){
        if(!Object.keys(data.objects).length)add('Pose source','No object results recorded.');
        else if(data.pose_mode==='rgbd'){
            add('Pose source','RGB-D counts frames where current depth supplied the pose. A model fallback can still provide a usable pose. Neither source establishes accuracy.');
            add('Coverage','Share of initially valid points usable in the frame.');
            add('Agreement','Share of usable points that fit the same motion. Both rollout percentages use total point counts across frames with evidence, including model fallback.');
        }
    }
    for(const obj of Object.values(data.objects||{})){
        const a=obj.initial_alignment;
        const statuses=obj.pose_sources?'':' · '+Object.entries(obj.statuses).map(([k,v])=>`${k}: ${v} frames`).join(' · ');
        add(obj.name,`${obj.mapped_landmarks??'—'}/${obj.landmarks} landmarks matched at initialization${statuses}`);
        add('Initial alignment',a?`${mm(a.position_median_m==null?null:a.position_median_m*1000)} median disagreement with live depth; signed camera depth ${mm(a.camera_z_median_m==null?null:a.camera_z_median_m*1000)} (${a.depth_source}, ${a.points} points).`:'No initialization depth check recorded.');
        add('Tracking',`Fit residual median: accepted RGB-D ${mm(obj.fit_residual_mm?.median)}, model ${mm(obj.model_fit_residual_mm?.median)} · pose change from initial, max ${mm(obj.pose_change_mm?.max)} (includes object motion).`);
    }
    const e=data.execution||{};
    add('Execution',`IK residual median ${mm(e.ik_residual_mm?.median)} · feedback vs command in force: horizontal ${mm(e.feedback_horizontal_mm?.median)}, vertical ${mm(e.feedback_vertical_abs_mm?.median)} median.`);
    add('Timing',`${data.tracking_fps?.toFixed(2)??'—'} tracking FPS · ${e.startup_s?.toFixed(2)??'—'} s to first trajectory command.`);
    if(data.timings?.processing_ms)add('Frame durations',`Tracking ${data.timings.processing_ms.median.toFixed(0)} ms · depth ${data.timings.depth_ms?.median.toFixed(0)??'—'} ms · segmentation ${data.timings.mask_ms?.median.toFixed(0)??'—'} ms median (overlapping stages).`);
    const note=document.createElement('p');note.textContent=data.limitations;root.append(note);
}

// A run also records the robot profile's other cameras (a wrist camera). Each tile shows the newest image its
// camera had when the main view's image arrived; the rollout keeps both times on one clock.
function flashRolloutImageAt(images,time){
    let low=0,high=images.length;  // first image recorded after `time`
    while(low<high){const mid=(low+high)>>1;if(images[mid][1]<=time)low=mid+1;else high=mid;}
    return low?images[low-1]:null;
}
function clearFlashRolloutCameras(){
    if(flashEditor.runCameras){clearTimeout(flashEditor.runCameras.timer);flashEditor.runCameras=null;}
    flashLive.onShownImage=null;
    liveElement('cameras').replaceChildren();
    liveElement('cameras').hidden=liveElement('cameras-divider').hidden=true;
}
function flashRolloutCameraTile(name){
    const tile=document.createElement('figure');tile.className='flash-editor-camera-tile';
    const image=document.createElement('img');image.alt=`${name} camera`;
    image.addEventListener('load',()=>{tile.style.aspectRatio=`${image.naturalWidth} / ${image.naturalHeight}`;},{once:true});
    const caption=document.createElement('figcaption');caption.textContent=name;
    tile.append(image,caption);liveElement('cameras').append(tile);
    return {tile,image,caption,shown:undefined};
}
// A run's gripper states from its journal: `measured` once the run's measurement line has been read, and each
// gripper's changes of state as [time_s, state], oldest first. `update` reads only what was added since.
function flashRunJaws(rollout){
    const jaws={measured:null,reason:null,changes:{},cursor:0};
    jaws.update=async()=>{
        const data=await editorRequest(`/api/run/flash/editor/rollouts/${rollout}/jaws?cursor=${jaws.cursor}`);
        jaws.cursor=data.cursor;
        if(data.measured){jaws.measured=data.measured;jaws.reason=data.reason;}
        for(const [time,key,state] of data.changes)(jaws.changes[key]??=[]).push([time,state]);
    };
    jaws.at=time=>(jaws.measured||[]).map(key=>({key,state:time==null?jaws.changes[key]?.at(-1)?.[1]:
        flashRolloutImageAt(jaws.changes[key]?.map(([t,state])=>[state,t])||[],time)?.[0]}));
    return jaws;
}
function showFlashRunCameras(rollout){
    if(flashEditor.runCameras?.rollout===rollout)return;
    stopFlashRunCameras();
    flashEditor.runCameras={rollout,tiles:new Map(),jaws:rollout?flashRunJaws(rollout):null,timer:null};
    void pollFlashRunCameras(flashEditor.runCameras);
}
function stopFlashRunCameras(){
    const run=flashEditor.runCameras;if(!run)return;
    clearTimeout(run.timer);flashEditor.runCameras=null;
    for(const {tile} of run.tiles.values())tile.remove();
    liveElement('cameras').hidden=liveElement('cameras-divider').hidden=!liveElement('cameras').children.length;
}
async function pollFlashRunCameras(run){
    try{
        const [{cameras}]=await Promise.all([
            editorRequest(run.rollout?`/api/run/flash/editor/rollouts/${run.rollout}/other-cameras/latest`:'/api/run/flash/editor/preview/other-cameras'),run.jaws?.update()]);
        if(flashEditor.runCameras!==run)return;
        const grippers=run.jaws?.at(null);
        for(const camera of cameras){
            let shown=run.tiles.get(camera.name);
            if(!shown){
                shown=flashRolloutCameraTile(camera.name);run.tiles.set(camera.name,shown);
                liveElement('cameras').hidden=liveElement('cameras-divider').hidden=false;flashEditor.fitRolloutCameras?.();
            }
            shown.caption.textContent=camera.reason?`${camera.name} · ${camera.reason}`:camera.name;
            if(camera.image!=null&&camera.image!==shown.shown){
                shown.shown=camera.image;
                shown.image.src=run.rollout?`/api/run/flash/editor/rollouts/${run.rollout}/other-cameras/${encodeURIComponent(camera.name)}/${camera.image}`:
                    `/api/run/flash/editor/preview/other-cameras/${encodeURIComponent(camera.name)}/image?n=${camera.image}`;
            }
            if(run.jaws?.measured)showFlashJawLabel(shown.tile,grippers,run.jaws.reason);
        }
    }catch(error){console.debug('[FLASH editor] run cameras:',error.message);}
    if(flashEditor.runCameras===run)run.timer=setTimeout(()=>pollFlashRunCameras(run),100);
}
async function showFlashRolloutCameras(entry){
    const jaws=flashRunJaws(entry.id);
    const [{cameras}]=await Promise.all([
        editorRequest(`/api/run/flash/editor/rollouts/${entry.id}/other-cameras`),
        jaws.update().catch(error=>console.debug('[FLASH editor] gripper states:',error.message))]);
    if(flashEditor.mode!=='rollout'||flashEditor.entry?.id!==entry.id)return;
    clearFlashRolloutCameras();
    const tiles=cameras.filter(camera=>camera.images.length).map(camera=>({camera,...flashRolloutCameraTile(camera.name)}));
    liveElement('cameras').hidden=liveElement('cameras-divider').hidden=!tiles.length;
    if(!tiles.length)return;
    flashEditor.fitRolloutCameras?.();
    flashLive.onShownImage=row=>{
        const grippers=jaws.measured&&jaws.at(row.time_s);
        for(const tile of tiles){
            if(grippers)showFlashJawLabel(tile.tile,grippers,jaws.reason);
            const image=flashRolloutImageAt(tile.camera.images,row.time_s);
            // The other cameras stop after the tracked one, so passing a camera's last image means it had stopped.
            const last=tile.camera.images.at(-1);
            tile.caption.textContent=image===last?`${tile.camera.name} · stopped ${(row.time_s-last[1]).toFixed(1)} s earlier`:tile.camera.name;
            if(image?.[0]===tile.shown)continue;
            tile.shown=image?.[0];
            if(image)tile.image.src=`/api/run/flash/editor/rollouts/${entry.id}/other-cameras/${encodeURIComponent(tile.camera.name)}/${image[0]}`;
            else tile.image.removeAttribute('src');
        }
    };
    const shown=flashLive.historyFrames?.[Number(liveElement('history-position').value)];
    if(shown&&flashLive.frame)flashLive.onShownImage(shown);
}

function initFlashOutputDivider(){
    const handle=editorElement('output-divider'),log=editorElement('run-log');
    const panel=log.querySelector('.run-terminal-panel'),main=editorElement('main');
    let preferred=flashPreferences.read(handle,170);
    panel.style.height=`${preferred}px`;
    const resize=(height,persist=true)=>{
        if(log.hidden||!log.open)return;
        const viewer=liveElement('image').parentElement;
        const maximum=Math.max(100,panel.clientHeight+viewer.clientHeight-120);
        const value=Math.max(100,Math.min(height,maximum));
        panel.style.height=`${value}px`;
        handle.setAttribute('aria-valuemin','100');
        handle.setAttribute('aria-valuemax',String(Math.round(maximum)));
        handle.setAttribute('aria-valuenow',String(Math.round(value)));
        if(persist){preferred=value;flashPreferences.save(handle,value);}
    };
    log.addEventListener('toggle',()=>{
        handle.hidden=log.hidden||!log.open;
        resize(preferred,false);
    });
    editorElement('diagnostics').addEventListener('toggle',()=>{
        resize(preferred,false);
        flashEditor.showPoseFrame?.();
    });
    handle.addEventListener('pointerdown',event=>{
        event.preventDefault();handle.setPointerCapture(event.pointerId);handle.classList.add('dragging');
        const y=event.clientY,height=panel.clientHeight;
        const move=e=>resize(height+y-e.clientY);
        const finish=()=>{
            handle.classList.remove('dragging');
            handle.removeEventListener('pointermove',move);
            handle.removeEventListener('pointerup',finish);handle.removeEventListener('pointercancel',finish);
        };
        handle.addEventListener('pointermove',move);handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);
    });
    handle.addEventListener('keydown',event=>{
        if(['ArrowUp','ArrowDown','Home','End'].includes(event.key)){
            event.preventDefault();
            resize(event.key==='Home'?100:event.key==='End'?Infinity:panel.clientHeight+(event.key==='ArrowUp'?20:-20));
        }
    });
    new ResizeObserver(()=>resize(preferred,false)).observe(main);
}

// The main view and the column of other cameras share the stage; the divider moves the boundary.
// The demo view and the rollout view each have one; they remember a single width. Returns the fit function.
function initFlashCamerasDivider(handle,cameras,onResize=()=>{}){
    const stage=handle.parentElement;
    const least=120,step=20;
    const resize=(width,persist=true)=>{
        if(cameras.hidden||!stage.clientWidth)return;
        // The main view keeps at least half of the stage: objects are picked on it.
        const maximum=Math.max(least,stage.clientWidth/2),value=Math.max(least,Math.min(width,maximum));
        cameras.style.flex=`0 0 ${value}px`;cameras.style.maxWidth='none';
        handle.setAttribute('aria-valuemin',String(least));
        handle.setAttribute('aria-valuemax',String(Math.round(maximum)));
        handle.setAttribute('aria-valuenow',String(Math.round(value)));
        if(persist)flashPreferences.save(handle,value);
        onResize();
    };
    // Until someone drags it the column keeps its stylesheet width.
    const fit=()=>{const preferred=flashPreferences.read(handle,0);if(preferred)resize(preferred,false);};
    handle.addEventListener('pointerdown',event=>{
        event.preventDefault();handle.setPointerCapture(event.pointerId);handle.classList.add('dragging');
        const x=event.clientX,width=cameras.getBoundingClientRect().width;
        const move=e=>resize(width+x-e.clientX);
        const finish=()=>{
            handle.classList.remove('dragging');
            handle.removeEventListener('pointermove',move);
            handle.removeEventListener('pointerup',finish);handle.removeEventListener('pointercancel',finish);
        };
        handle.addEventListener('pointermove',move);handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);
    });
    handle.addEventListener('keydown',event=>{
        if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){
            event.preventDefault();
            const width=cameras.getBoundingClientRect().width;
            resize(event.key==='Home'?least:event.key==='End'?Infinity:width+(event.key==='ArrowLeft'?step:-step));
        }
    });
    new ResizeObserver(fit).observe(stage);
    return fit;
}

document.addEventListener('DOMContentLoaded',()=>{
    initFlashOutputDivider();
    flashEditor.fitCameras=initFlashCamerasDivider(editorElement('cameras-divider'),editorElement('cameras'),drawFlashDemoMarks);
    flashEditor.fitRolloutCameras=initFlashCamerasDivider(liveElement('cameras-divider'),liveElement('cameras'));
    const handle=editorElement('library-divider'),section=editorElement('demo-section'),sidebar=editorElement('sidebar');
    const resize=height=>{
        const maximum=Math.max(100,sidebar.clientHeight-220),value=Math.max(100,Math.min(height,maximum));
        section.style.flex=`0 0 ${value}px`;
        handle.setAttribute('aria-valuemin','100');handle.setAttribute('aria-valuemax',String(Math.round(maximum)));
        handle.setAttribute('aria-valuenow',String(Math.round(value)));
        flashPreferences.save(handle,value);
    };
    const saved=flashPreferences.read(handle,0);
    if(saved>0){section.style.flex=`0 0 ${saved}px`;handle.setAttribute('aria-valuemin','100');handle.setAttribute('aria-valuemax',String(Math.max(saved,100)));handle.setAttribute('aria-valuenow',String(saved));}
    handle.addEventListener('pointerdown',event=>{
        event.preventDefault();handle.setPointerCapture(event.pointerId);
        const y=event.clientY,height=section.getBoundingClientRect().height;
        const move=e=>resize(height+e.clientY-y);
        const finish=()=>{handle.removeEventListener('pointermove',move);handle.removeEventListener('pointerup',finish);handle.removeEventListener('pointercancel',finish);};
        handle.addEventListener('pointermove',move);handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);
    });
    handle.addEventListener('keydown',event=>{
        if(['ArrowUp','ArrowDown'].includes(event.key)){
            event.preventDefault();resize(section.getBoundingClientRect().height+(event.key==='ArrowUp'?-20:20));
        }
    });
});

async function trackFlashDemo(){
    if(!flashEditor.document||flashEditor.trackingPid)return;
    if(flashEditor.dirty && !(await saveFlashDemo()))return;
    if(!flashEditor.document.revision && !(await saveFlashDemo()))return;
    try{
        const result=await editorRequest('/api/run/flash/editor/track',{dataset_id:flashEditor.dataset.id,episode:flashEditor.episode,revision:flashEditor.document.revision});
        flashEditor.trackingPid=result.pid;
        if(result.state!=='complete')flashEditor.overlay=null;
        await pollFlashDemoTracking();
    }catch(error){editorElement('tracking-status').textContent=error.message;}
    renderFlashEditor();
}
async function pollFlashDemoTracking(ensureCurrent=false){
    clearTimeout(flashEditor.trackingTimer);
    if(!flashEditor.dataset)return;
    const generation=flashEditor.generation;
    try{
        let status=await editorRequest(`/api/run/flash/editor/tracking?dataset_id=${encodeURIComponent(flashEditor.dataset.id)}&episode=${flashEditor.episode}`);
        if(generation!==flashEditor.generation)return;
        if(ensureCurrent&&!flashEditor.dirty&&flashEditor.document?.revision&&flashEditor.document.objects.length&&
            (status.stale||status.state==='none')){
            editorElement('tracking-status').textContent=(status.stale_reason||'Tracking missing')+'. Updating…';
            flashEditor.overlay=null;flashEditor.displaySchema=false;flashEditor.displayResult=null;
            openFlashDemoPlayer();
            status=await editorRequest('/api/run/flash/editor/track',{
                dataset_id:flashEditor.dataset.id,episode:flashEditor.episode,revision:flashEditor.document.revision,ensure_current:true});
            if(generation!==flashEditor.generation)return;
        }
        const running=['loading','running'].includes(status.state);
        if((status.stale||status.state!=='complete')&&flashEditor.displayResult){
            flashEditor.overlay=null;flashEditor.displayResult=null;openFlashDemoPlayer();
        }
        flashEditor.trackingPid=running?status.pid:null;
        editorElement('cancel-track').hidden=!running;
        const playback=status.tracking_method==='mose3'?`MoSE3 playback · v${status.pipeline_version} · reference frame ${flashEditor.document.reference_frame}`:
            `Surface playback · v${status.pipeline_version}. Masks, surface and poses come from the surface tracker.`;
        const progress=status.selection_changed?'Finishing previous selection…':`Tracking ${status.object||''} ${status.done||0}${status.total?' / '+status.total:''} frames…`;
        editorElement('tracking-status').textContent=status.stale?`${status.stale_reason}. Updating required.`:
            status.state==='complete'?playback:status.state==='failed'?status.reason:running?progress:'';
        const hadDepth=flashDemoHasDepth();
        flashEditor.displaySchema=status.state==='complete'&&!status.stale&&!!status.display_schema;
        if(status.state==='complete'&&!status.stale&&flashEditor.displayResult!==status.result_id){
            // Some demos only acquire depth once processing has completed.
            const restore=!hadDepth&&flashDemoHasDepth()&&!flashEditor.picking;
            if(restore)await chooseFlashDemoView();
            if(generation!==flashEditor.generation)return;
            const loaded=!restore&&flashEditor.overlay?.result_id===status.result_id&&status.tracking_method==='mose3';
            flashEditor.displayResult=status.result_id;
            if(!loaded)openFlashDemoPlayer();
        }
        renderFlashEditor();
        if(running && flashEditor.visible)flashEditor.trackingTimer=setTimeout(()=>pollFlashDemoTracking(!!status.selection_changed),1000);
    }catch(error){editorElement('tracking-status').textContent=error.message;}
}
async function cancelFlashDemoTracking(){
    const pid=flashEditor.rebuildPid||flashEditor.trackingPid;
    if(!pid)return;
    if(flashEditor.rebuildPid)flashEditor.generation++;
    try{await editorRequest('/api/run/flash/editor/cancel-tracking',{pid});await pollFlashDemoTracking();}
    catch(error){editorElement('tracking-status').textContent=error.message;}
}
