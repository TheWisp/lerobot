/* Live acquisition/display. Saved result capabilities determine available overlays. */
const flashLive = {visible: false, timer: null, generation: 0, packet: null, overlay: null, bitmap: null,
    viewer: null, view: '2d', frame: null, previewDepth: null, depthColorRange: null,
    processed: null,
    historyActive: false, picking: false, playing: false, episodePlayer: null, streamMode: 'processed'};
const liveElement = id => document.getElementById('flash-live-' + id);
async function liveRequest(path, body) {
    const response = await fetch('/api/run/flash/tracking/' + path, body === undefined ? {} :
        {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!response.ok) { const error = await response.json(); throw new Error(typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail)); }
    return response.json();
}
function flashMoSE3PoseMode(options){
    return options?.mose3_pose_mode||(options?.rgbd_assistance===false?'native':'rgbd');
}
async function controlFlashLive(action, point, frameId=flashLive.frame?.frame_id) {
    try {
        if(point && (flashLive.historyActive || frameId == null))
            throw new Error('Pick an object in the live camera image');
        const command = {id: crypto.randomUUID(), action, prompt:point ? '' : liveElement('name').value,
            ...(point ? {point, frame_id:frameId} : {})};
        await liveRequest('control', command);
        liveElement('status').textContent = action === 'clear' ? 'Clearing object…' : 'Selecting object…';
    } catch(error) { liveElement('status').textContent = error.message; }
}
async function saveFlashLiveTrackingDefaults(){
    const setup=await editorRequest('/api/run/flash/editor/settings');
    const saved=await putFlashSetup(flashPreferences.collect(liveElement('tracking-controls'),setup));
    flashEditor.setup=saved;
    return saved;
}
async function setFlashLiveGeometry(){
    if(flashLive.running||flashLive.optionsPending||flashLive.historyActive||flashEditor.execution?.running)return;
    flashLive.optionsPending=true;flashLive.assistanceError='';syncFlashLiveControls();
    if(flashEditor.visible)renderFlashEditor();
    try{await saveFlashLiveTrackingDefaults();}
    catch(error){flashLive.assistanceError=error.message;}
    finally{flashLive.optionsPending=false;syncFlashLiveControls();if(flashEditor.visible)renderFlashEditor();}
}
async function setFlashOpticalFlow(enabled){
    flashLive.optionsPending=true;flashLive.assistanceError='';
    syncFlashLiveControls();renderFlashEditor();
    try{
        await saveFlashLiveTrackingDefaults();
        if(flashLive.running){
            flashLive.flowPending=enabled;
            await liveRequest('control',{id:crypto.randomUUID(),action:'optical_flow',enabled});
        }
    }catch(error){
        flashLive.flowPending=null;flashLive.assistanceError=error.message;
    }finally{
        flashLive.optionsPending=false;syncFlashLiveControls();renderFlashEditor();
    }
}
async function setFlashLiveContextStrategy(strategy){
    if(flashLive.memoryPending||flashLive.optionsPending||flashLive.historyActive||flashEditor.execution?.running)return;
    flashLive.optionsPending=true;syncFlashLiveControls();
    try{await saveFlashLiveTrackingDefaults();}
    catch(error){flashLive.memoryError=error.message;return;}
    finally{flashLive.optionsPending=false;syncFlashLiveControls();}
    if(!flashLive.running)return;
    const enabled=strategy==='visible_memory';
    const id=crypto.randomUUID();
    flashLive.memoryPending={id,enabled};flashLive.memoryError='';
    syncFlashLiveControls();
    try{await liveRequest('control',{id,action:'retain_visible_frame',enabled});}
    catch(error){
        flashLive.memoryPending=null;flashLive.memoryError=error.message;
        syncFlashLiveControls();
    }
}
function flashDepthPanel(){return liveElement('depth-summary').closest('details');}
function updateFlashDepthFilterSummary() {
    const enabled=flashPreferences.fields(flashDepthPanel()).filter(field=>field.checked).map(field=>field.name);
    liveElement('depth-summary').textContent=`Camera depth filters: ${enabled.length?enabled.join(', ').replaceAll('_',' '):'off'}`;
}
async function setFlashLiveStream(mode) {
    if(!['raw','processed'].includes(mode))return;
    if(flashLive.streamMode===mode){syncFlashLiveControls();return;}
    if(flashLive.picking)toggleFlashLivePicker();
    const wasPlaying=flashLive.playing;
    const shown=flashLive.historyFrames?.find(row=>row.frame===flashLive.frame?.frame_id);
    const previousTime=flashLive.playbackTimeS??(shown?flashHistoryTime(shown,flashLive.streamMode):null);
    stopFlashHistoryPlayback();
    flashLive.streamMode=mode;
    const control=liveElement('stream-mode');control.dataset.mode=mode;
    for(const button of control.querySelectorAll('button'))
        button.setAttribute('aria-pressed',String(button.dataset.mode===mode));
    flashLive.packet=null;flashLive.previewDepth=null;flashLive.overlay=null;
    flashLive.episodeModelDepth=null;
    flashLive.episodeOverlaySource=undefined;
    if(flashLive.historyActive){
        const request=flashLive.historyRequest=(flashLive.historyRequest||0)+1;
        flashLive.switchingStream=true;
        try {await refreshFlashHistory();}
        finally {flashLive.switchingStream=false;}
        if(request!==flashLive.historyRequest||!flashLive.historyActive)return;
        const frames=flashLive.historyFrames||[];
        // A newly opened recording has its own timeline, even before the first image loads.
        const at=previousTime??flashHistoryOrigin();
        const index=frames.findLastIndex(row=>flashHistoryTime(row,mode)<=at);
        flashLive.playbackTimeS=at;
        if(index>=0)await loadFlashHistory(index,at);
        else {
            flashLive.packet=null;flashLive.previewDepth=null;flashLive.overlay=null;
            flashLive.frame=null;flashLive.bitmap?.close();flashLive.bitmap=null;
            flashEditor.showPoseFrame?.();
            liveElement('objects').textContent='';
            liveElement('image').getContext('2d').clearRect(0,0,liveElement('image').width,liveElement('image').height);
            liveElement('play-time').textContent=`${Math.max(0,at-flashHistoryOrigin(at)).toFixed(2)} s`;
        }
        if(wasPlaying && index>=0)void playFlashHistory();
    }else void drawFlashLive();
    updateFlashLiveMode();
}
function flashHistoryTime(row,mode) {
    return mode==='processed'?
        (row.tracking_ready_time_s??row.processed_ready_time_s??row.time_s):row.time_s;
}
function showFlashCameraStreams(streams) {
    const color=streams.color,depth=streams.depth;
    if(!color||!depth)return;
    liveElement('stream-info').textContent=`Captured: color ${color.width} × ${color.height} @ ${color.fps} fps; `+
        `depth ${depth.width} × ${depth.height} @ ${depth.fps} fps, aligned to color.`;
}
async function controlFlashDepthFilters() {
    updateFlashDepthFilterSummary();
    if(!flashLive.running)return;
    const id=crypto.randomUUID();
    flashLive.depthFilterPendingId=id;
    const depth_processing=flashPreferences.collect(flashDepthPanel());
    try {await liveRequest('control',{id,action:'depth_filters',depth_processing});}
    catch(error){flashLive.depthFilterPendingId=null;liveElement('status').textContent=error.message;}
}
function setFlashLiveView(mode) {
    if(!['2d','3d','depth'].includes(mode))return;
    const caps=flashLiveCapabilities();
    if((mode==='3d'&&caps.scene_3d===false)||(mode==='depth'&&caps.depth===false))return;
    flashLive.view = mode;
    if(flashLive.episodePlayer && mode!=='2d')void loadFlashEpisodeDepth(flashLive.episodePlayer.frame());
    if(flashLive.picking) toggleFlashLivePicker();
    const control=liveElement('view-mode');
    control.dataset.mode=mode;
    for(const button of control.querySelectorAll('button'))
        button.setAttribute('aria-pressed', String(button.dataset.mode===mode));
    liveElement('camera-view').hidden=mode!=='3d';
    liveElement('mask').closest('label').hidden=mode!=='2d';
    liveElement('surface').closest('label').hidden=mode==='depth'||!flashLiveCapabilities().surface;
    liveElement('pose').closest('label').hidden=mode==='depth'||!flashLiveCapabilities().pose;
    liveElement('filled-control').hidden=mode==='2d';
    liveElement('groups').closest('.flash-group-control').hidden=mode==='depth'||!flashLiveCapabilities().groups;
    liveElement('pick').disabled=mode==='depth' || flashLive.streamMode==='raw' || !flashLive.running || flashLive.historyActive;
    if((mode==='depth'||mode==='3d') && !flashLive.packet && flashLive.frame?.frame_id!=null &&
        !flashLive.previewDepth && (flashLive.streamMode==='raw' ||
            flashLive.activeDepthSource==='sensor')) {
        const frame=flashLive.frame;
        void loadFlashPreviewDepth(frame).then(depth=>{
            if(depth && flashLive.frame?.frame_id===frame.frame_id && !flashLive.historyActive){
                flashLive.previewDepth=depth;drawFlashLive();
            }
        });
    }
    drawFlashLive();
}
function syncFlashLiveControls(){
    for(const [id,mode] of [['stream-mode',flashLive.streamMode],['view-mode',flashLive.view]]){
        const control=liveElement(id);control.dataset.mode=mode;
        for(const button of control.querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.dataset.mode===mode));
    }
    const caps=flashLiveCapabilities();
    if(caps.anchors&&typeof caps.metric_pose==='boolean'&&caps.metric_pose!==flashLive.displayAssistance){
        flashLive.displayAssistance=caps.metric_pose;
        liveElement('pose-source').value=caps.metric_pose?
            flashPreferences.read(liveElement('pose-source'),liveElement('pose-source').options[0].value):'prediction';
    }
    if(caps.metric_pose===false)liveElement('pose-source').value='prediction';
    liveElement('pose-source').querySelector('[value="rgbd"]').disabled=caps.metric_pose===false;
    for(const [mode,enabled] of [['3d',caps.scene_3d],['depth',caps.depth]]){
        const button=liveElement('view-mode').querySelector(`[data-mode="${mode}"]`);
        button.disabled=enabled===false;
        button.title=enabled===false?'Choose sensor or estimated depth to use this view':'';
    }
    if((flashLive.view==='3d'&&caps.scene_3d===false)||(flashLive.view==='depth'&&caps.depth===false)){
        setFlashLiveView('2d');return;
    }
    const mose3=flashEditor.setup?.live_tracking_method==='mose3';
    liveElement('tracking-controls').hidden=flashLive.historyActive||flashEditor.mode!=='live';
    liveElement('history-menu').hidden=flashEditor.mode!=='live'||!!flashEditor.execution?.running;
    liveElement('assistance-control').hidden=!mose3;
    liveElement('matching-control').hidden=mose3;
    const locked=!!(flashLive.running||flashEditor.previewRunning||flashLive.optionsPending||flashLive.historyActive||flashEditor.execution?.running);
    liveElement('depth-assistance').disabled=locked;
    liveElement('matching').disabled=locked;
    liveElement('depth-model-control').hidden=mose3&&liveElement('depth-assistance').value!=='rgbd';
    liveElement('initial-depth').hidden=!mose3||liveElement('depth-assistance').value!=='model';
    liveElement('geometry-source').disabled=locked||(mose3&&liveElement('depth-assistance').value!=='rgbd');
    liveElement('depth-model-control').title=mose3?'Used by RGB-D fit. Robot scale uses only the initial sensor depth.':'';
    liveElement('window-control').hidden=!mose3;
    liveElement('mose3-window').disabled=locked;
    for(const id of ['depth-assistance','geometry-source','mose3-window'])liveElement(id).title=locked?'Stop the camera or run to change this option':'';
    const poseMode=liveElement('depth-assistance');
    poseMode.title=(poseMode.selectedOptions[0]?.title||'')+(locked?' Stop the camera or run to change.':'');
    liveElement('pose-source').querySelector('[value="rgbd"]').textContent=poseMode.value==='model'?'Robot-scale pose':'Depth-assisted pose';
    liveElement('assistance-status').textContent=flashLive.optionsPending?'Saving…':flashLive.flowPending!=null||flashLive.assistancePending||flashLive.assistance?.pending?'Applying…':flashLive.assistanceError||'';
    liveElement('memory-control').hidden=!mose3;
    liveElement('context-strategy').disabled=!!flashLive.memoryPending||!!flashLive.optionsPending||flashLive.historyActive||!!flashEditor.execution?.running||!mose3;
    if(flashLive.memoryPending)liveElement('context-strategy').value=flashLive.memoryPending.enabled?'visible_memory':'recent';
    else if(flashLive.running&&flashLive.contextMemory&&!flashLive.optionsPending)liveElement('context-strategy').value=flashLive.contextMemory.enabled?'visible_memory':'recent';
    liveElement('memory-status').textContent=flashLive.memoryPending?'Applying…':flashLive.memoryError||'';
    liveElement('pose-source-control').hidden=!caps.anchors||caps.metric_pose===false;
    liveElement('flow-control').hidden=!mose3||flashLive.historyActive;
    liveElement('flow').disabled=!!flashEditor.busy||!!flashLive.optionsPending||flashLive.flowPending!=null;
    if(!flashLive.optionsPending)liveElement('flow').checked=flashLive.flowPending??
        (flashLive.running?flashLive.opticalFlow!==false:flashEditor.setup?.optical_flow!==false);
    const predictions=!!currentFlashFlow()?.overlay.frame||Object.values(flashLive.overlay?.objects||{}).some(obj=>
        obj.anchors?.some(a=>Object.hasOwn(a,'prediction_axes_xy')));
    liveElement('pose-source').querySelector('[value="prediction"]').disabled=!predictions;
    const native3d=flashLive.view==='3d'&&flashPoseSource()==='prediction';
    liveElement('pick').disabled=flashLive.view==='depth'||native3d||flashLive.streamMode==='raw'||!flashLive.running||flashLive.historyActive;
    liveElement('pick').title=native3d?'Pick in 2D or the calibrated RGB-D view':'';
    for(const [id,capability] of [['surface','surface'],['rejected','rejected_poses'],['pose','pose']]){
        liveElement(id).disabled=!caps[capability];
        liveElement(id).closest('label').hidden=!caps[capability]||flashLive.view==='depth';
        liveElement(id).closest('label').title=caps[capability]?'':'Unavailable with this tracking method';
    }
    liveElement('groups').closest('.flash-group-control').hidden=!caps.groups||flashLive.view==='depth';
    for(const button of liveElement('groups').querySelectorAll('button'))button.disabled=!caps.groups;
    liveElement('groups').title=caps.groups?'Group wireframe: solid links have measured endpoints; faint links include hidden members.':'MoSE3 does not run scene-group tracking';
    liveElement('pose-label').textContent=caps.anchors?'Anchors + axes':'Pose + axes';
}
function flashPoseSource(){
    if(flashLiveCapabilities().metric_pose===false)return 'prediction';
    return flashLiveCapabilities().anchors?liveElement('pose-source').value:'rgbd';
}
function setFlashPoseSource(source){
    if(!['rgbd','prediction'].includes(source))return;
    if(flashLive.picking)toggleFlashLivePicker();
    liveElement('pose-source').value=source;
    drawFlashLive();syncFlashLiveControls();
}
function flashDisplayAnchors(obj){
    if(flashPoseSource()==='prediction')return (obj.anchors||[]).map(a=>({...a,camera_pose:null,
        axes_xy:a.prediction_axes_xy,visible:!!a.prediction_visible}));
    return obj.status==='lost'?[]:(obj.anchors||[]).filter(a=>a.camera_pose);
}
function flashLiveCapabilities(){
    const saved=flashLive.overlay?.capabilities||flashLive.packet?.capabilities;
    if(saved)return saved;
    if(!flashLive.historyActive){
        if(flashLive.running&&flashLive.capabilities)return flashLive.capabilities;
        if(flashEditor.setup?.live_tracking_method==='mose3'){
            const mode=liveElement('depth-assistance').value;
            return {groups:false,surface:false,rejected_poses:false,pose:true,anchors:true,
                depth:mode==='rgbd',scene_3d:mode==='rgbd',metric_pose:mode!=='native'};
        }
    }
    // Legacy recordings predate the capability flags and use surface tracking.
    return {groups:true,surface:true,rejected_poses:true,pose:true,depth:true,anchors:false};
}
function flashHistoryOrigin(fallback=0){return flashLive.trajectoryOriginS??flashLive.rawFrames?.[0]?.time_s??fallback;}
function setFlashLiveTrajectory(data){
    flashLive.trajectoryOriginS=data?.origin_s??null;
    flashLive.trajectory?.dispose();flashLive.trajectory=null;
    flashLive.viewer?.setOverlayRenderer(null);
    const tools=liveElement('trajectory-tools');tools.hidden=!data;
    liveElement('trajectory').disabled=!data?.points.length;
    tools.title=data?.points.length?'Dispatched targets; waypoint times are relative to playback':'No dispatched targets in this recording';
    if(data?.points.length)flashLive.trajectory=new FlashTrajectory(liveElement('image').parentElement,data,async time=>{
        stopFlashHistoryPlayback();const frames=flashLive.historyFrames||[];
        const index=frames.findLastIndex(row=>flashHistoryTime(row,flashLive.streamMode)<=time);
        await loadFlashHistory(Math.max(0,index),time);
    });
    if(data&&flashLive.playbackTimeS!=null)liveElement('play-time').textContent=`${(flashLive.playbackTimeS-flashHistoryOrigin()).toFixed(2)} s`;
    drawFlashLiveTrajectory();
}
function drawFlashLiveTrajectory(){
    const depth=flashDepthPackets(flashLive).displayed;
    flashLive.trajectory?.render({enabled:liveElement('trajectory').checked,view:flashLive.view,
        camera:depth?.camera||flashLive.frame?.camera,time:flashLive.playbackTimeS??flashLive.frame?.time_s??0,
        viewer:flashLive.viewer});
}
async function loadFlashPreviewDepth(frame) {
    const response=await fetch('/api/run/flash/tracking/preview-depth');
    if(!response.ok)return null;
    const buffer=await response.arrayBuffer(), id=new DataView(buffer).getUint32(0,true);
    if(id!==frame.frame_id || flashLive.historyActive)return null;
    const expected=frame.width*frame.height;
    if(buffer.byteLength!==4+expected*2 && buffer.byteLength!==4+expected*4)return null;
    const raw=new Uint16Array(buffer,4,expected);
    const depth=new Float32Array(expected), scale=frame.depth_m_per_unit;
    for(let i=0;i<expected;i++)depth[i]=raw[i]*scale;
    const rawBefore=buffer.byteLength===4+expected*4?new Uint16Array(buffer,4+expected*2,expected):null;
    const depthBeforeFilters=rawBefore?new Float32Array(expected):null;
    if(rawBefore)for(let i=0;i<expected;i++)depthBeforeFilters[i]=rawBefore[i]*scale;
    return {depth,camera:{width:frame.width,height:frame.height,intrinsics:frame.intrinsics},
        depthBeforeFilters,
        depth_processing:frame.depth_processing,
        depth_filter_revision:frame.depth_filter_revision};
}
const flashDepthPalette=DepthChip.PALETTE.map(hex=>
    [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)));
function flashDepthSource(packet) {
    return ({lingbot:'LingBot-Depth-v0.5',foundation_stereo:'Fast-FoundationStereo',
        lite_any_stereo_v2_s:'Lite Any Stereo V2-S',lite_any_stereo_v2_m:'Lite Any Stereo V2-M',
        lite_any_stereo_v2_l:'Lite Any Stereo V2-L',lite_any_stereo_v2:'Lite Any Stereo V2-H'})[packet.depth_source]||'RealSense depth';
}
function flashLossReason(object) {
    // The code is durable evidence; older recordings may have stored a generic
    // prediction warning even when the visible fit passed and fusion rejected it.
    return ({innovation_conflict:'Visible fit rejected by motion filter',
        fused_pose_contradicts_observation:'Motion-fused pose contradicts current depth'})[object.reason_code]
        || object.reason;
}
function flashDepthPackets(state) {
    const captured=state.episodePlayer ? state.previewDepth : state.packet||state.previewDepth;
    // A live model packet carries selected depth as its primary map and the
    // sensor map as the comparison; history keeps the two maps separately.
    const sensor=captured?.depth_source!=='sensor' && captured?.depthBeforeFilters && !captured?.modelDepth
        ? {...captured, depth:captured.depthBeforeFilters, modelDepth:captured.depth,
           depthBeforeFilters:null, depth_source:'sensor', tracking_depth_source:captured.depth_source}
        : captured;
    const displayed=state.streamMode==='processed' && sensor?.modelDepth
        ? {...sensor, depth:sensor.modelDepth, depthBeforeFilters:sensor.depth,
           depth_source:sensor.processed_depth_source||sensor.tracking_depth_source} : sensor;
    return {captured,displayed};
}
function flashAddedDepthKind(packet) {
    if(!packet?.depthBeforeFilters)return null;
    return packet.depth_source==='sensor'?'filter-filled':'model-only';
}
function drawFlashDepth(ctx, packet, canvas, controls={}) {
    const state=controls.state||flashLive, info=controls.info||liveElement('depth-info');
    const depth=packet.depth, width=packet.camera.width, height=packet.camera.height;
    const before=packet.depthBeforeFilters, highlight=(controls.highlight??liveElement('filled').checked) && !!before;
    if(depth.length!==width*height)throw new Error('Depth and image sizes differ');
    const sample=[];
    for(let y=0;y<height;y+=8)for(let x=0;x<width;x+=8){
        const z=depth[y*width+x];if(Number.isFinite(z)&&z>0)sample.push(z);
    }
    sample.sort((a,b)=>a-b);
    // One color scale per viewing session. Recomputing percentiles every frame
    // makes static depths flash different colors as the camera's valid pixels vary.
    if(!state.depthColorRange && sample.length)
        state.depthColorRange={near:sample[Math.floor((sample.length-1)*0.01)],
            far:sample[Math.floor((sample.length-1)*0.99)]};
    const {near,far}=state.depthColorRange||{near:0,far:1};
    const span=Math.max(0.001,far-near), image=ctx.createImageData(width,height), pixels=image.data;
    let holes=0;
    for(let i=0;i<depth.length;i++){
        const z=depth[i], j=i*4;
        if(!Number.isFinite(z)||z<=0){holes++;pixels[j+3]=255;continue;}
        if(highlight && before[i]<=0){pixels[j]=255;pixels[j+1]=89;pixels[j+2]=191;pixels[j+3]=255;continue;}
        const position=Math.max(0,Math.min(10,(z-near)/span*10));
        const lo=Math.min(9,Math.floor(position)), t=position-lo;
        for(let channel=0;channel<3;channel++)
            pixels[j+channel]=flashDepthPalette[lo][channel]*(1-t)+flashDepthPalette[lo+1][channel]*t;
        pixels[j+3]=255;
    }
    canvas.width=width;canvas.height=height;ctx.putImageData(image,0,0);
    const filters=Object.entries(packet.depth_processing||{}).filter(([,on])=>on)
        .map(([name])=>name.replace('_',' '));
    const added=flashAddedDepthKind(packet);
    state.depthSummary=`${flashDepthSource(packet)} · ${near.toFixed(2)}–${far.toFixed(2)} m · `+
        `${(100*holes/depth.length).toFixed(1)}% no depth`+
        (filters.length?` · ${filters.join(', ')} filter${filters.length===1?'':'s'}`:'')+
        (highlight?` · pink: ${added} depth`:'');
    info.textContent=state.depthSummary;
}
function inspectFlashLiveDepth(event) {
    const packet=flashDepthPackets(flashLive).displayed;
    if(flashLive.view!=='depth'||!packet)return;
    const canvas=event.currentTarget, rect=canvas.getBoundingClientRect();
    const scale=Math.min(rect.width/canvas.width,rect.height/canvas.height);
    const x=Math.floor((event.clientX-rect.left-(rect.width-canvas.width*scale)/2)/scale);
    const y=Math.floor((event.clientY-rect.top-(rect.height-canvas.height*scale)/2)/scale);
    if(x<0||y<0||x>=canvas.width||y>=canvas.height)return;
    const z=packet.depth[y*canvas.width+x];
    liveElement('depth-info').textContent=flashLive.depthSummary+
        ` · (${x}, ${y}) ${Number.isFinite(z)&&z>0?z.toFixed(4)+' m':'no measurement'}`;
}
function toggleFlashLivePicker() {
    flashLive.picking=!flashLive.picking;
    liveElement('pick').setAttribute('aria-pressed', String(flashLive.picking));
    liveElement('image').classList.toggle('flash-live-picking',flashLive.picking);
    liveElement('scene').classList.toggle('flash-live-picking',flashLive.picking);
    flashLive.viewer?.setPicking(flashLive.picking);
}
function projectLive(points, pose, k) {
    return points.map(p => {
        const q = pose.slice(0,3).map(r => r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);
        return q[2] > 0 ? [k[0][0]*q[0]/q[2]+k[0][2], k[1][1]*q[1]/q[2]+k[1][2]] : null;
    });
}
function flashRejectedPoses(object) {
    const details = object.diagnostics || {};
    const stored = object.rejected_poses || {};
    // A successful update can retain attempted poses in diagnostics. They are
    // not rejected poses for this frame, and must not appear beside its output.
    if(object.status !== 'lost') return {fit:null, prediction:null};
    // Even a recent recording can lack the rejected fit when geometry passed
    // but the motion filter rejected it; that pose is in the filter evidence.
    return {fit: stored.fit || details.fit?.rejected_camera_from_reference ||
            details.candidate_camera_from_reference || details.kalman?.observation_pose || null,
        prediction: stored.prediction || (details.prediction_geometry?.accepted === false
            ? details.unpublished_camera_from_reference || null : null)};
}
function drawFlashPointTag(ctx, anchor, label, color, offsetY=0) {
    if(!anchor)return;
    ctx.save();ctx.font='12px sans-serif';
    const width=ctx.measureText(label).width+10, height=19;
    const x=Math.max(2,Math.min(ctx.canvas.width-width-2,anchor[0]+6));
    const y=Math.max(2,Math.min(ctx.canvas.height-height-2,anchor[1]+offsetY));
    ctx.fillStyle='#101923e8';ctx.fillRect(x,y,width,height);
    ctx.strokeStyle=color;ctx.lineWidth=1;ctx.strokeRect(x+.5,y+.5,width-1,height-1);
    ctx.fillStyle=color;ctx.fillText(label,x+5,y+13);
    ctx.restore();
}
function drawFlashRejectedPixels(ctx, poses, name='object') {
    for (const [kind, color] of [
        ['prediction', '#49bcff'],
        ['fit', '#ff52d7'],
    ]) {
        const pixels = poses[kind];
        if (!pixels || (kind === 'prediction' && JSON.stringify(pixels) === JSON.stringify(poses.fit))) continue;
        ctx.fillStyle = color;
        for (let i = 4; i < pixels.length; i += Math.max(1, Math.ceil(pixels.length / 900))) {
            const pixel = pixels[i];
            if (pixel) ctx.fillRect(pixel[0] - 1.5, pixel[1] - 1.5, 3, 3);
        }
        const axes = pixels.slice(0, 4);
        if (axes[0]) {
            ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
            for (const end of axes.slice(1)) {
                if (!end) continue;
                ctx.beginPath(); ctx.moveTo(...axes[0]); ctx.lineTo(...end); ctx.stroke();
            }
            ctx.setLineDash([]);
            drawFlashPointTag(ctx,axes[0],`${name} (rejected ${kind === 'fit' ? 'fit' : 'group pose'})`,color,
                kind==='fit'?-27:24);
        }
    }
}
function drawFlashRejectedPoses(ctx, object, intrinsics, name='object') {
    const surface = object.surface_used || object.surface || [];
    if (!surface.length) return;
    const poses = flashRejectedPoses(object), projected = {};
    for (const kind of ['fit', 'prediction']) if (poses[kind])
        projected[kind] = projectLive([...(object.axis_points || []), ...surface], poses[kind], intrinsics);
    drawFlashRejectedPixels(ctx, projected, name);
}
function drawFlashObjectPose(ctx,obj,intrinsics,name,{surface=true,pose=true,color='#ffa343'}={}){
    if(!obj.pose)return;
    if(surface){ctx.fillStyle=color;for(const p of projectLive(obj.surface||[],obj.pose,intrinsics))if(p)ctx.fillRect(p[0]-1,p[1]-1,2,2);}
    if(pose){
        const axes=projectLive(obj.axis_points||[],obj.pose,intrinsics);
        ['#ff6969','#6fe08a','#75a8ff'].forEach((color,i)=>{
            if(!axes[0]||!axes[i+1])return;
            ctx.strokeStyle=color;ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(...axes[0]);ctx.lineTo(...axes[i+1]);ctx.stroke();
        });
        drawFlashPointTag(ctx,axes[0],name,color,-23);
    }
}
function flashAnchorAxes(anchor,intrinsics){
    if(anchor.camera_pose&&intrinsics){
        const axes=projectLive([[0,0,0],[0.025,0,0],[0,0.025,0],[0,0,0.025]],anchor.camera_pose,intrinsics);
        if(axes.every(p=>p&&p.every(Number.isFinite)))return axes;
    }
    return anchor.axes_xy;
}
function drawFlashAnchors(ctx,anchors,name,{pixelSize=1,intrinsics=null,width=ctx.canvas.width,height=ctx.canvas.height}={}){
    const labels=[],unit=pixelSize;
    for(const anchor of anchors||[]){
        if(!anchor.xy)continue;
        const axes=flashAnchorAxes(anchor,intrinsics),origin=axes?.[0]||anchor.xy;
        ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
        ctx.setLineDash(anchor.visible?[]:[3*unit,3*unit]);
        for(const [i,color] of ['#ff7777','#72e59a','#7daeff'].entries()){
            if(!axes?.[0]||!axes[i+1])continue;
            const end=axes[i+1],dx=end[0]-origin[0],dy=end[1]-origin[1],length=Math.hypot(dx,dy);
            ctx.beginPath();ctx.moveTo(...origin);ctx.lineTo(...end);
            ctx.strokeStyle='#101923a0';ctx.lineWidth=3*unit;ctx.stroke();
            ctx.strokeStyle=color;ctx.lineWidth=1.3*unit;ctx.stroke();
            if(length>5*unit){
                const ux=dx/length,uy=dy/length,head=4*unit;
                ctx.beginPath();ctx.moveTo(...end);
                ctx.lineTo(end[0]-head*ux+head*.55*uy,end[1]-head*uy-head*.55*ux);
                ctx.lineTo(end[0]-head*ux-head*.55*uy,end[1]-head*uy+head*.55*ux);
                ctx.closePath();ctx.fillStyle=color;ctx.fill();
            }
        }
        ctx.setLineDash([]);ctx.strokeStyle='#101923';ctx.lineWidth=unit;ctx.fillStyle='#ffe1a0';
        ctx.beginPath();ctx.arc(...origin,2.5*unit,0,2*Math.PI);ctx.fill();ctx.stroke();
        ctx.font=`500 ${11*unit}px system-ui, sans-serif`;
        const label=String(anchor.label),w=Math.max(17*unit,ctx.measureText(label).width+8*unit),h=17*unit;
        const choices=[[7,-24],[7,7],[-w/unit-7,-24],[-w/unit-7,7]].map(([x,y])=>({
            x:Math.max(unit,Math.min(width-w-unit,origin[0]+x*unit)),
            y:Math.max(unit,Math.min(height-h-unit,origin[1]+y*unit)),w,h}));
        const box=choices.find(b=>labels.every(a=>b.x+b.w<a.x||b.x>a.x+a.w||b.y+b.h<a.y||b.y>a.y+a.h))||choices[0];
        labels.push(box);ctx.beginPath();ctx.roundRect(box.x,box.y,w,h,4*unit);ctx.fillStyle='#101923dd';ctx.fill();
        ctx.fillStyle='#f3f6fb';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(label,box.x+w/2,box.y+h/2);
        ctx.restore();
    }
}
// The 2D tracking view follows the selected pipeline. Depth, 3D and
// comparisons with the original model output stay on the model frame.
function useFlashFlow(){
    return flashLive.running&&!flashLive.historyActive&&flashLive.streamMode==='processed'&&
        flashLive.view==='2d'&&flashEditor.setup?.live_tracking_method==='mose3'&&flashLive.opticalFlow!==false&&
        (flashLive.assistance?.pose_mode==='native'||flashPoseSource()==='rgbd');
}
function currentFlashFlow(){
    const flow=flashLive.flow;
    return flow&&flow.generation===flashLive.generation&&flow.request===flashLive.historyRequest&&useFlashFlow()?flow:null;
}
async function showFlashFlow(frame,generation,serverTime,started,tracking){
    const previous=currentFlashFlow(),request=flashLive.historyRequest;
    if(frame.frame_id<=(previous?.frameId??-1))return;
    const motion=tracking&&frame.flow;
    // Everything drawn here travels with the JPEG. A late depth packet or
    // a newer MoSE3 result cannot replace the poses for this capture.
    const image=new Image();image.src=frame.image;await image.decode();
    if(!flashLive.visible||flashLive.generation!==generation||request!==flashLive.historyRequest||!useFlashFlow())return;
    if(frame.frame_id<=(currentFlashFlow()?.frameId??-1))return;
    const overlay={camera:{intrinsics:frame.intrinsics},tracking_method:'mose3',objects:{}};
    // A selection change or a model refresh can leave one capture without
    // matching poses. Draw its RGB alone, never the older model image.
    if(motion&&(!flashLive.acceptPacket||flashLive.acceptPacket(motion))){
        overlay.frame=motion.model_frame;
        overlay.demo_preview=motion.demo_preview;
        overlay.objects=motion.objects;
    }
    for(const obj of Object.values(overlay.objects)){
        if(!obj.affine)for(const a of obj.anchors)a.visible=a.prediction_visible=false;
    }
    if(!previous||overlay.frame!==previous.overlay.frame){
        flashLive.onPacket?.(overlay);
        showFlashObjects(overlay);
    }
    const samples=previous?.samples||[];
    const flow=flashLive.flow={generation,request,image,frameId:frame.frame_id,overlay,samples};
    await drawFlashLive();
    const now=performance.now();
    samples.push([now,frame.captured_s]);
    while(samples.length>2&&now-samples[1][0]>1500)samples.shift();
    const span=Math.max(now-samples[0][0],1000*(frame.captured_s-samples[0][1]));
    flow.fps=span>0?(samples.length-1)*1000/span:null;
    flow.ageMs=1000*(serverTime-frame.captured_s)+now-started;
}
function drawFlashAnchorOverlay(){
    const flow=currentFlashFlow();
    const canvas=liveElement('anchors'),image=flashLive.episodePlayer?flashLive.episodeImage:flow?.image||flashLive.bitmap;
    const overlay=flashLive.streamMode==='processed'?flow?.overlay||flashLive.overlay:null;
    canvas.hidden=!flashLive.visible||flashLive.view!=='2d'||!image||!overlay||!liveElement('pose').checked;
    if(canvas.hidden)return;
    const rect=liveElement('image').getBoundingClientRect(),ratio=window.devicePixelRatio||1;
    if(!rect.width||!rect.height)return;
    canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);
    const scale=Math.min(rect.width/image.width,rect.height/image.height),ctx=canvas.getContext('2d');
    ctx.setTransform(ratio*scale,0,0,ratio*scale,(rect.width-image.width*scale)*ratio/2,(rect.height-image.height*scale)*ratio/2);
    for(const [role,obj] of Object.entries(overlay.objects))if(obj.anchors)
        drawFlashAnchors(ctx,flashDisplayAnchors(obj),flashObjectDisplayName(role,obj),
            {pixelSize:1/scale,intrinsics:overlay.camera?.intrinsics,width:image.width,height:image.height});
}
new ResizeObserver(drawFlashAnchorOverlay).observe(liveElement('image'));
function drawFlashMeasuredMasks(ctx, packet, width, height) {
    const masks=packet?.masks_rle;
    if(!masks || !liveElement('mask').checked)return;
    if(!packet.maskLayer || packet.maskLayer.width!==width || packet.maskLayer.height!==height){
        const pixels=ctx.createImageData(width,height);
        for(const runs of Object.values(masks))for(const [start,length] of runs){
            const end=Math.min(start+length,width*height);
            for(let p=start;p<end;p++){
                const i=p*4;pixels.data[i]=51;pixels.data[i+1]=220;
                pixels.data[i+2]=169;pixels.data[i+3]=70;
            }
        }
        const layer=document.createElement('canvas');layer.width=width;layer.height=height;
        layer.getContext('2d').putImageData(pixels,0,0);
        packet.maskLayer=layer;
    }
    ctx.drawImage(packet.maskLayer,0,0);
}
async function drawFlashLive() {
    const state=flashLive, packet=state.packet, flow=currentFlashFlow(),
        overlay=state.streamMode==='processed'?flow?.overlay||state.overlay:null,
        image=state.episodePlayer ? state.episodeImage : flow?.image||state.bitmap;
    syncFlashLiveControls();
    drawFlashAnchorOverlay();
    if(!image || !state.visible) return;
    liveElement('play-frame').textContent=state.historyActive && state.rawFrames?.length
        ? `Frame ${state.frame.frame_id} · ${state.rawFrames.length} frames` : '';
    const resolution=liveElement('resolution-overlay');
    const rollout=flashEditor.mode==='rollout';
    resolution.textContent=rollout?`${image.width} × ${image.height}`:'';
    resolution.hidden=!resolution.textContent;
    const shownGroups = overlay ? flashSceneGroups(overlay.scene_group_tracks, overlay.objects,
        flashGroupMode('flash-live-groups')) : [];
    liveElement('group-count').textContent = overlay && flashLiveCapabilities().groups
        ? `${overlay.scene_group_tracks?.length || 0} groups · ${shownGroups.length} shown` : '';
    // Saved episodes decode RGB and depth separately. An older live packet
    // must never override the depth for the episode frame on screen.
    const {captured:capturedDepthPacket,displayed:depthPacket}=flashDepthPackets(state);
    const added=flashAddedDepthKind(depthPacket);
    liveElement('filled').disabled=!added;
    liveElement('filled-label').textContent=added==='model-only'?'Show model-only depth':
        added==='filter-filled'?'Show filter-filled depth':'Show added depth';
    liveElement('filled-control').title=added==='model-only'
        ? 'Pink pixels have model depth where the RealSense sensor measured none. Camera hole filling can be off.'
        : added==='filter-filled'
            ? 'Pink pixels have filtered sensor depth where the unfiltered sensor measured none.'
            : 'No model-only or filter-filled depth is available on this frame.';
    const three=state.view==='3d' && !!depthPacket;
    liveElement('image').hidden=state.view==='3d'; liveElement('scene').hidden=!three;
    if(state.view==='3d' && !three)return;
    liveElement('depth-info').hidden=state.view!=='depth'||!depthPacket;
    if(state.view==='depth'){
        drawFlashLiveTrajectory();
        const canvas=liveElement('image'),ctx=canvas.getContext('2d');
        if(depthPacket)drawFlashDepth(ctx,depthPacket,canvas);
        else {ctx.fillStyle='#101923';ctx.fillRect(0,0,canvas.width,canvas.height);}
        return;
    }
    if(three) {
        const source=flashPoseSource(),prediction=source==='prediction';
        const module=await import('/static/rgbd_scene.js?v=14');
        if(!state.visible || (state.episodePlayer?state.previewDepth:state.packet||state.previewDepth)!==capturedDepthPacket) return;
        if(source!==flashPoseSource())return;
        state.viewer ||= module.createRgbdScene(liveElement('scene'));
        state.viewer.setPicking(state.picking);
        state.viewer.setOverlayRenderer(drawFlashLiveTrajectory);
        const descriptions=[];
        let predictionCamera=null;
        for(const [role,obj] of Object.entries(overlay?.objects||{})) {
            const name=flashObjectDisplayName(role,obj);
            if(obj.anchors){
                if(prediction){
                    predictionCamera ||= obj.prediction_camera;
                    descriptions.push({layer:'estimate',points:obj.prediction_surface||[],
                        pose:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],color:0xffd166,axes:false,opacity:0.5});
                    for(const a of obj.anchors)if(a.prediction_pose){
                        const length=a.prediction_axis_length;
                        descriptions.push({layer:'estimate',points:[[0,0,0]],pose:a.prediction_pose,
                            axisPoints:[[0,0,0],[length,0,0],[0,length,0],[0,0,length]],
                            dashed:!a.prediction_visible,color:0xffd166,
                            label:liveElement('pose').checked?`${name} ${a.label} (prediction)`:null,surface:false});
                    }
                    continue;
                }
                if(obj.status==='lost')continue;
                for(const anchor of obj.anchors)if(anchor.camera_pose)descriptions.push({
                    layer:'estimate',points:[[0,0,0]],pose:anchor.camera_pose,
                    axisPoints:[[0,0,0],[0.025,0,0],[0,0.025,0],[0,0,0.025]],
                    color:0xffd166,label:liveElement('pose').checked?`${name} ${anchor.label}`:null,surface:false});
                continue;
            }
            descriptions.push({layer:'estimate', points:obj.surface, pose:obj.pose, axisPoints:obj.axis_points,
                color:0xffa343,label:liveElement('pose').checked?name:null,surface:liveElement('surface').checked});
            const rejected=flashRejectedPoses(obj);
            if(liveElement('rejected').checked) for(const [kind, color] of [['prediction', 0x49bcff], ['fit', 0xff52d7]]) {
                const pose=rejected[kind];
                if(pose && (kind!=='prediction' || JSON.stringify(pose)!==JSON.stringify(rejected.fit)))
                    descriptions.push({layer:kind==='fit'?'rejectedFit':'rejectedPrediction',
                        points:obj.surface_used||[],pose,color,opacity:0.75,axes:false,pointSize:2.5,
                        label:`${name} (rejected ${kind})`});
            }
        }
        const displayGroups=overlay?flashSceneGroups(overlay.scene_group_tracks, overlay.objects, flashGroupMode('flash-live-groups')):[];
        descriptions.push(...flashGroupSceneDescriptions(displayGroups));
        let camera=depthPacket.camera;
        if(predictionCamera){
            const k=predictionCamera.intrinsics,sx=camera.width/predictionCamera.width,sy=camera.height/predictionCamera.height;
            camera={...camera,intrinsics:[[k[0][0]*sx,0,(k[0][2]+0.5)*sx-0.5],
                [0,k[1][1]*sy,(k[1][2]+0.5)*sy-0.5],[0,0,1]]};
        }
        state.viewer.setOptions({scene:!prediction,metric:!prediction});
        state.viewer.update(depthPacket.depth,image,camera,descriptions,
            depthPacket.depthBeforeFilters);
        if(state.viewerSource!==source){
            state.viewerSource=source;
            if(prediction)state.viewer.focus();else state.viewer.reset();
        }
        state.viewerFrameId=depthPacket.frame??state.frame?.frame_id;
        state.viewer.setOptions({estimate:liveElement('surface').checked||liveElement('pose').checked,
            rejectedFit:liveElement('rejected').checked,
            rejectedPrediction:liveElement('rejected').checked,
            groups:!prediction&&flashGroupMode('flash-live-groups') !== 'none',axes:liveElement('pose').checked,
            highlightFilled:liveElement('filled').checked});
        return;
    }
    const canvas=liveElement('image'), ctx=canvas.getContext('2d');
    if(canvas.width!==image.width||canvas.height!==image.height){canvas.width=image.width;canvas.height=image.height;}
    ctx.drawImage(image,0,0);
    if(!flow&&state.streamMode==='processed')drawFlashMeasuredMasks(ctx,packet,canvas.width,canvas.height);
    drawFlashLiveTrajectory();
    if(!overlay) return;
    for(const [role,obj] of Object.entries(overlay.objects)) {
        const name=flashObjectDisplayName(role,obj);
        if(liveElement('mask').checked) {
            ctx.strokeStyle='#65dcba'; ctx.lineWidth=2;
            ctx.beginPath();
            for(const contour of obj.contours || []){contour.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();}
            if(flow){ctx.fillStyle='rgba(51,220,169,0.27)';ctx.fill('evenodd');}
            ctx.stroke();
        }
        if((liveElement('surface').checked||liveElement('pose').checked) && obj.pose) {
            drawFlashObjectPose(ctx,obj,overlay.camera.intrinsics,name,
                {surface:liveElement('surface').checked,pose:liveElement('pose').checked});
        }
        if(liveElement('rejected').checked)
            drawFlashRejectedPoses(ctx,obj,overlay.camera.intrinsics,name);
    }
    drawFlashGroups2D(ctx,shownGroups);
}
function flashTrackingLabel(estimate){
    const statuses=Object.values(estimate.object_statuses||{});
    if(statuses.length&&statuses.every(s=>s==='lost'))return 'Object lost';
    if(statuses.some(s=>s==='lost'))return 'Partly tracked';
    if(statuses.length&&statuses.every(s=>s==='rgb_prediction'))return 'RGB prediction';
    return 'Tracking';
}
async function pollFlashLive() {
    clearTimeout(flashLive.timer);
    if(!flashLive.visible) return;
    let generation=flashLive.generation;
    const started=performance.now();
    let previewPeriod;
    try {
        const data=await liveRequest('state');
        if(!flashLive.visible || generation!==flashLive.generation)return;
        if(data.session_id&&data.session_id!==flashLive.sessionId){
            flashLive.sessionId=data.session_id;flashLive.assistancePending=null;flashLive.assistanceError='';
            flashLive.memoryPending=null;flashLive.memoryError='';flashLive.flowPending=null;
            flashLive.processed=null;flashLive.processedMode=null;flashLive.historyUpdated=0;
            if(!flashLive.historyActive){
                // Frame numbers restart with the camera. Invalidate pending
                // decodes and every image/overlay belonging to its predecessor.
                generation=++flashLive.generation;
                flashLive.historyRequest=(flashLive.historyRequest||0)+1;
                if(flashLive.picking)toggleFlashLivePicker();
                flashLive.bitmap?.close();flashLive.bitmap=null;flashLive.frame=null;
                flashLive.packet=null;flashLive.overlay=null;flashLive.previewDepth=null;
                flashLive.depthColorRange=null;flashLive.viewerFrameId=null;
                flashLive.viewer?.dispose();flashLive.viewer=null;
                liveElement('objects').textContent='';
            }
        }
        const estimate=data.estimate || {}, running=data.running && data.config?.engine==='experiment';
        flashLive.opticalFlow=estimate.optical_flow??data.config?.optical_flow??false;
        if(!running||flashLive.opticalFlow===flashLive.flowPending)flashLive.flowPending=null;
        flashLive.contextMemory=estimate.context_memory||{enabled:data.config?.retain_visible_frame===true};
        if(!running||flashLive.memoryPending?.id===estimate.context_memory?.request_id)flashLive.memoryPending=null;
        flashLive.assistance=estimate.assistance||{enabled:data.config?.rgbd_assistance!==false,pending:false};
        if(!running)flashLive.assistancePending=null;
        if(flashLive.assistancePending&&flashLive.assistancePending.id===estimate.assistance?.request_id&&!estimate.assistance.pending){
            flashLive.assistancePending=null;
            flashLive.assistanceError=estimate.assistance.error||'';
        }
        flashLive.capabilities=estimate.capabilities||data.config?.capabilities||null;
        if(estimate.camera_streams)showFlashCameraStreams(estimate.camera_streams);
        flashLive.previewDepthProcessing=estimate.depth_processing||data.config?.depth_processing;
        flashLive.running=running;
        flashLive.activeDepthSource=running?(estimate.depth_source||data.config?.depth_source||'sensor'):null;
        if(running)liveElement('depth-assistance').value=flashLive.assistance.pose_mode||flashMoSE3PoseMode(data.config);
        flashLive.onState?.(data);
        document.querySelector('.flash-live-depth-processing').hidden=!running||flashLive.historyActive||
            !!flashEditor.execution?.running||flashLive.activeDepthSource!=='sensor';
        if(estimate.depth_processing && (!flashLive.depthFilterPendingId ||
            estimate.command_id===flashLive.depthFilterPendingId)){
            flashPreferences.restore(flashDepthPanel(),estimate.depth_processing);
            flashLive.depthFilterPendingId=null;
            updateFlashDepthFilterSummary();
        }
        updateFlashLiveMode();
        const timing=estimate.timings;
        const flowPreview=useFlashFlow()&&estimate.status!=='frozen'&&!!(data.preview||currentFlashFlow());
        const shown=flowPreview&&currentFlashFlow();
        const rates=shown
            ? `display ${shown.fps?.toFixed(1)??'…'} fps · image age ~${shown.ageMs?.toFixed(0)??'…'} ms · model ${timing?.processed_fps?.toFixed(1)??'…'} fps`
            : `${timing?.processed_fps?.toFixed(1)??'…'} fps`;
        const modelTime=estimate.depth_source && estimate.depth_source!=='sensor'
            ?`model depth ${(timing?.depth_ms||0).toFixed(0)} ms · `:'';
        const trackingTime=timing?.overlap
            ? `parallel tracking ${timing.processing_ms.toFixed(0)} ms`
            : timing?.processing_ms!=null ? `tracking ${(timing.processing_ms-timing.mask_ms).toFixed(0)} ms` : '';
        const loading=estimate.status==='loading_models';
        const loadingSeconds=Math.max(0,(data.server_time_s||0)-(estimate.updated_s||0));
        if(running&&!flashLive.historyActive)liveElement('status').textContent=loading
            ? `${estimate.message||'Loading models…'} · ${Math.floor(loadingSeconds)}s`
            : estimate.message || (
            estimate.status==='preview_model' ? `${shown?rates+' · ':''}${modelTime}Pick an object to track` : timing?.processed_fps ?
            `${flashTrackingLabel(estimate)} · ${rates} · ${modelTime}mask ${timing.mask_ms.toFixed(0)} ms · ${trackingTime} · ${shown?'model':'frame'} age ${timing.age_ms.toFixed(0)} ms` : estimate.status);
        else if(!flashLive.historyActive) liveElement('status').textContent=data.estimate?.status==='error' ? data.estimate.message : 'Camera stopped. Press Start for a new tracking session.';
        let rejectedPacket=false;
        if(flowPreview){
            previewPeriod=1000/(estimate.camera_streams?.color?.fps||30);
            if(shown?.frameId===data.preview?.frame_id)previewPeriod/=2;
            if(data.preview)await showFlashFlow(data.preview,generation,data.server_time_s,started,estimate.status==='tracking');
        }else{
            // When switching off, let the model catch up to the last displayed capture.
            if(running&&!flashLive.opticalFlow&&estimate.status==='tracking'&&
                flashLive.flow?.generation===generation&&estimate.frame_id<flashLive.flow.frameId)return;
            flashLive.flow=null;
        }
        if(!flowPreview&&!flashLive.historyActive && running && flashLive.streamMode==='processed' &&
            (['tracking','processed','preview_model'].includes(estimate.status)||estimate.preview_model) &&
            (estimate.frame_id!==flashLive.processed || estimate.status!==flashLive.processedMode)) {
            const request=flashLive.historyRequest||0;
            const response=await fetch('/api/run/flash/tracking/scene');
            if(!response.ok) throw new Error('Processed scene unavailable');
            rejectedPacket=await displayFlashLivePacket(await response.arrayBuffer(), generation, request)===false;
        }
        const cameraFallback=estimate.status==='reconfiguring'||(flashLive.keepCameraLive&&
            (rejectedPacket||(!estimate.preview_model&&['loading_models','error','waiting_for_frame'].includes(estimate.status))));
        if(!flowPreview&&!flashLive.historyActive && running &&
            (flashLive.streamMode==='raw' ||
                cameraFallback ||
                (flashLive.activeDepthSource==='sensor' && estimate.status==='preview'))) {
            const frame=estimate.status==='frozen' || (estimate.status==='loading_models'&&!cameraFallback) ? estimate.frame : data.preview;
            if(frame && frame.frame_id>(flashLive.frame?.frame_id ?? -1)) {
                const request=flashLive.historyRequest||0;
                const image=new Image();image.src=frame.image;await image.decode();
                const bitmap=await createImageBitmap(image);
                if(!flashLive.visible || generation!==flashLive.generation || request!==(flashLive.historyRequest||0)){bitmap.close();return;}
                const needsDepth=flashLive.view==='depth'||flashLive.view==='3d';
                const depth=needsDepth?await loadFlashPreviewDepth(frame):null;
                // Keep the last paired RGB-D frame when the camera advances
                // between the JSON snapshot and depth fetch. Never flash RGB
                // into Depth mode or combine depth with a different RGB frame.
                if(!flashLive.visible || generation!==flashLive.generation || request!==(flashLive.historyRequest||0)
                    || flashLive.historyActive || (needsDepth && !depth)){bitmap.close();return;}
                flashLive.bitmap?.close();flashLive.bitmap=bitmap;flashLive.packet=null;flashLive.previewDepth=depth;
                if(cameraFallback){flashLive.overlay=null;liveElement('objects').textContent='';}
                flashLive.frame={...frame,frozen:estimate.status==='frozen'};
                await drawFlashLive();
            } else if(frame)flashLive.frame.frozen=estimate.status==='frozen';
        }
        if((liveElement('history-menu').open||flashLive.historyActive)&&
            (!flashLive.historyUpdated||Date.now()-flashLive.historyUpdated>2000))await refreshFlashHistory();
    } catch(error) {
        if(flashLive.visible&&generation===flashLive.generation)liveElement('status').textContent=error.message;
    } finally {
        if(flashLive.visible&&generation===flashLive.generation)flashLive.timer=setTimeout(pollFlashLive,
            previewPeriod
                ? Math.max(0,previewPeriod-(performance.now()-started))
                : !flashLive.historyActive && flashLive.streamMode==='raw' && flashLive.view==='2d' ? 33 : 150);
    }
}
function clickFlashLive(event) {
    const frameId=currentFlashFlow()?.frameId??flashLive.frame?.frame_id;
    if(!flashLive.picking || flashLive.historyActive || frameId==null)return;
    const canvas=liveElement('image'),rect=canvas.getBoundingClientRect();
    // object-fit: contain can letterbox; discard clicks in the bars.
    const scale=Math.min(rect.width/canvas.width,rect.height/canvas.height);
    const x=(event.clientX-rect.left-(rect.width-canvas.width*scale)/2)/scale;
    const y=(event.clientY-rect.top-(rect.height-canvas.height*scale)/2)/scale;
    if(x>=0 && y>=0 && x<canvas.width && y<canvas.height) {
        toggleFlashLivePicker();
        controlFlashLive('select',[x,y],frameId);
    }
}
function clickFlashLive3D(event) {
    if(!flashLive.picking || flashLive.historyActive || flashLive.view!=='3d')return;
    const rect=liveElement('scene').getBoundingClientRect();
    const point=flashLive.viewer?.pickPixel(event.clientX-rect.left,event.clientY-rect.top);
    if(!point){liveElement('status').textContent='Pick a visible surface with depth';return;}
    toggleFlashLivePicker();
    void controlFlashLive('select',point,flashLive.viewerFrameId);
}

function rememberFlashOverlay(packet, recording) {
    flashLive.overlay={frame:packet.frame, camera:packet.camera, objects:packet.objects||{},
        capabilities:packet.capabilities, tracking_method:packet.tracking_method,
        demo_preview:packet.demo_preview, mose3:packet.mose3, mose3_by_object:packet.mose3_by_object,
        scene_group_tracks:packet.scene_group_tracks||[]};
    flashLive.overlayRecording=recording;
    showFlashObjects(flashLive.overlay);
}
function showFlashObjects(overlay){
    liveElement('objects').textContent=Object.values(overlay.objects).map(o=>
        `${o.name}: ${{depth_supported:'RGB-D anchors',rgb_prediction:'RGB prediction only'}[o.status]||o.status}${flashLossReason(o) ? ` — ${flashLossReason(o)}` : ''}`).join(' · ');
}
async function displayFlashLivePacket(buffer, generation, request, replay=false, asOf=null) {
    const n=new DataView(buffer).getUint32(0,true);
    const packet=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,n))), start=4+n;
    if(!flashLive.visible || generation!==flashLive.generation || request!==(flashLive.historyRequest||0))return;
    // Reject another view's tracking result without freezing the editor camera.
    // The poller falls back to the current camera snapshot, without its overlay.
    if(!replay&&flashLive.acceptPacket&&!flashLive.acceptPacket(packet))return false;
    if(!replay)flashLive.onPacket?.(packet);
    if((!replay || asOf==null || (packet.tracking_ready_time_s??packet.time_s)<=asOf) &&
        (packet.result!=null || Object.keys(packet.objects||{}).length || packet.scene_group_tracks?.length))
        rememberFlashOverlay(packet,replay?liveElement('recording').value:'live');
    if(!replay){
        flashLive.processed=packet.frame;
        flashLive.processedMode=packet.preview_model?'preview_model':packet.processed_input?'processed':'tracking';
        if(packet.preview_model)flashLive.overlay=null;
        // The tracker may finish an older frame after a newer camera preview is
        // already visible. Update its overlay without jumping the image back.
        if(packet.frame<(flashLive.frame?.frame_id ?? -1) &&
            !(packet.depth_source && packet.depth_source!=='sensor')){await drawFlashLive();return;}
    }
    const measured=buffer.slice(start,start+packet.depth_bytes);
    if(packet.depth_format==='sensor_u16'){
        const raw=new Uint16Array(measured), scale=packet.depth_m_per_unit;
        packet.depth=new Float32Array(raw.length);
        for(let i=0;i<raw.length;i++)packet.depth[i]=raw[i]*scale;
    }else packet.depth=new Float32Array(measured);
    const beforeBytes=packet.depth_before_filter_bytes||0;
    if(beforeBytes){
        const rawBefore=new Uint16Array(buffer.slice(start+packet.depth_bytes,start+packet.depth_bytes+beforeBytes));
        packet.depthBeforeFilters=new Float32Array(rawBefore.length);
        const scale=packet.depth_before_filter_m_per_unit||packet.depth_m_per_unit||0.001;
        for(let i=0;i<rawBefore.length;i++)packet.depthBeforeFilters[i]=rawBefore[i]*scale;
    }
    const modelStart=start+packet.depth_bytes+beforeBytes+2*(packet.infrared_bytes||0);
    if(packet.model_depth_bytes){
        packet.modelDepth=new Float32Array(buffer.slice(modelStart,modelStart+packet.model_depth_bytes));
    }
    const rgb=buffer.slice(modelStart+(packet.model_depth_bytes||0));
    let bitmap;
    if(packet.rgb_format==='raw_rgb8'){
        const raw=new Uint8Array(rgb), rgba=new Uint8ClampedArray(packet.camera.width*packet.camera.height*4);
        for(let i=0,j=0;i<raw.length;i+=3,j+=4){
            rgba[j]=raw[i];rgba[j+1]=raw[i+1];rgba[j+2]=raw[i+2];rgba[j+3]=255;
        }
        bitmap=await createImageBitmap(new ImageData(rgba,packet.camera.width,packet.camera.height));
    }else bitmap=await createImageBitmap(new Blob([rgb],{type:packet.rgb_format==='jpeg'?'image/jpeg':'image/png'}));
    if(!flashLive.visible || generation!==flashLive.generation || request!==(flashLive.historyRequest||0)){bitmap.close();return;}
    if(!replay&&flashLive.acceptPacket&&!flashLive.acceptPacket(packet)){bitmap.close();return false;}
    flashLive.bitmap?.close();flashLive.bitmap=bitmap;flashLive.packet=packet;flashLive.previewDepth=null;
    flashLive.frame={frame_id:packet.frame, frozen:false};
    if(replay)flashEditor.showPoseFrame?.();
    await drawFlashLive();
}
async function refreshFlashHistory() {
    if(flashLive.renaming&&liveElement('history-menu').open)return;
    flashLive.renaming=null;
    const generation=flashLive.generation;
    const recording=liveElement('recording').value||'recent';
    const data=await liveRequest('history?recording='+encodeURIComponent(recording));
    if(generation!==flashLive.generation||recording!==liveElement('recording').value)return;
    flashLive.historyUpdated=Date.now();
    flashLive.recordings=data.recordings;
    flashLive.overlayIndices=data.overlay_indices||[];
    flashLive.episodeCamera=data.episode_camera;
    if(flashLive.historyActive && data.camera_streams)showFlashCameraStreams(data.camera_streams);
    const list=liveElement('recordings');
    list.replaceChildren();
    for(const item of [{id:'recent', label:'Recent history', frames:data.recent_frames ?? (data.recording==='recent'?data.frames.length:0)},
        ...data.recordings.map(r=>({id:r.id,name:r.name||'',label:r.name||(r.objects||[]).join(', ')||'Saved clip',frames:r.frames}))]) {
        const row=document.createElement('div');row.className='flash-live-recording-row';row.setAttribute('role','listitem');
        const select=document.createElement('button');select.type='button';select.className='flash-live-recording-select';
        select.textContent=item.frames==null?item.label:`${item.label} · ${item.frames} frames`;
        select.title=select.textContent;
        select.setAttribute('aria-current',String(flashLive.historyActive && item.id===recording));
        select.onclick=()=>{
            liveElement('history-menu').open=false;
            void selectFlashHistory(item.id);
        };
        const action=document.createElement('button');action.type='button';
        const remove=document.createElement('button');remove.type='button';remove.className='flash-live-delete';
        if(item.id==='recent'){
            action.id='flash-live-save-history';action.textContent='Save';action.title='Save recent history';
            action.onclick=()=>saveFlashHistory();action.disabled=!item.frames;
            remove.textContent='Clear';remove.setAttribute('aria-label','Clear recent history');
        }else{
            action.textContent='✎';action.title=`Rename ${item.label}`;
            action.setAttribute('aria-label',`Rename recording ${item.label}`);
            action.onclick=()=>editFlashHistoryName(item,row);
            remove.textContent='×';remove.title=`Delete ${item.label}`;
            remove.setAttribute('aria-label',`Delete recording ${item.label}`);
        }
        remove.onclick=()=>deleteFlashHistory(item.id);
        row.append(select,action,remove);list.append(row);
    }
    flashLive.episodeRows=data.frames;
    flashLive.rawFrames=data.frames.filter(f=>!f.context_only);
    flashLive.rawIndexByFrame=new Map(data.frames.map((row,index)=>[row.frame,index]));
    const recordedOverlays=new Set(flashLive.overlayIndices.map(index=>data.frames[index]?.frame));
    flashLive.historyFrames=flashLive.streamMode==='raw' ? flashLive.rawFrames :
        flashLive.rawFrames.filter(f=>f.processed_ready_time_s!=null ||
            f.tracking_ready_time_s!=null || recordedOverlays.has(f.frame));
    const frames=flashLive.historyFrames, slider=liveElement('history-position');
    slider.max=Math.max(0,frames.length-1);slider.disabled=!frames.length;
    if(!flashLive.historyActive)slider.value=slider.max;
    else {const index=frames.findIndex(f=>f.frame===flashLive.frame?.frame_id);if(index>=0)slider.value=index;}
    const span=frames.length>1?frames.at(-1).time_s-frames[0].time_s:0;
    const missing=frames.filter(f=>f.missing_dependencies?.length).length;
    const untimed=flashLive.streamMode==='processed' && frames.some(f=>
        f.tracking_ready_time_s==null && f.processed_ready_time_s==null);
    const gaps=(data.dropped_frames?` · ${data.dropped_frames} frames not logged`:'') +
        (missing?` · older source frames unavailable for ${missing} frames`:'');
    liveElement('history-info').textContent=`${frames.length} ${flashLive.streamMode} frames · ${span.toFixed(1)} seconds retained · ${((data.bytes||0)/1048576).toFixed(0)} MiB${untimed?' · completion times unavailable for older frames':''}${gaps}${data.error?' · '+data.error:''}`;
    if(flashLive.historyActive && !flashLive.switchingStream && !flashLive.playing &&
        !flashLive.packet && !flashLive.episodePlayer && frames.length && recording==='recent')
        await loadFlashHistory(frames.length-1);
}
function editFlashHistoryName(item,row) {
    flashLive.renaming=item.id;
    const input=document.createElement('input');input.value=item.name||item.label;
    input.maxLength=80;input.setAttribute('aria-label','Recording name');
    const save=document.createElement('button');save.type='button';save.textContent='Save';
    const cancel=document.createElement('button');cancel.type='button';cancel.textContent='Cancel';
    const finish=()=>{flashLive.renaming=null;void refreshFlashHistory();};
    save.onclick=async()=>{
        const name=input.value.trim();if(!name){input.focus();return;}
        save.disabled=true;
        try {
            const response=await fetch('/api/run/flash/tracking/history/name',
                {method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({recording:item.id,name})});
            if(!response.ok){const error=await response.json();throw new Error(error.detail||'Could not rename recording');}
            finish();
        }catch(error){liveElement('history-info').textContent=error.message;save.disabled=false;}
    };
    cancel.onclick=finish;
    input.onkeydown=event=>{if(event.key==='Enter')void save.click();if(event.key==='Escape')finish();};
    row.replaceChildren(input,save,cancel);input.focus();input.select();
}
function closeFlashEpisode() {
    flashLive.episodePlayer?.close();
    flashLive.episodePlayer=null;
    flashLive.episodeHasPreFilterDepth=false;
    flashLive.episodeHasModelDepth=false;
    flashLive.episodeImage=null;
    flashLive.episodeModelDepth=null;
    flashLive.episodeDepthRequest=(flashLive.episodeDepthRequest||0)+1;
}
async function openFlashEpisode(recording) {
    const selected=flashLive.recordings?.find(item=>item.id===recording);
    if(!selected)return;
    const request=flashLive.historyRequest;
    liveElement('history-info').textContent='Preparing episode playback…';
    let root=selected.episode_root;
    if(!root){
        const exported=await liveRequest('history/episode',{recording});
        root=exported.episode_root;
    }
    const response=await fetch('/api/datasets',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({local_path:root})});
    if(!response.ok)throw new Error(`Could not open saved episode: ${await response.text()}`);
    const dataset=await response.json();
    flashLive.episodeHasPreFilterDepth=!!dataset.features_schema?.['observation.images.camera_depth_before_filters'];
    flashLive.episodeHasModelDepth=!!dataset.features_schema?.['observation.images.camera_depth_model'];
    if(request!==flashLive.historyRequest || !flashLive.historyActive || liveElement('recording').value!==recording)return;
    const camera=flashLive.episodeCamera || flashLive.overlay?.camera;
    const stored=dataset.features_schema?.['observation.images.camera']?.shape;
    const width=camera?.width || stored?.[1], height=camera?.height || stored?.[0];
    if(!width || !height)throw new Error('Saved episode has no camera dimensions');
    flashLive.episodeImage=document.createElement('canvas');
    flashLive.episodeImage.width=width;flashLive.episodeImage.height=height;
    const tile=document.createElement('canvas');
    const player=window.ChunkPlayer.create({datasetId:dataset.id,fps:dataset.fps,profile:'native',
        length:flashLive.episodeRows.length,cameras:['observation.images.camera'],
        tiles:()=>tile,
        onPaint:frame=>{if(flashLive.episodePlayer!==player)return;
            flashLive.episodeImage.getContext('2d').drawImage(tile,0,0,width,height);
            const row=flashLive.episodeRows[frame];
            const displayIndex=flashLive.historyFrames.findIndex(item=>item.frame===row?.frame);
            if(displayIndex<0)return;
            flashLive.frame={frame_id:row.frame,frozen:false};
            // Never render this RGB frame against the preceding depth frame.
            flashLive.previewDepth=null;flashLive.packet=null;flashLive.episodeModelDepth=null;
            liveElement('history-position').value=displayIndex;
            const shownAt=flashLive.playbackTimeS??flashHistoryTime(row,flashLive.streamMode);
            liveElement('play-time').textContent=`${(shownAt-flashHistoryOrigin()).toFixed(2)} s`;
            if(flashLive.streamMode==='processed')void loadFlashEpisodeProcessed(frame,recording);
            if(flashLive.view!=='2d')void loadFlashEpisodeDepth(frame);
            if(flashLive.streamMode==='processed')
                void loadFlashEpisodeOverlay(frame,recording,flashLive.playbackTimeS??null);
            void drawFlashLive();
        },
        onHold:waiting=>{if(waiting)liveElement('history-info').textContent='Buffering episode…';},
        onLog:line=>console.debug('[FLASH episode]',line),
    });
    flashLive.episodePlayer=player;
    flashLive.episodeDataset=dataset.id;
    player.open(0);
    player.seek(flashLive.rawIndexByFrame.get(flashLive.historyFrames.at(-1)?.frame)??0);
    liveElement('history-info').textContent=`${flashLive.historyFrames.length} ${flashLive.streamMode} frames · LeRobot episode`;
}
async function loadFlashEpisodeOverlay(index,recording,asOf=null) {
    const indices=flashLive.overlayIndices||[];
    const source=indices.findLast(i=>i<=index && (asOf==null ||
        (flashLive.episodeRows[i]?.tracking_ready_time_s??flashLive.episodeRows[i]?.time_s)<=asOf));
    if(source===flashLive.episodeOverlaySource)return;
    flashLive.episodeOverlaySource=source;
    if(source==null){flashLive.overlay=null;liveElement('objects').textContent='';return;}
    const response=await fetch(`/api/run/flash/tracking/history/overlay?recording=${encodeURIComponent(recording)}&index=${index}`);
    if(!response.ok)return;
    const packet=await response.json();
    if(flashLive.episodeOverlaySource!==source || liveElement('recording').value!==recording)return;
    rememberFlashOverlay(packet,recording);
    void drawFlashLive();
}
async function loadFlashEpisodeDepth(index) {
    const player=flashLive.episodePlayer;if(!player)return;
    const request=++flashLive.episodeDepthRequest;
    const url=`/api/datasets/${encodeURIComponent(flashLive.episodeDataset)}/episodes/0/frame/${index}/depth?camera=observation.images.camera_depth`;
    try {
        const beforeUrl=`/api/datasets/${encodeURIComponent(flashLive.episodeDataset)}/episodes/0/frame/${index}/depth?camera=observation.images.camera_depth_before_filters`;
        const [response,beforeResponse]=await Promise.all([fetch(url),
            flashLive.episodeHasPreFilterDepth?fetch(beforeUrl):Promise.resolve(null)]);
        if(!response.ok)throw new Error(`Depth frame ${index}: HTTP ${response.status}`);
        if(beforeResponse && !beforeResponse.ok)throw new Error(`Pre-filter depth frame ${index}: HTTP ${beforeResponse.status}`);
        const raw=new Uint16Array(await response.arrayBuffer());
        const rawBefore=beforeResponse?new Uint16Array(await beforeResponse.arrayBuffer()):null;
        if(request!==flashLive.episodeDepthRequest || flashLive.episodePlayer!==player)return;
        const camera=flashLive.episodeCamera || flashLive.overlay?.camera;
        if(!camera)return;
        const depth=new Float32Array(raw.length);
        for(let i=0;i<raw.length;i++)depth[i]=raw[i]*0.001;
        const depthBeforeFilters=rawBefore?new Float32Array(rawBefore.length):null;
        if(rawBefore)for(let i=0;i<rawBefore.length;i++)depthBeforeFilters[i]=rawBefore[i]*0.001;
        const modelDepth=flashLive.episodeModelDepth?.index===index?flashLive.episodeModelDepth.depth:null;
        flashLive.previewDepth={depth,camera,
            depthBeforeFilters,
            modelDepth,
            processed_depth_source:flashLive.episodeRows[index]?.processed_depth_source,
            tracking_depth_source:flashLive.episodeRows[index]?.tracking_depth_source,
            depth_processing:flashLive.episodeRows[index]?.depth_processing||null,
            depth_filter_revision:flashLive.episodeRows[index]?.depth_filter_revision};
        void drawFlashLive();
    }catch(error){liveElement('history-info').textContent=error.message;}
}
async function loadFlashEpisodeProcessed(index,recording) {
    const player=flashLive.episodePlayer, row=flashLive.episodeRows[index];
    if(!player || !row)return;
    try {
        const response=await fetch(`/api/run/flash/tracking/history/processed?recording=${encodeURIComponent(recording)}&frame=${row.frame}`);
        if(!response.ok)throw new Error(`Processed frame ${row.frame}: HTTP ${response.status}`);
        const buffer=await response.arrayBuffer();
        const size=new DataView(buffer).getUint32(0,true);
        const packet=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,size)));
        const depth=packet.model_depth_bytes?new Float32Array(buffer.slice(4+size)):null;
        if(flashLive.episodePlayer!==player || flashLive.frame?.frame_id!==row.frame ||
            flashLive.streamMode!=='processed' || liveElement('recording').value!==recording)return;
        flashLive.packet=packet;
        flashLive.episodeModelDepth={index,depth};
        if(flashLive.previewDepth)flashLive.previewDepth.modelDepth=depth;
        void drawFlashLive();
    }catch(error){liveElement('history-info').textContent=error.message;}
}
// Keep a small window of immutable scene packets ahead of playback. Fetching
// only at the display deadline turned ordinary request latency into skipped images.
const flashScenePackets=new Map();
function flashHistoryPacket(recording,frame) {
    const key=`${recording}/${flashLive.streamMode}/${frame}`;
    if(flashScenePackets.has(key))return flashScenePackets.get(key);
    const pending=fetch(`/api/run/flash/tracking/history/scene?recording=${encodeURIComponent(recording)}&frame=${frame}`)
        .then(response=>{if(!response.ok)throw new Error('Frame expired; refresh recent history.');return response.arrayBuffer();});
    if(recording==='recent')return pending;
    flashScenePackets.set(key,pending);
    pending.catch(()=>{if(flashScenePackets.get(key)===pending)flashScenePackets.delete(key);});
    while(flashScenePackets.size>8)flashScenePackets.delete(flashScenePackets.keys().next().value);
    return pending;
}
function prefetchFlashHistory(index) {
    if(flashLive.episodePlayer)return;
    const recording=liveElement('recording').value;
    if(!recording||recording==='recent')return;
    for(const row of flashLive.historyFrames.slice(index,index+4))
        void flashHistoryPacket(recording,row.frame).catch(()=>{});
}
async function loadFlashHistory(index,asOf=null) {
    const frames=flashLive.historyFrames, row=frames?.[index];if(!row)return;
    if(asOf==null&&flashLive.playing)stopFlashHistoryPlayback(); // A manual seek owns the timeline.
    if(flashLive.episodePlayer){
        const rawIndex=flashLive.rawIndexByFrame.get(row.frame);
        if(flashLive.frame?.frame_id===row.frame){
            if(flashLive.streamMode==='processed'){
                if(flashLive.packet?.source_frame_id!==row.frame)
                    void loadFlashEpisodeProcessed(rawIndex,liveElement('recording').value);
                void loadFlashEpisodeOverlay(rawIndex,liveElement('recording').value,asOf);
            }else{flashLive.overlay=null;void drawFlashLive();}
            if(flashLive.view!=='2d' && !flashLive.previewDepth)void loadFlashEpisodeDepth(rawIndex);
        }else flashLive.episodePlayer.seek(rawIndex);
        return;
    }
    flashLive.historyActive=true;
    updateFlashLiveMode();
    liveElement('history-position').value=index;
    const first=flashLive.historyFrames[0]?.time_s || row.time_s;
    const shownAt=asOf??flashHistoryTime(row,flashLive.streamMode);
    flashLive.playbackTimeS=shownAt;
    liveElement('play-time').textContent=`${(shownAt-flashHistoryOrigin(first)).toFixed(2)} s`;
    const token=(flashLive.historyRequest||0)+1;flashLive.historyRequest=token;
    const generation=flashLive.generation;
    const recording=liveElement('recording').value;
    try {
        const buffer=await flashHistoryPacket(recording,row.frame);
        if(token!==flashLive.historyRequest || !flashLive.historyActive)return;
        const n=new DataView(buffer).getUint32(0,true);
        const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,n)));
        if(flashLive.streamMode==='processed'){
            const prior=frames.slice(0,index+1).reverse().find(item=>Object.keys(item.objects||{}).length &&
                (asOf==null || (item.tracking_ready_time_s??item.time_s)<=asOf));
            if(prior && (flashLive.overlayRecording!==recording || flashLive.overlay?.frame!==prior.frame)){
                const earlier=await flashHistoryPacket(recording,prior.frame), length=new DataView(earlier).getUint32(0,true);
                if(token!==flashLive.historyRequest || !flashLive.historyActive)return;
                rememberFlashOverlay(JSON.parse(new TextDecoder().decode(new Uint8Array(earlier,4,length))),recording);
            }else if(!prior){flashLive.overlay=null;liveElement('objects').textContent='';}
        }
        await displayFlashLivePacket(buffer,generation,token,true,asOf);
        // A rollout's other cameras follow the image now on screen.
        if(token===flashLive.historyRequest && flashLive.historyActive){
            flashLive.onShownImage?.(row);window.FlashStagePreview?.playbackFrame(row);
        }
    } catch(error) {
        if(token===flashLive.historyRequest)liveElement('history-info').textContent=error.message;
        return false;
    }
}
async function selectFlashHistory(recording) {
    setFlashLiveTrajectory(null);
    liveElement('resolution-overlay').hidden=true;
    stopFlashHistoryPlayback();
    closeFlashEpisode();
    flashLive.episodeOverlaySource=undefined;
    flashLive.historyRequest=(flashLive.historyRequest||0)+1;
    flashLive.renaming=null;
    if(recording)liveElement('recording').value=recording;
    flashScenePackets.clear();
    flashLive.historyActive=true;flashLive.historyUpdated=0;flashLive.packet=null;
    flashLive.historyFrames=[];flashLive.rawFrames=[];
    liveElement('history-position').disabled=true;
    flashLive.playbackTimeS=null;
    flashLive.bitmap?.close();flashLive.bitmap=null;flashLive.frame=null;flashLive.previewDepth=null;
    flashLive.overlay=null;flashLive.overlayRecording=null;liveElement('objects').textContent='';
    flashLive.depthColorRange=null;
    updateFlashLiveMode();
    liveElement('status').textContent='Recording replay';
    const request=flashLive.historyRequest;
    await refreshFlashHistory();
    if(request!==flashLive.historyRequest||flashLive.playing)return; // The user may start playback while the index loads.
    const last=flashLive.historyFrames.length-1;
    liveElement('history-position').value=last;
    if(last>=0 && recording?.startsWith('rollout-'))await loadFlashHistory(0);
    else if(last>=0 && recording!=='recent'){
        try{await openFlashEpisode(recording);}
        catch(error){liveElement('history-info').textContent=error.message;}
    }else if(last>=0)await loadFlashHistory(last);
}
function followFlashLive() {
    stopFlashHistoryPlayback();
    closeFlashEpisode();
    flashLive.historyRequest=(flashLive.historyRequest||0)+1;
    flashLive.historyActive=false;flashLive.processed=null;flashLive.processedMode=null;
    flashLive.depthColorRange=null;
    liveElement('resolution-overlay').hidden=true;
    liveElement('group-count').textContent='';
    liveElement('status').textContent='';
    // A recorded frame must never be the target of a live pick.
    flashLive.bitmap?.close();flashLive.bitmap=null;flashLive.frame=null;
    flashLive.packet=null;flashLive.previewDepth=null;
    flashLive.viewer?.dispose();flashLive.viewer=null;
    const canvas=liveElement('image');
    canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    canvas.hidden=false;liveElement('scene').hidden=true;liveElement('depth-info').hidden=true;
    flashLive.playbackTimeS=null;
    flashLive.overlay=null;flashLive.overlayRecording=null;liveElement('objects').textContent='';
    liveElement('recording').value='recent';flashLive.historyUpdated=0;
    flashLive.streamMode=flashPreferences.read(liveElement('stream-mode'),liveElement('stream-mode').dataset.mode);
    setFlashLiveView(flashPreferences.read(liveElement('view-mode'),liveElement('view-mode').dataset.mode));
    updateFlashLiveMode();
}
function updateFlashLiveMode() {
    liveElement('playback').hidden=!flashLive.historyActive;
    liveElement('return-camera').hidden=!flashLive.historyActive;
    syncFlashLiveControls();
    liveElement('select').disabled=liveElement('clear').disabled=flashLive.historyActive || !flashLive.running;
    if((flashLive.historyActive||!flashLive.running)&&flashLive.picking)toggleFlashLivePicker();
}
function stopFlashHistoryPlayback() {
    flashLive.playing=false;flashLive.playSession=null;clearTimeout(flashLive.playTimer);
    flashLive.episodePlayer?.pause();
    if(liveElement('play'))liveElement('play').textContent='Play';
}
async function playFlashHistory() {
    if(flashLive.playing){stopFlashHistoryPlayback();return;}
    if(!flashLive.historyFrames?.length)return;
    flashLive.playing=true;liveElement('play').textContent='Pause';
    const session=flashLive.playSession={};
    const current=()=>flashLive.playSession===session&&flashLive.playing&&flashLive.historyActive;
    const frames=flashLive.historyFrames;
    const shownAt=row=>flashHistoryTime(row,flashLive.streamMode);
    const origin=flashHistoryOrigin();
    let index=Number(liveElement('history-position').value);
    if(index>=frames.length-1){
        index=-1;
        flashLive.historyRequest=(flashLive.historyRequest||0)+1;
        flashLive.playbackTimeS=null;
        flashLive.frame=null;
        flashLive.packet=null;flashLive.previewDepth=null;flashLive.overlay=null;
        flashEditor.showPoseFrame?.();
        flashLive.bitmap?.close();flashLive.bitmap=null;
        flashLive.episodeImage?.getContext('2d').clearRect(0,0,flashLive.episodeImage.width,flashLive.episodeImage.height);
        const canvas=liveElement('image');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
        liveElement('play-time').textContent='0.0 s';
    }
    const events=frames.map((row,i)=>({time:shownAt(row),index:i,type:'frame'}));
    if(flashLive.streamMode==='processed')for(const row of flashLive.rawFrames){
        if(row.tracking_ready_time_s==null || !Object.keys(row.objects||{}).length ||
            frames.some(frame=>frame.frame===row.frame))continue;
        const at=frames.findLastIndex(frame=>shownAt(frame)<=row.tracking_ready_time_s);
        if(at>=0)events.push({time:row.tracking_ready_time_s,index:at,type:'result'});
    }
    events.sort((a,b)=>a.time-b.time || (a.type==='frame'?-1:1));
    const selectedTime=flashLive.playbackTimeS??(index<0?shownAt(frames[0]):shownAt(frames[index]));
    let cursor=index<0?-1:events.findLastIndex(event=>event.time<=selectedTime);
    const recording=liveElement('recording').value;
    const ordered=!flashLive.episodePlayer&&recording&&recording!=='recent'&&flashLive.streamMode==='processed';
    prefetchFlashHistory(Math.max(0,index));
    let startedAt=performance.now()-(selectedTime-origin)*1000;
    const advance=async ()=>{
        if(!current())return;
        const clock=origin+(performance.now()-startedAt)/1000;
        // A saved scene can arrive later than the whole prefetch window. Consume
        // one timestamp at a time so a later request cannot supersede that scene.
        const due=ordered&&cursor+1<events.length?Math.min(clock,events[cursor+1].time):clock;
        flashLive.playbackTimeS=due;
        flashLive.trajectory?.updateTime(due);
        liveElement('play-time').textContent=`${Math.max(0,due-origin).toFixed(2)} s`;
        let next=cursor, frameIndex=index, resultDue=false;
        while(next+1<events.length && events[next+1].time<=due){
            const event=events[++next];
            if(event.type==='frame')frameIndex=event.index;
            else resultDue=true;
        }
        flashLive.playbackCutoff=due;
        cursor=next;
        if(frameIndex!==index || resultDue){
            index=frameIndex;
            const displayed=loadFlashHistory(index,due);
            prefetchFlashHistory(index+1);
            if(ordered){
                const ok=await displayed;
                if(!current())return;
                if(ok===false){stopFlashHistoryPlayback();return;}
                // Resume from the image actually shown after a stall. Keep the
                // original clock when decoding finishes before the next frame.
                const now=performance.now();
                if(cursor+1<events.length&&now>=startedAt+(events[cursor+1].time-origin)*1000)
                    startedAt=now-(due-origin)*1000;
            }
        }
        if(cursor>=events.length-1){stopFlashHistoryPlayback();return;}
        flashLive.playTimer=setTimeout(advance,Math.max(1,Math.min(50,
            startedAt+(events[cursor+1].time-origin)*1000-performance.now())));
    };
    advance();
}
async function deleteFlashHistory(recording) {
    try {
        stopFlashHistoryPlayback();
        const response=await fetch('/api/run/flash/tracking/history?recording='+encodeURIComponent(recording),{method:'DELETE'});
        if(!response.ok){const error=await response.json();throw new Error(error.detail || 'Could not delete recording');}
        if(recording===liveElement('recording').value){
            liveElement('recording').value='recent';
            flashLive.historyFrames=[];
            if(flashLive.historyActive)followFlashLive();
        }
        flashLive.historyUpdated=0;
        await refreshFlashHistory();
    } catch(error){liveElement('history-info').textContent=error.message;}
}
async function saveFlashHistory() {
    try {
        liveElement('save-history').disabled=true;
        const saved=await liveRequest('history/save',{});
        await selectFlashHistory(saved.id);
    } catch(error) {liveElement('history-info').textContent=error.message;}
}
