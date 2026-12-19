/* A camera-local reference preview. Its recording player never controls live tracking. */
window.FlashStagePreview = (() => {
    const el = id => editorElement(id);
    const state = {open:false,pinned:false,loop:flashPreferences.value(el('match-loop')),mode:'reference',frame:null,player:null,
        pending:null,source:null,generation:0,position:null,drag:null,moved:[],mounted:false,error:false,liveReference:null,
        debug:null,debugAvailable:false,densePoints:flashPreferences.value(el('match-dense')),session:null,playback:null};
    const stage = () => flashPreviewStage();
    const liveReference = () => !state.playback&&!el('apply-demo').value?state.liveReference:null;
    const panel = () => el('match-reference');
    const widget = () => el('reference-widget');
    const overlay = () => el('preview-overlay');
    let leaveTimer, observer, debugCommands=Promise.resolve();

    function debugControl(id,enabled){
        debugCommands=debugCommands.catch(()=>{}).then(async()=>{
            if(enabled&&state.debug?.id!==id)return;
            const response=await fetch('/api/run/flash/tracking/control',{
                method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(4000),
                body:JSON.stringify({action:'mose3_inputs',id,enabled})});
            if(!response.ok){const error=await response.json();throw new Error(error.detail||'Input debug unavailable');}
        });
        return debugCommands;
    }
    function stopDebug(){
        const debug=state.debug;if(!debug)return;
        state.debug=null;clearTimeout(debug.timer);debug.controller.abort();
        el('match-inputs').replaceChildren();state.mode='reference';
        if(!debug.playback)void debugControl(debug.id,false).catch(()=>{}); // The worker lease also expires if the camera stops.
    }
    function toggleDebug(){
        if(state.debug){stopDebug();render();return;}
        if(!state.debugAvailable)return;
        releasePlayer();state.mode='debug';state.pinned=state.open=true;
        const debug={id:crypto.randomUUID(),session:state.session,controller:new AbortController(),
            snapshot:null,error:null,nextLease:0,timer:null,playback:state.playback};
        state.debug=debug;render();void pollDebug(debug);
    }
    function toggleDensePoints(){
        state.densePoints=!state.densePoints;
        drawDebugPoints();render();
    }
    function drawDebugPoints(){
        const snapshot=state.debug?.snapshot;if(!snapshot)return;
        const [width,height]=snapshot.model_size;
        el('match-inputs').querySelectorAll('figure').forEach((tile,index)=>{
            const canvas=tile.querySelector('canvas'),ctx=canvas.getContext('2d');
            canvas.width=width;canvas.height=height;
            let total=0,visible=0,outside=0;const sourceErrors=[];
            for(const [groupIndex,group] of (snapshot.query_groups||[]).entries()){
                if(index===0&&group.query_xy){
                    group.query_xy.forEach(([x,y],i)=>{
                        if(!state.densePoints&&!group.landmarks[i])return;
                        ctx.strokeStyle='#facc15';ctx.lineWidth=state.densePoints?1:1.5;
                        ctx.beginPath();ctx.arc(x,y,state.densePoints?3:6,0,Math.PI*2);ctx.stroke();
                    });
                    if(Number.isFinite(group.self_error_px))sourceErrors.push(group.self_error_px);
                }
                const points=snapshot.images[index].tracks?.[groupIndex]||[];
                points.forEach(([x,y,logit],i)=>{
                    if(!state.densePoints&&!group.landmarks[i])return;
                    total++;
                    const seen=Number.isFinite(logit)&&logit>0;
                    if(seen)visible++;
                    if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||y<0||x>=width||y>=height){outside++;return;}
                    const radius=state.densePoints?1.7:4;
                    ctx.strokeStyle='#ff7bb2';ctx.fillStyle='#67e8f9';ctx.lineWidth=state.densePoints?1.2:2;
                    ctx.beginPath();
                    if(seen){ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();}
                    else{ctx.moveTo(x-radius,y-radius);ctx.lineTo(x+radius,y+radius);
                        ctx.moveTo(x-radius,y+radius);ctx.lineTo(x+radius,y-radius);ctx.stroke();}
                    if(!state.densePoints){ctx.font='12px sans-serif';ctx.fillStyle='white';ctx.fillText(String(group.labels?.[i]||group.point_ids[i]),x+6,y-5);}
                });
            }
            const count=tile.querySelector('.flash-input-count');
            const error=sourceErrors.length?` · error ${Math.max(...sourceErrors).toFixed(1)} px`:' visible';
            count.textContent=total?`${visible}/${total}${error}${outside?` · ${outside} outside`:''}`:'No point predictions';
            count.title=`Raw model visibility (logit > 0). Cyan dots: visible; pink crosses: hidden. Yellow rings: fixed source pixels. Source error is the largest per-object median in model pixels. ${state.densePoints?'All valid initial object queries sampled from the dense output':'Selected landmarks'}.`;
            canvas.setAttribute('aria-label',count.title+' '+count.textContent);
        });
    }
    async function pollDebug(debug){
        if(state.debug!==debug)return;
        try{
            if(!debug.playback&&performance.now()>=debug.nextLease){
                await debugControl(debug.id,true);debug.nextLease=performance.now()+3000;
            }
            if(state.debug!==debug)return;
            const endpoint=debug.playback?`/api/run/flash/editor/rollouts/${debug.playback.id}/mose3-inputs?frame=${debug.playback.frame??0}`:'/api/run/flash/tracking/mose3-inputs';
            const response=await fetch(endpoint,{
                cache:'no-store',signal:AbortSignal.any([debug.controller.signal,AbortSignal.timeout(4000)])});
            if(!response.ok)throw new Error('Could not load model inputs');
            const payload=await response.json(),snapshot=debug.playback?payload.snapshot:payload;
            if(debug.playback)debug.note=payload.reason||(!payload.exact_frame&&snapshot?`Saved model call #${snapshot.frame_id} · playback #${payload.requested_frame}`:'');
            if(state.debug!==debug)return;
            debug.error=null;
            if(snapshot&&(debug.playback||snapshot.request_id===debug.id)&&snapshot.frame_id!==debug.snapshot?.frame_id){
                const tiles=await Promise.all(snapshot.images.map(async(frame,index)=>{
                    const tile=document.createElement('figure'),image=new Image(),label=document.createElement('figcaption');
                    const picture=document.createElement('div'),canvas=document.createElement('canvas'),count=document.createElement('div');
                    picture.className='flash-input-picture';count.className='flash-input-count';
                    const role=document.createElement('span'),number=document.createElement('small');
                    const source=index===0?(snapshot.query_source==='recorded_demo'?'Demo reference':'Initial live'):frame.role;
                    image.alt=`${source}, frame ${frame.frame_id}`;image.src=frame.image;await image.decode();
                    tile.setAttribute('role','listitem');tile.dataset.role=frame.role;
                    role.textContent=source;number.textContent=`#${frame.frame_id}`;
                    label.title=`Input ${index+1} · ${image.alt}${index===0?' · yellow rings are fixed source pixels; coloured points are model predictions':frame.role==='Retained'?' · latest frame accepted as visible; may also be a recent frame':''}`;label.append(role,number);
                    picture.append(image,canvas);tile.append(picture,label,count);return tile;
                }));
                if(state.debug!==debug)return;
                debug.snapshot=snapshot;
                const strip=el('match-inputs'),scroll=strip.scrollLeft;
                strip.replaceChildren(...tiles);strip.scrollLeft=scroll;
                drawDebugPoints();
            }else if(!snapshot||(!debug.playback&&snapshot.request_id!==debug.id)){
                debug.snapshot=null;el('match-inputs').replaceChildren();
            }
        }catch(error){if(state.debug===debug)debug.error=error.message;}
        finally{
            if(state.debug===debug){render();debug.timer=setTimeout(()=>void pollDebug(debug),250);}
        }
    }

    async function rollout(id){
        reset();
        const playback={id,frame:flashLive.frame?.frame_id??0,data:null};state.playback=playback;
        try{
            const data=await editorRequest(`/api/run/flash/editor/rollouts/${id}/mose3-reference`);
            if(state.playback!==playback||flashEditor.mode!=='rollout')return;
            if(!data){state.playback=null;state.debugAvailable=false;render();return;}
            playback.data=data;state.debugAvailable=true;state.session=id;
            liveElement('geometry-source').value=data.depth_source;
            liveElement('depth-assistance').value=data.mose3_pose_mode;
            liveElement('mose3-window').value=String(data.tracking_options?.mose3_window_images||4);
            liveElement('context-strategy').value=data.tracking_options?.retain_visible_frame?'visible_memory':'recent';
            setFlashPreviewData(data);
            flashEditor.match.index=recordedStage(flashLive.playbackTimeS??flashLive.frame?.time_s);
            await selectRecordedStage();
            state.open=state.pinned=flashPreferences.read(el('match-pin'),true,'rollout-');
            renderFlashPreviewStage();render();
        }catch(error){if(state.playback===playback){el('match-status').textContent=error.message;render();}}
    }
    async function selectRecordedStage(){
        const playback=state.playback;if(!playback?.data)return;
        const current=stage();
        const saved=current&&current.reference!=='world'&&playback.data.references[current.reference_index??flashEditor.match.index];
        const debug=state.debug;releasePlayer();
        flashEditor.match.image=null;flashEditor.match.landmarks=[];flashEditor.match.bounds=null;
        const canvas=el('match-image');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
        if(saved){
            const image=new Image();image.src=saved.snapshot.image;await image.decode();
            if(state.playback!==playback||stage()!==current)return;
            Object.assign(flashEditor.match,{image,landmarks:saved.landmarks,bounds:saved.bounds_xyxy,
                referenceFrame:saved.reference_frame});
        }
        if(!debug)state.mode='reference';
        renderFlashPreviewStage();render();
    }
    function recordedStage(time){
        const timeline=state.playback?.data?.stage_timeline||[];
        const event=timeline.findLast(row=>row.time_s<=time)??timeline[0];
        if(event?.demo_frame!=null){
            flashEditor.match.demoFrame=event.demo_frame;
            return flashStageAtFrame(event.demo_frame);
        }
        return event?.stage_index??0;
    }
    function playbackFrame(row){
        if(!state.playback)return;
        state.playback.frame=row.frame;
        const index=recordedStage(row.time_s??flashLive.playbackTimeS??flashLive.frame?.time_s);
        if(!state.playback.data)return;
        const intended=flashPreviewStages()[index];
        if(index!==flashEditor.match.index&&!sameFlashWindow(intended,stage())){
            flashEditor.match.index=index;void selectRecordedStage();
        }
    }

    function releasePlayer(){
        state.generation++;state.player?.close();state.player=null;state.pending=null;
        state.source=null;state.frame=null;state.error=false;
    }
    function reset(){
        stopDebug();releasePlayer();state.mode='reference';
        el('match-playback-status').textContent=el('match-status').textContent='';
        const canvas=el('match-image');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    }
    function close(focus=false){
        clearTimeout(leaveTimer);state.open=false;state.pinned=false;state.drag=null;
        widget().classList.remove('is-dragging');
        reset();render();if(focus)el('stage-label').focus();
    }
    function show(pin=false){
        if(!state.mounted||(!stage()&&!liveReference())||!['live','rollout'].includes(flashEditor.mode))return;
        clearTimeout(leaveTimer);state.open=true;if(pin)state.pinned=true;render();
    }
    function leave(){
        clearTimeout(leaveTimer);
        leaveTimer=setTimeout(()=>{if(!state.pinned&&!panel().contains(document.activeElement))close();},180);
    }
    function rememberPin(){
        flashPreferences.save(el('match-pin'),state.pinned,state.playback?'rollout-':'');
    }
    function dismiss(focus=false){close(focus);rememberPin();}
    // Opening the preview holds it for inspection. Only the pin button opts
    // into opening it automatically on the next visit.
    function toggle(){if(state.pinned)dismiss();else show(true);}
    function pin(){state.pinned=!state.pinned;rememberPin();state.open=true;render();if(!state.pinned)el('stage-label').focus();}
    function library(open=!el('workspace').classList.contains('flash-editor-library-open')){
        el('workspace').classList.toggle('flash-editor-library-open',open);
        el('library-toggle').setAttribute('aria-expanded',String(open));
        el('library-backdrop').hidden=!open;
    }
    const portal=document.createElement('div');portal.id='flash-editor-reference-portal';portal.hidden=true;document.body.append(portal);
    function place(){
        const node=widget();
        if(node.hidden)return;
        if(!state.position){
            const origin=overlay().getBoundingClientRect();
            // Keep playback controls reachable when diagnostics reduce the viewer height.
            node.style.maxHeight=state.playback&&el('diagnostics').open?`${origin.bottom-24}px`:'';
            const box=node.getBoundingClientRect();
            node.style.left=Math.max(8,Math.min(innerWidth-box.width-8,origin.left+16))+'px';node.style.top='';
            node.style.bottom=Math.max(8,Math.min(innerHeight-box.height-8,innerHeight-origin.bottom+16))+'px';return;
        }
        node.style.maxHeight='';
        const bounds=portal.getBoundingClientRect(),box=node.getBoundingClientRect();
        const maxX=Math.max(8,bounds.width-box.width-8),maxY=Math.max(8,bounds.height-box.height-8);
        state.position=[Math.max(8,Math.min(maxX,state.position[0])),Math.max(8,Math.min(maxY,state.position[1]))];
        node.style.left=state.position[0]+'px';
        node.style.bottom=state.position[1]+'px';node.style.top='';
    }
    function moveTo(x,y){
        const bounds=portal.getBoundingClientRect(),box=widget().getBoundingClientRect();
        state.position=[x,bounds.height-box.height-y];place();
    }
    function move(node,parent){
        const home=document.createComment('editor preview control');node.replaceWith(home);
        parent.append(node);state.moved.push([node,home]);
    }
    function mount(){
        if(state.mounted||!['live','rollout'].includes(flashEditor.mode)||flashEditor.recording)return;
        state.mounted=true;
        state.open=state.pinned=flashPreferences.read(el('match-pin'),false);
        const position=flashPreferences.read(widget(),null);
        if(Array.isArray(position)&&position.length===2&&position.every(Number.isFinite))state.position=position;
        const viewer=liveElement('image').closest('.flash-live-viewer');
        viewer.append(overlay());overlay().hidden=false;
        move(widget(),portal);portal.hidden=false;
        el('camera-toolbar').hidden=false;
        move(liveElement('history-menu'),el('view-controls'));
        move(liveElement('view-mode'),el('view-controls'));
        el('view-controls').prepend(liveElement('view-mode'));
        move(liveElement('tracking-controls'),el('camera-toolbar'));
        el('camera-toolbar').prepend(liveElement('tracking-controls'));
        move(liveElement('panel').querySelector('.flash-viewer-toolbar'),el('view-options-content'));
        move(liveElement('status'),el('camera-diagnostics'));
        move(liveElement('objects'),el('camera-diagnostics'));
        observer=new ResizeObserver(place);observer.observe(viewer);observer.observe(widget());observer.observe(portal);
        render();
    }
    function unmount(){
        state.mounted=false;portal.hidden=true;
        state.liveReference=null;state.playback=null;
        close();observer?.disconnect();observer=null;
        for(const [node,home] of state.moved.reverse())home.replaceWith(node);
        state.moved=[];el('preview-layout').append(overlay());overlay().hidden=true;
        el('camera-toolbar').hidden=true;
        el('view-options').open=el('camera-state').open=false;
        render();
    }
    function status(data){
        if(state.playback)return;
        const estimate=data.estimate||{},camera=flashEditor.setup?.camera||'Camera';
        const available=!!data.running&&(estimate.tracking_method||data.config?.tracking_method||flashEditor.setup?.live_tracking_method)==='mose3';
        const debugChanged=available!==state.debugAvailable||state.session!==data.session_id;
        state.debugAvailable=available;state.session=data.session_id;
        if(state.debug&&(!available||state.debug.session!==state.session))stopDebug();
        if(debugChanged)render();
        const detail=!data.running?'Stopped':estimate.status==='error'?'Selection failed':estimate.status==='loading_models'?(estimate.message||'Finding object…'):
            estimate.status==='tracking'?flashTrackingLabel(estimate):data.running?'Live':'Stopped';
        const fps=currentFlashFlow()?.fps??estimate.timings?.processed_fps;
        const rate=data.running&&(estimate.status==='tracking'||currentFlashFlow())&&Number.isFinite(fps)&&fps>0?` · ${fps.toFixed(1)} fps`:'';
        el('camera-summary').textContent=`${camera} · ${detail}${rate}`;
        el('camera-summary').title=estimate.message||'';
        flashLive.cameraError=estimate.status==='error'?estimate.message||'Camera error':null;
        el('camera-state').classList.toggle('has-error',estimate.status==='error');
        const reference=state.mounted&&data.running&&!el('apply-demo').value?estimate.live_reference:null;
        if(reference?.key!==state.liveReference?.key){
            reset();state.liveReference=reference?{...reference,image:null,landmarks:[]}:null;
            render();
            if(state.liveReference)void loadLiveReference(state.liveReference);
        }
    }
    async function loadLiveReference(reference){
        try{
            const data=await liveRequest('reference?'+new URLSearchParams({key:reference.key}));
            if(state.liveReference!==reference)return;
            const image=new Image();image.src=data.snapshot.image;await image.decode();
            if(state.liveReference!==reference)return;
            reference.image=image;reference.landmarks=data.landmarks;reference.bounds=data.bounds_xyxy;
            reference.intrinsics=data.snapshot.intrinsics;render();
        }catch(error){
            if(state.liveReference===reference){reference.error=error.message;render();}
        }
    }
    function render(){
        const compact=state.mounted&&['live','rollout'].includes(flashEditor.mode)&&!flashEditor.recording;
        if(state.mounted&&!compact){unmount();return;}
        if(!compact&&state.open){close();return;}
        el('workspace').classList.toggle('flash-editor-camera',compact);
        el('camera-state').hidden=flashEditor.mode==='rollout';
        el('library-toggle').hidden=!compact;el('camera-settings').hidden=!compact||!!state.playback;
        if(!compact)library(false);
        const current=stage(),match=flashEditor.match,reference=liveReference();
        const visible=state.mounted&&compact&&!!(current||reference)&&state.open;
        panel().hidden=!visible;
        el('preview-stage').hidden=!compact||(!state.playback&&!el('apply-demo').value&&!reference);
        widget().hidden=el('preview-stage').hidden;
        widget().classList.toggle('is-expanded',visible);
        widget().classList.toggle('is-live-reference',!!reference);
        el('preview-stage').classList.toggle('is-live-reference',!!reference);
        const navigation=visible?el('match-navigation'):el('preview-stage');
        if(el('stage-prev').parentElement!==navigation){
            navigation.prepend(el('stage-prev'));navigation.append(el('stage-next'));
        }
        el('stage-prev').hidden=el('stage-next').hidden=!!reference;
        el('stage-label').setAttribute('aria-expanded',String(visible));
        el('stage-label').disabled=!current&&!reference;
        panel().setAttribute('aria-label',reference?'Live tracking reference':'Demo stage preview');
        el('match-playback').hidden=el('match-home').hidden=!!reference||!!state.debug;
        el('match-playback-status').hidden=!!state.debug;
        el('match-caption').hidden=el('match-status').hidden=!!state.debug;
        el('match-inputs-footer').hidden=!state.debug;
        el('match-debug').hidden=!state.debugAvailable;
        el('match-debug').setAttribute('aria-pressed',String(!!state.debug));
        el('match-dense').hidden=!state.debug;
        el('match-dense').setAttribute('aria-pressed',String(state.densePoints));
        el('match-dense').title=el('match-dense').ariaLabel=state.densePoints?'Show landmarks':'Show all object queries';
        el('match-image').hidden=!!state.debug;
        el('match-inputs').hidden=!state.debug;
        widget().classList.toggle('is-input-debug',!!state.debug);
        el('match-pin').setAttribute('aria-pressed',String(state.pinned));
        el('match-pin').title=state.pinned?'Unpin reference preview':'Pin reference preview';
        el('match-pin').setAttribute('aria-label',el('match-pin').title);
        widget().classList.toggle('is-pinned',state.pinned);
        const playing=state.player?.playing()||false;
        el('match-play').classList.toggle('is-playing',playing);
        el('match-play').title=playing?'Pause demo stage':'Play demo stage';
        el('match-play').setAttribute('aria-label',playing?'Pause demo stage':'Play demo stage');
        el('match-loop').setAttribute('aria-pressed',String(state.loop));
        el('match-play').disabled=el('match-loop').disabled=!current||current.start===current.end;
        el('match-position').disabled=!current||current.start===current.end;
        el('match-home').disabled=!current;
        if(reference){
            el('stage-count').textContent='Tracking reference';
            el('stage-name').textContent=reference.name;
            el('stage-label').title=`Initial tracking frame ${reference.frame} · ${reference.name}`;
            el('match-heading').textContent='Tracking reference';
            el('match-image').setAttribute('aria-label','Initial tracking frame with matching point labels');
            el('match-caption').textContent=`${reference.name} · initial frame ${reference.frame}`;
            el('match-status').textContent=reference.error||(!reference.image?'Loading reference…':'');
        }else if(current){
            const fps=match.data.fps,slider=el('match-position');slider.min=current.start;slider.max=current.end;
            slider.value=state.mode==='recording'?(state.frame??current.start):current.start;
            el('match-time').textContent=state.mode==='recording'?`${((state.frame??current.start)/fps).toFixed(1)}s`:'Reference';
            el('match-heading').textContent=state.mode==='recording'?'Stage recording':'Demo reference';
            el('match-image').setAttribute('aria-label',state.mode==='recording'?'Recorded demo stage':'Demo reference with matching point labels');
            if(state.mode==='recording')el('match-caption').textContent=`Frames ${current.start}–${current.end} · recorded RGB`;
            else if(match.image){
                const frame=match.referenceFrame,outside=frame<current.start||frame>current.end;
                el('match-caption').textContent=`${current.name} · frame ${frame}${outside?' · object reference outside this stage':''}`;
            }else el('match-caption').textContent=`${current.name} · frame ${current.start}`;
        }
        if(state.debug){
            const snapshot=state.debug.snapshot;
            el('match-heading').textContent=`MoSE3 · ${state.densePoints?'All object queries':'Landmarks'}`;
            const detail=el('match-inputs-detail'),status=el('match-inputs-status');
            detail.textContent=snapshot?
                `${snapshot.images.length} images · ${snapshot.model_size.join(' × ')} · Yellow: source · Cyan: visible · Pink ×: hidden`:
                'Tracking inputs';
            let message='Waiting for the next MoSE3 call…';
            if(snapshot){
                const retained=snapshot.images.find(frame=>frame.role==='Retained');
                message=snapshot.strategy==='initialization'?'Matching demo → initial live frame':snapshot.strategy==='visible_memory'?
                    retained?`Oldest → newest · Retained frame #${retained.frame_id} · refreshes while visible`:
                    snapshot.images.length<4?'Retention needs at least 4 images':
                    'No visible frame retained yet · using recent frames':
                    'Input order: oldest → newest';
            }
            status.textContent=state.debug.error||state.debug.note||message;
            status.title=status.textContent;detail.title=detail.textContent;
            status.classList.toggle('has-error',!!state.debug.error);
        }
        place();
        if(!visible)return;
        if(state.mode==='reference'){
            drawReference();
            if(!reference&&!match.image&&!state.player&&!state.error)void ensurePlayer();
        }
    }
    function drawReference(){
        if(state.mode!=='reference'||!state.open)return;
        const match=flashEditor.match,reference=liveReference(),image=reference?reference.image:match.image||state.source;
        if(!image)return;
        const iw=image.naturalWidth||image.width,ih=image.naturalHeight||image.height;
        if(!iw||!ih)return;
        const anchors=(reference?reference.landmarks:match.image?match.landmarks:[]).filter(a=>a.xy);
        let crop=[0,0,iw,ih];
        const bounds=reference?reference.bounds:match.bounds;
        if(bounds){
            const [minX,minY,maxX,maxY]=bounds;
            const padding=Math.max(12,Math.max(maxX-minX,maxY-minY)*0.08);
            const w=Math.min(iw,Math.max(160,maxX-minX+padding*2,(maxY-minY+padding*2)*16/9));
            const h=Math.min(ih,Math.max(maxY-minY+padding*2,w*9/16));
            crop=[Math.max(0,Math.min(iw-w,(minX+maxX-w)/2)),Math.max(0,Math.min(ih-h,(minY+maxY-h)/2)),w,h];
        }
        const canvas=el('match-image');canvas.width=640;canvas.height=Math.round(640*crop[3]/crop[2]);
        const ctx=canvas.getContext('2d');ctx.drawImage(image,...crop,0,0,canvas.width,canvas.height);
        ctx.save();ctx.scale(2,2);
        const project=xy=>[(xy[0]-crop[0])*320/crop[2],(xy[1]-crop[1])*320/crop[2]];
        if(liveElement('pose').checked)drawFlashAnchors(ctx,anchors.map(a=>({...a,xy:project(a.xy),
            axes_xy:flashAnchorAxes(a,reference?.intrinsics)?.map(project),camera_pose:null})), '',
            {width:320,height:canvas.height/2});
        ctx.restore();
    }
    function drawRecording(){
        if(!state.source||state.mode!=='recording')return;
        const canvas=el('match-image');canvas.width=state.source.width;canvas.height=state.source.height;
        canvas.getContext('2d').drawImage(state.source,0,0);
    }
    async function ensurePlayer(){
        if(state.player)return state.player;
        if(state.pending)return state.pending;
        const data=flashEditor.match.data,current=stage(),generation=state.generation;
        const entry=state.playback?.data.entry||flashEditor.library.demos.find(d=>d.id===data?.demo_id);
        if(!entry||!current||!data.length)return null;
        state.error=false;
        const pending=(async()=>{
            try{
                el('match-playback-status').textContent='Loading recording…';
                const dataset=await editorRequest('/api/datasets',{local_path:entry.root});
                if(generation!==state.generation)return null;
                const source=document.createElement('canvas');state.source=source;
                const player=ChunkPlayer.create({datasetId:dataset.id,fps:data.fps,length:data.length,cameras:[data.camera],profile:'native',
                    tiles:()=>source,onPaint:frame=>{
                        if(state.player!==player)return;
                        state.frame=frame;
                        el('match-playback-status').textContent='';
                        if(state.mode==='recording')drawRecording();else drawReference();
                        if(frame===current.end&&!state.loop)player.pause();
                        render();
                    },onHold:held=>{
                        if(state.player===player)el('match-playback-status').textContent=held?'Buffering recording…':'';
                    },onGaveUp:()=>{
                        if(state.player===player){player.pause();el('match-playback-status').textContent='Recording unavailable. Scrub to retry.';render();}
                    },onLog:message=>console.debug('[Stage preview]',message)});
                state.player=player;player.open(data.episode??entry.episode);player.setRange(current.start,current.end+1);player.seek(current.start);
                return player;
            }catch(error){
                if(generation===state.generation){state.error=true;el('match-playback-status').textContent=error.message;}
                return null;
            }finally{if(generation===state.generation)state.pending=null;}
        })();
        state.pending=pending;return pending;
    }
    async function play(){
        show(true);
        if(state.player?.playing()){state.player.pause();render();return;}
        const generation=state.generation,player=await ensurePlayer(),current=stage();
        if(!player||generation!==state.generation||!current||current.start===current.end)return;
        if(state.mode!=='recording'||player.frame()>=current.end)player.seek(current.start);
        state.mode='recording';player.play();render();
    }
    async function seek(frame){
        show(true);state.player?.pause();
        const generation=state.generation,player=await ensurePlayer(),current=stage();
        if(!player||generation!==state.generation||!current)return;
        state.mode='recording';player.pause();player.seek(Math.max(current.start,Math.min(current.end,frame)));render();
    }
    function reference(){
        stopDebug();
        state.player?.pause();state.mode='reference';
        if(!flashEditor.match.image&&stage())state.player?.seek(stage().start);
        render();
    }
    function loop(){state.loop=!state.loop;render();}

    el('stage-label').addEventListener('pointerenter',event=>{if(event.pointerType==='mouse')show();});
    liveElement('pose').addEventListener('change',drawReference);
    el('stage-label').addEventListener('pointerleave',leave);
    widget().addEventListener('pointerenter',()=>clearTimeout(leaveTimer));
    widget().addEventListener('pointerleave',leave);
    widget().addEventListener('focusout',leave);
    widget().addEventListener('keydown',event=>{if(event.key==='Escape'){event.stopPropagation();dismiss(true);}});
    el('sidebar').addEventListener('click',event=>{if(event.target.closest('.flash-demo-nav'))library(false);});
    const handle=el('match-drag');
    handle.addEventListener('pointerdown',event=>{
        if(!state.pinned||event.button!==0||event.target.closest('button'))return;
        event.preventDefault();event.stopPropagation();
        const box=widget().getBoundingClientRect(),bounds=portal.getBoundingClientRect();
        state.drag={id:event.pointerId,x:event.clientX,y:event.clientY,left:box.left-bounds.left,top:box.top-bounds.top};
        handle.setPointerCapture(event.pointerId);widget().classList.add('is-dragging');
    });
    handle.addEventListener('pointermove',event=>{
        const drag=state.drag;if(!drag||drag.id!==event.pointerId)return;
        moveTo(drag.left+event.clientX-drag.x,drag.top+event.clientY-drag.y);
    });
    const endDrag=()=>{
        if(state.drag&&state.position)flashPreferences.save(widget(),state.position);
        state.drag=null;widget().classList.remove('is-dragging');
    };
    handle.addEventListener('pointerup',endDrag);handle.addEventListener('pointercancel',endDrag);handle.addEventListener('lostpointercapture',endDrag);
    handle.addEventListener('keydown',event=>{
        if(!state.pinned||event.target!==handle)return;
        const direction={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];if(!direction)return;
        event.preventDefault();const box=widget().getBoundingClientRect(),bounds=portal.getBoundingClientRect(),step=event.shiftKey?40:10;
        moveTo(box.left-bounds.left+direction[0]*step,box.top-bounds.top+direction[1]*step);
        flashPreferences.save(widget(),state.position);
    });
    return {mount,unmount,reset,render,drawReference,status,toggle,pin,close:dismiss,play,seek,reference,loop,library,toggleDebug,toggleDensePoints,rollout,playbackFrame,selectRecordedStage};
})();
