import React, { useEffect, useMemo, useRef, useState } from "react";
import { BATTERS, PITCHERS, SAVANT_BATTER, SAVANT_PITCHER, rawId } from "./dataStore";
import motionManifest from "./data/motion_manifest.json";

/**
 * 3D motion input:
 * {player_id, kind:"pitching"|"hitting", season, label, fps, source,
 *  frames:[[[x,y,z], ... 14 landmarks], ...]}
 * Frame joints: head, neck, left/right shoulder, left/right elbow,
 * left/right wrist, left/right hip, left/right knee, left/right ankle.
 * Coordinates are normalized, Y-up and the same orientation for all frames.
 * No real-player motion is generated from Statcast; only authorized, analyzed
 * motion files are accepted. The synthetic preview is explicitly labeled.
 */
const JOINTS = [[0,1],[1,2],[1,3],[2,4],[4,6],[3,5],[5,7],[2,8],[3,9],[8,9],[8,10],[10,12],[9,11],[11,13]];
const EXAMPLE_FRAMES = [
  [[0,1.78,0],[0,1.54,0],[-.22,1.48,0],[.22,1.48,0],[-.42,1.29,.10],[.37,1.34,.10],[-.26,1.17,.35],[.16,1.43,.27],[-.15,.99,0],[.15,.99,0],[-.18,.51,0],[.18,.51,0],[-.20,.04,0],[.20,.04,0]],
  [[0,1.79,0],[0,1.55,0],[-.22,1.49,0],[.22,1.49,0],[-.36,1.36,.25],[.40,1.54,-.18],[-.48,1.48,.36],[.33,1.79,-.30],[-.15,.99,0],[.15,.99,0],[-.28,.9,.38],[.2,.53,0],[-.29,.52,.42],[.21,.04,0]],
  [[0,1.71,.14],[0,1.48,.15],[-.24,1.45,.1],[.23,1.45,.12],[-.48,1.3,.21],[.45,1.59,-.10],[-.63,1.31,.46],[.43,1.90,-.08],[-.15,.95,.10],[.15,.95,.08],[-.3,.53,.53],[.24,.55,-.14],[-.45,.04,.73],[.24,.04,-.20]],
  [[0,1.63,.31],[0,1.40,.27],[-.19,1.38,.21],[.20,1.38,.30],[-.39,1.18,.22],[.37,1.33,.60],[-.18,1.03,.32],[.18,1.12,.84],[-.15,.92,.20],[.15,.92,.17],[-.37,.50,.65],[.27,.56,-.22],[-.45,.04,.80],[.29,.04,-.25]],
  [[0,1.47,.50],[0,1.22,.43],[-.21,1.19,.31],[.21,1.19,.47],[-.34,1.00,.38],[.08,1.0,.80],[-.20,.90,.56],[-.26,.82,.90],[-.15,.90,.25],[.15,.90,.25],[-.35,.50,.70],[.3,.67,-.26],[-.45,.04,.86],[.33,.47,-.54]]
];
function lerpFrames(frames, progress) {
  const f = Math.min(frames.length - 1.000001, Math.max(0, progress * (frames.length - 1)));
  const i = Math.floor(f), alpha = f - i;
  return frames[i].map((p, j) => p.map((v, k) => v + (frames[i + 1][j][k] - v) * alpha));
}
function pointAngle(a,b,c) {
  if (!a || !b || !c) return null;
  const u=a.map((v,i)=>v-b[i]),v=c.map((n,i)=>n-b[i]);
  const denom=Math.hypot(...u)*Math.hypot(...v);
  return denom?Math.acos(Math.max(-1,Math.min(1,u.reduce((s,n,i)=>s+n*v[i],0)/denom)))*180/Math.PI:null;
}
function SkeletonViewer({ frames, fps, kind }) {
  const canvas = useRef(null), playback = useRef({ progress:0,playing:false,last:0,speed:1 });
  const [progress,setProgress]=useState(0),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1),[angle,setAngle]=useState(null);
  const [view,setView]=useState({yaw:.55,pitch:.17});
  const dragging=useRef(null);
  const valid=Array.isArray(frames)&&frames.length>=2&&frames.every(f=>Array.isArray(f)&&f.length>=14&&f.slice(0,14).every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)));
  useEffect(()=>{setProgress(0);setPlaying(false);playback.current.progress=0;playback.current.playing=false},[frames]);
  useEffect(()=>{playback.current.playing=playing;playback.current.speed=speed},[playing,speed]);
  useEffect(()=>{
    const el=canvas.current;if(!el||!valid)return;
    const ctx=el.getContext("2d");let raf;
    function render(now) {
      const d=Math.min(window.devicePixelRatio||1,2),w=el.clientWidth||600,h=el.clientHeight||320;
      if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
      ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
      const state=playback.current;
      if(state.last&&state.playing){state.progress+=Math.min(50,now-state.last)*state.speed/(1000*(frames.length-1)/(fps||12));if(state.progress>=1)state.progress=0;setProgress(state.progress)}
      state.last=now;
      const pts=lerpFrames(frames,state.progress);
      const scale=Math.min(w/3.3,h/2.5);
      function pr(p){const x=p[0]*Math.cos(view.yaw)-p[2]*Math.sin(view.yaw),z=p[0]*Math.sin(view.yaw)+p[2]*Math.cos(view.yaw);return [w/2+x*scale,h*.85-(p[1]*Math.cos(view.pitch)-z*Math.sin(view.pitch))*scale]}
      function ln(a,b,color,width=1){const A=pr(a),B=pr(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineCap="round";ctx.beginPath();ctx.moveTo(...A);ctx.lineTo(...B);ctx.stroke()}
      for(let i=-4;i<=4;i++){ln([i*.4,0,-1.6],[i*.4,0,1.6],"#2c4051");ln([-1.6,0,i*.4],[1.6,0,i*.4],"#2c4051")}
      JOINTS.forEach(([a,b])=>ln(pts[a],pts[b],(a===3||a===5)?"#F6B94A":"#69A9F9",4));
      pts.slice(0,14).forEach((p,i)=>{const [x,y]=pr(p);ctx.beginPath();ctx.arc(x,y,i===0?7:3.7,0,Math.PI*2);ctx.fillStyle="#EAF1F8";ctx.fill()});
      const e=pointAngle(pts[3],pts[5],pts[7]);setAngle(a=>Math.round(a||0)===Math.round(e||0)?a:e);
      raf=requestAnimationFrame(render);
    }
    raf=requestAnimationFrame(render);return()=>{cancelAnimationFrame(raf);playback.current.last=0};
  },[frames,fps,view,valid]);
  if(!valid)return <div style={{padding:24,fontSize:13,color:"var(--text-dim)"}}>3D 관절 좌표 형식이 올바르지 않습니다.</div>;
  return <div>
    <div style={{position:"relative",background:"#111D2B",borderRadius:9,overflow:"hidden"}}>
      <canvas ref={canvas} aria-label="인터랙티브 3D 스켈레톤" style={{display:"block",width:"100%",height:320,touchAction:"none",cursor:"grab"}}
        onPointerDown={e=>{dragging.current=[e.clientX,e.clientY];e.currentTarget.setPointerCapture(e.pointerId)}}
        onPointerMove={e=>{if(!dragging.current)return;const [x,y]=dragging.current;setView(v=>({yaw:v.yaw+(e.clientX-x)*.011,pitch:Math.max(-.5,Math.min(.8,v.pitch+(e.clientY-y)*.008))}));dragging.current=[e.clientX,e.clientY]}}
        onPointerUp={()=>dragging.current=null} onPointerCancel={()=>dragging.current=null}/>
      <span style={{position:"absolute",left:12,top:10,color:"#BFD0E0",fontSize:11}}>DRAG TO ROTATE · {kind==="pitching"?"PITCH DELIVERY":"BATTING SWING"}</span>
    </div>
    <div style={{display:"flex",gap:8,alignItems:"center",marginTop:10,flexWrap:"wrap"}}>
      <button className="tab-btn" onClick={()=>setPlaying(x=>!x)} style={{padding:"6px 10px",border:"1px solid #D1D6DB",borderRadius:6,background:"#fff"}}>{playing?"Ⅱ 정지":"▶ 재생"}</button>
      <input aria-label="동작 진행 위치" type="range" min="0" max="1000" value={Math.round(progress*1000)} onChange={e=>{playback.current.progress=Number(e.target.value)/1000;setProgress(playback.current.progress)}} style={{flex:1,minWidth:80,accentColor:"var(--accent)"}}/>
      <select aria-label="재생 속도" value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value="1">1×</option><option value=".5">0.5×</option><option value=".25">0.25×</option></select>
      <button className="tab-btn" onClick={()=>setView({yaw:.55,pitch:.17})} style={{padding:"6px 10px",border:"1px solid #D1D6DB",borderRadius:6,background:"#fff"}}>시점 초기화</button>
    </div>
    <div style={{display:"flex",gap:18,marginTop:10,fontSize:12,color:"var(--text-dim)"}}><span>진행률 <b>{Math.round(progress*100)}%</b></span><span>우측 팔꿈치 각도 <b>{angle==null?"—":angle.toFixed(1)+"°"}</b></span></div>
  </div>;
}
function UploadLab({kind}) {
  const [file,setFile]=useState(null),[authorized,setAuthorized]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState(""),[result,setResult]=useState(null);
  async function analyze(){
    if(!file||!authorized||busy)return;
    setBusy(true);setError("");setResult(null);
    try{
      const body=new FormData();body.append("file",file);body.append("kind",kind);body.append("authorized","yes");
      const response=await fetch((import.meta.env.VITE_MOTION_API||"http://127.0.0.1:8000")+"/motion/analyze",{method:"POST",body});
      const data=await response.json();
      if(!response.ok)throw Error(typeof data.detail==="string"?data.detail:"HTTP "+response.status);
      setResult(data);
    }catch(e){setError(e.message)}finally{setBusy(false)}
  }
  return <div className="card" style={{padding:16}}>
    <div className="headline" style={{fontSize:19}}>Motion Lab · 영상 직접 분석</div>
    <p style={{fontSize:12}}>전신이 보이는 단일 인물 영상 · 최대 20초 / 100 MiB · {kind==="pitching"?"투구":"타격"}</p>
    <input type="file" accept=".mp4,.mov,.webm" disabled={busy} onChange={e=>{setFile(e.target.files[0]||null);setResult(null);setError("")}}/>
    <p><label><input type="checkbox" checked={authorized} disabled={busy} onChange={e=>setAuthorized(e.target.checked)}/> 영상 분석 및 이용 권한을 확인했습니다.</label></p>
    <button className="tab-btn" disabled={!file||!authorized||busy} onClick={analyze}>{busy?"분석 중…":"영상 분석 시작"}</button>
    {error&&<p role="alert">{error}</p>}
    {result&&<div style={{marginTop:16}}>
      <SkeletonViewer frames={result.frames} fps={result.fps} kind={result.kind}/>
      <p>유효 연속 구간: {result.quality.retained_frames}/{result.quality.total_frames} 프레임 · 시작 {result.start_seconds.toFixed(2)}초</p>
      <p style={{fontSize:12}}>단안 영상 기반 추정 3D입니다. 선수 신원과 동작 종류는 자동 검증되지 않으며 선택한 선수 기록에 저장되지 않습니다.</p>
    </div>}
  </div>;
}
function searchName(s) { return String(s||"").normalize("NFD").replace(/[\u0300-\u036f]/g,"").normalize("NFC").toLowerCase().replace(/[^a-z0-9가-힣]+/g," ").trim(); }
const aliases={"660271":"오타니 쇼헤이","592450":"애런 저지","665742":"후안 소토","808967":"야마모토 요시노부","694973":"폴 스킨스","669373":"타릭 스쿠발"};
function PlayerControl({ role, pool, value, onPick, current }) {
  const [query,setQuery]=useState("");
  const filtered=useMemo(()=>{const q=searchName(query);return q?pool.filter(p=>{const hay=searchName(p.name+" "+rawId(p)+" "+(aliases[rawId(p)]||""));return q.split(" ").every(t=>hay.includes(t))}).slice(0,20):[]},[pool,query]);
  return <div style={{flex:"1 1 240px",minWidth:0}}>
    <div style={{fontSize:11,color:"var(--text-faint)",marginBottom:5}}>{role} 선택</div>
    <input type="text" value={query} onChange={e=>setQuery(e.target.value)} placeholder={role+" 이름 또는 MLB ID 검색"} style={{width:"100%"}}/>
    {query.trim() && !filtered.length && <div style={{fontSize:12,marginTop:6}}>검색 결과 없음 · 선수 이름 또는 MLB ID를 입력하세요.</div>}
    {filtered.length>0&&<div style={{border:"1px solid #DCE2DD",borderRadius:6,background:"#fff",maxHeight:150,overflowY:"auto",marginTop:4}}>
      {filtered.map(p=><button key={p.id} onClick={()=>{onPick({id:String(rawId(p)),name:p.name});setQuery("")}} style={{display:"block",width:"100%",padding:"7px 8px",border:0,borderBottom:"1px solid #F1F3F5",textAlign:"left",background:"#fff",cursor:"pointer"}}>{p.name}</button>)}
    </div>}
    <div style={{display:"flex",alignItems:"center",gap:8,marginTop:8,fontSize:12}}><b>{value?.name||"선택 없음"}</b>{current&&<button onClick={()=>onPick(null)} style={{fontSize:11,border:"1px solid #D1D6DB",borderRadius:6,background:"#fff",padding:"3px 6px"}}>현재 선수로</button>}</div>
  </div>;
}
function MotionAnalysisTab({ currentBatter,unknownBatter,currentPitcher,unknownOnMound }) {
  const [kind,setKind]=useState("pitching"),[pickedBat,setPickedBat]=useState(null),[pickedPit,setPickedPit]=useState(null),[demo,setDemo]=useState(false);
  const curBat=currentBatter?{id:String(rawId(currentBatter)),name:currentBatter.name}:unknownBatter?.id?{id:String(unknownBatter.id),name:unknownBatter.name}:null;
  const curPit=currentPitcher?{id:String(rawId(currentPitcher)),name:currentPitcher.name}:unknownOnMound?.id?{id:String(unknownOnMound.id),name:unknownOnMound.name}:null;
  const selBat=pickedBat||curBat,selPit=pickedPit||curPit,selected=kind==="pitching"?selPit:selBat;
  const all=Array.isArray(motionManifest)?motionManifest:[];
  const samples=all.filter(x=>String(x.player_id)===String(selected?.id)&&x.kind===kind);
  const [sampleIndex,setSampleIndex]=useState(0);
  const [loaded,setLoaded]=useState({key:"",data:null,error:null});
  const sample=samples[Math.min(sampleIndex,samples.length-1)];
  useEffect(()=>{setSampleIndex(0)},[selected?.id,kind]);
  useEffect(()=>{
    let alive=true;
    if(!sample?.url){setLoaded({key:"",data:null,error:null});return}
    const key=sample.url;
    setLoaded({key,data:null,error:null});
    fetch(key.startsWith("/motion/") ? import.meta.env.BASE_URL + key.slice(1) : key).then(r=>{if(!r.ok)throw Error("HTTP "+r.status);return r.json()}).then(data=>{if(alive)setLoaded({key,data,error:null})}).catch(e=>{if(alive)setLoaded({key,data:null,error:String(e.message)})});
    return()=>{alive=false};
  },[sample?.url]);
  const stat=selected?(kind==="pitching"?SAVANT_PITCHER:SAVANT_BATTER)[selected.id]:null;
  const latest=stat?Object.keys(stat).sort((a,b)=>Number(b)-Number(a))[0]:null;
  const values=latest?stat[latest]?.v||{}:{};
  const labels=kind==="pitching"?[["fb_velocity","패스트볼 구속","mph"],["xera","xERA",""],["whiff_percent","헛스윙 %","%"],["k_percent","탈삼진 %","%"]]:[["bat_speed","배트 스피드","mph"],["xwoba","xwOBA",""],["brl_percent","배럴 %","%"],["hard_hit_percent","하드히트 %","%"]];
  const frames=demo?EXAMPLE_FRAMES:(loaded.key===sample?.url?loaded.data?.frames:null);
  const real=!!sample&&!demo;
  const motionError=loaded.key===sample?.url?loaded.error:null;
  return <div style={{display:"flex",flexDirection:"column",gap:14}}>
    <div className="card" style={{padding:16}}>
      <div className="headline" style={{fontSize:19}}>3D 모션 분석 <span style={{fontSize:11,color:"var(--text-faint)",fontFamily:"var(--body)",fontWeight:400}}>실측 지표와 영상 기반 추정 분석을 구분해 표시합니다.</span></div>
      <div style={{display:"flex",flexWrap:"wrap",gap:10,marginTop:14}}>
        <button className="tab-btn" onClick={()=>{setKind("pitching");setDemo(false)}} style={{flex:1,padding:10,borderRadius:7,border:"1px solid "+(kind==="pitching"?"var(--accent)":"#D1D6DB"),background:kind==="pitching"?"var(--accent-bg)":"#fff"}}>투구폼</button>
        <button className="tab-btn" onClick={()=>{setKind("hitting");setDemo(false)}} style={{flex:1,padding:10,borderRadius:7,border:"1px solid "+(kind==="hitting"?"var(--accent)":"#D1D6DB"),background:kind==="hitting"?"var(--accent-bg)":"#fff"}}>타격폼</button>
      </div>
      <div style={{display:"flex",gap:20,marginTop:14,flexWrap:"wrap"}}>
        {kind==="pitching"?<PlayerControl role="투수" pool={PITCHERS} value={selPit} onPick={setPickedPit} current={!!pickedPit}/>:<PlayerControl role="타자" pool={BATTERS} value={selBat} onPick={setPickedBat} current={!!pickedBat}/>}
        {all.some(x=>String(x.player_id)==="0"&&x.kind===kind)&&<button type="button" onClick={()=>{(kind==="pitching"?setPickedPit:setPickedBat)({id:"0",name:"테스트 영상 (실제 선수 아님)"});setDemo(false)}} style={{alignSelf:"center",padding:8}}>테스트 모션 보기</button>}
        {samples.length>0&&<div style={{flex:"1 1 180px"}}><div style={{fontSize:11,color:"var(--text-faint)",marginBottom:5}}>분석 영상</div><select value={Math.min(sampleIndex,samples.length-1)} onChange={e=>{setSampleIndex(Number(e.target.value));setDemo(false)}} style={{width:"100%"}}>{samples.map((s,i)=><option key={i} value={i}>{s.label||s.season||"모션 "+(i+1)}</option>)}</select></div>}
      </div>
    </div>
    <UploadLab key={kind} kind={kind}/>
    <div className="card" style={{padding:16}}>
      <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",gap:8,flexWrap:"wrap",marginBottom:12}}>
        <b>{selected?.name||"선수를 선택하세요"} · {kind==="pitching"?"투구폼":"타격폼"}</b>
        <span style={{fontSize:11,color:real?"var(--good)":"var(--text-faint)"}}>{demo?"가상 관절 데이터 · 데모":real?"분석 모션 데이터":"분석 영상 미등록"}</span>
      </div>
      {frames?.length>=2?<><SkeletonViewer frames={frames} fps={real?loaded.data.fps||sample.fps:8} kind={kind}/><div style={{fontSize:11,color:"var(--text-faint)",marginTop:10}}>{demo?"이 움직임은 테스트용 가상 애니메이션입니다. 선택 선수의 실제 투구·타격폼이 아닙니다.": "출처: "+(loaded.data?.source||sample?.source||"미기재")+" · 단안 영상의 3D 좌표는 추정치이며 실제 측정과 다를 수 있습니다."}</div></>
        :<div style={{padding:"28px 10px",textAlign:"center",background:"#F6F8F6",borderRadius:8,fontSize:12,color:"var(--text-dim)"}}>
          {motionError?"모션 데이터를 불러오지 못했습니다: "+motionError:real?"3D 모션을 불러오는 중…":"이 선수의 3D 모션 분석 데이터가 아직 없습니다."}
          <div style={{marginTop:12}}><button className="tab-btn" onClick={()=>setDemo(true)} style={{padding:"7px 13px",border:"1px solid var(--accent-border)",borderRadius:6,background:"var(--accent-bg)",color:"var(--accent)"}}>가상 3D 뷰어 체험</button></div>
        </div>}
      {real && loaded.key===sample?.url && loaded.data?.metrics && <div style={{marginTop:14}}>
        <b>영상 기반 추정 관절 각도 범위</b>
        <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(120px,1fr))",gap:8,marginTop:8}}>
          {Object.entries({left_elbow:"좌측 팔꿈치",right_elbow:"우측 팔꿈치",left_knee:"좌측 무릎",right_knee:"우측 무릎"}).map(([k,label])=><div key={k} style={{padding:8,border:"1px solid #D1D6DB",borderRadius:6,fontSize:12}}>{label}<div><b>{loaded.data.metrics[k] ? loaded.data.metrics[k].min+"° – "+loaded.data.metrics[k].max+"°" : "—"}</b></div></div>)}
        </div>
        {loaded.data.quality && <div style={{fontSize:11,marginTop:8,color:"var(--text-dim)"}}>유효 연속 구간: {loaded.data.quality.retained_frames}/{loaded.data.quality.total_frames} 프레임 · 전체 동작을 포함하지 않을 수 있습니다.</div>}
      </div>}
      {demo&&<button onClick={()=>setDemo(false)} style={{marginTop:9,border:0,background:"none",color:"var(--accent)",cursor:"pointer",fontSize:12}}>데모 종료 · 선수 데이터로 돌아가기</button>}
    </div>
    <div className="card" style={{padding:16}}>
      <div className="headline" style={{fontSize:15,marginBottom:10}}>Statcast 참고 지표 {latest?"· "+latest+" 시즌":""}</div>
      <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(140px,1fr))",gap:8}}>
        {labels.map(([key,label,unit])=><div key={key} style={{border:"1px solid var(--panel-border)",borderRadius:7,padding:12,background:"#FAFBFA"}}><div style={{fontSize:11,color:"var(--text-faint)"}}>{label}</div><b style={{fontFamily:"var(--mono)",fontSize:19}}>{values[key]==null?"—":Number(values[key]).toFixed(key==="xwoba"?3:1)}{values[key]==null?"":unit?" "+unit:""}</b></div>)}
      </div>
      <div style={{fontSize:11,color:"var(--text-faint)",marginTop:9}}>이 수치는 기존 Baseball Savant 시즌 데이터에서 가져온 참고 지표입니다. 위의 3D 동작에서 계산한 값이 아니며 교체 추천 모델에도 자동 반영되지 않습니다.</div>
    </div>
  </div>;
}
export default MotionAnalysisTab;
