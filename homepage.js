const root = document.documentElement;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
function playbackButton(button, playing) {
  button.classList.toggle('running', playing);
  button.title = playing ? button.dataset.pause : button.dataset.play;
  button.setAttribute('aria-label',button.title);
}

function research() {
  const rail = document.querySelector('.rail');
  const track = rail.querySelector('.track');
  const stages = [...track.querySelectorAll('.step')];
  const [motion,prev,next] = document.querySelectorAll('.controls button');
  const canvas = track.querySelector('.route-path');
  const scenes = createTrajectory(stages);
  const c = canvas.getContext('2d');
  let width, y, gap, visible = false, playing = !reduced.matches;
  let time = reduced.matches ? 3.9 : 0, last = 0, frame, hover = -1;
  function measure() {
    width = canvas.clientWidth;
    gap = width/4;
    y = track.querySelector('.sketch').offsetHeight + 12;
    const scale = Math.min(2,devicePixelRatio);
    canvas.width = width*scale;
    canvas.height = canvas.clientHeight*scale;
    c.setTransform(scale,0,0,scale,0,0);
    scenes.resize();
    updateArrows();
    draw();
  }
  function updateArrows() {
    prev.disabled = rail.scrollLeft < 2;
    next.disabled = rail.scrollLeft + rail.clientWidth >= rail.scrollWidth-2;
  }
  function step(dir) {
    const i = Math.round(rail.scrollLeft/gap) + dir;
    rail.scrollTo({left: i*gap,behavior:reduced.matches?'instant':'smooth'});
  }
  prev.onclick = ()=>step(-1);
  next.onclick = ()=>step(1);
  rail.addEventListener('scroll',updateArrows,{passive:true});
  rail.addEventListener('keydown', e=>{
    if (e.key!=='ArrowLeft' && e.key!=='ArrowRight') return;
    e.preventDefault();
    const dir = e.key==='ArrowLeft' ? -1 : 1;
    if (e.target===rail) return step(dir);
    stages[stages.indexOf(e.target.closest('.step'))+dir]?.firstElementChild.focus();
  });
  stages.forEach((node,i)=>{
    function light(active) {
      hover = active ? i : -1;
      if (!playing) draw();
    }
    node.onpointerenter = ()=>light(true);
    node.addEventListener("focusin",()=>light(true));
    node.onpointerleave = ()=>light(false);
    node.addEventListener("focusout",()=>light(false));
  });

  // A tapered silver thread joins the four stage markers.
  function draw() {
    const light = root.dataset.theme === 'light';
    scenes.draw(time,light);
    const ink = light ? '49,96,151' : '155,205,242';
    c.clearRect(0,0,width,canvas.clientHeight);
    const narrow = rail.clientWidth < width - 2;
    const progress = narrow
      ? (rail.scrollLeft + rail.clientWidth/2)/gap - .5 + (time%4)/4 - .5
      : (time%14)/4;
    const head = gap * (.5+Math.min(progress,narrow ? 3.5 : 3));
    const opacity = narrow ? Math.sin(Math.PI*(time%4)/4) : Math.max(0, Math.min(1,(3.4-progress)*3,progress*5));
    for (let i=0;i<stages.length-1;i++) {
      const x = (.5+i)*gap;
      const active = hover===i||hover===i+1;
      c.save();
      c.translate(x,y);
      const fade = c.createLinearGradient(0,0,gap,0);
      fade.addColorStop(0,'rgba('+ink+',0)');
      fade.addColorStop(.5,'rgba('+ink+','+(active ? .84 : .58)+')');
      fade.addColorStop(1,'rgba('+ink+',0)');
      c.strokeStyle=fade;
      c.lineWidth=.9;
      if(i===2) c.setLineDash([3,5]);
      c.beginPath(); c.moveTo(0,0);c.lineTo(gap,0);c.stroke();
      if(i!==2) {
        const spread=5+3*Math.cos(time*.75-i);
        for (const side of [-1,1]) {
          c.globalAlpha=.25;
          c.beginPath(); c.moveTo(0,0);
          c.bezierCurveTo(.44*gap,side*spread,.6*gap,-side*spread,gap,0);
          c.stroke();
        }
      }
      c.restore();
    }
    if (!playing) return;
    c.save();
    c.globalAlpha = opacity;
    const start = Math.max(narrow ? 0 : gap*.5,head-gap*.44);
    const line = c.createLinearGradient(start,0,head,0);
    line.addColorStop(0,'rgba('+ink+',0)');
    line.addColorStop(1,light?'#1b6298':'#ebfdff');
    c.shadowBlur=8; c.shadowColor='rgb('+ink+')';
    c.fillStyle=line;
    c.fillRect(start,y-1,head-start,2);
    c.beginPath();c.arc(head,y,2.5,0,Math.PI*2);c.fill();
    c.restore();
  }
  function tick(now) {
    if(now-last>=1000/36) {
      if(last) time += Math.min(.1,(now-last)/1000);
      last=now;
      draw();
    }
    frame=requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame);
    last=0;
    const run = visible && playing && !document.hidden;
    track.classList.toggle('moving',run);
    playbackButton(motion,playing);
    if(run) frame=requestAnimationFrame(tick);
    else if(width) draw();
  }
  motion.onclick=()=>{playing=!playing; sync()};
  reduced.addEventListener('change',()=>{playing=!reduced.matches;sync()});
  document.addEventListener('visibilitychange',sync);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()}).observe(track);
  new ResizeObserver(measure).observe(track);
  new MutationObserver(draw).observe(root,{attributeFilter:['data-theme']});
  measure();
  sync();
}

// The gallery is only for still images.
function setupGallery(dialog) {
  if (!dialog.showModal) return;
  const viewer = dialog.querySelector('.viewer');
  for (const link of document.querySelectorAll('a.preview')) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const card = link.closest('article');
      const panel = link.closest('.q-panel') || card;
      const label = card.querySelector('h3').textContent;
      const caption = link.getAttribute('aria-label') || link.querySelector('img').alt;
      dialog.querySelector('h3').textContent = label + ' · ' + caption;
      dialog.querySelector('p').textContent = link.dataset.detail;
      dialog.querySelector('a').href = panel.querySelector('.source').href;
      const media = new Image();
      media.src = link.href;
      media.alt = caption;
      media.addEventListener('click', () => viewer.classList.toggle('zoomed'));
      viewer.replaceChildren(media);
      dialog.showModal();
    });
  }
  dialog.querySelector('button').onclick = () => dialog.close();
  dialog.onclick = event => { if (event.target === dialog) dialog.close(); };
  dialog.onclose = () => {
    viewer.replaceChildren();
    viewer.classList.remove('zoomed');
  };
}

// Load short clips as blobs only when a static server ignores Range requests.
function seekableClip(video) {
  let ready;
  async function prepare() {
    if (location.protocol==='file:') return;
    const res=await fetch(video.src+'?seek',{headers:{Range:'bytes=0-0'}});
    if (res.status!==200) {
      await res.body?.cancel();
      return;
    }
    const url=URL.createObjectURL(await res.blob());
    video.src=url;
    video.load();
    window.addEventListener('pagehide',event=>{
      if (!event.persisted) URL.revokeObjectURL(url);
    });
  }
  return ()=>ready ??= prepare().catch(()=>{});
}

function setupShipCaption() {
  const toggle=document.querySelector('#videollama2 .caption-switch');
  const versions=document.querySelectorAll('#ship-caption > [lang]');
  toggle.onclick=()=>{
    for (const version of versions) version.hidden=!version.hidden;
    const previous=toggle.textContent;
    toggle.textContent=toggle.dataset.alt;
    toggle.dataset.alt=previous;
  };
}

function setupPouring() {
  const card=document.querySelector('#videollama3');
  const video=card.querySelector('video');
  const clock=card.querySelector('.pour-player time');
  const strip=card.querySelector('.pour-strip');
  const [left,right]=strip.querySelectorAll('input');
  const compare=card.querySelector('.compare');
  const compareLabel=compare.textContent;
  const result=card.querySelector('.pour-result');
  const overlap=result.querySelector('b');
  const times=result.querySelector('time');
  const badge=card.querySelector('.in-range');
  const prepare=seekableClip(video);
  const start=Number(card.dataset.start), end=Number(card.dataset.end);
  const offset=Number(card.dataset.offset), length=Number(right.max)-offset;
  const pct=t=>100*(t-offset)/length+'%';
  let edited=false, pending=0, stopAt=null, raf;
  card.style.setProperty('--start',pct(start));
  card.style.setProperty('--end',pct(end));

  function update() {
    if (stopAt!==null && video.currentTime>=stopAt) {
      const endTime=stopAt;
      stopAt=null;
      video.pause();
      video.currentTime=endTime;
    }
    const source=offset+video.currentTime;
    clock.textContent='00:'+source.toFixed(1);
    badge.hidden=source<start || source>end;
    strip.style.setProperty('--now',pct(source));
  }
  function tick() {
    update();
    if (!video.paused) raf=requestAnimationFrame(tick);
  }
  video.addEventListener('play',()=>{cancelAnimationFrame(raf); tick()});
  video.addEventListener('pause',()=>{cancelAnimationFrame(raf); update()});
  video.addEventListener('timeupdate',update);
  video.addEventListener('seeking',()=>{
    if (stopAt!==null && video.currentTime>stopAt+.05) stopAt=null;
  });
  async function seek(t,until) {
    const id=++pending;
    stopAt=null;
    video.pause();
    await prepare();
    if (id!==pending) return;
    video.currentTime=Math.min(t-offset,length-.05);
    update();
    if (until!==undefined) {
      stopAt=until-offset;
      video.play().catch(()=>{if(id===pending) stopAt=null});
    }
  }
  function render() {
    const a=left.valueAsNumber, b=right.valueAsNumber;
    strip.style.setProperty('--a',pct(result.hidden ? start : a));
    strip.style.setProperty('--b',pct(result.hidden ? end : b));
    times.textContent=a.toFixed(1)+' – '+b.toFixed(1)+' s';
    overlap.parentElement.hidden=!edited;
    const intersection=Math.max(0,Math.min(b,end)-Math.max(a,start));
    overlap.textContent=Math.round(100*intersection/(b-a+end-start-intersection))+'%';
  }
  for (const input of [left,right]) {
    input.oninput=()=>{
      if (input===left) left.value=Math.min(left.valueAsNumber,right.valueAsNumber-.1);
      else right.value=Math.max(right.valueAsNumber,left.valueAsNumber+.1);
      edited=true;
      render();
      seek(input.valueAsNumber);
    };
  }
  strip.onclick=event=>{
    if (event.target!==strip) return;
    const rect=strip.getBoundingClientRect();
    seek(offset+length*(event.clientX-rect.left)/rect.width);
  };
  card.querySelectorAll('[data-jump]').forEach(button=>button.onclick=()=>{
    seek(Number(button.dataset.jump));
  });
  card.querySelector('[data-replay="user"]').onclick=()=>seek(left.valueAsNumber,right.valueAsNumber);
  card.querySelector('[data-replay="model"]').onclick=()=>seek(start,end);
  compare.onclick=()=>{
    const open=result.hidden;
    result.hidden=left.hidden=right.hidden=!open;
    card.classList.toggle('comparing',open);
    compare.setAttribute('aria-expanded',String(open));
    compare.textContent=open ? compare.dataset.close : compareLabel;
    render();
  };
  result.querySelector('.reset').onclick=()=>{
    edited=false;
    left.value=left.min;
    right.value=right.max;
    render();
    seek(offset);
  };
  render();
}

// The hash also selects the model when following a research link or using Back.
function setupQwen() {
  const group = document.querySelector('#qwen');
  const list = group.querySelector('.q-tabs');
  const tabs = [...list.querySelectorAll('a')];
  const panels = tabs.map(tab => document.querySelector(tab.hash));
  list.setAttribute('role','tablist');
  function activate(index) {
    tabs.forEach((tab,i) => {
      const selected = i === index;
      tab.setAttribute('aria-selected',String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panels[i].hidden = !selected;
      if (!selected) panels[i].querySelectorAll('video').forEach(video=>video.pause());
    });
  }
  function follow() {
    const detail = document.getElementById(location.hash.slice(1));
    if (detail?.matches('#projects details')) {
      const panel = detail.closest('.q-panel');
      if (panel) activate(panels.indexOf(panel));
      detail.open=true;
      detail.scrollIntoView({block:'start',behavior:'instant'});
      return;
    }
    const index = tabs.findIndex(tab=>tab.hash===location.hash);
    if (index >= 0 || location.hash==='#qwen') {
      if (index >= 0) activate(index);
      group.scrollIntoView({block:'start',behavior:'instant'});
    }
  }
  tabs.forEach((tab,i)=>{
    tab.setAttribute('role','tab');
    tab.setAttribute('aria-controls',panels[i].id);
    panels[i].setAttribute('role','tabpanel');
    tab.onclick=e=>{
      if(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      activate(i);
      if (location.hash !== tab.hash) history.replaceState(null,'',tab.hash);
    };
    tab.onkeydown=e=>{
      const dest={ArrowRight:(i+1)%tabs.length,ArrowLeft:(i+tabs.length-1)%tabs.length,Home:0,End:tabs.length-1}[e.key];
      if(dest===undefined) return;
      e.preventDefault();
      tabs[dest].focus({preventScroll:true});
      tabs[dest].click();
    };
  });
  activate(tabs.findIndex(tab=>tab.hash==='#qwen3-vl'));
  follow();
  window.addEventListener('load',()=>requestAnimationFrame(follow),{once:true});
  window.addEventListener('hashchange',follow);
  // A second click on a route link does not dispatch hashchange.
  document.querySelectorAll('#research a').forEach(a=>a.addEventListener('click',e=>{
    if(a.hash===location.hash && tabs.some(t=>t.hash===a.hash) && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      follow();
    }
  }));
  const product=panels[0].querySelector('video');
  const prepare=seekableClip(product);
  // Defer media requests until the panel is near the viewport.
  const preload=new IntersectionObserver(entries=>{
    for (const entry of entries) if (entry.isIntersecting) {
      entry.target.preload='metadata';
      preload.unobserve(entry.target);
    }
  },{rootMargin:'240px'});
  document.querySelectorAll('#qwen video,.works video').forEach(el=>preload.observe(el));
  let cueId=0;
  group.querySelectorAll('[data-seconds]').forEach(cue=>cue.onclick=async()=>{
    const id=++cueId;
    await prepare();
    if(id!==cueId || panels[0].hidden) return;
    const seek=()=>{if(id===cueId) product.currentTime=Number(cue.dataset.seconds)};
    if (product.readyState) seek();
    else product.addEventListener('loadedmetadata',seek,{once:true});
    product.play().catch(()=>{});
  });
  const longVideo=group.querySelector('.q-long video');
  const clock=seconds=>[Math.floor(seconds/60),seconds%60].map(n=>String(n).padStart(2,'0')).join(':');
  const chapters=group.querySelectorAll('[data-clip]');
  const shots=group.querySelectorAll('[data-shot]');
  shots.forEach(shot=>shot.onclick=()=>showRecipe(group.querySelector('[data-clip="'+shot.dataset.shot+'"]')));
  const fullRecipe=group.querySelector('.q-full');
  const excerpt=group.querySelector('.excerpt');
  const status=group.querySelector('.q-long [role=status]');
  const fullText=fullRecipe.textContent;
  const clipLabel=longVideo.getAttribute('aria-label');
  let currentChapter=group.querySelector('[data-clip][aria-pressed=true]');
  function showRecipe(cue, autoplay=true) {
    if (cue) currentChapter=cue;
    const start=Number(currentChapter.dataset.clip);
    const path='media/projects/qwen/step'+start;
    status.hidden=true;
    excerpt.hidden=!cue;
    fullRecipe.textContent=cue ? fullText : fullRecipe.dataset.back;
    shots.forEach(item=>item.setAttribute('aria-pressed',String(item.dataset.shot===cue?.dataset.clip)));
    chapters.forEach(item=>item.setAttribute('aria-pressed',String(item===cue)));
    group.querySelector('#q-clip-time').textContent=clock(start)+'–'+clock(start+6);
    longVideo.setAttribute('aria-label',cue ? clipLabel : fullRecipe.dataset.label);
    longVideo.poster=path+'.jpg';
    longVideo.src=cue ? path+'.mp4' : fullRecipe.dataset.src;
    if (autoplay) longVideo.play().catch(()=>{});
  }
  chapters.forEach(cue=>cue.onclick=()=>showRecipe(cue));
  fullRecipe.onclick=()=>showRecipe(excerpt.hidden ? currentChapter : null);
  longVideo.onerror=()=>{
    if (!excerpt.hidden) return;
    showRecipe(currentChapter,false);
    status.hidden=false;
  };

  // Original demo sheets are 2520 × 1080, with four 600 × 440 images
  // in each row, separated by 40 px and preceded by timestamp headers.
  const image=group.querySelector('.q-spatial img');
  const output=group.querySelector('.q-box');
  const frames=group.querySelectorAll('[data-frame]');
  function selectFrame(frame) {
    const i=Number(frame.dataset.frame);
    image.style.left=(-(4+640*(i%4))/600*100)+'%';
    image.style.top=(-(82+560*Math.floor(i/4))/440*100)+'%';
    frames.forEach(item=>item.setAttribute('aria-pressed',String(item===frame)));
    output.textContent=i+'s  ·  bbox_2d  '+frame.dataset.box;
  }
  frames.forEach(frame=>frame.onclick=()=>selectFrame(frame));
  selectFrame(frames[4]);
  const toggle=group.querySelector('.q-spatial .q-toggle');
  const preview=image.closest('a');
  const description=preview.dataset.detail;
  toggle.onclick=()=>{
    const boxes=toggle.getAttribute('aria-pressed')!=='true';
    toggle.setAttribute('aria-pressed',String(boxes));
    toggle.textContent=boxes?toggle.dataset.on:toggle.dataset.off;
    image.src=preview.href='media/projects/qwen/'+(boxes?'track':'bike')+'.jpg';
    preview.dataset.detail=boxes?description:toggle.dataset.input;
  };

}

research();
setupGallery(document.querySelector('#gallery'));
setupQwen();
setupShipCaption();
setupPouring();
const nav = [...document.querySelectorAll('nav a')];
const sections = nav.map(link => document.querySelector(link.hash));
function trackSection() {
  let current = 0;
  sections.forEach((section, i) => {
    if (section.getBoundingClientRect().top < 125) current = i;
  });
  if (scrollY + innerHeight >= root.scrollHeight - 3) current = nav.length-1;
  if (nav[current].hasAttribute('aria-current')) return;
  nav.forEach(link => link.removeAttribute('aria-current'));
  nav[current].setAttribute('aria-current','location');
}
window.addEventListener('scroll', trackSection, {passive:true});
trackSection();

document.querySelector('.theme-toggle').onclick = () => {
  root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
  try { localStorage.setItem('folio-orbit-theme', root.dataset.theme); } catch {}
};
const language = document.querySelector('.language-link');
const other = language.getAttribute('href');
language.addEventListener('click',()=>{
  const current = document.querySelector('nav a[aria-current]').hash;
  const visibleAtCenter = node => {
    const rect=node.getBoundingClientRect();
    return rect.top < innerHeight*.6 && rect.bottom > 100;
  };
  const openDetail=[...document.querySelectorAll('#projects details[open][id]')].find(visibleAtCenter);
  const project=[...document.querySelectorAll('#projects article[id]')].find(visibleAtCenter);
  let hash=current==='#about' ? '' : current;
  if (current==='#projects' && project) {
    hash=openDetail ? '#'+openDetail.id : project.id==='qwen'
      ? document.querySelector('.q-tabs [aria-selected=true]').hash : '#'+project.id;
  }
  language.href=other+hash;
});

// One page view per document, with a single visitor marker for both languages.
async function countVisit() {
  const counter = document.querySelector('.traffic');
  if (!counter || location.origin !== 'https://clownrat6.github.io' ||
      navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
  if (document.prerendering) {
    document.addEventListener('prerenderingchange', countVisit, {once:true});
    return;
  }

  const marker = 'vercount_uv_clownrat6_github_io=1';
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const isNewUv = !document.cookie.split('; ').includes(marker);
    const url = location.origin + location.pathname;
    const response = await fetch('https://events.vercount.one/api/v2/log', {
      method:'POST', credentials:'omit', referrerPolicy:'no-referrer',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({url, isNewUv}), signal:controller.signal
    });
    if (!response.ok) return;
    const result = await response.json();
    if (result.status && result.status !== 'success') return;
    const {site_uv, site_pv} = result.data ?? result;
    const counts = [site_uv, site_pv].map(Number);
    if (!counts.every(n => Number.isSafeInteger(n) && n > 0)) return;
    if (isNewUv) document.cookie = marker + '; Max-Age=31536000; Path=/; Secure; SameSite=Lax';
    const format = new Intl.NumberFormat(document.documentElement.lang);
    counter.querySelector('[data-visitors]').textContent = format.format(counts[0]);
    counter.querySelector('[data-views]').textContent = format.format(counts[1]);
    counter.hidden = false;
  } catch {
    // Keep the footer usable if storage or the counter is blocked.
  } finally {
    clearTimeout(timer);
  }
}

countVisit();
