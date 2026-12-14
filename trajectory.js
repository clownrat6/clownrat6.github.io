// Concept illustrations, not recorded model output. All four use the rail clock.
function createTrajectory(stages) {
  const zh = document.documentElement.lang.startsWith('zh');
  const panels = stages.map(stage => ({
    ctx: stage.querySelector('canvas').getContext('2d'),
    caption: stage.querySelector('.sketch span')
  }));
  function resize() {
    for (const {ctx} of panels) {
      const el = ctx.canvas;
      const dpr = Math.min(2.5, Math.max(2, devicePixelRatio));
      el.width = el.clientWidth * dpr;
      el.height = el.clientHeight * dpr;
      const s = Math.min(el.width/260, el.height/180);
      ctx.setTransform(s,0,0,s,(el.width-260*s)/2,(el.height-180*s)/2);
      ctx.lineJoin = ctx.lineCap = 'round';
    }
  }
  const ease = (t,a,b) => {
    const x = Math.max(0, Math.min(1,(t-a)/(b-a)));
    return x*x*(3-2*x);
  };
  const tau = 2*Math.PI;
  let c, paper, rim, ice, mid, dim, highlight, warning, light;
  function gradient(x,y,u,v,...colors) {
    const g = c.createLinearGradient(x,y,u,v);
    colors.forEach((col,i) => g.addColorStop(i/(colors.length-1),col));
    return g;
  }
  function paint(p,stroke,width,fill) {
    if (fill) { c.fillStyle=fill; c.fill(p); }
    if (stroke) { c.strokeStyle=stroke; c.lineWidth=width; c.stroke(p); }
  }
  function line(d,stroke=mid,width=1,fill) {
    paint(new Path2D(d),stroke,width,fill);
  }
  function oval(x,y,r,h,stroke,width,fill) {
    const p = new Path2D();
    p.ellipse(x,y,r,h,0,0,tau);
    paint(p,stroke,width,fill);
  }
  function box(x,y,w,h,r,stroke,fill,width=1) {
    const p = new Path2D();
    p.roundRect(x,y,w,h,r);
    paint(p,stroke,width,fill);
  }
  // Brushed silver and smoked glass, lit from the same diagonal as the
  // portrait. Highlights travel within the material, not over the labels.
  let sheen;
  function metal(x,y,u,v) {
    return gradient(x,y,u,v,mid,rim,light?'#8299b5':'#7891ae',dim,paper,mid);
  }
  function bevel(x,y,w,h,cut,stroke,fill,width=1) {
    const p=new Path2D();
    p.moveTo(x+cut,y); p.lineTo(x+w,y); p.lineTo(x+w,y+h-cut);
    p.lineTo(x+w-cut,y+h); p.lineTo(x,y+h); p.lineTo(x,y+cut); p.closePath();
    paint(p,stroke,width,fill);
    c.save();
    c.globalAlpha*=.55;
    line(`M${x} ${y+cut}l${cut} -${cut}h${w*.26}`,rim,1.3);
    c.restore();
  }
  function glass(x,y,w,h,cut) {
    const glint=gradient(x,y+h,x+w,y,paper,dim,paper,dim,paper);
    bevel(x,y,w,h,cut,metal(x,y,x+w,y+h),glint,1.55);
    const stripe=x+w*(.22+.56*sheen);
    const wash=gradient(stripe-w*.52,y+h,stripe+w*.48,y+h*.35,'transparent',highlight,'transparent');
    c.save(); c.globalAlpha*=.5;
    bevel(x+2,y+2,w-4,h-4,cut-1,null,wash);
    c.restore();
  }
  function dot(x,y,r=2,col=ice) {
    c.save();
    c.shadowColor=col; c.shadowBlur=9;
    oval(x,y,r,r,null,0,col);
    c.restore();
  }
  function type(txt,x,y,size,color=rim) {
    c.textAlign='center';
    c.font='600 '+size+'px -apple-system,BlinkMacSystemFont,Arial,sans-serif';
    c.fillStyle=color;
    c.fillText(txt,x,y);
  }
  function target(x,y,t,col=ice) {
    oval(x,y,8,8,col,1.2);
    const r=12+2*Math.sin(t*3);
    for(const k of [-1,1]) {
      line(`M${x+k*5} ${y}H${x+k*r}M${x} ${y+k*5}V${y+k*r}`,col,1.4);
    }
    dot(x,y,2.3,col);
  }
  function foundation(time) {
    const t=(time+3.15)%8;
    // Synchronized inputs and circuit traces to the browser.
    for(const y of [41,90,139]) {
      const offset=(90-y)*.21;
      line(`M68 ${y} C94 ${y} 78 ${90-offset} 100 ${90-offset}`,mid,1.3);
      const u=(time*.52)%1;
      const v=1-u;
      dot(68*v**3+3*94*v*v*u+3*78*v*u*u+100*u**3,
          y*v*v*(1+2*u)+(90-offset)*u*u*(1+2*v),1.9);
    }
    bevel(16,18,54,40,8,mid,paper);
    glass(10,23,55,39,8);
    line('M32 33L46 41L32 49Z',ice,1,ice);
    line('M17 56H58',mid);
    dot(17+41*((time/4+.42)%1),56,1.7);
    glass(10,73,59,34,8);
    for(let i=0;i<16;i++) {
      const h=1.5+10*Math.abs(Math.sin(i*.56-time*2))*Math.sin(Math.PI*i/16);
      line(`M${17+3*i} ${90-h}v${2*h}`,ice,1.45);
    }
    glass(10,121,59,34,8);
    type('T',24,144,17);
    line('M36 132H60 M36 138H57 M36 144H50',rim,1.7);
    line('M140 90H164',ice,1.3);
    dot(140+24*((time*.8)%1),90);
    for(let i=0;i<5;i++) {
      const x=106+i*6;
      line(`M${x} 61v7 M${x} 112v7`,mid,1.7);
    }
    bevel(96,67,44,46,9,rim,metal(96,70,140,106),1);
    bevel(99,70,38,40,7,mid,paper);
    type('MLLM',118,94,12,ice);
    glass(164,34,88,108,12);
    line('M164 51H252',mid);
    for(let i=0;i<3;i++) oval(173+i*6,43,1.5,1.5,null,0,i?mid:ice);
    type('</>',233,46,13,ice);
    const load=ease(t,1,2.6)-ease(t,7.3,8);
    if(load<1) {
      c.save(); c.globalAlpha=1-load;
      line('M174 64h17m6 0h27M182 74h38M182 84h15m5 0h34M174 94h18',ice,2.6);
      line('M174 104h28M182 114h34M174 124h14',mid,2.6);
      c.restore();
    }
    if(load>0) {
      c.save(); c.globalAlpha=load;
      box(172,59,72,37,3,mid,gradient(172,80,244,63,dim,highlight));
      oval(227,69,4,4,null,0,rim);
      line('M173 92L193 71L211 87L219 79L243 94H173Z',ice,1,paper);
      line('M173 103H234 M173 109H215',mid,2);
      const click=ease(t,4.7,4.95)-ease(t,6.75,7.3);
      box(173,117,38,16,5,ice,click>.4?ice:dim);
      line(click>.4?'M186 125l4 4 8-8':'M184 125h15m-4-4 4 4-4 4',click>.4?paper:ice,1.6);
      const move=ease(t,2.8,4.65)-ease(t,6.6,7.6);
      c.translate(230-30*move,143-18*move);
      if(t>4.7 && t<5.45) {
        c.save(); c.globalAlpha=1-(t-4.7)/.75;
        oval(0,0,26*(t-4.7),26*(t-4.7),ice,1.3); c.restore();
      }
      line('M0 0L5 21L10 15L16 23L20 20L14 12L22 10Z',paper,1.7,rim);
      c.restore();
    }
    if(t<1.3 || t>=7.3) return zh?'对齐视频、语音与文本':'Align video, audio & text';
    if(t<3) return zh?'生成网页代码':'Generate web code';
    return zh?'智能体操作网页':'Agent interacts with page';
  }

  // The perception and control panels share the same physical scene.
  function table() {
    line('M9 143L250 151V158L9 150Z',mid,.7,metal(9,147,250,151));
    line('M9 143L42 98L219 103L250 151Z',mid,1.2,gradient(60,81,185,188,dim,paper,highlight,paper,dim));
    c.save(); c.globalAlpha*=.23;
    for(let i=1;i<8;i++) line(`M${42+22*i} ${98+.625*i}L${9+30*i} ${143+i}`,mid,.65);
    for(let i=1;i<4;i++) line(`M${42-8*i} ${98+11*i}L${219+8*i} ${103+12*i}`,mid,.65);
    c.restore();
    line('M10 143L249 151',rim,1);
    line('M18 148l25 1 M217 155l24 .8',ice,1.4);
  }
  function cup(x,y,color) {
    c.save(); c.translate(x,y);
    const g=gradient(-17,0,17,0,mid,ice,mid,dim,paper,dim,mid);
    line('M-15 -29C-34 -34 -31 -9 -14 -10',color,5.5);
    line('M-15 -29C-34 -34 -31 -9 -14 -10',dim,2.2);
    line('M-17 -35L-15 -4C-15 2 15 2 15 -4L17 -35Z',color,1.6,g);
    oval(0,-35,17,5.3,rim,1.3,gradient(-17,-35,17,-35,paper,dim,paper));
    line('M-11 -28L-10 -9',rim,1.2);
    c.restore();
  }
  function joint(x,y,r) {
    oval(x,y,r,r,mid,.9,metal(x-r,y-r,x+r,y+r));
    oval(x,y,r*.7,r*.7,mid,.85,gradient(x,y-r,x,y+r,paper,dim,paper));
    oval(x,y,r*.39,r*.39,ice,.9,metal(x-r*.35,y-r*.35,x+r*.35,y+r*.35));
  }
  function link(x,y,u,v,w) {
    c.save();
    c.translate(x,y); c.rotate(Math.atan2(v-y,u-x));
    const d=Math.hypot(v-y,u-x);
    box(0,-w/2,d,w,5,mid,metal(0,-w/2,0,w/2),.85);
    line(`M9 2H${d-10}`,paper,3);
    line(`M13 2H${d*.58}`,mid,.85);
    c.restore();
  }
  // Solve the elbow from fixed link lengths. The finger tips stay vertical.
  function arm(x,y,closed) {
    const wx=x, wy=y-24, sx=51, sy=99;
    const dx=wx-sx, dy=wy-sy, d=Math.hypot(dx,dy);
    const a=68, b=75, along=(a*a-b*b+d*d)/(2*d);
    const rise=Math.sqrt(Math.max(0,a*a-along*along));
    const ex=sx+(dx*along+dy*rise)/d, ey=sy+(dy*along-dx*rise)/d;
    oval(51,126,26,6,mid,1.2,paper);
    line('M30 124L36 106H66L72 124Q51 133 30 124Z',rim,1.2,metal(30,0,72,0));
    line('M34 118Q51 124 68 118',ice,1.4);
    link(sx,sy,ex,ey,21);
    link(ex,ey,wx,wy,15);
    joint(sx,sy,15); joint(ex,ey,12);
    box(x-8,wy,16,14,3,mid,dim);
    joint(wx,wy,8.5);
    for(const side of [-1,1]) {
      const r=(11-closed*7)*side;
      line(`M${x+side*5} ${y-12}L${x+r} ${y-6}v6`,rim,3.5);
      line(`M${x+r} ${y-4}v5`,ice,1.8);
    }
  }
  // Front view of the two hemispheres. The wrist camera supplies the input,
  // and the output converges on the selected point in the physical scene.
  function brain(x,y,t) {
    c.save();
    c.translate(x,y);
    const aura=c.createRadialGradient(0,0,5,0,0,59);
    aura.addColorStop(0,highlight); aura.addColorStop(1,'transparent');
    oval(0,0,60,60,null,0,aura);
    for(const side of [-1,1]) {
      c.save(); c.scale(side,1);
      line('M2 -26C3 -39 18 -39 21 -30Q35 -30 35 -16C44 -13 46 0 40 6C44 15 38 24 30 26Q26 37 14 34Q4 39 2 28Z',
        gradient(0,-34,24,36,rim,mid,ice,mid,ice),1.9,gradient(0,-36,31,36,mid,dim,paper,dim,paper));
      // Curved, tapering strands follow the shape of each hemisphere.
      c.save();
      for(let j=0;j<10;j++) {
        const u=j/9;
        c.globalAlpha=.12+.25*Math.pow(.5+.5*Math.cos(t*1.3+u*5),3);
        line(`M5 ${25-15*u} C${16+u*35} ${10-6*u} ${36-u*28} ${-16+10*u} 6 ${-31+u*12}`,ice,.7);
      }
      c.restore();
      line('M21 -30Q24 -22 14 -20Q8 -18 10 -10 M35 -16Q28 -19 25 -11Q22 -5 15 -7 M40 6Q36 -1 27 1Q20 1 19 11 M30 26Q34 16 26 14 M14 34Q20 25 12 18Q7 14 11 7 M2 -4Q10 -6 11 1',ice,1.05);
      line('M4 -21L17 -27L30 -11L15 1L29 9L14 23L3 13M15 1L4 -9',mid,1);
      const nodes=[[17,-27],[30,-11],[15,1],[29,9],[14,23]];
      nodes.forEach(([u,v],i)=>{
        const pulse=(1+Math.cos(i*1.23+side*1.5-t*4))*.5;
        dot(u,v,1.32+1.02*pulse,pulse>.55?rim:ice);
      });
      c.restore();
    }
    c.restore();
  }
  function perception(time) {
    const t=time%7;
    const scan=121-25*Math.cos(t*tau/7);
    const lock=ease(t,2.6,3.7)-ease(t,6.3,7);
    c.save(); c.translate(17,51); c.scale(.74,.74);
    table(); arm(106,83,0);
    c.restore();
    line('M97 97L207 104L211 152L96 103Z',null,0,gradient(97,99,214,130,highlight,'transparent'));
    line('M96 94l10 4-3 8-10-4Z',ice,1.4,dim);
    dot(104,101);
    // Send the visual input to the brain before returning a grasp point.
    line('M100 93Q70 47 115 44',mid,1.6);
    line('M106 39l9 5-8 6',ice,1.6);
    const u=(t/1.75)%1, v=1-u;
    dot(100*v*v+140*v*u+115*u*u,93*v*v+94*v*u+44*u*u,2.6);
    line('M197 46Q249 85 143 131',mid,1.6);
    line('M149 123l-7 9 12 1',ice,1.5);
    if(t>=1.75) dot(197*v*v+498*v*u+143*u*u,46*v*v+170*v*u+131*u*u,2.7);
    brain(155,45,t);
    cup(169,151,ice);
    c.save(); c.setLineDash([3,3]);
    line('M130 106L140 96H200V143L190 154H130Z M130 106H190L200 96M190 106V154',mid,1.2);
    c.restore();
    c.save(); c.globalAlpha=1-lock*.84;
    line(`M124 ${scan+7}l13 -9h69l-13 9Z`,ice,1.3,highlight);
    c.restore();
    c.save(); c.globalAlpha=.12+.88*lock;
    target(142,131,t); c.restore();
    if(t<1.5) return zh?'视觉输入 · 定位水杯':'Vision · Locate mug';
    if(t<3.1) return zh?'空间推理 · 识别杯柄':'Infer handle position';
    return zh?'输出抓取点 · 选择杯柄':'Predict grasp on handle';
  }

  // A controller above the arm gets a visual observation and selects a tool
  // action. The policy trace and the actuator use the same timing.
  function controller(t) {
    const miss=t>=2.25 && t<5.25;
    const [observation,action]=t<.85
      ? (zh?['发现水杯','定位杯柄']:['Mug','Locate'])
      : t<2.25 ? (zh?['已定位','尝试抓取']:['Located','Grasp'])
      : t<3.55 ? (zh?['抓空','检查偏差']:['Missed','Inspect'])
      : t<5.25 ? (zh?['夹爪偏左','右移重试']:['Missed','Shift →'])
      : t<7.95 ? (zh?['已抓稳','移向目标']:['In hand','Move'])
      : (zh?['已放下','核验结果']:['Placed','Verify']);
    const feedback=miss?warning:ice;
    // Sensor feedback on the right, action command on the left.
    c.save(); c.setLineDash([8,5]); c.lineDashOffset=-t*13;
    line('M206 134H229L249 114V55L234 40H228',feedback,1.12);
    line('M32 40H25L10 55V103L30 123H52',ice,1.12);
    c.restore();
    line('M234 35l-7 5 7 5',feedback,1.8);
    line('M46 118l7 5-7 5',ice,1.8);
    glass(31,10,198,51,12);
    bevel(96,2,68,17,6,mid,paper);
    type('A G E N T',130,14,11,ice);
    line('M37 37Q46 25 55 37Q46 49 37 37Z',feedback,1.3);
    dot(46,37,2.7,feedback);
    type(observation,91,42,zh?13.5:12,miss?warning:rim);
    line('M122 37H141M136 32l6 5-6 5',ice,1.7);
    type(action,183,42,zh?13.5:13,ice);
  }
  function agent(time) {
    const t=time%10;
    const correct=ease(t,3.55,4.65), move=ease(t,6.05,7.5);
    const lift=32*(ease(t,5.45,6.3)-ease(t,7.25,8));
    const x=144+63*move, y=132-lift;
    const grip=ease(t,5.1,5.5)-ease(t,8,8.45);
    const miss=ease(t,.75,2.35)-ease(t,3.2,4.1);
    const settle=ease(t,4.2,5.15)-ease(t,8.4,9.15);
    const retract=ease(t,8.65,9.95);
    const wx=99+18*correct+63*move-81*retract;
    const wy=77+35*(miss+settle)-lift;
    controller(t);
    c.save(); c.translate(23,55); c.scale(.8,.72);
    table();
    c.save(); c.setLineDash([3,4]);
    oval(207,132,25,8,ice,1.4,highlight);
    line('M144 116Q176 38 207 116',ice,1.4);
    c.restore();
    line('M199 111l8 5 2-10',ice,1.5);
    const feedback=ease(t,2.1,2.55)-ease(t,4.9,5.45);
    const accent=t<3.55 ? warning : ice;
    c.save();
    c.globalAlpha=1-ease(t,9,9.5)+ease(t,9.5,10);
    cup(t<9.5?x:144,y,ice);
    c.restore();
    arm(wx,wy,grip);
    if(t<5.2) {
      c.save(); c.globalAlpha=.5+.5*feedback;
      target(117,112,t);
      if(feedback>0) {
        c.globalAlpha=feedback;
        line('M98 118Q97 133 116 122 M109 121l8 1-3 7',accent,1.6);
        dot(99,112,2.8,accent);
      }
      c.restore();
    }
    c.restore();
    if(t<.75) return zh?'观察目标 · 规划路径':'Observe · Plan';
    if(t<2.25) return zh?'执行抓取':'Attempt grasp';
    if(t<3.55) return zh?'视觉反馈 · 抓取偏移':'Feedback · Missed grasp';
    if(t<5.25) return zh?'重新规划 · 对准杯柄':'Replan · Realign';
    if(t<7.95) return zh?'抓住杯柄 · 移动水杯':'Grasp · Move';
    return zh?'放置水杯 · 检查结果':'Place · Verify';
  }
  // Distinct environments, with a separate task and motion in each one.
  // Local drawing coordinates are 120 x 78 per simulator.
  function kitchen(t,col) {
    for(let i=0;i<3;i++) {
      box(9+23*i,6,21,21,2,mid,dim);
      line(`M${25+23*i} 15v6`,rim,1.4);
    }
    line('M83 6H99V18L111 28H71L83 18Z',col,1.4,dim);
    line('M8 53H112V74H8ZM40 53V74M72 53V74M8 64H40',mid,1.3,dim);
    line('M5 52H115 M19 58H29 M19 69H29 M47 57H54M80 57H87',rim,1.7);
    line('M16 50V37Q16 30 24 34L28 39',col,2);
    const lift=6-6*Math.cos(t*1.6);
    c.save(); c.translate(54,51-lift); c.scale(.48,.48); cup(0,0,col); c.restore();
    line('M77 40H104L100 51H81ZM73 39H108 M85 36H95',col,1.6,highlight);
    line(`M84 34q${3*Math.sin(t*3)} -2 0 -4M96 34v-4`,rim,1.2);
    const y=43-lift;
    line(`M39 18V${y-6}l-3 3v4 M39 ${y-6}l5 3v4`,rim,2.2);
  }
  function warehouse(t,col) {
    for(const x of [6,81]) {
      line(`M${x} 63V6h33v57M${x} 27h33M${x} 47h33`,rim,1.6);
      for(let i=0;i<4;i++) {
        const u=x+3+(i%2)*15, v=12+20*Math.floor(i/2);
        box(u,v,12,14,1,col,dim);
        line(`M${u+6} ${v}v5`,col,1.2);
      }
    }
    box(8,58,104,12,6,mid,dim);
    for(let i=0;i<10;i++) oval(15+10*i,64,3.3,3.3,mid,1,paper);
    const x=60+8*Math.sin(t*1.2), y=55-12*(.5+.5*Math.cos(t*2.4));
    line(`M12 4H108M${x} 4V${y-21}m-8 3v-4h16v4`,rim,2.3);
    box(x-10,y-17,20,18,1,col,dim,1.7);
    line(`M${x} ${y-17}v7`,col,2);
  }
  function lounge(t,col) {
    box(10,5,34,23,1,mid,highlight);
    line('M27 5V28M10 17H44M99 23V56M90 56H108',mid,1.5);
    line('M93 6H105L112 23H85Z',col,1.4,highlight);
    box(13,34,64,25,7,col,dim,1.4);
    box(17,46,56,10,4,rim,dim);
    line('M45 35V55M17 57v6M72 57v6',rim,1.5);
    for(const x of [7,70]) box(x,41,11,18,3,col,dim);
    c.save(); c.translate(69+24*Math.sin(t*1.25),0);
    box(-16,60,32,11,5,rim,dim,1.4);
    box(-9,51,18,9,2,col,paper,1.3);
    for(const x of [-10,10]) oval(x,71,3,3,col,1,paper);
    line('M-5 56H5',ice,2);
    c.restore();
  }
  function laboratory(t,col) {
    box(5,60,109,10,2,mid,dim);
    line('M6 59H115 M14 71v4M106 71v4',rim,1.6);
    line('M19 19H34M22 19V34L10 53Q8 58 15 58H38Q44 57 42 53L31 34V19',rim,1.6);
    line('M18 42H35L42 55H11Z',col,1.25,highlight);
    for(let i=0;i<4;i++) {
      const x=57+i*14;
      box(x,32,8,24,4,col,paper,1.4);
      line(`M${x+4} 51v-${6+i*3}`,col,3.8);
    }
    line('M51 40H111M51 56H111M53 40V58M108 40V58',rim,1.6);
    const x=82+21*Math.cos(t*1.3);
    line(`M44 5H113 M${x} 5V20`,mid,3);
    box(x-4,7,8,13,1,col,dim,1.4);
    line(`M${x} 20v5`,col,2);
    dot(x,26+5*(t*2%1),1.5,col);
  }
  function scale(time) {
    const scenes=[kitchen,warehouse,lounge,laboratory];
    const names=zh?['厨房 · 抓取水杯','仓储 · 搬运纸箱','客厅 · 移动配送','实验室 · 自动移液']:
      ['Kitchen · Grasp','Warehouse · Move boxes','Home · Deliver','Lab · Pipette'];
    const hues=light?['#245379','#434f77','#20546a','#435578']:['#c2e2f8','#b9c9e8','#aad1e5','#e1e5f4'];
    const t=(time+2.72)%12;
    const selected=Math.floor(t/3), phase=t%3;
    const zoom=ease(phase,.83,1.58)-ease(phase,2.04,2.81);
    for(let i=0;i<4;i++) {
      const idx=(selected+i+1)%4;
      if (idx!==selected && zoom>=.85) continue;
      const z=idx===selected?zoom:0;
      c.save();
      c.globalAlpha=idx===selected?1:1-ease(zoom,0,.85);
      const x=130+((idx%2)*2-1)*63*(1-z);
      const y=90+(idx<2?-42:42)*(1-z);
      c.translate(x,y); c.scale(.97+.93*z,.97+.93*z);
      c.translate(-60,-39);
      const col=hues[idx];
      glass(0,0,120,78,11);
      c.translate(6,4); c.scale(.9,.9);
      c.save(); c.globalAlpha*=.48;
      for(let j=1;j<6;j++) line(`M${20*j} 1V77`,mid,.45);
      c.restore();
      scenes[idx](time,col);
      c.restore();
    }
    return zoom>.38 ? names[selected] : (zh?'多场景 · 并行仿真':'Parallel simulations');
  }
  const renderers=[foundation,perception,agent,scale];
  function draw(time,isLight) {
    light=isLight;
    [paper,dim,mid,rim,ice,highlight,warning] = light
      ? ['#f2f7ff','#d3e1f6','#6784ab','#334d72','#006d9e','#4d9bd654','#b45b00']
      : ['#070e19','#213247','#728ba7','#f3f8ff','#b6dff7','#8bbce741','#eac5a2'];
    panels.forEach(({ctx,caption},i)=>{
      c=ctx;
      c.save();
      c.clearRect(-300,-200,860,580);
      sheen=.5+.5*Math.sin(time*.61-i*1.27);
      const text=renderers[i](time);
      // Only the illustration catches the moving edge light.
      if (!light) {
        const x=40+250*sheen;
        const shine=gradient(x-115,150,x+5,60,'transparent','#a7d8ff0d','#e7f3ff24','#a7d8ff0d','transparent');
        c.globalCompositeOperation='source-atop';
        c.fillStyle=shine;
        c.fillRect(0,0,260,180);
      }
      if(caption.textContent!==text) caption.textContent=text;
      c.restore();
    });
  }
  return {resize,draw};
}
