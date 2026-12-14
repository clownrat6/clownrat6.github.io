// WebGL port of the Neso short film’s satin background, without the logo.
function createSatin(canvas, ribbon = false) {
  const gl = canvas.getContext('webgl', {
    alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'low-power'
  });
  if (!gl) return;

  const vertex = `
    attribute vec2 point;
    varying vec2 uv;
    void main() {
      uv = point * .5 + .5;
      gl_Position = vec4(point, 0., 1.);
    }`;

  const fragment = `
    precision highp float;
    varying vec2 uv;
    uniform float time, aspect, pixels;
    const bool ribbon = ${ribbon};

    void main() {
      // Source WebM 44.1s corresponds to 1.0s on the outro clock.
      float t = 1. + time;
      vec2 p = vec2(.5 + (uv.x - .5) * clamp(aspect * .5625, .68, 1.), uv.y);
      // One shallow fold field extends across the entire research rail.
      if (ribbon) {
        p.y = .47 + (uv.y-.5)*.49 + .13*sin(uv.x*5.2-t*.36);
        p.x = uv.x*1.35;
      }
      float u = p.x + .63*p.y;
      float v = p.y - .38*p.x;
      float warp = u + .065*sin(p.y*5. + t*.65) + .025*sin(p.x*4. - t*.7);
      float q = warp*15. - t*1.05;
      float slope = 1.05*cos(q + .30*sin(p.y*4. + t*.7)) + .30*cos(q*2.15 + p.y*1.8 + t*.6);
      vec3 n = normalize(vec3(-slope, -slope*.52 + .18*sin(p.y*5. + t*.8), 1.));

      float diffuse = max(dot(n, normalize(vec3(-.35,.30,.88))), 0.);
      float grain = fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5;

      // Break the uniform reflection into a soft shoulder, satin sheen
      // and a narrow glint. Occlude the reflected light in the troughs.
      float ridge = .5+.5*sin(q + .30*sin(p.y*4. + t*.7));
      float occlusion = .37+.63*smoothstep(.03,.91,ridge);
      float drape = sin(5.5*v + q*.37 + t*.81);
      float transverse = n.y-.52*n.x;
      float incidence = n.x+.085*drape + .055*sin(q*1.63+v*3.);
      float shoulder = exp(-6.8*pow(abs(incidence+.40),2.));
      float gloss = exp(-40.*pow(abs(incidence+.44),2.)) * exp(-18.*transverse*transverse);
      float glint = exp(-230.*pow(abs(incidence+.49),2.)) * (.58+.42*drape);
      float sky = exp(-11.*pow(abs(incidence-.47),2.));
      float edge = exp(-68.*pow(abs(incidence-.64),2.));
      vec3 ambient = vec3(.006,.012,.022)+vec3(.012,.022,.041)*diffuse;
      vec3 color = ambient + occlusion*(
          vec3(.080,.125,.174)*shoulder
        + vec3(.120,.177,.215)*gloss
        + vec3(.18,.205,.23)*glint
        + vec3(.078,.109,.164)*sky
        + vec3(.048,.082,.110)*edge);
      // Fine lengthwise strands become visible only where light grazes
      // the raised face. Use pixel footprint to suppress distant threads.
      float yarn = (u+.018*sin(q+.7*v)+.006*drape)*285.;
      float thread = sin(6.283185*yarn);
      float visibility = smoothstep(750.,1650.,pixels);
      color *= 1. + (.082*thread*visibility+.16*grain)*(.38+.62*occlusion);
      gl_FragColor = vec4(color + grain*.003, 1.);
    }`;

  function shader(type, source) {
    const part = gl.createShader(type);
    gl.shaderSource(part, source);
    gl.compileShader(part);
    if (!gl.getShaderParameter(part, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(part));
    return part;
  }

  let time, aspect, pixels, frame, last = 0, elapsed = 0, visible = false;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  function draw() {
    if (!canvas.width || gl.isContextLost()) return;
    gl.uniform1f(time, elapsed);
    gl.uniform1f(pixels, canvas.width);
    gl.uniform1f(aspect, canvas.width / canvas.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function tick(now) {
    if (now - last >= 1000/60 - 1) {
      if (last) elapsed += (now-last)/1000;
      last = now;
      draw();
    }
    frame = requestAnimationFrame(tick);
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const budget = ribbon ? 520000 : 1600000;
    const scale = Math.min(devicePixelRatio, ribbon ? 1.5 : 2, Math.sqrt(budget/(w*h)));
    const width = Math.round(w*scale), height = Math.round(h*scale);
    if (width !== canvas.width || height !== canvas.height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0,0,width,height);
    }
  }
  function sync() {
    cancelAnimationFrame(frame);
    last = 0;
    if (gl.isContextLost() || !visible || document.hidden) return;
    resize();
    draw();
    canvas.classList.add('ready');
    if (!reduced.matches) frame = requestAnimationFrame(tick);
  }

  function setup() {
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1,3,-1,-1,3]), gl.STATIC_DRAW);
    const point = gl.getAttribLocation(program,'point');
    gl.enableVertexAttribArray(point);
    gl.vertexAttribPointer(point, 2, gl.FLOAT, false, 0, 0);
    time = gl.getUniformLocation(program,'time');
    pixels = gl.getUniformLocation(program,'pixels');
    aspect = gl.getUniformLocation(program,'aspect');
    if (ribbon) {
      resize();
      draw();
      canvas.classList.add('ready');
    } else sync();
  }
  try {
    setup();
  } catch (error) {
    console.warn('Using static satin fallback', error);
    return;
  }
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    cancelAnimationFrame(frame);
    canvas.classList.remove('ready');
  });
  canvas.addEventListener('webglcontextrestored', setup);
  // Use the research clock so pause, visibility and reduced motion also
  // control the fabric without an extra requestAnimationFrame loop.
  if (ribbon) return {resize, draw(t) { elapsed = t*.51; draw(); }};
  new ResizeObserver(sync).observe(canvas.parentElement);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(canvas.parentElement);
  document.addEventListener('visibilitychange', sync);
  reduced.addEventListener('change', sync);
}
createSatin(document.querySelector('.silk canvas'));
