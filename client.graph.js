/**
 * dsh-memory 的 3D 记忆网络视图（浏览器端）。
 *
 * 渲染层是 WebGL2：晶体是真的三维网格，光照按法线在 GPU 上算，
 * 有菲涅尔边缘光、高光和被光穿过的透射。之前那版是 Canvas 2D 手画的多边形，
 * 无论怎么调都像贴纸，因为它是假的——没有真正的法线和光照。
 *
 * 相机是一个可以自由移动的视点：
 *   - 点一下画面锁定指针，之后鼠标可以无限移动、水平能一直转
 *   - 按住 Alt 解锁指针，这时可以去点界面
 *   - WASD / 方向键平移，空格升、Ctrl 降，Shift 加速
 *   - 滚轮前后
 */

window.__ModuleLoader__.load({
  id: '@local/dsh-memory',
  factory(require) {
    const React = require('react');
    const h = React.createElement;

    const DATA_URL = '/memory-graph/data.json';

    /** 房间的半边长。相机被关在这个立方体里，网格贴在内壁上当坐标系。 */
    const ROOM_HALF = 12000;
    /** 墙上格子的边长。 */
    const ROOM_CELL = 1200;

    /**
     * 渲染倍率上限。
     *
     * 屏是 2 倍 DPR 的话，全分辨率渲染等于 2560×1440 = 370 万像素，
     * 每帧还要在上面跑一遍泛光和星空噪声，普通独显/核显都吃不住，
     * 144Hz 的屏也只能跑到 60 上下。压到 1.5 倍是 208 万像素，少 44%，
     * 而光点本身是柔和的亮点，降到 1.5 倍肉眼几乎看不出来。
     *
     * 注意这是「渲染倍率」，不是 devicePixelRatio。界面上的字
     * （顶栏、卡片、准心）都是 DOM，不受影响，永远是原生清晰的。
     */
    const RENDER_SCALE = 1.0;
    /** 实际用的倍率：屏是 1 倍的就别硬撑到 1.5。 */
    const renderRatio = () => Math.min(window.devicePixelRatio || 1, RENDER_SCALE);

    /** 显卡型号。跑不动的时候先看这个——软件渲染再怎么优化都是白搭。 */
    function readGpuName(gl) {
      try {
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const raw = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
        const text = String(raw || '未知');
        const inner = text.match(/\(([^)]*)\)/);
        const body = inner ? inner[1] : text.replace(/^ANGLE\s*/, '');
        const parts = body.split(',').map((part) => part.trim()).filter(Boolean);
        return parts.slice(0, 2).join(' ').slice(0, 44) || text.slice(0, 44);
      } catch {
        return '未知';
      }
    }

    // -----------------------------------------------------------------------
    // 矩阵（列主序，和 WebGL 一致）
    // -----------------------------------------------------------------------
    function mat4Perspective(fovY, aspect, near, far) {
      const f = 1 / Math.tan(fovY / 2);
      const nf = 1 / (near - far);
      const out = new Float32Array(16);
      out[0] = f / aspect;
      out[5] = f;
      out[10] = (far + near) * nf;
      out[11] = -1;
      out[14] = 2 * far * near * nf;
      return out;
    }

    function mat4Multiply(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c += 1) {
        for (let r = 0; r < 4; r += 1) {
          out[c * 4 + r] =
            a[r] * b[c * 4] +
            a[4 + r] * b[c * 4 + 1] +
            a[8 + r] * b[c * 4 + 2] +
            a[12 + r] * b[c * 4 + 3];
        }
      }
      return out;
    }

    function normalize(v) {
      const len = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0] / len, v[1] / len, v[2] / len];
    }

    function cross(a, b) {
      return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
      ];
    }

    function dot(a, b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    /**
     * 从相机位置和朝向构造视图投影矩阵。
     * 朝向约定：yaw = 0 时看向 +z，pitch 为正时抬头。
     */
    function viewProjection(cam, aspect) {
      const cy = Math.cos(cam.yaw);
      const sy = Math.sin(cam.yaw);
      const cp = Math.cos(cam.pitch);
      const sp = Math.sin(cam.pitch);

      const forward = [sy * cp, sp, cy * cp];
      const right = [cy, 0, -sy];
      const up = cross(forward, right);
      const eye = [cam.x, cam.y, cam.z];

      // 标准透视矩阵假设相机看向 -z，而我们的 forward 是看向 +z 的，
      // 所以视图矩阵的第三行要取反。不取反的话整个画面会左右镜像、上下颠倒。
      const view = new Float32Array(16);
      view[0] = right[0];
      view[1] = up[0];
      view[2] = -forward[0];
      view[3] = 0;
      view[4] = right[1];
      view[5] = up[1];
      view[6] = -forward[1];
      view[7] = 0;
      view[8] = right[2];
      view[9] = up[2];
      view[10] = -forward[2];
      view[11] = 0;
      view[12] = -dot(right, eye);
      view[13] = -dot(up, eye);
      view[14] = dot(forward, eye);
      view[15] = 1;

      // near 从 4 提到 20、far 从 16000 提到 60000。
      // 原来的 4:16000 比例太悬殊，深度精度全浪费在贴着镜头的一小段上，
      // 远处的网格线到不了那个精度，一退后就被裁掉。
      // far 放大之后，房间最远的角落也不会被裁。
      const proj = mat4Perspective((62 * Math.PI) / 180, aspect, 20, 60000);
      return mat4Multiply(proj, view);
    }

    // -----------------------------------------------------------------------
    // 光点：每个记忆就是一颗发光的点
    // -----------------------------------------------------------------------
    // 不建模了。参考图那种晶体是离线渲染的活，实时画不出来；
    // 但「一片发光的点浮在黑暗里」这件事，WebGL 反而做得比什么都好。
    //
    // 每个点是一个面向相机的四边形，片元里做成一粒硬核套一圈柔光。
    // 颜色和亮度全由 importance 决定：越重要越亮、越偏金；最高的那颗是红的。

    const DOT_QUAD = new Float32Array([
      -1, -1, 1, -1, -1, 1,
      1, -1, 1, 1, -1, 1,
    ]);

    /** 每个实例：位置 3 + 颜色 3 + 亮度 1 + 大小 1 = 8 */
    const DOT_STRIDE = 9;

    // 按记忆类型分色。不对着 importance 硬拗颜色——
    // 类型本身就是分类，事实最多所以白色最多，约定金、事件蓝、偏好粉。
    const KIND_COLORS = {
      fact: [0.95, 0.96, 1.0],
      preference: [1.0, 0.58, 0.80],
      agreement: [1.0, 0.80, 0.32],
      event: [0.56, 0.78, 1.0],
      skill: [1.0, 0.86, 0.52],
    };

    /**
     * importance → 亮度和大小；kind → 颜色。
     */
    function dotStyle(importance, kind) {
      const t = Math.max(0, Math.min(1, Number(importance) || 0));
      return {
        color: KIND_COLORS[kind] || KIND_COLORS.fact,
        brightness: 1.70 + Math.pow(t, 1.6) * 3.4,
        // 小。核心靠亮度亮，不靠体积撑。
        size: 4.2 + Math.pow(t, 1.2) * 3.2,
      };
    }
    // -----------------------------------------------------------------------
    // 着色器
    // -----------------------------------------------------------------------
    const DOT_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aQuad;
layout(location = 1) in vec3 iPos;
layout(location = 2) in vec3 iColor;
layout(location = 3) in float iBright;
layout(location = 4) in float iSize;

uniform mat4 uViewProj;
uniform vec3 uCam;

out vec2 vUv;
out vec3 vColor;
out float vBright;

void main() {
  // 四边形永远正对相机，所以不管转到哪个角度都是一颗圆点，不会变成纸片。
  vec3 toCam = uCam - iPos;
  float dist = length(toCam);
  vec3 dir = toCam / max(dist, 0.0001);

  // 屏幕上的直径固定在 iSize 像素上下：距离翻倍，世界尺寸跟着翻倍。
  // 这样无论离多近都不会变成一张大光饼，远看也不会缩成看不见的尘埃。
  // 四边形放大一倍，给光晕留出扩散的空间；核心在片元里缩回去。
  float worldSize = iSize * dist * 0.0009 * 2.0;

  vec3 right = cross(vec3(0.0, 1.0, 0.0), dir);
  float rl = length(right);
  if (rl < 0.001) {
    right = vec3(1.0, 0.0, 0.0);
  } else {
    right = right / rl;
  }
  vec3 up = cross(dir, right);

  vec3 world = iPos + (right * aQuad.x + up * aQuad.y) * worldSize;

  vUv = aQuad;
  vColor = iColor;
  vBright = iBright;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

    const DOT_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in vec3 vColor;
in float vBright;

out vec4 frag;

void main() {
  float d = length(vUv);
  if (d > 1.0) discard;

  // 核心：极窄的高斯，屏幕半径就一两个像素。亮不亮都不变大。
  // 指数从 300 提到 560——更锐，看起来是一粒「点」而不是一颗「球」。
  float core = exp(-d * d * 900.0);

  // 光晕再压一档，只剩一圈很淡的边，别把点糊成珠子
  float halo = pow(max(0.0, 1.0 - d), 2.8) * (0.02 + vBright * 0.075);

  // 边缘归零，不然点一大就露出四边形的硬边
  float window = smoothstep(1.0, 0.62, d);

  float a = (core + halo) * window;
  frag = vec4(vColor * a * vBright, a);
}`;

    const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uViewProj;
out vec4 vColor;
void main() {
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

    const LINE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 frag;
void main() {
  frag = vColor;
}`;

    // -----------------------------------------------------------------------
    // 天空：一次性烘成经纬图
    // -----------------------------------------------------------------------
    // 银河和三层星只跟视线方向有关，永远不变。原来每帧每个像素现算，
    // 是三四十次 sin，两百多万像素就是每帧近亿次三角函数——整帧最贵的一步。
    // 现在开场上烘一张 2048×1024 的图，之后每帧只采样一次。
    const SKY_W = 2048;
    const SKY_H = 1024;

    const SKY_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

    const SKY_FS = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 frag;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// 平滑的值噪声。原来银河的碎屑直接用 floor 的哈希，格子内部是常数，
// 高分屏上一格就两三个像素，看着就是一片马赛克。这里在格子角点之间插值，
// 才有云雾感。
float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash(i);
  float b = hash(i + vec2(1.0, 0.0));
  float c = hash(i + vec2(0.0, 1.0));
  float d = hash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// 一层星。把天球切格子，每格最多一颗，位置和亮度都是格子坐标的哈希。
// 三层叠起来就有远有近：大格子稀疏而亮，小格子密而暗。
float starLayer(vec2 uv, float scale, float threshold) {
  vec2 p = uv * scale;
  vec2 id = floor(p);
  vec2 f = fract(p);
  float h = hash(id);
  if (h < threshold) return 0.0;
  vec2 c = vec2(hash(id + 3.11), hash(id + 7.73)) * 0.66 + 0.17;
  float d = length(f - c);
  return smoothstep(0.075, 0.0, d) * (0.35 + 0.65 * hash(id + 1.37));
}

void main() {
  // 这张图的 uv 直接就是经纬度：横着是经度、竖着是纬度。
  float lon = vUv.x;
  float lat = vUv.y;
  vec3 col = vec3(0.0);

  // ---- 银河 ----
  // 沿纬度的淡带。碎屑用平滑噪声、叠两个尺度，才有云气和暗尘的感觉。
  float bandLat = lat - 0.44 + sin(lon * 6.28318) * 0.05 + sin(lon * 18.0) * 0.012;
  float band = exp(-bandLat * bandLat * 900.0);
  float cloud = valueNoise(vec2(lon, lat) * 26.0);
  float cloud2 = valueNoise(vec2(lon, lat) * 70.0);
  float dust = cloud * 0.65 + cloud2 * 0.35;
  col += vec3(0.30, 0.31, 0.44) * band * (0.09 + dust * 0.30);

  // ---- 星空 ----
  vec2 sky = vec2(lon, lat);
  float s = 0.0;
  s += starLayer(sky, 120.0, 0.955) * 0.85;
  s += starLayer(sky + 0.37, 220.0, 0.940) * 0.55;
  s += starLayer(sky + 0.71, 400.0, 0.920) * 0.32;
  col += vec3(0.80, 0.86, 1.0) * s * 0.52;

  frag = vec4(col, 1.0);
}`;

    // -----------------------------------------------------------------------
    // 背景：烘焙好的天空 + 屏幕空间的渐变和光晕
    // -----------------------------------------------------------------------
    // 原来是纯色 clear，整块屏幕一个色，前后没有差别，看着就是块板子。
    // 现在中间偏暖偏亮、四周沉进黑里，再叠三团固定的光晕——
    // 等于给晶体堆垫了一层「光是从这边来的」的底，空间才有深度。
    const BG_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
uniform float uAspect;
uniform float uTanHalfFov;
out vec2 vUv;
out vec3 vRay;
void main() {
  vUv = aPos * 0.5 + 0.5;
  // 每个像素对应一条从相机射出去的视线。星空要按这条线的方向去天上取，
  // 不能按屏幕坐标——那样背景就成了一张贴在镜头上的纸。
  vRay = vec3(aPos.x * uAspect * uTanHalfFov, aPos.y * uTanHalfFov, 1.0);
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

    const BG_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in vec3 vRay;

uniform float uAspect;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec3 uForward;
uniform sampler2D uSky;

out vec4 frag;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// 平滑的值噪声。原来银河的碎屑直接用 floor 的哈希，格子内部是常数，
// 高分屏上一格就两三个像素，看着就是一片马赛克。这里在格子角点之间插值，
// 才有云雾感。
float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash(i);
  float b = hash(i + vec2(1.0, 0.0));
  float c = hash(i + vec2(0.0, 1.0));
  float d = hash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// 一个软光斑。远处那几盏看不见的灯全靠它撑场面——
// 没有它们，暗场就只是一块黑布，有的只是黑，不是深。
float glow(vec2 p, vec2 c, float r) {
  vec2 d = p - c;
  return exp(-dot(d, d) / (r * r));
}

// 一层星。把天球切格子，每格最多一颗，位置和亮度都是格子坐标的哈希。
// 三层叠起来就有远有近：大格子稀疏而亮，小格子密而暗。
float starLayer(vec2 uv, float scale, float threshold) {
  vec2 p = uv * scale;
  vec2 id = floor(p);
  vec2 f = fract(p);
  float h = hash(id);
  if (h < threshold) return 0.0;
  vec2 c = vec2(hash(id + 3.11), hash(id + 7.73)) * 0.66 + 0.17;
  float d = length(f - c);
  return smoothstep(0.075, 0.0, d) * (0.35 + 0.65 * hash(id + 1.37));
}

void main() {
  // 把像素的视线转到天球坐标：u 是经度、v 是纬度。
  // 所以转头的时候星星按透视走，而不是整体平移——这是「真的在天上」和
  // 「贴了张纸在镜头上」的分界线。
  vec3 dir = normalize(uRight * vRay.x + uUp * vRay.y + uForward * vRay.z);
  float lon = atan(dir.x, dir.z) * 0.15915494 + 0.5;
  float lat = asin(clamp(dir.y, -1.0, 1.0)) * 0.31830989 + 0.5;

  // 银河和三层星是提前烘好的一张经纬图，这里只采一次。
  // 原来这部分每像素要算两次平滑噪声、三次星层，三四十次 sin，
  // 两百多万像素叠起来就是每帧近亿次三角函数——整帧最贵的一步。
  vec3 col = texture(uSky, vec2(lon, lat)).rgb;

  vec2 p = (vUv - vec2(0.5)) * vec2(uAspect, 1.0);
  float d = length(p);

  vec3 inner = vec3(0.052, 0.036, 0.024);
  vec3 mid   = vec3(0.013, 0.011, 0.009);
  vec3 outer = vec3(0.004, 0.004, 0.005);

  vec3 base = mix(inner, mid, smoothstep(0.0, 0.58, d));
  base = mix(base, outer, smoothstep(0.46, 1.05, d));
  col += base;

  // 三团光晕，位置固定、加色叠加。半径收小强度留着——
  // 要的是「一小块烧起来的地方」，不是满屏雾霾。
  col += vec3(1.00, 0.61, 0.24) * 0.28 * glow(p, vec2(-0.42, 0.10), 0.19);
  col += vec3(1.00, 0.56, 0.21) * 0.17 * glow(p, vec2(0.40, -0.14), 0.16);
  col += vec3(0.96, 0.52, 0.19) * 0.10 * glow(p, vec2(0.10, 0.38), 0.26);

  // 静态细噪声，专治暗部色带。每帧变化会闪，所以只跟 uv 有关。
  float n = hash(floor(vUv * vec2(900.0, 500.0)));
  col += (n - 0.5) * 0.007;

  frag = vec4(col, 1.0);
}`;

    // -----------------------------------------------------------------------
    // 后处理：泛光
    // -----------------------------------------------------------------------
    // 参考图里亮的碎片是「发光」的，边缘有柔和的溢出。
    // 光靠材质做不到——必须在整张画面之后再过一遍：把超过阈值的亮度
    // 抽出来糊一糊，再叠回去。这就是 bloom。
    const POST_FS = `#version 300 es
precision highp float;

in vec2 vUv;

uniform sampler2D uScene;
uniform vec2 uTexel;

out vec4 frag;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
  // 只算泛光，输出到半分辨率的纹理上。base 不进这里。
  //
  // 5x5 高斯采样，采样点按像素位置抖一下。
  // 不抖的话，间距正好是整数倍纹素，亮的地方会浮出一层规整的方块——
  // 那些「光点旁边的马赛克」就是它。抖动把格子打散成细噪点，眼睛就看不出来了。
  //
  // 原来在全分辨率上做 7x7：每像素 49 次纹理采样，2 倍屏下一帧三亿多次，
  // 是整个场景里最贵的一步。收到 5x5（25 次）还不够——
  // 现在整个搬到半分辨率上算，像素只有四分之一，等于再省四分之三。
  // 模糊本来就是低频的东西，半分辨率完全看不出来。
  float jitter = hash(vUv * 917.0) - 0.5;
  vec3 bloom = vec3(0.0);
  float wsum = 0.0;
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      vec2 g = vec2(float(i), float(j)) + jitter;
      float falloff = exp(-dot(g, g) / 3.4);
      // 半分辨率的纹素是全分辨率的 2 倍，所以步长也翻倍，模糊半径才跟原来一样
      vec3 s = texture(uScene, vUv + g * uTexel * 24.0).rgb;
      float lum = dot(s, vec3(0.299, 0.587, 0.114));
      bloom += s * smoothstep(0.40, 0.86, lum) * falloff;
      wsum += falloff;
    }
  }
  bloom /= max(wsum, 0.001);

  frag = vec4(bloom, 1.0);
}`;

    const COMPOSITE_FS = `#version 300 es
precision highp float;

in vec2 vUv;

uniform sampler2D uScene;
uniform sampler2D uBloom;

out vec4 frag;

void main() {
  vec3 base = texture(uScene, vUv).rgb;
  // 半分辨率的泛光纹理放回来，线性插值自动当掉了放大带来的锯齿
  vec3 bloom = texture(uBloom, vUv).rgb;
  frag = vec4(base + bloom * 0.55, 1.0);
}`;

    function compile(gl, type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error(`着色器编译失败：${log}`);
      }
      return shader;
    }

    function link(gl, vsSource, fsSource) {
      const program = gl.createProgram();
      const vs = compile(gl, gl.VERTEX_SHADER, vsSource);
      const fs = compile(gl, gl.FRAGMENT_SHADER, fsSource);
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(program);
        gl.deleteProgram(program);
        throw new Error(`着色器链接失败：${log}`);
      }
      return program;
    }

    // -----------------------------------------------------------------------
    // 渲染器
    // -----------------------------------------------------------------------
    function createRenderer(canvas) {
      // antialias 关掉：场景是画在离屏 FBO 上的，这个选项只对默认帧缓冲生效，
      // 对我们一点用没有，白白让驱动多分配一块多重采样缓冲。
      const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
      if (!gl) throw new Error('这个浏览器不支持 WebGL2');
      const gpuName = readGpuName(gl);
      // 烘焙这类「画一次就完」的步骤失败时，不抛错把整个渲染器带崩，
      // 把原因记在这里，界面上能看到是哪一步出了问题。
      let rendererError = null;

      const dotProgram = link(gl, DOT_VS, DOT_FS);
      const bgProgram = link(gl, BG_VS, BG_FS);
      const blurProgram = link(gl, BG_VS, POST_FS);
      const compositeProgram = link(gl, BG_VS, COMPOSITE_FS);
      const lineProgram = link(gl, LINE_VS, LINE_FS);

      // 光点用的四边形，六个顶点两个三角形
      const quadVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
      gl.bufferData(gl.ARRAY_BUFFER, DOT_QUAD, gl.STATIC_DRAW);

      // 实例缓冲：一个记忆一个点，留足余量
      const instanceData = new Float32Array(16384 * DOT_STRIDE);
      const instanceVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
      gl.bufferData(gl.ARRAY_BUFFER, instanceData.byteLength, gl.DYNAMIC_DRAW);

      const lineVbo = gl.createBuffer();
      let lineData = new Float32Array(8192 * 7);

      // 全屏三角形：背景和泛光都用它铺满屏幕
      const bgBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bgBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      const bgVao = gl.createVertexArray();
      gl.bindVertexArray(bgVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, bgBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

      // 离屏画布：场景先画到这张纹理上，最后叠一层泛光再上屏
      const sceneTex = gl.createTexture();
      const sceneFbo = gl.createFramebuffer();
      const depthRb = gl.createRenderbuffer();
      let sceneW = 0;
      let sceneH = 0;

      const ensureScene = (w, h) => {
        if (sceneW === w && sceneH === h) return;
        sceneW = w;
        sceneH = h;
        gl.bindTexture(gl.TEXTURE_2D, sceneTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sceneTex, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      };

      // 泛光用的半分辨率画布。模糊是低频的东西，在半分辨率上算完全够用，
      // 像素只有四分之一，采样次数不变但总开销砍掉四分之三。
      const bloomTex = gl.createTexture();
      const bloomFbo = gl.createFramebuffer();
      let bloomW = 0;
      let bloomH = 0;

      const ensureBloom = (w, h) => {
        if (bloomW === w && bloomH === h) return;
        bloomW = w;
        bloomH = h;
        gl.bindTexture(gl.TEXTURE_2D, bloomTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, bloomFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bloomTex, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      };

      // 天空：整个天球的银河和星星，烘成一张经纬图，开场一次，之后每帧只采样。
      const skyTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, skyTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, SKY_W, SKY_H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      // 经度方向要能绕回去，不然转到接缝处会有一条硬线
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      const skyFbo = gl.createFramebuffer();

      const bakeSky = () => {
        const program = link(gl, SKY_VS, SKY_FS);
        gl.useProgram(program);
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.BLEND);
        // 烘焙之前把纹理从采样槽上解下来，否则同一张纹理既当输出又当采样，
        // WebGL 会当成反馈循环，画出来的东西是未定义的。
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, skyFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, skyTex, 0);
        gl.viewport(0, 0, SKY_W, SKY_H);
        gl.bindVertexArray(bgVao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindVertexArray(null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteProgram(program);
      };
      bakeSky();

      return {
        gl,
        dotProgram,
        bgProgram,
        blurProgram,
        compositeProgram,
        lineProgram,
        quadVbo,
        instanceVbo,
        lineVbo,
        bgVao,
        sceneTex,
        sceneFbo,
        skyTex,
        bloomTex,
        bloomFbo,
        gpuName,
        get error() {
          return rendererError;
        },
        ensureScene,
        ensureBloom,
        dotLoc: {
          viewProj: gl.getUniformLocation(dotProgram, 'uViewProj'),
          cam: gl.getUniformLocation(dotProgram, 'uCam'),
        },
        bgLoc: {
          aspect: gl.getUniformLocation(bgProgram, 'uAspect'),
          tanHalfFov: gl.getUniformLocation(bgProgram, 'uTanHalfFov'),
          right: gl.getUniformLocation(bgProgram, 'uRight'),
          up: gl.getUniformLocation(bgProgram, 'uUp'),
          forward: gl.getUniformLocation(bgProgram, 'uForward'),
          sky: gl.getUniformLocation(bgProgram, 'uSky'),
        },
        blurLoc: {
          scene: gl.getUniformLocation(blurProgram, 'uScene'),
          texel: gl.getUniformLocation(blurProgram, 'uTexel'),
        },
        compositeLoc: {
          scene: gl.getUniformLocation(compositeProgram, 'uScene'),
          bloom: gl.getUniformLocation(compositeProgram, 'uBloom'),
        },
        lineLoc: {
          viewProj: gl.getUniformLocation(lineProgram, 'uViewProj'),
        },
        instanceData,
        get lineData() {
          return lineData;
        },
        ensureLineCapacity(floats) {
          if (lineData.length < floats) {
            lineData = new Float32Array(Math.ceil(floats * 1.5));
          }
        },
        dispose() {
          gl.deleteBuffer(quadVbo);
          gl.deleteBuffer(instanceVbo);
          gl.deleteBuffer(lineVbo);
          gl.deleteBuffer(bgBuffer);
          gl.deleteVertexArray(bgVao);
          gl.deleteProgram(dotProgram);
          gl.deleteProgram(bgProgram);
          gl.deleteProgram(blurProgram);
          gl.deleteProgram(compositeProgram);
          gl.deleteProgram(lineProgram);
        },
      };
    }

    // -----------------------------------------------------------------------
    // 组件
    // -----------------------------------------------------------------------
    /**
     * 一次性把布局算好。
     *
     * 原来力导向是每帧跑的，节点会从初始位置慢慢散开、收敛——这段时间里
     * 标签的投影每帧都在变，很容易看成「框不跟着动」。
     * 现在只在加载时跑几百轮，跑完就定死，之后谁也别动。
     */
    function layoutOnce(nodes, edges, iterations) {
      const count = nodes.length;
      for (let iter = 0; iter < iterations; iter += 1) {
        for (let i = 0; i < count; i += 1) {
          const a = nodes[i];
          for (let j = i + 1; j < count; j += 1) {
            const b = nodes[j];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dz = b.z - a.z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < 1) {
              dx = Math.random() - 0.5;
              dy = Math.random() - 0.5;
              dz = Math.random() - 0.5;
              d2 = 1;
            }
            const d = Math.sqrt(d2);
            const force = Math.min(26000 / d2, 2);
            const fx = (dx / d) * force;
            const fy = (dy / d) * force * 0.3;
            const fz = (dz / d) * force;
            a.vx -= fx;
            a.vy -= fy;
            a.vz -= fz;
            b.vx += fx;
            b.vy += fy;
            b.vz += fz;
          }
        }
        for (const edge of edges) {
          const dx = edge.b.x - edge.a.x;
          const dy = edge.b.y - edge.a.y;
          const dz = edge.b.z - edge.a.z;
          const d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
          const force = (d - 260) * 0.03 * (0.5 + edge.w);
          const fx = (dx / d) * force;
          const fy = (dy / d) * force;
          const fz = (dz / d) * force;
          edge.a.vx += fx;
          edge.a.vy += fy;
          edge.a.vz += fz;
          edge.b.vx -= fx;
          edge.b.vy -= fy;
          edge.b.vz -= fz;
        }
        for (const n of nodes) {
          n.vx -= n.x * 0.0016;
          n.vy -= n.y * 0.0016;
          n.vz -= n.z * 0.0016;
          n.vx *= 0.88;
          n.vy *= 0.88;
          n.vz *= 0.88;
          const speed = Math.hypot(n.vx, n.vy, n.vz);
          if (speed > 5) {
            const k = 5 / speed;
            n.vx *= k;
            n.vy *= k;
            n.vz *= k;
          }
          n.x += n.vx;
          n.y += n.vy;
          n.z += n.vz;
          const dist = Math.hypot(n.x, n.y, n.z);
          if (dist > 1250) {
            const k = 1250 / dist;
            n.x *= k;
            n.y *= k;
            n.z *= k;
          }
          if (n.y > 340) n.y = 340 - (n.y - 340) * 0.25;
          if (n.y < -340) n.y = -340 + (-n.y - 340) * 0.25;
        }
      }
      for (const n of nodes) {
        n.vx = 0;
        n.vy = 0;
        n.vz = 0;
      }
    }

    // -----------------------------------------------------------------------
    // 观察窗面板：准心选中一颗点之后，右侧固定展开这张卡片
    // -----------------------------------------------------------------------
    // 面板用纯 DOM 拼，不走 React —— 两个原因：
    //   1. 渲染循环每帧 setState 会一路重渲染到卡死；
    //   2. 预览页的 React 替身不支持重渲染（setState 只改值不重绘），
    //      走 state 的话截图验证不了面板，只能靠脑补。
    const KIND_LABELS = {
      fact: '事实',
      preference: '偏好',
      agreement: '约定',
      event: '事件',
      skill: '技能',
    };

    const KIND_TINTS = {
      fact: '#dfe9ff',
      preference: '#ff9ec8',
      agreement: '#ffcf7a',
      event: '#96c8ff',
      skill: '#ffdc96',
    };

    /** 面板外壳。放成常量，createElement 时一次性写进 cssText。 */
    const PANEL_CSS = [
      'position:absolute',
      'right:22px',
      'top:20px',
      'width:378px',
      'max-height:calc(100% - 40px)',
      'overflow-y:auto',
      'overscroll-behavior:contain',
      'padding:16px 17px 18px',
      'border-radius:12px',
      // backdrop-filter 去掉了：它要对卡片背后那块画面做实时磨砂，
      // 开着卡片的时候每帧都要重算一遍，集显上白烧。背景本来就不透明度 94%，
      // 拿去之后几乎看不出差别。
      'background:linear-gradient(158deg,rgba(29,26,21,0.97) 0%,rgba(15,14,12,0.985) 60%,rgba(9,9,8,0.99) 100%)',
      'border:1px solid rgba(190,150,86,0.30)',
      'box-shadow:0 0 0 1px rgba(8,7,6,0.6),0 0 30px rgba(150,110,50,0.10),0 18px 48px rgba(0,0,0,0.72)',
      'color:#e4dece',
      'font-size:13px',
      'line-height:1.7',
      'letter-spacing:0.2px',
      'display:none',
      'z-index:6',
      'scrollbar-width:thin',
      // 宿主是 pointer-events:none，卡片自己要把鼠标事件收回来，不然滚不动
      'pointer-events:auto',
    ].join(';');

    function makeEl(tag, css, text) {
      const node = document.createElement(tag);
      if (css) node.style.cssText = css;
      if (text !== undefined && text !== null) node.textContent = String(text);
      return node;
    }

    /** 时间戳（毫秒或 ISO）→ 2026-11-11 16:00。拿不到就直说，别编。 */
    function formatMoment(value) {
      if (value === null || value === undefined || value === '') return '未记录';
      const ms = typeof value === 'number' ? value : Date.parse(String(value));
      if (!Number.isFinite(ms)) return String(value);
      const date = new Date(ms);
      if (Number.isNaN(date.getTime())) return String(value);
      const pad = (v) => String(v).padStart(2, '0');
      return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
    }

    /**
     * 把一颗记忆画成卡片。node 为空就是收起。
     * edges 传整张图的边，这里自己筛出跟这颗点相连的部分。
     */
    function renderMemoryPanel(box, node, edges) {
      if (!box) return;
      box.textContent = '';
      if (!node) {
        box.style.display = 'none';
        return;
      }
      const selfId = String(node.id);
      const tint = KIND_TINTS[node.kind] || KIND_TINTS.fact;
      const related = (edges || [])
        .filter((edge) => String(edge.a.id) === selfId || String(edge.b.id) === selfId)
        .sort((a, b) => (Number(b.w) || 0) - (Number(a.w) || 0));

      // ---- 头部：类型 / 重要度 / 连线数 ----
      const head = makeEl('div', 'display:flex;align-items:center;gap:8px;');
      head.appendChild(
        makeEl(
          'span',
          `font-size:11px;letter-spacing:1.6px;padding:2px 9px;border-radius:999px;border:1px solid ${tint}66;color:${tint};background:rgba(255,255,255,0.03);`,
          KIND_LABELS[node.kind] || node.kind || '记忆',
        ),
      );
      const importance = Number(node.importance);
      head.appendChild(
        makeEl(
          'span',
          'font-size:10.5px;letter-spacing:0.6px;color:#8b8272;',
          `重要度 ${Number.isFinite(importance) ? importance.toFixed(2) : '—'}`,
        ),
      );
      head.appendChild(makeEl('span', 'flex:1;'));
      head.appendChild(
        makeEl('span', 'font-size:10.5px;letter-spacing:0.6px;color:#6d6557;', `${related.length} 条连线`),
      );
      box.appendChild(head);

      box.appendChild(
        makeEl(
          'div',
          'height:1px;margin:12px 0 13px;background:linear-gradient(90deg,rgba(190,150,86,0.42),rgba(190,150,86,0.02));',
        ),
      );

      // ---- 原话：全文，不截断 ----
      box.appendChild(
        makeEl(
          'div',
          'font-size:13.5px;line-height:1.88;color:#e6dfcf;white-space:pre-wrap;word-break:break-word;',
          node.text,
        ),
      );

      // ---- 元信息 ----
      const meta = makeEl(
        'div',
        'margin-top:15px;display:grid;grid-template-columns:38px 1fr;gap:4px 8px;font-size:11.5px;line-height:1.65;',
      );
      const rows = [
        ['时间', formatMoment(node.recordedAt ?? node.occurredAt)],
        ['编号', String(node.id ?? '—')],
        ['度数', String(related.length)],
      ];
      for (const [key, value] of rows) {
        meta.appendChild(makeEl('span', 'color:#6d6557;letter-spacing:0.6px;', key));
        meta.appendChild(makeEl('span', 'color:#b3a892;word-break:break-all;', value));
      }
      box.appendChild(meta);

      // ---- 实体 ----
      const entities = Array.isArray(node.entities) ? node.entities : [];
      if (entities.length) {
        box.appendChild(makeEl('div', 'margin-top:15px;font-size:10px;letter-spacing:2px;color:#6d6557;', '命中的实体'));
        const chips = makeEl('div', 'margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;');
        for (const entity of entities) {
          chips.appendChild(
            makeEl(
              'span',
              'font-size:11px;padding:2px 8px;border-radius:6px;background:rgba(120,160,230,0.07);border:1px solid rgba(120,160,230,0.17);color:#9db4d8;',
              entity,
            ),
          );
        }
        box.appendChild(chips);
      }

      // ---- 连线：每条都说清楚经由什么连上的 ----
      if (related.length) {
        box.appendChild(makeEl('div', 'margin-top:16px;font-size:10px;letter-spacing:2px;color:#6d6557;', '连到谁'));
        const list = makeEl('div', 'margin-top:9px;display:flex;flex-direction:column;gap:8px;');
        for (const rel of related) {
          const other = String(rel.a.id) === selfId ? rel.b : rel.a;
          const item = makeEl(
            'div',
            'padding:9px 10px;border-radius:8px;background:rgba(32,28,22,0.72);border:1px solid rgba(170,140,86,0.15);',
          );
          const line = makeEl('div', 'display:flex;align-items:baseline;gap:6px;font-size:10.5px;color:#a28a5c;');
          const via = Array.isArray(rel.via) && rel.via.length ? rel.via.join('」「') : '—';
          line.appendChild(makeEl('span', 'letter-spacing:0.3px;', `经由「${via}」`));
          line.appendChild(makeEl('span', 'flex:1;'));
          line.appendChild(
            makeEl('span', 'color:#c9a86a;font-variant-numeric:tabular-nums;', `强度 ${(Number(rel.w) || 0).toFixed(2)}`),
          );
          item.appendChild(line);
          const snippet = String(other.text ?? '').replace(/\s+/g, ' ').trim();
          item.appendChild(
            makeEl(
              'div',
              'margin-top:5px;font-size:12px;line-height:1.7;color:#c2b8a3;',
              snippet.length > 68 ? `${snippet.slice(0, 68)}…` : snippet,
            ),
          );
          list.appendChild(item);
        }
        box.appendChild(list);
      }

      // ---- 脚注 ----
      box.appendChild(
        makeEl(
          'div',
          'margin-top:16px;padding-top:10px;border-top:1px solid rgba(120,100,64,0.16);font-size:10.5px;line-height:1.7;color:#625b4e;',
          '点空白处或按 Esc 收起 · 指针锁着的时候 Alt 解锁才能滚动这张卡',
        ),
      );

      box.style.display = 'block';
      box.scrollTop = 0;
    }

    function MemoryGraphOverlay() {
      const canvasRef = React.useRef(null);
      // 面板挂在一块空宿主上，容器和内容都由渲染循环自己造。
      // 交给 React 管 style 的话，任何一次重渲染都可能把 display 打回去。
      const panelHostRef = React.useRef(null);
      const panelRef = React.useRef(null);
      const crossRef = React.useRef(null);
      const fpsRef = React.useRef(null);
      const gpuRef = React.useRef(null);
      const stateRef = React.useRef(null);
      const lastMouseRef = React.useRef(null);
      const lastTouchRef = React.useRef(null);

      const [open, setOpen] = React.useState(false);
      const [status, setStatus] = React.useState('idle');
      const [failure, setFailure] = React.useState(null);
      const [pointerLocked, setPointerLocked] = React.useState(false);
      // 移速倍率。滚轮调它，界面底部会显示出来。
      const [speedScale, setSpeedScale] = React.useState(1);

      React.useEffect(() => {
        if (!open) return undefined;
        const onChange = () => {
          const locked = document.pointerLockElement === canvasRef.current;
          setPointerLocked(locked);
          const canvas = canvasRef.current;
          // 锁住的时候光标由准心代替；没锁就留个正常光标，不然找不到鼠标。
          if (canvas) canvas.style.cursor = locked ? 'none' : 'default';
          // 锁上的头几帧 movement 是假数据，扔了，否则画面会猛甩一下。
          const S = stateRef.current;
          if (S && locked) {
            S.lockGuard = 3;
            lastMouseRef.current = null;
          }
        };
        document.addEventListener('pointerlockchange', onChange);
        return () => document.removeEventListener('pointerlockchange', onChange);
      }, [open]);

      const [sensitivity, setSensitivity] = React.useState(() => {
        try {
          const saved = Number(localStorage.getItem('dsh-memory-look-sensitivity'));
          return Number.isFinite(saved) && saved > 0 ? saved : 1;
        } catch {
          return 1;
        }
      });
      const sensRef = React.useRef(sensitivity);

      React.useEffect(() => {
        sensRef.current = sensitivity;
        try {
          localStorage.setItem('dsh-memory-look-sensitivity', String(sensitivity));
        } catch {
          // 隐私模式存不了
        }
      }, [sensitivity]);

      // 极淡的颗粒层，压掉数字画面的塑料感
      const grainUrl = React.useMemo(() => {
        try {
          const c = document.createElement('canvas');
          c.width = 140;
          c.height = 140;
          const g = c.getContext('2d');
          const img = g.createImageData(140, 140);
          for (let i = 0; i < img.data.length; i += 4) {
            const v = 108 + Math.random() * 142;
            img.data[i] = v;
            img.data[i + 1] = v;
            img.data[i + 2] = v;
            img.data[i + 3] = 32;
          }
          g.putImageData(img, 0, 0);
          return c.toDataURL();
        } catch {
          return null;
        }
      }, []);

      // ---- 数据 -----------------------------------------------------------
      React.useEffect(() => {
        if (!open) return undefined;
        let cancelled = false;
        setStatus('loading');
        fetch(DATA_URL, { cache: 'no-store' })
          .then((response) => {
            if (!response.ok) throw new Error(String(response.status));
            return response.json();
          })
          .then((payload) => {
            if (cancelled) return;
            const nodes = (payload.nodes || []).map((node, index) => {
              const angle = (index / Math.max(1, payload.nodes.length)) * Math.PI * 2;
              const radius = 280 + Math.random() * 160;
              return {
                ...node,
                x: Math.cos(angle) * radius,
                y: (Math.random() - 0.5) * 300,
                z: Math.sin(angle) * radius,
                vx: 0,
                vy: 0,
                vz: 0,
                style: dotStyle(node.importance, node.kind),
              };
            });
            // 按实际数据的范围归一化，让亮度真的用得满 0~1 这一段。
            let lo = Infinity;
            let hi = -Infinity;
            for (const n of nodes) {
              const v = Number(n.importance) || 0;
              if (v < lo) lo = v;
              if (v > hi) hi = v;
            }
            const span = hi - lo || 1;
            for (const n of nodes) {
              const v = Number(n.importance) || 0;
              n.style = dotStyle((v - lo) / span, n.kind);
            }

            // 先建边（力导向要用它），再布好局，最后交给渲染循环。
            // 250 轮大概一两百毫秒，加载时无感。
            const byId2 = new Map(nodes.map((node) => [node.id, node]));
            const edges = (payload.edges || [])
              .map((edge) => ({ ...edge, a: byId2.get(edge.s), b: byId2.get(edge.t) }))
              .filter((edge) => edge.a && edge.b);
            // 迭代次数不能太高：这是 O(n²)，370 个点跑 250 轮要好几秒，
            // 加载时会明显卡一下。90 轮已经足够散开。
            layoutOnce(nodes, edges, 90);

            stateRef.current = {
              nodes,
              edges,
              stats: payload.stats || {},
              cam: { x: 0, y: 0, z: -1150, yaw: 0, pitch: 0 },
              keys: new Set(),
              pinch: null,
              speedScale: 1,
              // 准心当前锁着谁（渲染循环每帧写），以及观察窗展开的那颗（点击决定）
              aim: null,
              selectedId: null,
              // 从按下那一刻起累计挪了多少像素，松手时判断是点选还是转视角
              dragMoved: 0,
              // 刚锁定指针时吞掉几次移动，见 pointerlockchange
              lockGuard: 0,
            };
            setStatus('ready');
          })
          .catch((error) => {
            if (cancelled) return;
            setStatus('error');
            setFailure(`加载记忆数据失败：${String(error)}`);
          });
        return () => {
          cancelled = true;
        };
      }, [open]);

      // ---- WebGL + 渲染循环 ------------------------------------------------
      React.useEffect(() => {
        if (!open) return undefined;
        const canvas = canvasRef.current;
        if (!canvas) return undefined;

        let renderer;
        try {
          renderer = createRenderer(canvas);
          setFailure(renderer.error || null);
        } catch (error) {
          setFailure(String(error));
          return undefined;
        }

        const gl = renderer.gl;
        let raf = 0;

        // 帧率统计：每半秒刷一次底栏，直接改 DOM，不走 setState。
        let frameCount = 0;
        let fpsMark = performance.now();

        // 分辩率自适应。
        // 固定倍率怎么调都不对：设高了掉帧，设低了糊。干脆让它自己找——
        // 帧率不够就降一档，富余了就升回去，找的是「刚好够用的那一档」。
        // 0.6 是下限，再低星星就成一团了。
        let renderScale = Math.min(window.devicePixelRatio || 1, RENDER_SCALE);
        const MAX_SCALE = Math.min(window.devicePixelRatio || 1, RENDER_SCALE);
        const MIN_SCALE = Math.max(0.6, MAX_SCALE * 0.6);
        let lastAdjust = 0;

        // ---- 观察窗面板：自己造，不让 React 碰 ----
        // React 只在挂载时给这块宿主 div 写过 style，之后卡片增删都归这里。
        const host = panelHostRef.current;
        let panel = null;
        if (host) {
          panel = document.createElement('div');
          panel.style.cssText = PANEL_CSS;
          host.appendChild(panel);
          panelRef.current = panel;
        }

        const resize = () => {
          const rect = canvas.parentElement.getBoundingClientRect();
          canvas.width = Math.max(1, Math.floor(rect.width * renderScale));
          canvas.height = Math.max(1, Math.floor(rect.height * renderScale));
          canvas.style.width = `${rect.width}px`;
          canvas.style.height = `${rect.height}px`;
          // 实际渲染分辨率 + 显卡型号，跑不动的时候一眼看出问题在哪
          if (gpuRef.current) {
            gpuRef.current.textContent = `${canvas.width}×${canvas.height} · ${renderer.gpuName}`;
          }
        };
        resize();
        window.addEventListener('resize', resize);

        const step = () => {
          const S = stateRef.current;
          const W = canvas.width;
          const H = canvas.height;
          if (!S) {
            raf = requestAnimationFrame(step);
            return;
          }
          const cam = S.cam;
          const keys = S.keys;

          // 只留 W/S 沿视线前后走。鼠标管朝向，滚轮管移速，Shift 临时加速。
          // 原来还有 A/D 横移、空格升降，键太多反而找不准位置——点是那么小一粒，
          // 想凑近看就得能一寸一寸地推。
          const cyaw = Math.cos(cam.yaw);
          const syaw = Math.sin(cam.yaw);
          const cp = Math.cos(cam.pitch);
          const sp2 = Math.sin(cam.pitch);
          const fx = syaw * cp;
          const fy = sp2;
          const fz = cyaw * cp;

          const speedScale = S.speedScale || 1;
          const speed = 6 * speedScale * (keys.has('shift') ? 3.2 : 1);

          if (keys.has('w')) {
            cam.x += fx * speed;
            cam.y += fy * speed;
            cam.z += fz * speed;
          }
          if (keys.has('s')) {
            cam.x -= fx * speed;
            cam.y -= fy * speed;
            cam.z -= fz * speed;
          }
          // 横移只在水平面上走，不跟着 pitch。抬头的时候按 D 还是贴着地面往右挪，
          // 不然眼睛一低，横移就变成斜着往下掉，方向感全乱。
          if (keys.has('a')) {
            cam.x -= cyaw * speed;
            cam.z += syaw * speed;
          }
          if (keys.has('d')) {
            cam.x += cyaw * speed;
            cam.z -= syaw * speed;
          }

          // 方向键微调视角。鼠标拖不准的时候靠这个一寸一寸挪，按住 Shift 走快点。
          const turnStep = 0.013 * (keys.has('shift') ? 3 : 1);
          if (keys.has('arrowleft')) turnBy(-turnStep, 0);
          if (keys.has('arrowright')) turnBy(turnStep, 0);
          if (keys.has('arrowup')) turnBy(0, turnStep);
          if (keys.has('arrowdown')) turnBy(0, -turnStep);

          // 把人关在房间里，别飞出去看见一片虚空
          const LIMIT = ROOM_HALF - 90;
          cam.x = Math.max(-LIMIT, Math.min(LIMIT, cam.x));
          cam.y = Math.max(-LIMIT, Math.min(LIMIT, cam.y));
          cam.z = Math.max(-LIMIT, Math.min(LIMIT, cam.z));

          // 布局已经在加载时一次算完，这里不再每帧推。
          // 节点不动，投影就稳定，准心压在谁身上也就稳定。
          const nodes = S.nodes;
          const vp = viewProjection(cam, W / Math.max(1, H));

          const dpr2 = renderScale;
          const cssW = W / dpr2;
          const cssH = H / dpr2;
          const centerX = cssW * 0.5;
          const centerY = cssH * 0.5;

          // ---- 准心判定 ----
          // 屏幕正中钉一个十字，只认屏幕距离：7 个 CSS 像素以内算中。
          // 背后（cw <= 0）的一律不给点，不然准心会「穿透」过去点到身后那颗；
          // 范围里挤了好几个就取屏幕上最近的那个。
          //
          // 已经锁着的那颗放宽到 13 像素才松手（迟滞）。不这么做的话，准心压在
          // 边缘时会一帧命中一帧落空，准心自己就在那儿闪，看着像是画面在抖。
          const HIT_IN = 7;
          const HIT_OUT = 13;
          const inLimit = HIT_IN * HIT_IN;
          const outLimit = HIT_OUT * HIT_OUT;
          const previousAim = S.aim;
          let aim = null;
          let aimBest = Infinity;
          for (const node of nodes) {
            const cw = vp[3] * node.x + vp[7] * node.y + vp[11] * node.z + vp[15];
            if (cw <= 0.001) continue;
            const sx =
              ((vp[0] * node.x + vp[4] * node.y + vp[8] * node.z + vp[12]) / cw * 0.5 + 0.5) * cssW;
            const sy =
              (1 - ((vp[1] * node.x + vp[5] * node.y + vp[9] * node.z + vp[13]) / cw * 0.5 + 0.5)) *
              cssH;
            const dx = sx - centerX;
            const dy = sy - centerY;
            const d2 = dx * dx + dy * dy;
            const limit = node === previousAim ? outLimit : inLimit;
            if (d2 <= limit && d2 < aimBest) {
              aimBest = d2;
              aim = node;
            }
          }
          S.aim = aim;

          // 准心自己亮一下，「现在按下去有东西」这件事得有个反馈，
          // 不然只能靠数像素判断自己有没有对准。
          const cross = crossRef.current;
          if (cross) {
            const hot = aim !== null;
            if (cross.__hot !== hot) {
              cross.__hot = hot;
              cross.style.color = hot ? 'rgba(255,214,140,0.95)' : 'rgba(216,208,190,0.44)';
              cross.style.filter = hot ? 'drop-shadow(0 0 7px rgba(255,184,84,0.85))' : 'none';
              cross.style.transform = hot ? 'scale(1.22)' : 'scale(1)';
            }
          }

          // ---- 实例数据 ----
          const inst = renderer.instanceData;
          const stride = DOT_STRIDE;
          const selectedId = S.selectedId;
          let visible = 0;
          for (const node of nodes) {
            if ((visible + 1) * stride > inst.length) break;
            const base = visible * stride;
            // 选中的那颗提亮加个号，一眼看得出来观察窗在看谁。
            const isSelected = selectedId !== null && String(node.id) === selectedId;
            inst[base] = node.x;
            inst[base + 1] = node.y;
            inst[base + 2] = node.z;
            inst[base + 3] = node.style.color[0];
            inst[base + 4] = node.style.color[1];
            inst[base + 5] = node.style.color[2];
            inst[base + 6] = node.style.brightness * (isSelected ? 1.45 : 1);
            inst[base + 7] = node.style.size + (isSelected ? 2.4 : 0);
            inst[base + 8] = 0;
            visible += 1;
          }

          // ---- 线段：网格 + 连线 ----
          renderer.ensureLineCapacity(7000 * 14);
          const lineData = renderer.lineData;
          let lp = 0;
          const pushSeg = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
            if (lp + 14 > lineData.length) return;
            lineData[lp] = x1;
            lineData[lp + 1] = y1;
            lineData[lp + 2] = z1;
            lineData[lp + 3] = r;
            lineData[lp + 4] = g;
            lineData[lp + 5] = b;
            lineData[lp + 6] = a;
            lineData[lp + 7] = x2;
            lineData[lp + 8] = y2;
            lineData[lp + 9] = z2;
            lineData[lp + 10] = r;
            lineData[lp + 11] = g;
            lineData[lp + 12] = b;
            lineData[lp + 13] = a;
            lp += 14;
          };

          // 房间网格。原来是一套亮蓝色，等于给整个画面罩一张 CAD 图，
          // 晶体全被它压住。参考图里根本没有这种参照物——空间是靠雾和深浅讲的。
          // 所以压到几乎看不见，并且按距离继续淡出。
          const CELL = ROOM_CELL;
          const R = ROOM_HALF;
          const GR = 0.30;
          const GG = 0.235;
          const GB = 0.175;

          const distFade = (x, y, z) => {
            const d = Math.hypot(x - cam.x, y - cam.y, z - cam.z);
            const f = 1 - d / 15000;
            return f <= 0 ? 0 : f * f;
          };

          const pushGrid = (x1, y1, z1, x2, y2, z2) => {
            const fade = distFade((x1 + x2) * 0.5, (y1 + y2) * 0.5, (z1 + z2) * 0.5);
            if (fade < 0.012) return;
            pushSeg(x1, y1, z1, x2, y2, z2, GR, GG, GB, 0.085 * fade);
          };
          for (let i = -R; i <= R; i += CELL) {
            // 左右两堵墙
            pushGrid(-R, i, -R, -R, i, R);
            pushGrid(-R, -R, i, -R, R, i);
            pushGrid(R, i, -R, R, i, R);
            pushGrid(R, -R, i, R, R, i);
            // 前后两堵墙
            pushGrid(-R, i, -R, R, i, -R);
            pushGrid(i, -R, -R, i, R, -R);
            pushGrid(-R, i, R, R, i, R);
            pushGrid(i, -R, R, i, R, R);
            // 地板和天花板
            pushGrid(-R, -R, i, R, -R, i);
            pushGrid(i, -R, -R, i, -R, R);
            pushGrid(-R, R, i, R, R, i);
            pushGrid(i, R, -R, i, R, R);
          }

          // 十二条棱也一起压暗，但比格线稍亮，留着认边界。
          const CR = 0.34;
          const CG = 0.27;
          const CB = 0.20;
          const pushEdge = (x1, y1, z1, x2, y2, z2) => {
            const fade = distFade((x1 + x2) * 0.5, (y1 + y2) * 0.5, (z1 + z2) * 0.5);
            if (fade < 0.012) return;
            pushSeg(x1, y1, z1, x2, y2, z2, CR, CG, CB, 0.22 * fade);
          };
          pushEdge(-R, -R, -R, R, -R, -R);
          pushEdge(R, -R, -R, R, -R, R);
          pushEdge(R, -R, R, -R, -R, R);
          pushEdge(-R, -R, R, -R, -R, -R);
          pushEdge(-R, R, -R, R, R, -R);
          pushEdge(R, R, -R, R, R, R);
          pushEdge(R, R, R, -R, R, R);
          pushEdge(-R, R, R, -R, R, -R);
          pushEdge(-R, -R, -R, -R, R, -R);
          pushEdge(R, -R, -R, R, R, -R);
          pushEdge(R, -R, R, R, R, R);
          pushEdge(-R, -R, R, -R, R, R);

          // 网格到这里为止。后面是晶体之间的连线，两者要分开画：
          // 网格是参照物，不该被任何东西挡住；连线是真的连接，该被晶体挡。
          const gridVertexEnd = lp / 7;

          for (const edge of S.edges) {
            // 连线平时一律不画。整张图画在离屏 FBO 上、没开多重采样，
            // 1px 的细线一转动就在像素之间跳，满屏七百多条一起跳就是一片沙沙的闪，
            // 光点根本没法对准。所以只有观察窗展开某颗的时候才画它那一圈。
            const hot =
              selectedId !== null &&
              (String(edge.a.id) === selectedId || String(edge.b.id) === selectedId);
            if (!hot) continue;
            {
              // alpha 跟着 w 走：w 大致 0.15~1.0，除以 0.9 归一化。
              const strength = Math.max(0, Math.min(1, (Number(edge.w) || 0) / 0.9));
              const alpha = 0.20 + 0.55 * strength;

              // 同一根线画三遍、沿垂直方向各偏一个屏幕像素，装作加粗。
              // gl.LINES 的线宽在多数驱动上锁死 1px，改不了。
              const dx = edge.b.x - edge.a.x;
              const dy = edge.b.y - edge.a.y;
              const dz = edge.b.z - edge.a.z;
              const span = Math.hypot(dx, dy, dz);
              const mx = (edge.a.x + edge.b.x) * 0.5 - cam.x;
              const my = (edge.a.y + edge.b.y) * 0.5 - cam.y;
              const mz = (edge.a.z + edge.b.z) * 0.5 - cam.z;
              const dist = Math.hypot(mx, my, mz) || 1;
              // 视线方向 × 边方向 = 屏幕上的垂直方向
              const ox = dy * (mz / dist) - dz * (my / dist);
              const oy = dz * (mx / dist) - dx * (mz / dist);
              const oz = dx * (my / dist) - dy * (mx / dist);
              const ol = Math.hypot(ox, oy, oz);
              if (ol < 1e-4 || span < 1e-3) {
                pushSeg(edge.a.x, edge.a.y, edge.a.z, edge.b.x, edge.b.y, edge.b.z, 1.0, 0.83, 0.44, alpha);
              } else {
                // 62° 竖直视角下，1 个 CSS 像素约等于 dist * 0.0017 世界单位
                const step = (dist * 0.0017) / ol;
                for (let k = -1; k <= 1; k += 1) {
                  const off = step * k;
                  pushSeg(
                    edge.a.x + ox * off,
                    edge.a.y + oy * off,
                    edge.a.z + oz * off,
                    edge.b.x + ox * off,
                    edge.b.y + oy * off,
                    edge.b.z + oz * off,
                    1.0,
                    0.83,
                    0.44,
                    alpha,
                  );
                }
              }
            }
          }
          const edgeVertexCount = lp / 7 - gridVertexEnd;

          // ---- 绘制 ----
          gl.viewport(0, 0, W, H);
          renderer.ensureScene(W, H);
          gl.bindFramebuffer(gl.FRAMEBUFFER, renderer.sceneFbo);
          gl.clearColor(0.006, 0.006, 0.006, 1);
          gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
          gl.enable(gl.DEPTH_TEST);
          gl.disable(gl.CULL_FACE);

          // ---- 第零层：背景 ----
          // 一张全屏渐变铺掉 clear 的纯色。关深度、不写深度，纯粹当底。
          gl.disable(gl.DEPTH_TEST);
          gl.depthMask(false);
          gl.disable(gl.BLEND);
          gl.useProgram(renderer.bgProgram);
          gl.uniform1f(renderer.bgLoc.aspect, W / Math.max(1, H));

          // 相机的三根轴和半视场角，交给背景算天球方向。
          // 这样星空是「真的在天上」：转头时星点按透视滑过，不会像贴纸一样跟着窗口。
          const bcp = Math.cos(cam.pitch);
          const bsp = Math.sin(cam.pitch);
          const bfx = Math.sin(cam.yaw) * bcp;
          const bfy = bsp;
          const bfz = Math.cos(cam.yaw) * bcp;
          const brx = Math.cos(cam.yaw);
          const brz = -Math.sin(cam.yaw);
          const bux = bfy * brz - bfz * 0;
          const buy = bfz * brx - bfx * brz;
          const buz = bfx * 0 - bfy * brx;
          gl.uniform1f(renderer.bgLoc.tanHalfFov, Math.tan((31 * Math.PI) / 180));
          gl.uniform3f(renderer.bgLoc.right, brx, 0, brz);
          gl.uniform3f(renderer.bgLoc.up, bux, buy, buz);
          gl.uniform3f(renderer.bgLoc.forward, bfx, bfy, bfz);
          // 烘好的天空立方体贴图。0 号纹理留给后处理的场景，这里用 1 号。
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, renderer.skyTex);
          gl.uniform1i(renderer.bgLoc.sky, 1);
          gl.bindVertexArray(renderer.bgVao);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindVertexArray(null);

          // ---- 第一层：网格 ----
          // 关掉深度测试先画。网格是参照物，不该被晶体挡住，
          // 也不该因为相机退远一点就整片消失。
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.disable(gl.DEPTH_TEST);
          gl.depthMask(false);

          gl.useProgram(renderer.lineProgram);
          gl.uniformMatrix4fv(renderer.lineLoc.viewProj, false, vp);
          gl.bindBuffer(gl.ARRAY_BUFFER, renderer.lineVbo);
          gl.bufferData(gl.ARRAY_BUFFER, lineData.subarray(0, lp), gl.DYNAMIC_DRAW);
          gl.enableVertexAttribArray(0);
          gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
          gl.enableVertexAttribArray(1);
          gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
          // 上一帧画光点时把 1 号属性的 divisor 设成了 1（每个实例前进一次）。
          // 这个状态是全局的，不重置的话，画线时所有顶点都会去读「第 0 个顶点」
          // 的颜色——整层线全被染成第一个网格顶点的暗棕色，等于看不见。
          // 这就是为什么之前的连线怎么看怎么没有。
          gl.vertexAttribDivisor(0, 0);
          gl.vertexAttribDivisor(1, 0);
          gl.drawArrays(gl.LINES, 0, gridVertexEnd);

          // ---- 第二层：光点 ----
          // 加法混合，关深度。点之间互相叠加，密的地方自然变亮——
          // 这正好把「关系密集的区域」也画出来了，不用另外做。
          gl.disable(gl.DEPTH_TEST);
          gl.depthMask(false);
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.ONE, gl.ONE);
          gl.disable(gl.CULL_FACE);

          gl.useProgram(renderer.dotProgram);
          gl.uniformMatrix4fv(renderer.dotLoc.viewProj, false, vp);
          gl.uniform3f(renderer.dotLoc.cam, cam.x, cam.y, cam.z);

          gl.bindBuffer(gl.ARRAY_BUFFER, renderer.instanceVbo);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, inst.subarray(0, visible * stride));

          gl.bindBuffer(gl.ARRAY_BUFFER, renderer.quadVbo);
          gl.enableVertexAttribArray(0);
          gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
          gl.vertexAttribDivisor(0, 0);

          // 这里必须再绑一次实例缓冲：vertexAttribPointer 记的是「调用时绑着的」
          // 那个 buffer，上面为了四边形刚换成了 quadVbo，不换回来 1-4 号属性
          // 会全部去读那块只有 12 个数字的四边形数据。
          gl.bindBuffer(gl.ARRAY_BUFFER, renderer.instanceVbo);
          gl.enableVertexAttribArray(1);
          gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride * 4, 0);
          gl.vertexAttribDivisor(1, 1);
          gl.enableVertexAttribArray(2);
          gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride * 4, 12);
          gl.vertexAttribDivisor(2, 1);
          gl.enableVertexAttribArray(3);
          gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride * 4, 24);
          gl.vertexAttribDivisor(3, 1);
          gl.enableVertexAttribArray(4);
          gl.vertexAttribPointer(4, 1, gl.FLOAT, false, stride * 4, 28);
          gl.vertexAttribDivisor(4, 1);

          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, visible);
          gl.disable(gl.BLEND);

          // ---- 第三层：晶体之间的连线 ----
          // 这层要开深度测试：连线该被前面挡住的晶体遮住。
          if (edgeVertexCount > 0) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
            gl.depthMask(false);
            gl.useProgram(renderer.lineProgram);
            gl.uniformMatrix4fv(renderer.lineLoc.viewProj, false, vp);
            gl.bindBuffer(gl.ARRAY_BUFFER, renderer.lineVbo);
            gl.enableVertexAttribArray(0);
            gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
            gl.enableVertexAttribArray(1);
            gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
            // 同上：刚画完光点，divisor 还是 1，不清掉连线会全变成一个颜色。
            gl.vertexAttribDivisor(0, 0);
            gl.vertexAttribDivisor(1, 0);
            gl.drawArrays(gl.LINES, gridVertexEnd, edgeVertexCount);
            gl.depthMask(true);
            gl.disable(gl.BLEND);
          }

          // ---- 后处理：泛光 ----
          // 两步：先把亮部糊到一张半分辨率的纹理上，再把它叠回屏幕上。
          // 原来是一步在全分辨率上算 25 次采样，现在这一步的像素只有四分之一。
          gl.disable(gl.DEPTH_TEST);
          gl.depthMask(false);
          gl.disable(gl.BLEND);
          gl.disable(gl.CULL_FACE);

          const bloomW = Math.max(1, Math.floor(W / 2));
          const bloomH = Math.max(1, Math.floor(H / 2));
          renderer.ensureBloom(bloomW, bloomH);

          // 第一步：糊到半分辨率
          gl.bindFramebuffer(gl.FRAMEBUFFER, renderer.bloomFbo);
          gl.viewport(0, 0, bloomW, bloomH);
          gl.useProgram(renderer.blurProgram);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, renderer.sceneTex);
          gl.uniform1i(renderer.blurLoc.scene, 0);
          gl.uniform2f(renderer.blurLoc.texel, 1 / bloomW, 1 / bloomH);
          gl.bindVertexArray(renderer.bgVao);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          // 第二步：场景 + 泛光，合成上屏
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.viewport(0, 0, W, H);
          gl.useProgram(renderer.compositeProgram);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, renderer.sceneTex);
          gl.uniform1i(renderer.compositeLoc.scene, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, renderer.bloomTex);
          gl.uniform1i(renderer.compositeLoc.bloom, 1);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindVertexArray(null);

          // 原来的浮动标签整块删了：现在只有准心选中之后才出内容，
          // 而且面板是固定在右侧的一张卡，不跟着光点跑，也没有淡入淡出。

          // 帧率：攒够半秒算一次，写进底栏那个 span。
          frameCount += 1;
          const stamp = performance.now();
          if (stamp - fpsMark >= 600) {
            const fps = Math.round((frameCount * 1000) / (stamp - fpsMark));
            if (fpsRef.current) fpsRef.current.textContent = `${fps} fps`;
            frameCount = 0;
            fpsMark = stamp;
            // 自适应分辨率：掉帧就降一档，富余了就升回去。
            // 1.2 秒冷却，免得每半秒来回抖一次；重建 FBO 会有一下卡顿，
            // 所以只在确实需要的时候动。
            if (stamp - lastAdjust > 1200) {
              let next = renderScale;
              if (fps < 115) next = Math.max(MIN_SCALE, renderScale * 0.88);
              else if (fps > 138) next = Math.min(MAX_SCALE, renderScale * 1.05);
              if (Math.abs(next - renderScale) > 0.005) {
                renderScale = next;
                lastAdjust = stamp;
                resize();
              }
            }
          }

          raf = requestAnimationFrame(step);
        };

        raf = requestAnimationFrame(step);

        return () => {
          cancelAnimationFrame(raf);
          window.removeEventListener('resize', resize);
          renderer.dispose();
          if (panel && panel.parentNode) panel.parentNode.removeChild(panel);
          panelRef.current = null;
          if (crossRef.current) crossRef.current.__hot = undefined;
        };
      }, [open]);

      // ---- 交互 -----------------------------------------------------------
      // 视角输入只有两个来源：按住鼠标左键拖动，或者按方向键。
      // 没有按下、没有按键，画面就绝对静止——「视角自己转」在结构上不可能再发生。
      //
      // 原来那套「鼠标一动就转 + pointer lock」整个拆了。它在这台机器上一直锁不住：
      // 锁不上就只能拿鼠标硬挪，转到窗口边上卡死；手搁在画面上抖一下画面就飘。
      // 用户连着两轮报「视角自己在转」，与其接着猜，不如把输入通道收窄到不可能出错。

      const PITCH_LIMIT = Math.PI / 2 - 0.02;

      const turnBy = (dYaw, dPitch) => {
        const S = stateRef.current;
        if (!S) return;
        S.cam.yaw += dYaw;
        S.cam.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, S.cam.pitch + dPitch));
      };

      const applyLook = (dx, dy) => {
        const k = 0.0022 * (sensRef.current || 1);
        turnBy(dx * k, -dy * k);
      };

      const onPointerDown = (event) => {
        const S = stateRef.current;
        if (!S) return;

        if (event.pointerType !== 'mouse') {
          event.currentTarget.setPointerCapture(event.pointerId);
          if (!S.touches) S.touches = new Map();
          S.touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
          if (S.touches.size === 1) {
            lastTouchRef.current = { x: event.clientX, y: event.clientY };
          } else {
            lastTouchRef.current = null;
            S.pinch = null;
          }
          return;
        }

        // 从按下这一刻开始算位移。松手时位移够小就当成一次点选，
        // 挪得多了说明刚才是在转视角，不开卡片。
        S.dragMoved = 0;
        // 按下就请求锁定指针：这是浏览器认的「用户手势」。
        // 锁上之后鼠标能无限转、不会撞到窗口边缘；锁不上就退回普通模式，
        // 照样是「鼠标一动就转」，只是转到边上会停住。
        const canvas = canvasRef.current;
        if (canvas && !document.pointerLockElement && canvas.requestPointerLock) {
          try {
            canvas.requestPointerLock();
          } catch {
            // 被拒绝就用普通模式
          }
        }
      };

      const onPointerMove = (event) => {
        const S = stateRef.current;
        if (!S) return;

        if (event.pointerType === 'mouse') {
          const canvas = canvasRef.current;
          const locked = canvas && document.pointerLockElement === canvas;
          if (locked) {
            lastMouseRef.current = null;
            // 刚锁上的头几次移动直接丢掉：指针被拽到画面中央时，
            // 那一两帧的 movement 是个巨大的跳变。
            if (S.lockGuard > 0) {
              S.lockGuard -= 1;
              return;
            }
            const mx = event.movementX || 0;
            const my = event.movementY || 0;
            // 单次挪超过 400px 一定是环境塞进来的假数据（切窗口、指针回位之类），
            // 真人的手不可能一帧挪那么多。这类值最会让人以为「视角自己飞了」。
            if (Math.abs(mx) > 400 || Math.abs(my) > 400) return;
            if (mx === 0 && my === 0) return;
            S.dragMoved += Math.abs(mx) + Math.abs(my);
            applyLook(mx, my);
            return;
          }
          // 没锁定：用两次指针位置之差转视角，一样是「一动就转」，
          // 只是转到窗口边上会停住。
          const last = lastMouseRef.current;
          lastMouseRef.current = { x: event.clientX, y: event.clientY };
          if (!last) return;
          const dx = event.clientX - last.x;
          const dy = event.clientY - last.y;
          if (dx === 0 && dy === 0) return;
          S.dragMoved += Math.abs(dx) + Math.abs(dy);
          applyLook(dx, dy);
          return;
        }

        if (!S.touches || !S.touches.has(event.pointerId)) return;
        S.touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
        if (S.touches.size === 2) {
          const [a, b] = [...S.touches.values()];
          const distance = Math.hypot(a.x - b.x, a.y - b.y);
          if (S.pinch === null || S.pinch === undefined) {
            S.pinch = distance;
            return;
          }
          const delta = (distance - S.pinch) * 1.6;
          S.cam.x += Math.sin(S.cam.yaw) * delta;
          S.cam.z += Math.cos(S.cam.yaw) * delta;
          S.pinch = distance;
          return;
        }
        const last = lastTouchRef.current;
        lastTouchRef.current = { x: event.clientX, y: event.clientY };
        if (last) applyLook(event.clientX - last.x, event.clientY - last.y);
      };

      const onPointerUp = (event) => {
        const S = stateRef.current;
        if (!S) return;

        if (event.pointerType === 'mouse') {
          const moved = S.dragMoved || 0;
          S.dragMoved = 0;
          // 按下到松开几乎没挪 —— 当成一次点击，看准心对准的那颗。
          // 挪超过 6px 就是在转视角，不选中。
          if (moved <= 6) {
            if (S.aim) selectNode(S.aim);
            else clearSelection();
          }
          return;
        }

        if (S.touches) S.touches.delete(event.pointerId);
        lastTouchRef.current = null;
        if (S.touches && S.touches.size < 2) S.pinch = null;
      };

      const onWheel = (event) => {
        const S = stateRef.current;
        if (!S) return;
        event.preventDefault();
        // 滚轮不再推位置，改成调移速。点那么小一粒，靠滚轮来回挪是撞运气，
        // 调速才是一寸一寸推得进去的办法。用指数曲线，快慢两头手感才匀。
        const current = S.speedScale || 1;
        const next = current * Math.exp(-event.deltaY * 0.0016);
        S.speedScale = Math.max(0.04, Math.min(24, next));
        setSpeedScale(S.speedScale);
      };

      // ---- 观察窗：选中 / 收起 --------------------------------------------
      const selectNode = (node) => {
        const S = stateRef.current;
        if (!S || !node) return;
        S.selectedId = String(node.id);
        renderMemoryPanel(panelRef.current, node, S.edges);
      };

      const clearSelection = () => {
        const S = stateRef.current;
        if (S) S.selectedId = null;
        renderMemoryPanel(panelRef.current, null, null);
      };

      React.useEffect(() => {
        if (!open) return undefined;

        const handleKeyDown = (event) => {
          if (event.key === 'Escape') {
            // 卡片开着就先收卡片，再按一下才关整个画面
            const S = stateRef.current;
            if (S && S.selectedId !== null) {
              clearSelection();
              return;
            }
            setOpen(false);
            return;
          }
          const S = stateRef.current;
          if (!S) return;
          const key = event.key.toLowerCase();
          // 方向键是给准心用的：鼠标不好使的时候靠它一寸一寸挪，比拖鼠标稳。
          const wanted = [
            'w', 'a', 's', 'd', 'shift',
            'arrowleft', 'arrowright', 'arrowup', 'arrowdown',
          ];
          if (wanted.includes(key)) {
            event.preventDefault();
            S.keys.add(key);
          }
        };

        const handleKeyUp = (event) => {
          const S = stateRef.current;
          if (S) S.keys.delete(event.key.toLowerCase());
        };

        const handleBlur = () => {
          lastMouseRef.current = null;
          const S = stateRef.current;
          if (S) {
            S.keys.clear();
            S.dragMoved = 0;
          }
        };

        document.addEventListener('keydown', handleKeyDown);
        document.addEventListener('keyup', handleKeyUp);
        window.addEventListener('blur', handleBlur);
        return () => {
          document.removeEventListener('keydown', handleKeyDown);
          document.removeEventListener('keyup', handleKeyUp);
          window.removeEventListener('blur', handleBlur);
        };
      }, [open]);

      // ---- 调试接口 --------------------------------------------------------
      // 预览页和排查用：准心瞄不准的时候，能直接从控制台指定看哪一条。
      // 正常使用不会碰它，删掉也不影响任何功能。
      React.useEffect(() => {
        if (!open) return undefined;
        window.__memoryGraph = {
          find: (id) => {
            const state = stateRef.current;
            if (!state) return null;
            return state.nodes.find((node) => String(node.id) === String(id)) || null;
          },
          select: (id) => {
            const node = window.__memoryGraph.find(id);
            if (node) selectNode(node);
            return node ? String(node.id) : null;
          },
          clear: () => clearSelection(),
          aim: () => {
            const state = stateRef.current;
            return state && state.aim ? String(state.aim.id) : null;
          },
          selected: () => {
            const state = stateRef.current;
            return state ? state.selectedId : null;
          },
          ids: () => {
            const state = stateRef.current;
            return state ? state.nodes.map((node) => String(node.id)) : [];
          },
          // 把相机挪到某颗点正前方并对准它。排查用：截图时总得有个
          // 「准心确实压在这颗点上」的稳定视角，否则每次都得碰运气。
          focus: (id, distance) => {
            const state = stateRef.current;
            if (!state) return null;
            const node = state.nodes.find((item) => String(item.id) === String(id));
            if (!node) return null;
            const cam = state.cam;
            const gap = Number(distance) > 0 ? Number(distance) : 420;
            let dx = cam.x - node.x;
            let dy = cam.y - node.y;
            let dz = cam.z - node.z;
            let len = Math.hypot(dx, dy, dz);
            if (len < 1) {
              dx = 0;
              dy = 0;
              dz = -1;
              len = 1;
            }
            cam.x = node.x + (dx / len) * gap;
            cam.y = node.y + (dy / len) * gap;
            cam.z = node.z + (dz / len) * gap;
            const fx = node.x - cam.x;
            const fy = node.y - cam.y;
            const fz = node.z - cam.z;
            const fl = Math.hypot(fx, fy, fz) || 1;
            cam.yaw = Math.atan2(fx, fz);
            const limit = Math.PI / 2 - 0.02;
            cam.pitch = Math.max(-limit, Math.min(limit, Math.asin(Math.max(-1, Math.min(1, fy / fl)))));
            return String(node.id);
          },
        };
        return () => {
          delete window.__memoryGraph;
        };
      }, [open]);

      const S = stateRef.current;
      const stats = S?.stats;

      // ---- 收起：右下角那颗源石碎片 ----------------------------------------
      if (!open) {
        return h(
          'button',
          {
            type: 'button',
            onClick: () => setOpen(true),
            title: '打开 3D 记忆网络',
            style: {
              position: 'fixed',
              right: 20,
              bottom: 96,
              zIndex: 60,
              width: 44,
              height: 44,
              borderRadius: 10,
              border: '1px solid rgba(200,140,58,0.35)',
              background: 'radial-gradient(circle at 32% 26%, #2b2119 0%, #14110c 72%)',
              cursor: 'pointer',
              padding: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 4px 18px rgba(0,0,0,0.45), inset 0 0 14px rgba(232,163,61,0.14)',
            },
            'aria-label': '打开 3D 记忆网络',
          },
          h(
            'svg',
            { width: 26, height: 26, viewBox: '0 0 24 24', 'aria-hidden': true },
            h('polygon', {
              points: '12,1.5 21,7 21,17 12,22.5 3,17 3,7',
              fill: 'none',
              stroke: '#C88C3A',
              strokeWidth: 1.1,
              opacity: 0.85,
            }),
            h('polygon', { points: '12,4.5 12,12 6,8', fill: '#E8A33D', opacity: 0.9 }),
            h('polygon', { points: '12,12 18,8 18,16', fill: '#F2C87A', opacity: 0.75 }),
            h('polygon', { points: '12,12 18,16 12,20', fill: '#A8692A', opacity: 0.8 }),
            h('polygon', { points: '12,12 6,16 6,8', fill: '#C98B3F', opacity: 0.7 }),
          ),
        );
      }

      // ---- 展开 ------------------------------------------------------------
      return h(
        'div',
        {
          style: {
            position: 'fixed',
            inset: 0,
            zIndex: 80,
            background: '#070607',
            display: 'flex',
            flexDirection: 'column',
          },
        },
        h(
          'button',
          {
            type: 'button',
            onClick: () => setOpen(false),
            'aria-label': '关闭',
            title: '关闭（Esc）',
            style: {
              position: 'fixed',
              right: 12,
              top: 12,
              zIndex: 99999,
              width: 44,
              height: 44,
              borderRadius: 22,
              border: '1px solid rgba(200,140,58,0.4)',
              background: 'rgba(20,17,12,0.9)',
              color: '#e8dcc4',
              cursor: 'pointer',
              fontSize: 22,
              lineHeight: '42px',
              textAlign: 'center',
              padding: 0,
              boxShadow: '0 4px 16px rgba(0,0,0,0.5)',
            },
          },
          '×',
        ),
        h(
          'div',
          {
            style: {
              display: 'flex',
              alignItems: 'center',
              gap: 16,
              // 上面留出 46px：这块覆盖层是从窗口最顶端开始的，
              // 不留的话自己的标题栏会压到 DSH 的系统标题栏上，两层字叠在一起。
              padding: '46px 70px 10px 18px',
              borderBottom: '1px solid rgba(120,95,60,0.22)',
              fontSize: 13,
              color: '#b8a98f',
              background: 'rgba(12,10,8,0.6)',
              flexWrap: 'wrap',
            },
          },
          h('strong', { style: { fontSize: 14, color: '#e8d9bd' } }, '记忆网络 · 光点'),
          h(
            'span',
            null,
            status === 'loading'
              ? '加载中…'
              : status === 'error'
                ? '加载失败'
                : `${stats?.drawnNodes ?? 0} 节点 / ${stats?.drawnEdges ?? 0} 连线`,
          ),
          h(
            'span',
            { style: { color: pointerLocked ? '#8fc47a' : '#b08a52', fontSize: 12 } },
            pointerLocked ? '● 指针已锁定' : '○ 点一下画面锁定指针',
          ),
          h(
            'span',
            { style: { color: '#7d7160', fontSize: 12 } },
            '准心对准光点按左键 · 鼠标转视角 · 方向键微调 · WASD 移动 · Shift 加速 · 滚轮调速',
          ),
          h('span', { style: { flex: 1 } }),
        ),
        h(
          'div',
          { style: { flex: 1, position: 'relative', minHeight: 0 } },
          h('canvas', {
            ref: canvasRef,
            style: {
              display: 'block',
              width: '100%',
              height: '100%',
              touchAction: 'none',
              // 锁定时由 pointerlockchange 改成 none，未锁定要能看见鼠标
              cursor: 'default',
            },
            onPointerDown,
            onPointerMove,
            onPointerUp,
            onPointerCancel: onPointerUp,
            onPointerLeave: () => {
              // 有指针捕获的时候鼠标「离开」其实还在往这里派事件，
              // 所以只清一下锚点，不动 dragging——dragging 只由 up/cancel 收尾。
              lastMouseRef.current = null;
            },
            onWheel,
            // 右键菜单会打断拖动，直接关掉
            onContextMenu: (event) => event.preventDefault(),
          }),
          // ---- 准心 ----
          // 屏幕正中钉着不动，靠转视角去对准。颜色和放大由渲染循环按命中状态改。
          h(
            'div',
            {
              ref: crossRef,
              'aria-hidden': true,
              style: {
                position: 'absolute',
                left: '50%',
                top: '50%',
                width: 26,
                height: 26,
                marginLeft: -13,
                marginTop: -13,
                color: 'rgba(216,208,190,0.44)',
                pointerEvents: 'none',
                transition: 'color 120ms ease, filter 120ms ease, transform 120ms ease',
                zIndex: 4,
              },
            },
            h(
              'svg',
              { width: 26, height: 26, viewBox: '0 0 26 26' },
              h('path', {
                d: 'M13 3.4 V8.6 M13 17.4 V22.6 M3.4 13 H8.6 M17.4 13 H22.6',
                style: {
                  stroke: 'currentColor',
                  strokeWidth: 1.15,
                  strokeLinecap: 'round',
                  fill: 'none',
                },
              }),
              h('circle', { cx: 13, cy: 13, r: 1.2, style: { fill: 'currentColor' } }),
            ),
          ),
          // ---- 观察窗面板的宿主 ----
          // 面板本身由渲染循环自己造、自己管，React 只负责提供这块空地。
          // 让 React 管 style 的话，每滚一次轮子（setSpeedScale 触发重渲染）
          // 都有可能把 display 打回 none。
          h('div', {
            ref: panelHostRef,
            style: { position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 6 },
          }),
          grainUrl
            ? h('div', {
                style: {
                  position: 'absolute',
                  inset: 0,
                  pointerEvents: 'none',
                  backgroundImage: `url(${grainUrl})`,
                  backgroundRepeat: 'repeat',
                  // 原来这里是 mix-blend-mode: overlay —— 全屏的混合模式，
                  // 合成器每帧都要把整块画布和噪点图逐像素混一遍。
                  // 集显上这一下很贵，而且跟 3D 场景的复杂度完全无关，
                  // 所以降分辨率对帧率帮助不大（用户实测 40 → 64 就到头了）。
                  // 换成普通的半透明叠加，近看没什么区别。
                  opacity: 0.28,
                  // 垫在准心和卡片下面，别往字上撒颗粒
                  zIndex: 3,
                },
              })
            : null,
          failure
            ? h(
                'div',
                {
                  style: {
                    position: 'absolute',
                    left: '50%',
                    top: '50%',
                    transform: 'translate(-50%,-50%)',
                    maxWidth: 560,
                    padding: '18px 22px',
                    background: 'rgba(40,16,12,0.94)',
                    border: '1px solid rgba(220,120,90,0.5)',
                    borderRadius: 10,
                    color: '#f0d8cc',
                    fontSize: 13,
                    lineHeight: 1.7,
                    whiteSpace: 'pre-wrap',
                    zIndex: 9,
                  },
                },
                `渲染没能启动：\n${failure}`,
              )
            : null,
        ),
        h(
          'div',
          {
            style: {
              display: 'flex',
              alignItems: 'center',
              gap: 18,
              padding: '5px 18px',
              fontSize: 11,
              color: '#7d7160',
              borderTop: '1px solid rgba(120,95,60,0.22)',
              background: 'rgba(12,10,8,0.6)',
              flexWrap: 'wrap',
            },
          },
          h(
            'span',
            { style: { flex: 1, minWidth: 200 } },
            stats
              ? `库里 ${stats.totalNotes} 条结论，画出来 ${stats.drawnNodes} 条；${stats.isolated} 条关联太弱没画。`
              : '',
          ),
          h(
            'span',
            { style: { color: '#b08a52', whiteSpace: 'nowrap' } },
            `移速 ×${speedScale.toFixed(2)}`,
          ),
          h('span', { ref: fpsRef, style: { color: '#6f6656', whiteSpace: 'nowrap' } }, '— fps'),
          h('span', { ref: gpuRef, style: { color: '#5d5548', whiteSpace: 'nowrap' } }, '—'),
          h(
            'label',
            { style: { display: 'inline-flex', alignItems: 'center', gap: 8, whiteSpace: 'nowrap' } },
            '灵敏度',
            h('input', {
              type: 'range',
              min: 0.2,
              max: 3,
              step: 0.1,
              value: sensitivity,
              onChange: (event) => setSensitivity(Number(event.target.value)),
              onPointerDown: (event) => event.stopPropagation(),
              style: { width: 96, accentColor: '#E8A33D', cursor: 'pointer' },
            }),
            h('span', { style: { minWidth: 22, display: 'inline-block' } }, sensitivity.toFixed(1)),
          ),
        ),
      );
    }

    return {
      inject: ['slots'],
      apply(ctx) {
        ctx.slots.inject('shell.overlay', () =>
          ctx.slots.register(
            { name: 'shell.overlay', id: 'dsh-memory-graph', order: 120 },
            MemoryGraphOverlay,
          ),
        );
      },
    };
  },
});
