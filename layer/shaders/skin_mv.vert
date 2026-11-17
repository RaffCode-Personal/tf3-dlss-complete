#version 450
// Motion vectors for animated models (people, animals): the layer redraws each skinned draw once more
// with this shader, skinning every vertex twice - with this frame's joint matrices and last frame's
// (matched on the CPU, the copy of the same model nearest to where this one is) - so each pixel gets
// "where was this point last frame" including the walk cycle and the character's own movement.
// The fragment side is object_mv.frag.
//
// Mirrors the game's shaders/mat/vs/skinning/*.vs and util.vs:
//   skinMat     = sum over the 4 influences of (fract(infl[i]) / .999) * u_skinned.joints[int(infl[i])]
//   posAmbient  = skinMat * attrPosition          (no model matrix: the joints are in world space)
//   gl_Position = projView * vec4(posAmbient.xyz, 1), RESCALE_Z_POS, INVERT_Y (when the viewport isn't flipped)

layout(location = 0) in vec4 inPos;   // game's attrPosition (w = 1 when the format has 3 components)
layout(location = 1) in vec4 inInfl;  // game's attrInfluence: joint index + weight in each component

layout(set = 0, binding = 1, std140) uniform Matrices {
    mat4 curInvViewProj;   // (camera pass) jittered
    mat4 prevViewProj;     // last frame, unjittered
    vec4 sizeAndScale;     // xy = render size
    vec4 jitterPx;         // xy = this frame's jitter in pixels
    mat4 curViewProj;      // this frame, unjittered (jitter is applied through the viewport)
    vec4 params;           // x = near, y = far, z = 1 to flip y in the shader
} u;

// One draw's joints: this frame's (copied from the game's u_skinned block) and last frame's.
layout(set = 1, binding = 0, std140) uniform Joints {
    mat4 cur[45];
    mat4 prev[45];
} j;

layout(location = 0) out vec4 prevClip;

const float WEIGHTS_SUM_1 = 1.0 / .999;  // as the game's util.vs

mat4 SkinCur(vec4 infl) {
    mat4 r = (WEIGHTS_SUM_1 * fract(infl[0])) * j.cur[int(infl[0])];
    for (int i = 1; i < 4; ++i) r += (WEIGHTS_SUM_1 * fract(infl[i])) * j.cur[int(infl[i])];
    return r;
}
mat4 SkinPrev(vec4 infl) {
    mat4 r = (WEIGHTS_SUM_1 * fract(infl[0])) * j.prev[int(infl[0])];
    for (int i = 1; i < 4; ++i) r += (WEIGHTS_SUM_1 * fract(infl[i])) * j.prev[int(infl[i])];
    return r;
}

void main() {
    vec4 infl = clamp(inInfl, vec4(0.0), vec4(44.999));  // stay inside the 45 joints whatever the data
    vec4 world = SkinCur(infl) * inPos;
    vec4 worldPrev = SkinPrev(infl) * inPos;
    gl_Position = u.curViewProj * vec4(world.xyz, 1.0);
    gl_Position.z = 0.5 * gl_Position.z + 0.5 * gl_Position.w;  // RESCALE_Z_POS, as the game
    if (u.params.z > 0.5) gl_Position.y = -gl_Position.y;        // INVERT_Y, as the game
    prevClip = u.prevViewProj * vec4(worldPrev.xyz, 1.0);
}
