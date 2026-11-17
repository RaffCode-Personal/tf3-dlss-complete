#version 450
// An animated (skinned) model, shaped like TF3's shaders/mat/vs/skinning/*.vs: no model matrix,
// 45 joint matrices in world space in "Skinned u_skinned" (set 3 binding 11), and a per-vertex
// attrInfluence with the joint index in the integer part and the weight in the fraction.
layout(location = 0) in vec4 attrPosition;
layout(location = 5) in vec4 attrInfluence;

layout(set = 0, binding = 10, std140) uniform View {
    mat4 projView;
    mat4 projViewInverse;
    mat4 proj;
} view;
layout(set = 3, binding = 11, std140) uniform Skinned {
    mat4 joints[45];
} u_skinned;

layout(location = 0) out vec3 worldPos;

const float WEIGHTS_SUM_1 = 1.0 / .999;

mat4 calcSkinMatrix(vec4 infl) {
    mat4 ret = (WEIGHTS_SUM_1 * fract(infl[0])) * u_skinned.joints[int(infl[0])];
    for (int i = 1; i < 4; ++i) ret += (WEIGHTS_SUM_1 * fract(infl[i])) * u_skinned.joints[int(infl[i])];
    return ret;
}

void main() {
    vec4 posAmbient = calcSkinMatrix(attrInfluence) * attrPosition;
    worldPos = posAmbient.xyz;
    gl_Position = view.projView * vec4(posAmbient.xyz, 1.0);
    gl_Position.z = 0.5 * gl_Position.z + 0.5 * gl_Position.w;  // RESCALE_Z_POS
    gl_Position.y = -gl_Position.y;                               // INVERT_Y
}
