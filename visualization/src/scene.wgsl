struct Camera { vp: mat4x4f, pixel: vec4f };
@group(0) @binding(0) var<uniform> camera: Camera;
struct Out { @builtin(position) pos: vec4f, @location(0) color: vec4f };
@vertex fn point(@builtin(vertex_index) i:u32, @location(0) xyz:vec3f, @location(1) color:vec4f) -> Out {
    var corners = array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1));
    var clip = camera.vp * vec4f(xyz,1.);
    let off = corners[i] * camera.pixel.xy * clip.w;
    clip = vec4f(clip.xy + off,clip.zw);
    return Out(clip,color);
}
@vertex fn line(@location(0) xyz:vec3f,@location(1) color:vec4f) -> Out {
    return Out(camera.vp * vec4f(xyz,1.),color);
}
@fragment fn color(o:Out)->@location(0) vec4f {return o.color;}
