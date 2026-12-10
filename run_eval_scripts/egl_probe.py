"""Probe one EGL device the way robosuite uses it: robosuite EGLGLContext + MjrContext, render a tiny scene
offscreen and read the pixels back (mjr_readPixels = where the eval jobs aborted).

Why (2026-12-09): on aiq (ainode01/02) every eval job that got GPU index 6 aborted (SIGABRT in robosuite
read_pixels). Inside the job CUDA_VISIBLE_DEVICES=0 (cgroup remap), so robosuite opens EGL device 0, which there
is not the job's GPU. run_libero_{pro,plus}.sh call this in a subprocess for each candidate id (an abort only
kills the probe) and export the first working MUJOCO_EGL_DEVICE_ID, which robosuite uses in place of
CUDA_VISIBLE_DEVICES. (mujoco.Renderer's own EGL path fails on these nodes, so it is not used.)

Usage: MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=<k> python egl_probe.py  -> "OK <renderer>", rc 0
"""

import mujoco
import numpy as np
from OpenGL import GL
from robosuite.renderers.context.egl_context import EGLGLContext

W = H = 64
ctx = EGLGLContext(max_width=W, max_height=H, device_id=-1)
ctx.make_current()
m = mujoco.MjModel.from_xml_string(
    "<mujoco><visual><global offwidth='64' offheight='64'/></visual><worldbody><light pos='0 0 3'/>"
    "<geom type='sphere' size='.2' rgba='1 0 0 1'/><camera name='c' pos='0 -1 0.3' xyaxes='1 0 0 0 0.3 1'/>"
    "</worldbody></mujoco>"
)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
scn = mujoco.MjvScene(m, maxgeom=100)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
cam.fixedcamid = 0
mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
vp = mujoco.MjrRect(0, 0, W, H)
mujoco.mjr_render(vp, scn, con)
rgb = np.zeros((H, W, 3), dtype=np.uint8)
mujoco.mjr_readPixels(rgb, None, vp, con)
name = GL.glGetString(GL.GL_RENDERER)
name = name.decode() if isinstance(name, bytes) else str(name)
assert rgb.max() > 0, "empty render"
assert "llvmpipe" not in name.lower() and "software" not in name.lower(), f"software renderer {name}"
print("OK", name)
