"""v1 observation builder (spec: docs/v1_inputs.md incl. UPDATE 1-3; payload: docs/PROTOCOL_v1_vision.md).

Numbers (86, float32) — normalisation:
  positions in arena: x' = (x-xmin)/(xmax-xmin), y' = (y-ymin)/(ymax-ymin)  (0..1, floor->ceiling)
  relative positions: (dx, dy) / ARENA_SCALE (20 world units), velocities / VEL_SCALE (20 u/s), sizes / SIZE_SCALE (5 u)
  booleans 0/1, facing +-1, masks / max_masks, soul / 99, jump_held / 0.5 s (clipped 0..1).
  Arena distances: (Knight - floor)/(H), (Knight - left)/(W), (right - Knight)/(W), (ceiling - Knight)/(H).
Image (17 x 86 x 86, float32):
  0-3 gray frames t, t-4, t-12, t-36 (game frames; with frame-skip 4 = step lags 0,1,3,9), /255
  4-6 Knight mask, vx, vy ; 7 slash mask ; 8-10 Hornet ; 11-13 needle ; 14-16 sphere/thread   (v / VEL_SCALE, clipped +-3)
  Box = collider box (pixels) + 2 px each side, min 5x5 (centered). Same-type overlap: object closer to Knight wins.
"""
import base64
import numpy as np

N_NUM = 86
IMG = 86
N_CH = 17
CROP = 32  # Hornet pose crop size (UPDATE 4)
ARENA_SCALE, VEL_SCALE, SIZE_SCALE = 20.0, 20.0, 5.0
HISTORY_LAGS = (0, 4, 12, 36)  # in game frames
HAZ_TYPES = ("needle", "sphere", "spikes")
CH = {"gray": 0, "knight": 4, "slash": 7, "hornet": 8, "needle": 11, "sphere": 14}
ATTACK_DIRS = ("side", "up", "down")

NUM_FIELDS = (
    ["k_x", "k_y", "k_vx", "k_vy", "k_facing", "k_grounded", "k_wall_l", "k_wall_r", "k_wall_sliding", "k_dashing",
     "k_attacking", "k_att_side", "k_att_up", "k_att_down", "k_double_jump_used", "k_jump_held", "k_hit_flash",
     "k_masks", "k_soul"]
    + ["h_x", "h_y", "h_rel_x", "h_rel_y", "h_vx", "h_vy", "h_facing", "h_grounded", "h_on_wall"]
    + [f"z{i}_{f}" for i in range(4) for f in ("rel_x", "rel_y", "vx", "vy", "w", "h", "needle", "sphere", "spikes")]
    + ["d_floor", "d_left", "d_right", "d_ceiling"]
    + [f"a{t}_{f}" for t in (1, 2) for f in ("move_l", "move_0", "move_r", "aim_d", "aim_0", "aim_u", "jump", "attack", "dash")]
)
assert len(NUM_FIELDS) == N_NUM, len(NUM_FIELDS)
# lean variant (experiment 2): drop spatial numbers that the image already shows (positions/velocities/hazards/arena)
LEAN_FIELDS = [f for f in NUM_FIELDS if not (f.startswith(("z", "d_", "h_")) or f in ("k_x", "k_y", "k_vx", "k_vy"))]
LEAN_IDX = np.array([NUM_FIELDS.index(f) for f in LEAN_FIELDS])


def hazard_kind(h):
    k = h.get("kind")
    if k in HAZ_TYPES:
        return k
    n = str(h.get("type", "")).lower()
    if "needle" in n:
        return "needle"
    if any(s in n for s in ("sphere", "thread", "silk", "strand")):
        return "sphere"
    return "spikes"


def encode_action(a):
    """a = (move 0..2, aim 0..2, jump, attack, dash) -> 9 one-hot/binary floats."""
    v = np.zeros(9, np.float32)
    v[int(a[0])] = 1
    v[3 + int(a[1])] = 1
    v[6:9] = [float(a[2]), float(a[3]), float(a[4])]
    return v


def build_numbers(obs, last_actions):
    """obs: mod obs dict (with 'fair'); last_actions: [a_{t-1}, a_{t-2}] (each len 5) or fewer."""
    ar = obs["arena"]
    xmin, xmax, ymin, ymax = ar["xmin"], ar["xmax"], ar["ymin"], ar["ymax"]
    W, H = max(xmax - xmin, 1e-3), max(ymax - ymin, 1e-3)
    k, h, f = obs["knight"], obs["hornet"], obs.get("fair", {})
    kx, ky = k["x"], k["y"]
    ad = f.get("attack_dir", "")
    v = [(kx - xmin) / W, (ky - ymin) / H, k["vx"] / VEL_SCALE, k["vy"] / VEL_SCALE, float(k["facing"]),
         float(k["grounded"]), float(f.get("wall_l", 0)), float(f.get("wall_r", 0)), float(f.get("wall_sliding", 0)),
         float(k["dashing"]), float(k["attacking"])] + [float(ad == d) for d in ATTACK_DIRS] + [
         float(f.get("double_jump_used", 0)), min(1.0, f.get("jump_held", 0.0) / 0.5), float(f.get("hit_flash", 0)),
         k["hp"] / max(1, k.get("max_hp", 5)), k.get("soul", 0) / 99.0]
    if h.get("present", True):
        v += [(h["x"] - xmin) / W, (h["y"] - ymin) / H, (h["x"] - kx) / ARENA_SCALE, (h["y"] - ky) / ARENA_SCALE,
              h["vx"] / VEL_SCALE, h["vy"] / VEL_SCALE, float(h["facing"]), float(f.get("hornet_grounded", 0)),
              float(f.get("hornet_on_wall", 0))]
    else:
        v += [0.0] * 9
    hz = sorted(obs.get("hazards", []), key=lambda z: (z["x"] - kx) ** 2 + (z["y"] - ky) ** 2)[:4]
    for i in range(4):
        if i < len(hz):
            z = hz[i]
            kind = hazard_kind(z)
            v += [(z["x"] - kx) / ARENA_SCALE, (z["y"] - ky) / ARENA_SCALE, z["vx"] / VEL_SCALE, z["vy"] / VEL_SCALE,
                  z.get("w", 0) / SIZE_SCALE, z.get("h", 0) / SIZE_SCALE] + [float(kind == t) for t in HAZ_TYPES]
        else:
            v += [0.0] * 9
    v += [(ky - ymin) / H, (kx - xmin) / W, (xmax - kx) / W, (ymax - ky) / H]
    for t in range(2):
        v += list(encode_action(last_actions[t])) if t < len(last_actions) else [0.0] * 9
    out = np.asarray(v, np.float32)
    assert out.shape == (N_NUM,)
    return out


def paint_box(x0, y0, x1, y1, size=IMG):
    """collider pixel box -> integer slice bounds with +2 px margin and min 5x5 (centered), clipped."""
    x0, y0, x1, y1 = x0 - 2, y0 - 2, x1 + 2, y1 + 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if x1 - x0 < 5:
        x0, x1 = cx - 2.5, cx + 2.5
    if y1 - y0 < 5:
        y0, y1 = cy - 2.5, cy + 2.5
    c0, c1 = int(np.floor(x0 + 0.5)), int(np.floor(x1 + 0.5))
    r0, r1 = int(np.floor(y0 + 0.5)), int(np.floor(y1 + 0.5))
    return max(0, r0), min(size, r1), max(0, c0), min(size, c1)


def paint_group(img, base, objs, knight_px):
    """paint mask/vx/vy for same-type objects; closer to Knight wins -> paint farthest first."""
    def d2(o):
        cx, cy = (o["x0"] + o["x1"]) / 2, (o["y0"] + o["y1"]) / 2
        return (cx - knight_px[0]) ** 2 + (cy - knight_px[1]) ** 2
    for o in sorted(objs, key=d2, reverse=True):
        r0, r1, c0, c1 = paint_box(o["x0"], o["y0"], o["x1"], o["y1"])
        if r1 <= r0 or c1 <= c0:
            continue
        img[base, r0:r1, c0:c1] = 1.0
        if base != CH["slash"]:
            img[base + 1, r0:r1, c0:c1] = np.clip(o.get("vx", 0) / VEL_SCALE, -3, 3)
            img[base + 2, r0:r1, c0:c1] = np.clip(o.get("vy", 0) / VEL_SCALE, -3, 3)


class ObsBuilderV1:
    """Stateful: keeps gray-frame ring buffer (game frames) and last 2 actions."""

    def __init__(self, frame_skip=4, variant="full", hornet_crop=False, fight_timer=False, mode_input=False):
        self.frame_skip, self.variant, self.hornet_crop = frame_skip, variant, hornet_crop
        self.fight_timer = fight_timer  # +1 number = fight time / 120 s (reward depends on time)
        self.mode_input = mode_input    # +1 number = is_dojo (0 real fight / 1 dojo), LAST input
        self.is_dojo = 0.0
        self.time_offset = 0.0          # stage 2a final: continuous dojo -> fight timer counts from the slot start
        self.n_ch = N_CH + (2 if hornet_crop else 0)  # +2 = Hornet pose crop t, t-4 (32x32, stored top-left of ch 17,18)
        self.hist_len = max(HISTORY_LAGS) // frame_skip + 1
        self.reset()

    def reset(self):
        self.crops = []
        self.frames = []   # newest last, one per step (stride = frame_skip game frames)
        self.actions = []  # newest first

    def push_action(self, a):
        self.actions = [list(a)] + self.actions[:1]

    def gray_from(self, obs):
        vis = obs.get("vision")
        if not vis:
            return np.zeros((IMG, IMG), np.uint8)
        return np.frombuffer(base64.b64decode(vis["gray"]), np.uint8).reshape(vis["h"], vis["w"])

    def build_image(self, obs):
        g = self.gray_from(obs)
        self.frames.append(g)
        self.frames = self.frames[-self.hist_len:]
        img = np.zeros((self.n_ch, IMG, IMG), np.float32)
        if self.hornet_crop:
            vis = obs.get("vision") or {}
            c = (np.frombuffer(base64.b64decode(vis["hornet_crop"]), np.uint8).reshape(CROP, CROP)
                 if vis.get("hornet_crop") else np.zeros((CROP, CROP), np.uint8))
            self.crops = (self.crops + [c])[-2:]
            img[N_CH, :CROP, :CROP] = self.crops[-1] / 255.0
            img[N_CH + 1, :CROP, :CROP] = self.crops[0] / 255.0  # t-4 game frames = previous step
        for i, lag in enumerate(HISTORY_LAGS):
            j = len(self.frames) - 1 - lag // self.frame_skip
            img[i] = self.frames[max(j, 0)] / 255.0  # pad with oldest frame at episode start
        objs = (obs.get("vision") or {}).get("objects", [])
        kn = [o for o in objs if o["type"] == "knight"]
        kpx = ((kn[0]["x0"] + kn[0]["x1"]) / 2, (kn[0]["y0"] + kn[0]["y1"]) / 2) if kn else (IMG / 2, IMG / 2)
        for t in ("knight", "slash", "hornet", "needle", "sphere"):
            paint_group(img, CH[t], [o for o in objs if o["type"] == t], kpx)
        return img

    def build(self, obs):
        num = build_numbers(obs, self.actions)
        if self.variant == "lean":
            num = num[LEAN_IDX]
        if self.fight_timer:
            num = np.append(num, np.float32(min(1.0, (float(obs.get("fight_time") or 0.0) - self.time_offset) / 120.0)))
        if self.mode_input:
            num = np.append(num, np.float32(self.is_dojo))
        return {"num": num, "img": self.build_image(obs)}

    @property
    def num_dim(self):
        return (len(LEAN_IDX) if self.variant == "lean" else N_NUM) + (1 if self.fight_timer else 0) + (1 if self.mode_input else 0)
