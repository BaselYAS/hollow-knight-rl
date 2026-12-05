# HkGym protocol additions for v1 — contract between mod and hkgym/obs_v1.py
All existing fields stay (back-compat). New request flags / commands:

## step / obs: `"vision": true` -> obs gets these blocks
- `obs["vision"]` = {
    "w":86, "h":86,
    "gray": base64 of 86*86 uint8, row 0 = TOP of image,
    "view": {"xmin","xmax","ymin","ymax"}  world rect rendered (= arena rect: loadout arena_* if given, else defaults
             for GG_Hornet_1 xmin 14, xmax 40, ymin 27, ymax 41; aspect is stretched to square),
    "objects": [ {"type": "knight"|"hornet"|"needle"|"sphere"|"slash",
                  "x0","y0","x1","y1": float PIXEL coords in the 86x86 frame (x right, y DOWN, x0<x1, y0<y1),
                  "vx","vy": world units/s (y up), "wx","wy": world centre } ... ] }
  Boxes are the object's collider bounds (Collider2D.bounds, union of enabled colliders) projected into the view.
  Types: knight = HeroController collider; hornet = Hornet Boss collider; needle = DamageHero objects whose name contains
  "Needle"; sphere = names containing "Sphere"/"Thread"/"Silk"/"Strand"; other DamageHero -> "spikes" (still listed).
  slash = the Knight's active nail slash collider (NailSlash / "Slash","AltSlash","UpSlash","DownSlash" GameObjects while
  active and the Knight is attacking).
- `obs["fair"]` = {"wall_l":bool,"wall_r":bool,"wall_sliding":bool,"attack_dir":"side"|"up"|"down"|"",
     "double_jump_used":bool,"jump_held":seconds,"hit_flash":bool (Knight's visible damage flash/invuln blink),
     "hornet_grounded":bool,"hornet_on_wall":bool}
- `obs["hazards"]` entries additionally carry "w","h" (world collider size) and "kind" (needle/sphere/spikes as above).
- `obs["reward_info"]` = {"hornet_hp","hornet_max_hp","dmg_dealt","dmg_taken","hits_dealt","hits_taken"}  (REWARD ONLY,
   never fed to the policy; Hornet FSM state is not used by v1 code)
- `obs["flags"]` = {"knight_oob": bool (outside arena rect), "hornet_idle_s": seconds since Hornet's position/FSM
   state last changed meaningfully, "damage_events": [{"frame","amount","source": hit-instance source GameObject name,
   "attack_type": e.g. "Nail","Spell"...}] for Hornet damage since the previous step}

## commands
- `{"cmd":"config","realtime":true}` -> Application.targetFrameRate=60, QualitySettings.vSyncCount=0, no uncapped
  (real-time recorded fights). `"realtime":false` -> back to uncapped. Lockstep unchanged.
- `{"cmd":"blackbox","enable":true,"seconds":30,"height":720,"quality":70}` -> every rendered frame is captured
  (ReadPixels on main thread from a RenderTexture of the main camera at height x 16/9), JPEG-encoded on a background thread
  (ImageConversion.EncodeToJPG needs main thread -> encode on main thread only if no alternative; keep raw bytes queue
  bounded), rolling buffer of seconds*60 frames.
- Speed round (2 Dec, optional, old clients never send these): `"stride":N` in the `blackbox` request keeps only every
  Nth simulated frame (the full-screen copy is skipped on the other frames; capacity = seconds*60/N; dump index fps = 60/N).
  `{"cmd":"config","screen":{"width":640,"height":360,"mode":"windowed"|"fullscreen"|"exclusive"}}` sets the GAME window
  size while training (the vision/crop cameras render into their own textures, so the observation does not depend on it);
  `"screen":{}` or a client disconnect (DORMANT) restores the resolution the game had before the first change.
- `{"cmd":"blackbox_dump","path":"C:\\...\\bb_xxx.mjpeg"}` -> writes concatenated JPEGs (MJPEG) + `path.json`
  index {fps, frames:[{frame, t}]}; replies {"ok":true,"frames":N}.

## Implementation notes (mod 0.2.x)
- `vision` flag also accepted on `reset` (obs of the reset reply). fair/reward_info/flags/vision are only emitted when `vision:true`; hazards "w","h","kind" always.
- damage_events are cleared after every step/reset reply (not by the `obs` command).
- `realtime:true` == `uncapped:false` (60 fps cap, vsync off, fixed 1/60 delta).
- Blackbox: raw RGB24 frames (downscaled to `height`, width = height*16/9) go into a ring buffer, captured at end of frame (one per simulated frame);
  JPEG encoding happens only at `blackbox_dump` on the main thread. Capacity = min(seconds*60, max_mb/frameBytes), `max_mb` default 1536
  (360p: 1800 frames = 1.24 GB; 720p: 555 frames ~ 9 s = 1.5 GB). The enable reply returns {capacity,width,height,bytes}.
  `blackbox` with enable:false stops capture but keeps the buffer for a later dump. Capture costs one extra main-camera render per frame.
- fair.hit_flash, wall_l/wall_r, hornet_grounded/on_wall are best-effort (see comments in HkGym.cs); hornet_idle_s uses the FSM state name only for that flag.

## Stage 2a loadout keys (30 Nov, mod change UNTESTED on the real game)
- `"dojo": true` - endless fight for this episode: Knight takes hits (knockback, i-frames, `hits_taken`/`dmg_taken`
  still counted) but loses no HP (TakeHealthHook returns 0 + HP refill backstop each frame); Hornet is refilled to full
  HP before any hit that lands while she is below half -> never dies, no win. Absent/false = old behaviour exactly.
- `"start_x": <float>` - after the arena loads, the Knight is moved to this x (same y, velocity 0). Python only sends it
  when `dojo.random_start` is on (default off).

## vec2 (2 Dec): port + no_save for a 2nd game instance (mod change compile-checked only, UNTESTED in the game)
The wire protocol is unchanged (same lockstep JSON lines). Only the listening port is configurable, read once at mod
load (`GymConf.Load`, first match wins):
1. command line `--hkgym-port N` (or `-hkgym-port N`)
2. environment variable `HKGYM_PORT=N`
3. `port=N` in `HkGym.cfg` next to `HkGym.dll` (key=value lines, `#` comments)
4. default **52525** (no cfg, no args, no env = exactly the old mod)

`no_save=1` in the cfg (or `--hkgym-no-save`, or `HKGYM_NO_SAVE=1`) registers a hook on
`GameManager.SaveGame(int, Action<bool>)` (the overload every save goes through) that skips the write and reports
success to the caller. vecctl.py sets it ONLY for instance 2 (HK2_DIR, port 52526). The ModLog line
`GymConf: port N (source), no_save B` shows what was picked.
