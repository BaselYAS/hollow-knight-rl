# v1 observation — design notes (2026-11-27)

> Original design notes, kept as written. Later updates are appended below; where they disagree, the later one
> (and `hkgym/obs_v1.py`) wins — e.g. a fight-timer input was added later, and the time penalty was replaced by the
> chain reward + kill-time bonus.

FAIRNESS RULE: only information a human can see on screen/HUD at that moment. Exact numbers for visible things are OK.
BANNED: Hornet FSM/move labels and their history, Hornet HP (no boss bar; reward only), hidden flags (vulnerable/invuln/next move),
cooldown + i-frame timers (except the visible hit-flash), time-to-impact precomputed. No reaction delay.

## A. Numbers (86, normalised)
Knight (19): position IN ARENA (0..1 x: left wall->right wall, 0..1 y: floor->ceiling) (2), velocity (2), facing (1), grounded (1),
  wall contact L/R (2), wall-sliding (1), dashing now (1), attacking now (1), attack dir side/up/down one-hot (3),
  double jump used (1), jump held time (1), hit-flash visible (1), masks (1), soul (1).
Hornet (9): position IN ARENA (2) AND position RELATIVE TO KNIGHT (2), velocity (2), facing (1), grounded (1), on wall (1).
Hazards nearest 4 x 9 (36): position relative to Knight (2), velocity (2), size (2), type one-hot needle/sphere/spikes (3); empty=0.
Arena (4): Knight distance to floor, left wall, right wall, ceiling.
Own last actions (18): last 2 steps x (move 3, aim 3, jump, attack, dash).

## B. Vision: 84x84, 9 channels
gray whole-arena frame x4 spaced history (t, t-4, t-12, t-36 frames); velocity channels vx, vy painted inside Hornet/hazard
outlines (2); motion-trail channel, fading 0.5 s (1); CoordConv x/y (2).

## Network v1
CNN(B) + MLP(A) -> concat -> policy (MultiDiscrete move3 x aim3 x jump x attack x dash, no heal/cast yet) + value. No LSTM in v1.
Frame-skip 4 (15 Hz). Builds: the user designs 2-4 charm builds (11 notches); train Attuned, record attempts on Radiant (one hit).

## UPDATE — vision = image + aligned DATA MAPS (replaces velocity/trail channels above)
Frame 86x86 gray (spaced history t, t-4, t-12, t-36). For each visible object (Hornet, each hazard; optionally Knight) paint its
data into its own region of extra 86x86 channels (zeros elsewhere): vx map, vy map, and one 0/1 type map per type
(hornet, needle, sphere/thread). REGION SIZE = the object's own collider/damage bounding box projected to pixels + 2 px margin
each side, minimum 5x5 px (so thin needles still show). Overlaps: the object closer to the Knight wins. Optional CoordConv x/y.
Builder: report the measured pixel sizes of Hornet, needle and sphere at 86x86 for a sanity check.
UPDATE 2: overlaps solved by PER-TYPE channel groups: for each type (hornet, needle, sphere/thread) its own 0/1 mask map + its own
vx map + its own vy map (3 types x 3 = 9 data channels) + 4 gray history frames = 13 channels at 86x86 (+2 CoordConv optional).
Only same-type overlaps need the rule (closer to Knight wins). No single coded type map (codes imply false ordering).
UPDATE 3: add KNIGHT group (mask, vx, vy) and a SLASH channel (the Knight's nail-attack hit area while attacking, visible on screen)
=> vision = 4 gray history + Knight 3 + slash 1 + Hornet 3 + needle 3 + sphere 3 = 17 channels at 86x86. Numbers stream unchanged (86).

## Agreed behaviour/infra additions
- "Inhuman AI" welcome: start frame-skip 4 (15 Hz), later fine-tune at frame-skip 2 (30 Hz). No reaction delay.
- Exploits welcome: no heavy out-of-arena penalty; such episodes end, get FLAGGED, replay saved. Curiosity/exploration bonus (e.g. RND) as an option; higher entropy early.
- Exploit detector flags: impossibly fast kill, Hornet stuck/not attacking long, Knight in odd place (wall/ceiling/out of bounds), damage without a normal hit.
- Two leaderboards: "legit" (no glitches, vs human WR) and "AI unleashed" (anything goes).
- v1-full keeps the duplicated numbers; experiment 2 = v1-lean (numbers only for non-spatial features).
- Time: flat per-step penalty; no clock input in v1; step-cap = truncation (bootstrap), not loss. Speed stage later: add elapsed time + pace-vs-record inputs with the WR-ghost reward.
- Recording: fights selected for recording run at REAL TIME (capped 60 fps) with OBS 1080p60 + audio; others uncapped.
- Black-box recorder: mod keeps a rolling ~30 s buffer of every game frame (~720p, compressed in background); on a flag it's saved as a smooth 60 fps video (no audio; hit sounds can be re-added from event log).
- Flagged exploit -> save the exact checkpoint; re-run it at real time with OBS until the exploit reproduces (HQ clip with sound).

UPDATE 4: whole-arena 86x86 gray is mostly background art; fighters are
~2x6 (Knight) and ~3x12 px (Hornet) -> unreadable. NEW vision:
- ARENA VIEW: foreground-only render (a dedicated hidden camera with a culling mask: Knight, Hornet, projectiles/hazards,
  floor/walls; NO background/parallax/particles/crowd), gray, 86x86, arena ASPECT PRESERVED (letterbox/pad, no stretching).
  Same history (t, t-4, t-12, t-36) and the same data-map channels as before (Knight 3, slash 1, Hornet 3, needle 3, sphere 3).
- HORNET POSE CROP: extra 32x32 gray crop centred on Hornet from a higher-res foreground render (so her wind-up pose is
  readable), 2 frames (t, t-4) -> 2 more channels in a separate small CNN branch (or concatenated features).
Answers to r3a questions: black box 360p ~30 s; step cap 1800 OK; fast-kill flag 15 s OK; lean = 33 numbers OK;
flagged re-runs are QUEUED (separate evaluator / between training chunks), training never pauses for them.
