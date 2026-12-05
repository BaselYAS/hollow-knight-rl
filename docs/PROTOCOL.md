# HkGym protocol (v1)
Served by the HkGym mod (Hollow Knight Modding API, game 1.5.78.11833).
TCP 127.0.0.1:52525, UTF-8, one JSON object per line ("\n"), strict request -> one response line.

Requests:
- {"cmd":"ping"} -> {"ok":true,"version":1,"in_game":bool,"scene":str}
- {"cmd":"config","lockstep":bool,"timescale":float,"frame_skip":int,"uncapped":bool} -> {"ok":true}
- {"cmd":"reset","loadout":{...optional...}} -> {"ok":true,"obs":OBS}   (may take seconds: scene load)
- {"cmd":"step","action":ACTION,"frames":int,"image":bool,"image_size":int} -> {"ok":true,"obs":OBS}
- {"cmd":"debug","hornet_hp":N} -> {"ok":true,"hornet_hp":int}   (test hook)
- {"cmd":"obs","image":bool} -> {"ok":true,"obs":OBS}
- {"cmd":"free"} -> {"ok":true}   (leave lockstep, game runs normally)
- errors: {"ok":false,"error":str}

ACTION: {"move":-1|0|1, "vert":-1|0|1 (down/up), "jump":bool, "attack":bool, "dash":bool, "cast":bool, "focus":bool}
 Held for the whole step. Jump hold length = number of consecutive steps with jump=true.

OBS:
{"frame":int, "time":float (game seconds since reset), "fight_time":float (since control gained),
 "knight":{"x","y","vx","vy":float,"facing":1|-1,"grounded","dashing","invuln","attacking","casting","recoiling","jumping":bool,"parent":str,"accepting_input":bool,"hp","max_hp","soul":int},
 "hornet":{"present":bool,"x","y","vx","vy":float,"facing":1|-1,"hp":int,"max_hp":int,"state":str,"state_time":float},
 "hazards":[{"type":str,"x","y","vx","vy":float}],   # up to 16, nearest first
 "arena":{"xmin","xmax","ymin","ymax":float},
 "dmg_dealt","dmg_taken","hits_dealt","hits_taken":int, "timescale":float (game s per frame = timescale/60), "scene":str,
 "error":str|null ("out_of_arena" => done),
 "done":bool,"win":bool,"loss":bool,"kill_time":float|null,
 "image":base64 str (only if requested; raw uint8 grayscale, row-major top-down), "image_w":int,"image_h":int}

Reset loadout "seed" seeds UnityEngine.Random; arena bounds default to scene bounds unless arena_xmin/xmax/ymin/ymax given.
Lockstep: main thread blocks between steps, fixed 1/60 s frames (Time.captureDeltaTime), timeScale forced each frame.
