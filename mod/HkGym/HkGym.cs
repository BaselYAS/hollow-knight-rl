// HkGym: lockstep TCP gym server for Hollow Knight 1.5.78.11833 (official Modding API mod, Mods\HkGym\HkGym.dll).
// Protocol: docs/PROTOCOL.md. 127.0.0.1:52525 by default (vec2 2 Dec: port configurable for a 2nd game instance, see
// GymConf below: --hkgym-port N on the command line > env HKGYM_PORT > HkGym.cfg next to the DLL > 52525).
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using InControl;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HkGym
{
    public class HkGymMod : Modding.Mod
    {
        public static HkGymMod Instance;
        public HkGymMod() : base("HkGym") { }
        public override string GetVersion() => "0.2.0";
        public override void Initialize()
        {
            Instance = this;
            GymConf.Load(); // vec2: port / no_save (defaults = old behaviour: 52525, saves untouched)
            if (GymConf.NoSave) // 2nd instance only: never write the shared save files (both games use the same LocalLow folder)
            {
                On.GameManager.hook_SaveGame_int_Action1 h = (orig, self, slot, cb) => { Log("no_save: SaveGame(" + slot + ") skipped"); cb?.Invoke(true); };
                On.GameManager.SaveGame_int_Action1 += h;
            }
            // Modding API hooks: count real damage events (dealt via HitInstance on enemies, taken via TakeHealth)
            Modding.ModHooks.TakeHealthHook += dmg => { GymServer.OnHeroDamaged(dmg); return GymServer.DojoActive ? 0 : dmg; }; // stage 2a dojo: hit counted, no HP lost
            On.HealthManager.TakeDamage += (orig, self, hit) => { GymServer.DojoRefill(self); int before = self.hp; orig(self, hit); GymServer.OnEnemyDamaged(self, before - self.hp, hit.Source != null ? hit.Source.name : "", hit.AttackType.ToString()); };
            var go = new GameObject("HkGymServer");
            UnityEngine.Object.DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            go.AddComponent<GymServer>();
            Log("HkGym loaded");
        }
    }

    // Injected binding: its value is read from GymServer.Held each InControl update.
    public class InjectedSource : BindingSource
    {
        public readonly string Key;
        public InjectedSource(string key) { Key = key; }
        public override float GetValue(InputDevice inputDevice) => GymServer.IsHeld(Key) ? 1f : 0f;
        public override bool GetState(InputDevice inputDevice) => GymServer.IsHeld(Key);
        public override string Name => "HkGym:" + Key;
        public override string DeviceName => "HkGym";
        public override bool Equals(BindingSource other) => ReferenceEquals(this, other);
        public override BindingSourceType BindingSourceType => BindingSourceType.None;
        public override InputDeviceClass DeviceClass => InputDeviceClass.Unknown;
        public override InputDeviceStyle DeviceStyle => InputDeviceStyle.Unknown;
        public override void Save(BinaryWriter writer) { }
        public override void Load(BinaryReader reader, ushort dataFormatVersion) { }
    }

    // vec2: two game instances train side by side -> the 2nd one listens on another port.
    // Sources, first match wins: command line "--hkgym-port N" (or "-hkgym-port N"), env HKGYM_PORT, "port=N" in HkGym.cfg
    // next to HkGym.dll; default 52525. "no_save=1" (cfg / --hkgym-no-save / env HKGYM_NO_SAVE=1) makes the game skip its
    // save-file writes (GameManager.SaveGame) - set only for the 2nd instance. No cfg, no args, no env = exactly as before.
    public static class GymConf
    {
        public static int Port = 52525; public static bool NoSave = false; public static string Source = "default";
        public static void Load()
        {
            try
            {
                string dir = Path.GetDirectoryName(typeof(GymConf).Assembly.Location) ?? "";
                string f = Path.Combine(dir, "HkGym.cfg");
                if (File.Exists(f))
                    foreach (var raw in File.ReadAllLines(f))
                    {
                        var l = raw.Trim(); int eq = l.IndexOf('='); if (l.StartsWith("#") || eq < 0) continue;
                        string k = l.Substring(0, eq).Trim().ToLowerInvariant(), v = l.Substring(eq + 1).Trim();
                        if (k == "port" && int.TryParse(v, out int p) && p > 0 && p < 65536) { Port = p; Source = "HkGym.cfg"; }
                        if (k == "no_save") NoSave = v == "1" || v.ToLowerInvariant() == "true";
                    }
                string ev = Environment.GetEnvironmentVariable("HKGYM_PORT");
                if (int.TryParse(ev, out int pe) && pe > 0 && pe < 65536) { Port = pe; Source = "env HKGYM_PORT"; }
                if (Environment.GetEnvironmentVariable("HKGYM_NO_SAVE") == "1") NoSave = true;
                var a = Environment.GetCommandLineArgs();
                for (int i = 0; i < a.Length; i++)
                {
                    string k = a[i].TrimStart('-').ToLowerInvariant();
                    if (k == "hkgym-port" && i + 1 < a.Length && int.TryParse(a[i + 1], out int pc) && pc > 0 && pc < 65536) { Port = pc; Source = "command line"; }
                    if (k == "hkgym-no-save") NoSave = true;
                }
            }
            catch (Exception e) { HkGymMod.Instance?.Log("GymConf: " + e.Message + " -> port " + Port); }
            HkGymMod.Instance?.Log("GymConf: port " + Port + " (" + Source + "), no_save " + NoSave);
        }
    }

    public class GymServer : MonoBehaviour
    {
        public static int Port => GymConf.Port; // 52525 unless configured (vec2)
        static readonly HashSet<string> held = new HashSet<string>();
        public static bool IsHeld(string k) { lock (held) return held.Contains(k); }

        readonly Queue<string> inbox = new Queue<string>();
        public static GymServer Inst;
        int dmgDealt, dmgTaken, hitsDealt, hitsTaken; string error = null; float[] bounds = new float[4];
        public static void OnHeroDamaged(int d) { if (Inst != null && Inst.fightStarted && !Inst.done) { Inst.dmgTaken += d; Inst.hitsTaken++; Inst.lastHitFightTime = Inst.fightTime; } }
        float lastHitFightTime = -100f;
        readonly List<JObject> damageEvents = new List<JObject>(); // Hornet damage since previous step reply (main thread only)
        public static void OnEnemyDamaged(HealthManager hm, int d, string source, string attackType) { if (Inst != null && Inst.fightStarted && !Inst.done && hm == Inst.hornet && d > 0) { Inst.dmgDealt += d; Inst.hitsDealt++;
            Inst.damageEvents.Add(new JObject { ["frame"] = Inst.frame, ["amount"] = d, ["source"] = source, ["attack_type"] = attackType }); if (hm.hp <= 0 || hm.isDead) Inst.MarkWin("hook"); } }
        bool hornetSeen;
        // ---- stage 2a DOJO: loadout {"dojo": true} -> endless fight. OFF (false) for every other loadout.
        bool dojo = false;
        public static bool DojoActive => Inst != null && Inst.dojo && Inst.fightStarted && !Inst.done;
        public static void DojoRefill(HealthManager hm) // before a hit lands: Hornet below half HP -> back to full (never dies)
        { if (DojoActive && hm != null && hm == Inst.hornet && hm.hp < Inst.hornetMaxHp / 2) hm.hp = Inst.hornetMaxHp; }
        void MarkWin(string how) { if (done) return; done = win = true; killTime = fightTime; Log("WIN (" + how + ") kill_time " + killTime); }
        TcpListener listener; TcpClient client; StreamWriter writer; Thread thread;
        bool lockstep = false; float stepTimeScale = 1f; bool uncapped = false;
        int framesLeft = 0; bool wantImage = false; int imageSize = 64;
        bool busy = false; // reset in progress
        long frame = 0; float epTime = 0f, fightTime = 0f; bool fightStarted = false;
        string lastState = ""; float stateTime = 0f; int hornetMaxHp = 1; int heroMaxHp = 5;
        bool done, win, loss; float killTime = -1f; bool bindingsAdded = false;
        JObject loadout = new JObject();
        Rigidbody2D heroRb; HealthManager hornet; PlayMakerFSM hornetFsm; Rigidbody2D hornetRb;
        RenderTexture rt; Texture2D tex;
        bool wantVision, resetVision; float jumpHeld = 0f;
        float[] view = { 14f, 40f, 27f, 41f }, arena = { 14f, 40f, 27f, 41f }; // vision view rect xmin,xmax,ymin,ymax
        float hornetIdle = 0f; Vector2 hornetAnchor; string idleState = "";

        void Start()
        {
            Inst = this;
            // runInBackground is only forced while a client is connected (see Update)
            listener = new TcpListener(IPAddress.Loopback, Port);
            listener.Start();
            thread = new Thread(NetLoop) { IsBackground = true };
            thread.Start();
            StartCoroutine(CapLoop());
            Log("listening on 127.0.0.1:" + Port);
        }

        static void Log(string s) => HkGymMod.Instance?.Log(s);

        void NetLoop()
        {
            while (true)
            {
                try
                {
                    var c = listener.AcceptTcpClient();
                    c.NoDelay = true;
                    lock (inbox) { client?.Close(); client = c; connected = true; Log("client connected -> ACTIVE"); writer = new StreamWriter(c.GetStream(), new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" }; }
                    var reader = new StreamReader(c.GetStream(), Encoding.UTF8);
                    string line;
                    while ((line = reader.ReadLine()) != null) lock (inbox) { inbox.Enqueue(line); Monitor.PulseAll(inbox); }
                    lock (inbox) { if (client == c) { connected = false; dormantPending = true; inbox.Clear(); Monitor.PulseAll(inbox); } }
                }
                catch (Exception e) { Log("net: " + e.Message); lock (inbox) { connected = false; dormantPending = true; inbox.Clear(); Monitor.PulseAll(inbox); } Thread.Sleep(100); }
            }
        }

        void Send(JObject o)
        {
            try { lock (inbox) writer?.WriteLine(o.ToString(Newtonsoft.Json.Formatting.None)); }
            catch (Exception e) { Log("send: " + e.Message); }
        }

        void EnsureBindings()
        {
            if (bindingsAdded || InputHandler.Instance == null) return;
            var a = InputHandler.Instance.inputActions;
            a.left.AddBinding(new InjectedSource("left")); a.right.AddBinding(new InjectedSource("right"));
            a.up.AddBinding(new InjectedSource("up")); a.down.AddBinding(new InjectedSource("down"));
            a.jump.AddBinding(new InjectedSource("jump")); a.attack.AddBinding(new InjectedSource("attack"));
            a.dash.AddBinding(new InjectedSource("dash")); a.cast.AddBinding(new InjectedSource("cast"));
            a.quickCast.AddBinding(new InjectedSource("quickcast"));
            bindingsAdded = true; Log("bindings injected");
        }

        void SetAction(JObject act)
        {
            lock (held)
            {
                held.Clear();
                if (act == null) return;
                int mv = (int?)act["move"] ?? 0, vt = (int?)act["vert"] ?? 0;
                if (mv < 0) held.Add("left"); if (mv > 0) held.Add("right");
                if (vt < 0) held.Add("down"); if (vt > 0) held.Add("up");
                foreach (var k in new[] { "jump", "attack", "dash" }) if ((bool?)act[k] ?? false) held.Add(k);
                if ((bool?)act["cast"] ?? false) held.Add("quickcast");
                if ((bool?)act["focus"] ?? false) held.Add("cast"); // holding cast = focus/heal
            }
        }

        volatile bool connected, dormantPending; int origFps = -2, origVsync;
        void GoDormant()
        {   // client gone: no inputs, no capture, no black box, normal time/frame pacing
            SetAction(null); lockstep = false; framesLeft = 0; busy = false; wantVision = false; wantImage = false;
            bbOn = false; bbRing = null; capOn = false; Time.timeScale = 1f;
            if (origFps != -2) { Application.targetFrameRate = origFps; QualitySettings.vSyncCount = origVsync; Time.captureDeltaTime = 0f; }
            SetScreen(null); bbStride = 1;
            Log("client disconnected -> DORMANT (inputs cleared, capture off)");
        }
        void OnApplicationFocus(bool f) { if (connected) Application.runInBackground = true; }
        void LateUpdate() { if (HeroController.instance != null && heroRb == null) heroRb = HeroController.instance.GetComponent<Rigidbody2D>(); ApplyPins(); }

        void Update()
        {
            if (dormantPending) { dormantPending = false; GoDormant(); }
            if (!connected) return; // DORMANT: no client -> mod does nothing
            if (!Application.runInBackground) Application.runInBackground = true;
            EnsureBindings();
            if (framesLeft > 0)
            {
                frame++; epTime += Time.deltaTime; Track(Time.deltaTime);
                framesLeft--;
                if (framesLeft > 0 && !done) { Time.timeScale = stepTimeScale; return; }
                framesLeft = 0;
                Send(new JObject { ["ok"] = true, ["obs"] = Obs(wantImage, wantVision) });
                damageEvents.Clear();
            }
            else if (!lockstep && !busy) { frame++; epTime += Time.deltaTime; Track(Time.deltaTime); }
            if (busy) return;
            // lockstep + fight running: block this frame until the next command (max 2 s, then idle one frame frozen)
            bool block = lockstep && fightStarted && HeroController.instance != null;
            string line = null;
            lock (inbox)
            {
                if (block && inbox.Count == 0) Monitor.Wait(inbox, 2000);
                if (inbox.Count > 0) line = inbox.Dequeue();
            }
            if (line != null) Handle(line);
            if (lockstep && framesLeft == 0 && !busy) Time.timeScale = 0f; // idle (no step pending)
        }

        void Handle(string line)
        {
            JObject req;
            try { req = JObject.Parse(line); } catch (Exception e) { Send(Err("bad json: " + e.Message)); return; }
            string cmd = (string)req["cmd"] ?? "";
            try
            {
                switch (cmd)
                {
                    case "ping":
                        Send(new JObject { ["ok"] = true, ["version"] = 1, ["in_game"] = HeroController.instance != null, ["scene"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name });
                        break;
                    case "config":
                        if (req["lockstep"] != null) lockstep = (bool)req["lockstep"];
                        if (req["timescale"] != null) stepTimeScale = Mathf.Clamp((float)req["timescale"], 0.1f, 10f);
                        if (req["uncapped"] != null) SetUncapped((bool)req["uncapped"]);
                        if (req["realtime"] != null) SetUncapped(!(bool)req["realtime"]); // realtime=true -> 60 fps cap, vsync off
                        if (req["screen"] != null) SetScreen(req["screen"] as JObject); // speed option: optional training window size (restored on disconnect)
                        // (SetUncapped(false) = targetFrameRate 60 + vSyncCount 0 + captureDeltaTime 1/60)
                        if (!lockstep) Time.timeScale = stepTimeScale;
                        Send(new JObject { ["ok"] = true });
                        break;
                    case "free":
                        lockstep = false; SetAction(null); Time.timeScale = stepTimeScale; Send(new JObject { ["ok"] = true });
                        break;
                    case "reset":
                        if (req["loadout"] is JObject lo) loadout = lo;
                        resetVision = (bool?)req["vision"] ?? false;
                        StartCoroutine(DoReset());
                        break;
                    case "step":
                        SetAction(req["action"] as JObject);
                        wantImage = (bool?)req["image"] ?? false; imageSize = (int?)req["image_size"] ?? 64; imageColor = (bool?)req["image_color"] ?? false; imageH = (int?)req["image_h"] ?? 0;
                        wantVision = (bool?)req["vision"] ?? false;
                        int n = Math.Max(1, (int?)req["frames"] ?? 4);
                        if (!lockstep)
                        { Send(new JObject { ["ok"] = true, ["obs"] = Obs(wantImage, wantVision) }); damageEvents.Clear(); break; }
                        framesLeft = n; Time.timeScale = stepTimeScale;
                        break;
                    case "debug": // test hooks: {"cmd":"debug","hornet_hp":N}
                        if (req["hornet_hp"] != null && hornet != null) hornet.hp = (int)req["hornet_hp"];
                        Send(new JObject { ["ok"] = true, ["hornet_hp"] = hornet != null ? hornet.hp : -1 });
                        break;
                    case "obs":
                        Send(new JObject { ["ok"] = true, ["obs"] = Obs((bool?)req["image"] ?? false, (bool?)req["vision"] ?? false) });
                        break;
                    case "vis_debug": VisDebug(req); break;
                    case "blackbox": BlackboxConfig(req); break;
                    case "blackbox_dump": BlackboxDump((string)req["path"]); break;
                    default: Send(Err("unknown cmd " + cmd)); break;
                }
            }
            catch (Exception e) { Send(Err(cmd + ": " + e)); }
        }

        void SetUncapped(bool on)
        {
            if (origFps == -2) { origFps = Application.targetFrameRate; origVsync = QualitySettings.vSyncCount; }
            uncapped = on;
            // lockstep always uses a fixed 1/60 s frame (deterministic dt); uncapped only removes the 60 fps wall-clock cap
            QualitySettings.vSyncCount = 0; Application.targetFrameRate = on ? -1 : 60; Time.captureDeltaTime = 1f / 60f;
        }

        // Speed round (2 Dec): {"screen":{"width":640,"height":360,"mode":"windowed"}} renders the GAME window smaller while
        // training (the vision/crop cameras use their own render textures, so the observation does not depend on it).
        // null / {} -> back to the resolution the game had before the first change. Also restored on disconnect (GoDormant).
        int origScrW = -1, origScrH = -1; FullScreenMode origScrMode;
        void SetScreen(JObject sc)
        {
            int w = (int?)sc?["width"] ?? 0, h = (int?)sc?["height"] ?? 0;
            if (w <= 0 || h <= 0)
            {
                if (origScrW < 0) return;
                Screen.SetResolution(origScrW, origScrH, origScrMode); Log("screen restored " + origScrW + "x" + origScrH + " " + origScrMode);
                origScrW = origScrH = -1; return;
            }
            if (origScrW < 0) { origScrW = Screen.width; origScrH = Screen.height; origScrMode = Screen.fullScreenMode; }
            string m = (string)sc["mode"] ?? "windowed";
            var mode = m == "fullscreen" ? FullScreenMode.FullScreenWindow : m == "exclusive" ? FullScreenMode.ExclusiveFullScreen : FullScreenMode.Windowed;
            Screen.SetResolution(Mathf.Clamp(w, 160, 3840), Mathf.Clamp(h, 90, 2160), mode);
            Log("screen set " + w + "x" + h + " " + mode + " (was " + origScrW + "x" + origScrH + " " + origScrMode + ")");
        }

        static JObject Err(string s) => new JObject { ["ok"] = false, ["error"] = s };

        // ---------------- reset ----------------
        IEnumerator DoReset()
        {
            busy = true; SetAction(null); Time.timeScale = 1f;
            float t0 = Time.realtimeSinceStartup;
            var gm = GameManager.instance;
            int slot = (int?)loadout["save_slot"] ?? 2;
            string scene = (string)loadout["scene"] ?? "GG_Hornet_1";
            string gate = (string)loadout["gate"] ?? "door_dreamEnter";
            if (HeroController.instance == null || gm.gameState == GlobalEnums.GameState.MAIN_MENU)
            {
                Log("loading save slot " + slot);
                gm.LoadGameFromUI(slot);
                while (HeroController.instance == null || !HeroController.instance.acceptingInput || gm.gameState != GlobalEnums.GameState.PLAYING)
                { if (Time.realtimeSinceStartup - t0 > 90) { Fail("timeout loading save"); yield break; } yield return null; }
            }
            // wait out death / transitions
            while (gm.IsInSceneTransition || HeroController.instance.cState.dead || gm.gameState != GlobalEnums.GameState.PLAYING)
            { if (Time.realtimeSinceStartup - t0 > 60) { Fail("timeout waiting for playable state"); yield break; } yield return null; }
            ApplyLoadout();
            BossSceneController.SetupEvent = self =>
            {
                self.BossLevel = (int?)loadout["boss_level"] ?? 0;
                self.DreamReturnEvent = "DREAM RETURN";
                self.OnBossSceneComplete += () => { };
            };
            hornet = null; hornetFsm = null; hornetRb = null;
            gm.BeginSceneTransition(new GameManager.SceneLoadInfo
            {
                SceneName = scene, EntryGateName = gate,
                Visualization = GameManager.SceneLoadVisualizations.GodsAndGlory,
                PreventCameraFadeOut = true, WaitForSceneTransitionCameraFade = false, AlwaysUnloadUnusedAssets = false
            });
            yield return null;
            while (gm.IsInSceneTransition || UnityEngine.SceneManagement.SceneManager.GetActiveScene().name != scene || HeroController.instance == null || !HeroController.instance.acceptingInput)
            { if (Time.realtimeSinceStartup - t0 > 60) { Fail("timeout loading " + scene); yield break; } yield return null; }
            ApplyLoadout(); // again, after scene load (HUD/health)
            float tf = Time.realtimeSinceStartup;
            while (hornet == null && Time.realtimeSinceStartup - tf < 10) { FindHornet(); if (hornet == null) yield return null; }
            heroRb = HeroController.instance.GetComponent<Rigidbody2D>();
            dojo = (bool?)loadout["dojo"] ?? false;
            if (loadout["start_x"] != null && heroRb != null) // stage 2a optional random start (Python sends it only if enabled)
            {   var hct = HeroController.instance.transform;
                hct.position = new Vector3((float)loadout["start_x"], hct.position.y, hct.position.z); heroRb.velocity = Vector2.zero; }
            physBefore = HeroPhys(); physFixed = EnsureHeroPhysics(); // guard: debug freeze/kinematic must never leak into a fight
            frame = 0; epTime = 0; fightTime = 0; fightStarted = true; // control gained now (human-record convention)
            done = win = loss = false; killTime = -1; lastState = ""; stateTime = 0; error = null;
            dmgDealt = dmgTaken = hitsDealt = hitsTaken = 0; hornetSeen = false; damageEvents.Clear(); lastHitFightTime = -100f; jumpHeld = 0f; hornetIdle = 0f; idleState = "";
            hornetAnchor = hornet != null ? (Vector2)hornet.transform.position : Vector2.zero;
            if (loadout["seed"] != null) UnityEngine.Random.InitState((int)loadout["seed"]); // reproducible boss RNG
            var gmi = GameManager.instance;
            bounds[0] = (float?)loadout["arena_xmin"] ?? -1f; bounds[1] = (float?)loadout["arena_xmax"] ?? gmi.sceneWidth + 1f;
            bounds[2] = (float?)loadout["arena_ymin"] ?? -1f; bounds[3] = (float?)loadout["arena_ymax"] ?? gmi.sceneHeight + 1f;
            { float m = (float?)loadout["oob_margin"] ?? 3f; bounds[0] -= m; bounds[1] += m; bounds[2] -= m; bounds[3] += m; } // walls/high jumps sit right on the arena rect -> only REAL escapes count
            view[0] = (float?)loadout["arena_xmin"] ?? 14f; view[1] = (float?)loadout["arena_xmax"] ?? 40f;
            view[2] = (float?)loadout["arena_ymin"] ?? 27f; view[3] = (float?)loadout["arena_ymax"] ?? 41f;
            Array.Copy(view, arena, 4); // true arena rect; view = its square hull (letterbox, pad rendered black)
            { float cx = (view[0] + view[1]) * 0.5f, cy = (view[2] + view[3]) * 0.5f, hs = Mathf.Max(view[1] - view[0], view[3] - view[2]) * 0.5f;
              view[0] = cx - hs; view[1] = cx + hs; view[2] = cy - hs; view[3] = cy + hs; } // square view: no stretching (pad beyond arena)
            visZ0 = (float?)loadout["vis_zmin"] ?? -2f; visZ1 = (float?)loadout["vis_zmax"] ?? 2f; visMask = (int?)loadout["vis_mask"] ?? -1; if ((string)loadout["vis_mask_mode"] == "fighters_only") visMask = -3; pins.Clear(); terrScene = "";
            cropHalf = (float?)loadout["crop_half"] ?? 2.5f;
            hornetMaxHp = hornet != null ? Math.Max(1, hornet.hp) : 1;
            heroMaxHp = PlayerData.instance.maxHealth;
            if (lockstep) Time.timeScale = 0f; else Time.timeScale = stepTimeScale;
            busy = false;
            var obs = Obs(false, resetVision); damageEvents.Clear(); obs["reset_seconds"] = Time.realtimeSinceStartup - t0; obs["hero_phys_before"] = physBefore; obs["hero_phys"] = physFixed;
            Send(new JObject { ["ok"] = true, ["obs"] = obs });
        }

        void Fail(string s) { busy = false; Send(Err(s)); }

        void ApplyLoadout()
        {
            var pd = PlayerData.instance;
            int masks = (int?)loadout["masks"] ?? 5;
            pd.maxHealth = masks; pd.maxHealthBase = masks; pd.health = masks; pd.prevHealth = masks;
            pd.nailDamage = 5 + 4 * ((int?)loadout["nail_level"] ?? 0);
            pd.hasDash = pd.canDash = (bool?)loadout["dash"] ?? true;
            pd.hasWalljump = pd.canWallJump = (bool?)loadout["claw"] ?? false;
            pd.hasDoubleJump = (bool?)loadout["wings"] ?? false;
            pd.hasShadowDash = pd.canShadowDash = (bool?)loadout["shade_cloak"] ?? false;
            pd.fireballLevel = (int?)loadout["fireball"] ?? 1; pd.hasSpell = pd.fireballLevel > 0;
            pd.quakeLevel = 0; pd.screamLevel = 0;
            pd.MPCharge = (int?)loadout["soul"] ?? 0; pd.MPReserve = 0;
            // charms: list of charm ids to equip (default none)
            for (int i = 1; i <= 40; i++) pd.SetBool("equippedCharm_" + i, false);
            pd.equippedCharms.Clear();
            if (loadout["charms"] is JArray ch) foreach (var c in ch) { int id = (int)c; pd.SetBool("equippedCharm_" + id, true); pd.SetBool("gotCharm_" + id, true); pd.equippedCharms.Add(id); }
            if ((bool?)loadout["unbreakable_strength"] ?? false) { pd.SetBool("fragileStrength_unbreakable", true); pd.SetBool("brokenCharm_25", false); } // Unbreakable Strength (charm 25)
            pd.CalculateNotchesUsed();
            if (HeroController.instance != null) HeroController.instance.CharmUpdate();
            PlayMakerFSM.BroadcastEvent("CHARM INDICATOR CHECK");
            PlayMakerFSM.BroadcastEvent("HUD IN");
            PlayMakerFSM.BroadcastEvent("UPDATE NAIL DAMAGE");
        }

        void FindHornet()
        {
            foreach (var hm in FindObjectsOfType<HealthManager>())
                if (hm.gameObject.name.StartsWith("Hornet Boss"))
                {
                    hornet = hm; hornetRb = hm.GetComponent<Rigidbody2D>();
                    hornetFsm = PlayMakerFSM.FindFsmOnGameObject(hm.gameObject, "Control");
                    return;
                }
        }

        void Track(float dt)
        {
            jumpHeld = IsHeld("jump") ? jumpHeld + dt : 0f;
            if (!fightStarted || done) return;
            fightTime += dt;
            string s = hornetFsm != null ? hornetFsm.ActiveStateName : "";
            if (s == lastState) stateTime += dt; else { lastState = s; stateTime = 0; }
            // hornet_idle_s: reset when Hornet moved > 0.05u from anchor or FSM state name changed (only use of FSM state in v1 flags)
            if (hornet != null)
            {
                Vector2 hpos = hornet.transform.position;
                if ((hpos - hornetAnchor).magnitude > 0.05f || s != idleState) { hornetAnchor = hpos; idleState = s; hornetIdle = 0f; } else hornetIdle += dt;
            }
            var hc = HeroController.instance;
            if (dojo && hc != null && PlayerData.instance.health < PlayerData.instance.maxHealth) // dojo backstop: HP straight back up
                PlayerData.instance.health = PlayerData.instance.maxHealth;
            if (hornet != null) hornetSeen = true;
            if (hornet != null && (hornet.hp <= 0 || hornet.isDead)) MarkWin("hp");
            else if (hornetSeen && hornet == null) MarkWin("boss destroyed"); // GG boss object removed on death
            else if (hc != null && (PlayerData.instance.health <= 0 || hc.cState.dead)) { done = loss = true; }
            else if (hc != null)
            {   // sanity guard: Knight outside arena bounds -> episode ends as error (logged)
                Vector2 p = hc.transform.position;
                if (p.x < bounds[0] || p.x > bounds[1] || p.y < bounds[2] || p.y > bounds[3])
                {
                    done = true; error = "out_of_arena";
                    Log($"OUT OF ARENA frame {frame} pos {p} parent {(hc.transform.parent ? hc.transform.parent.name : "-")} transition {hc.transitionState} scene {UnityEngine.SceneManagement.SceneManager.GetActiveScene().name}");
                }
            }
        }

        // ---------------- observation ----------------
        static float R(float v) => (float)Math.Round(v, 3);

        JObject Obs(bool image, bool vision)
        {
            var o = new JObject { ["frame"] = frame, ["time"] = R(epTime), ["fight_time"] = R(fightTime), ["scene"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name };
            var hc = HeroController.instance; Vector2 kp = Vector2.zero;
            if (hc != null)
            {
                if (heroRb == null) heroRb = hc.GetComponent<Rigidbody2D>();
                kp = hc.transform.position; var v = heroRb != null ? heroRb.velocity : Vector2.zero; var cs = hc.cState;
                o["knight"] = new JObject
                {
                    ["x"] = R(kp.x), ["y"] = R(kp.y), ["vx"] = R(v.x), ["vy"] = R(v.y), ["facing"] = cs.facingRight ? 1 : -1,
                    ["grounded"] = cs.onGround, ["dashing"] = cs.dashing, ["invuln"] = cs.invulnerable || cs.shadowDashing,
                    ["attacking"] = cs.attacking, ["casting"] = cs.focusing, ["recoiling"] = cs.recoiling, ["jumping"] = cs.jumping,
                    ["parent"] = hc.transform.parent ? hc.transform.parent.name : "", ["accepting_input"] = hc.acceptingInput,
                    ["hp"] = PlayerData.instance.health, ["max_hp"] = PlayerData.instance.maxHealth, ["soul"] = PlayerData.instance.MPCharge,
                };
                if (heroRb != null) { o["knight"]["kinematic"] = heroRb.isKinematic; o["knight"]["gravity_scale"] = R(heroRb.gravityScale); }
            }
            if (hornet == null && UnityEngine.SceneManagement.SceneManager.GetActiveScene().name.Contains("Hornet")) FindHornet();
            var h = new JObject { ["present"] = hornet != null && hornet.gameObject.activeInHierarchy };
            if (hornet != null)
            {
                Vector2 hp = hornet.transform.position; var hv = hornetRb != null ? hornetRb.velocity : Vector2.zero;
                h["x"] = R(hp.x); h["y"] = R(hp.y); h["vx"] = R(hv.x); h["vy"] = R(hv.y);
                h["facing"] = hornet.transform.localScale.x < 0 ? 1 : -1; // Hornet sprite faces left at +scale
                h["hp"] = hornet.hp; h["max_hp"] = hornetMaxHp; h["state"] = lastState == "" && hornetFsm != null ? hornetFsm.ActiveStateName : lastState; h["state_time"] = R(stateTime);
            }
            else { h["x"] = 0; h["y"] = 0; h["vx"] = 0; h["vy"] = 0; h["facing"] = 1; h["hp"] = 0; h["max_hp"] = 1; h["state"] = ""; h["state_time"] = 0; }
            o["hornet"] = h;
            // hazards: active DamageHero objects (needle, threads, spikes...) except Hornet's own body, nearest 16 within 20u
            var hz = new List<KeyValuePair<float, JObject>>(); var hzBox = new List<Bounds?>();
            foreach (var d in FindObjectsOfType<DamageHero>())
            {
                if (!d.isActiveAndEnabled || d.damageDealt <= 0) continue;
                if (hornet != null && d.gameObject == hornet.gameObject) continue;
                Vector2 p = d.transform.position; float dist = (p - kp).magnitude; if (dist > 20f) continue;
                var rb = d.GetComponent<Rigidbody2D>(); var v = rb != null ? rb.velocity : Vector2.zero;
                var bx = ColBounds(d.gameObject); string kind = HazardKind(d.gameObject.name);
                var jo = new JObject { ["type"] = d.gameObject.name, ["x"] = R(p.x), ["y"] = R(p.y), ["vx"] = R(v.x), ["vy"] = R(v.y),
                    ["w"] = bx.HasValue ? R(bx.Value.size.x) : 0f, ["h"] = bx.HasValue ? R(bx.Value.size.y) : 0f, ["kind"] = kind };
                hz.Add(new KeyValuePair<float, JObject>(dist, jo));
                hzBox.Add(bx);
            }
            var order = new List<int>(); for (int i = 0; i < hz.Count; i++) order.Add(i);
            order.Sort((a, b) => hz[a].Key.CompareTo(hz[b].Key));
            var arr = new JArray(); for (int i = 0; i < order.Count && i < 16; i++) arr.Add(hz[order[i]].Value);
            o["hazards"] = arr;
            o["arena"] = new JObject { ["xmin"] = bounds[0], ["xmax"] = bounds[1], ["ymin"] = bounds[2], ["ymax"] = bounds[3] };
            o["dmg_dealt"] = dmgDealt; o["dmg_taken"] = dmgTaken; o["hits_dealt"] = hitsDealt; o["hits_taken"] = hitsTaken;
            o["error"] = error; o["timescale"] = stepTimeScale;
            if (GameManager.instance != null && GameManager.instance.sceneWidth > 0)
            { o["scene_w"] = GameManager.instance.sceneWidth; o["scene_h"] = GameManager.instance.sceneHeight; }
            o["done"] = done; o["win"] = win; o["loss"] = loss; o["kill_time"] = killTime >= 0 ? (JToken)R(killTime) : JValue.CreateNull();
            if (image) AddImage(o);
            if (vision)
            {
                var objs = new JArray();
                if (hc != null) AddObj(objs, "knight", ColBounds(hc.gameObject), heroRb != null ? heroRb.velocity : Vector2.zero);
                if (hornet != null && hornet.gameObject.activeInHierarchy) AddObj(objs, "hornet", ColBounds(hornet.gameObject), hornetRb != null ? hornetRb.velocity : Vector2.zero);
                for (int i = 0; i < order.Count && i < 16; i++)
                {
                    var d0 = hz[order[i]].Value; var bx = hzBox[order[i]]; if (!bx.HasValue) continue;
                    AddObj(objs, (string)d0["kind"], bx, new Vector2((float)d0["vx"], (float)d0["vy"]));
                }
                string adir; var sb = SlashBounds(hc, out adir); if (sb.HasValue) AddObj(objs, "slash", sb, Vector2.zero);
                var vis = new JObject { ["w"] = VisN, ["h"] = VisN, ["view"] = new JObject { ["xmin"] = view[0], ["xmax"] = view[1], ["ymin"] = view[2], ["ymax"] = view[3] }, ["objects"] = objs };
                AddVisionGray(vis);
                o["vision"] = vis;
                o["fair"] = FairBlock(hc, adir);
                o["reward_info"] = new JObject { ["hornet_hp"] = hornet != null ? hornet.hp : 0, ["hornet_max_hp"] = hornetMaxHp, ["dmg_dealt"] = dmgDealt, ["dmg_taken"] = dmgTaken, ["hits_dealt"] = hitsDealt, ["hits_taken"] = hitsTaken };
                var evs = new JArray(); foreach (var e in damageEvents) evs.Add(e.DeepClone());
                bool oob = hc != null && (kp.x < bounds[0] || kp.x > bounds[1] || kp.y < bounds[2] || kp.y > bounds[3]);
                o["flags"] = new JObject { ["knight_oob"] = oob, ["hornet_idle_s"] = R(hornetIdle), ["damage_events"] = evs };
            }
            return o;
        }

        // ---------------- vision helpers ----------------
        const int VisN = 86;
        static string HazardKind(string name)
        {
            if (name.IndexOf("Needle", StringComparison.OrdinalIgnoreCase) >= 0) return "needle";
            foreach (var k in new[] { "Sphere", "Thread", "Silk", "Strand" }) if (name.IndexOf(k, StringComparison.OrdinalIgnoreCase) >= 0) return "sphere";
            return "spikes";
        }

        // union of enabled Collider2D bounds on the object (falls back to children if none on the root)
        static Bounds? ColBounds(GameObject go)
        {
            Bounds? u = null;
            var cols = go.GetComponents<Collider2D>();
            if (cols.Length == 0) cols = go.GetComponentsInChildren<Collider2D>();
            foreach (var c in cols)
            {
                if (c == null || !c.enabled || c.isTrigger && c.GetComponent<DamageHero>() == null && c.gameObject != go) continue;
                var b = c.bounds; if (b.size.x <= 0f && b.size.y <= 0f) continue;
                if (u.HasValue) { var t = u.Value; t.Encapsulate(b); u = t; } else u = b;
            }
            return u;
        }

        void AddObj(JArray arr, string type, Bounds? bb, Vector2 v)
        {
            if (!bb.HasValue) return; var b = bb.Value;
            float sx = VisN / (view[1] - view[0]), sy = VisN / (view[3] - view[2]);
            arr.Add(new JObject
            {
                ["type"] = type,
                ["x0"] = R((b.min.x - view[0]) * sx), ["x1"] = R((b.max.x - view[0]) * sx),
                ["y0"] = R((view[3] - b.max.y) * sy), ["y1"] = R((view[3] - b.min.y) * sy),
                ["vx"] = R(v.x), ["vy"] = R(v.y), ["wx"] = R(b.center.x), ["wy"] = R(b.center.y)
            });
        }

        // Knight's active nail slash collider (only while cState.attacking). attack_dir from which slash object is active.
        static Bounds? SlashBounds(HeroController hc, out string dir)
        {
            dir = "";
            if (hc == null || !hc.cState.attacking) return null;
            var cands = new[] { new KeyValuePair<NailSlash, string>(hc.normalSlash, "side"), new KeyValuePair<NailSlash, string>(hc.alternateSlash, "side"),
                                new KeyValuePair<NailSlash, string>(hc.upSlash, "up"), new KeyValuePair<NailSlash, string>(hc.downSlash, "down") };
            foreach (var kv in cands)
            {
                if (kv.Key == null || !kv.Key.gameObject.activeInHierarchy) continue;
                var col = kv.Key.GetComponent<Collider2D>(); if (col == null || !col.enabled) continue;
                dir = kv.Value; return col.bounds;
            }
            dir = hc.cState.upAttacking ? "up" : hc.cState.downAttacking ? "down" : "side"; // attacking but no collider active this frame
            return null;
        }

        // fair block: Knight state straight from HeroController.cState (what a human sees) + best-effort Hornet contact (no FSM).
        static System.Reflection.FieldInfo djField;
        JObject FairBlock(HeroController hc, string adir)
        {
            bool wl = false, wr = false, ws = false, dj = false, flash = false;
            if (hc != null)
            {
                var cs = hc.cState; ws = cs.wallSliding; dj = cs.doubleJumping; // fallback; prefer private HeroController.doubleJumped via reflection (stays true until landing)
                if (djField == null) djField = typeof(HeroController).GetField("doubleJumped", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
                if (djField != null) dj = (bool)djField.GetValue(hc);
                // best effort: touchingWall + facing. While wall sliding the Knight faces away from the wall in HK, so wall side = opposite of facing.
                if (cs.touchingWall) { bool right = ws ? !cs.facingRight : cs.facingRight; if (right) wr = true; else wl = true; }
                // hit_flash best effort: invulnerable (not shadow dash) while recoiling or within 1.3 s of the last damage taken (HK i-frame blink)
                flash = cs.invulnerable && !cs.shadowDashing && (cs.recoiling || fightTime - lastHitFightTime < 1.3f);
            }
            bool hg = false, hw = false;
            if (hornet != null && hornet.gameObject.activeInHierarchy)
            {   // Hornet grounded / on_wall: best effort, physics only. Near-zero velocity + Terrain-layer (8) raycast just below / beside her collider.
                var bb = ColBounds(hornet.gameObject); var hv = hornetRb != null ? hornetRb.velocity : Vector2.zero;
                if (bb.HasValue)
                {
                    var b = bb.Value; int mask = 1 << 8;
                    hg = Mathf.Abs(hv.y) < 0.1f && Physics2D.Raycast(new Vector2(b.center.x, b.min.y + 0.05f), Vector2.down, 0.3f, mask).collider != null;
                    hw = Mathf.Abs(hv.x) < 0.1f && (Physics2D.Raycast(b.center, Vector2.left, b.extents.x + 0.3f, mask).collider != null || Physics2D.Raycast(b.center, Vector2.right, b.extents.x + 0.3f, mask).collider != null);
                }
            }
            return new JObject { ["wall_l"] = wl, ["wall_r"] = wr, ["wall_sliding"] = ws, ["attack_dir"] = adir ?? "", ["double_jump_used"] = dj, ["jump_held"] = R(jumpHeld), ["hit_flash"] = flash, ["hornet_grounded"] = hg, ["hornet_on_wall"] = hw };
        }

        // ---------------- vision debug (layers query, mask override, placement for visibility proofs) ----------------
        static JArray LayersOf(GameObject go)
        {
            var set = new SortedSet<int>(); if (go != null) foreach (var r in go.GetComponentsInChildren<Renderer>(true)) set.Add(r.gameObject.layer);
            var a = new JArray(); foreach (var l in set) a.Add(l); return a;
        }
        static JObject RendInfo(Renderer r)
        {
            var b = r.bounds; return new JObject { ["name"] = r.gameObject.name, ["path"] = r.transform.parent != null ? r.transform.parent.name + "/" + r.gameObject.name : r.gameObject.name,
                ["layer"] = r.gameObject.layer, ["sort"] = r.sortingLayerName, ["z"] = R(r.transform.position.z), ["x0"] = R(b.min.x), ["x1"] = R(b.max.x), ["y0"] = R(b.min.y), ["y1"] = R(b.max.y), ["enabled"] = r.enabled && r.gameObject.activeInHierarchy };
        }
        List<GameObject> NeedleObjs()
        {
            var l = new List<GameObject>(); var sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
            foreach (var g in Resources.FindObjectsOfTypeAll<GameObject>())
                if (g.scene == sc && g.name.IndexOf("Needle", StringComparison.OrdinalIgnoreCase) >= 0 && g.GetComponent<DamageHero>() != null) l.Add(g);
            return l;
        }
        // vis_mask -2 = auto: main mask restricted to layers drawn by tracked objects (Knight, Hornet, every DamageHero in scene incl. inactive
        // needle/threads) + Terrain(8) + renderer layers of terrain colliders -> scenery-only layers (leafy pillar decor) drop out.
        int autoMask; string autoScene = "";
        int AutoMask(Camera main)
        {
            var sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene(); if (autoScene == sc.name + (hornet != null)) return autoMask;
            int m = 1 << 8; System.Action<GameObject> add = g => { if (g == null) return; m |= 1 << g.layer; foreach (var r in g.GetComponentsInChildren<Renderer>(true)) m |= 1 << r.gameObject.layer; };
            if (HeroController.instance != null) add(HeroController.instance.gameObject); if (hornet != null) add(hornet.gameObject);
            foreach (var d in Resources.FindObjectsOfTypeAll<DamageHero>()) if (d.gameObject.scene == sc) add(d.gameObject);
            foreach (var c in FindObjectsOfType<Collider2D>()) if (c.gameObject.layer == 8 && !c.isTrigger) add(c.gameObject);
            autoMask = m & main.cullingMask; autoScene = sc.name + (hornet != null); Log("vision auto mask " + autoMask); return autoMask;
        }
        // vis_mask -3 = fighters_only: explicit allow-list Player 9, Enemies 11, Attack 17, enemy attacks/needle 22, plus any other layer
        // that a renderer UNDER Knight / Hornet / a scene DamageHero sits on (their own body/attack sprites), never Default 0 (leafy decor
        // gg_bush*, floor-edge black_solid*, HeroLight, Vignette), UI 5, Terrain FX 8 (dust/chunks), Grass 21. Floor/walls drawn as lines.
        const int FighterBase = (1 << 9) | (1 << 11) | (1 << 17) | (1 << 22), FighterDeny = (1 << 0) | (1 << 5) | (1 << 8) | (1 << 21);
        int fighterMask; string fighterScene = "";
        int FighterMask(Camera main)
        {
            var sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene(); if (fighterScene == sc.name + (hornet != null)) return fighterMask;
            int m = FighterBase; System.Action<GameObject> add = g => { if (g == null) return; m |= 1 << g.layer; foreach (var r in g.GetComponentsInChildren<Renderer>(true)) m |= 1 << r.gameObject.layer; };
            if (HeroController.instance != null) add(HeroController.instance.gameObject); if (hornet != null) add(hornet.gameObject);
            foreach (var d in Resources.FindObjectsOfTypeAll<DamageHero>()) if (d.gameObject.scene == sc) add(d.gameObject);
            fighterMask = m & ~FighterDeny; fighterScene = sc.name + (hornet != null); Log("vision fighters_only mask " + fighterMask); return fighterMask;
        }
        // floor / walls / ceiling world coords from solid Terrain(8) colliders around the arena centre (fallback: arena rect edges)
        float[] terr = new float[4]; string terrScene = "";
        float[] TerrainLines()
        {
            var sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene(); if (terrScene == sc.name) return terr;
            float cx = (arena[0] + arena[1]) * 0.5f, cy = (arena[2] + arena[3]) * 0.5f;
            float fl = float.NegativeInfinity, ce = float.PositiveInfinity, wl = float.NegativeInfinity, wr = float.PositiveInfinity;
            foreach (var c in FindObjectsOfType<Collider2D>())
            {
                if (c.gameObject.layer != 8 || c.isTrigger) continue; var b = c.bounds;
                if (b.min.x < cx && b.max.x > cx) { if (b.max.y <= cy) fl = Mathf.Max(fl, b.max.y); else if (b.min.y >= cy) ce = Mathf.Min(ce, b.min.y); }
                if (b.min.y < cy && b.max.y > cy - 2f) { if (b.max.x <= cx) wl = Mathf.Max(wl, b.max.x); else if (b.min.x >= cx) wr = Mathf.Min(wr, b.min.x); }
            }
            terr[0] = float.IsInfinity(wl) ? arena[0] : wl; terr[1] = float.IsInfinity(wr) ? arena[1] : wr;
            terr[2] = float.IsInfinity(fl) ? arena[2] : fl; terr[3] = ce; // ceiling may be +inf = not drawn
            terrScene = sc.name; Log("vision terrain lines wallL " + terr[0] + " wallR " + terr[1] + " floor " + terr[2] + " ceil " + terr[3]); return terr;
        }
        const byte LineGray = 140; public static bool visLines = false;
        void DrawTerrainLines(byte[] g, int n)
        {
            if (!visLines) return;   // collider-based floor/wall detection picked wrong colliders (lines misplaced) -> off by default; geometry is in the numbers stream
            var t = TerrainLines(); float px = n / (view[1] - view[0]);
            int X(float wx) => Mathf.Clamp(Mathf.RoundToInt((wx - view[0]) * px), 0, n - 1);
            int Y(float wy) => Mathf.Clamp(Mathf.RoundToInt((view[3] - wy) * px), 0, n - 1);
            float x0 = Mathf.Max(t[0], arena[0]), x1 = Mathf.Min(t[1], arena[1]), y0 = Mathf.Max(t[2], arena[2]), y1 = Mathf.Min(t[3], arena[3]);
            int a = X(x0), b = X(x1) == n - 1 ? n - 1 : X(x1), top = Y(y1), bot = Y(y0);
            for (int x = a; x <= b; x++) { g[bot * n + x] = Math.Max(g[bot * n + x], LineGray); if (!float.IsInfinity(t[3]) && t[3] <= arena[3]) g[top * n + x] = Math.Max(g[top * n + x], LineGray); }
            for (int y = top; y <= bot; y++) { g[y * n + a] = Math.Max(g[y * n + a], LineGray); g[y * n + b] = Math.Max(g[y * n + b], LineGray); }
        }
        // test placement pins: re-applied every LateUpdate (before rendering) so Hornet keeps her FSM/renderer/tracking alive
        readonly Dictionary<string, Vector3> pins = new Dictionary<string, Vector3>(); GameObject pinNeedle;
        JObject physBefore, physFixed;
        JObject HeroPhys()
        {
            var hc = HeroController.instance; var o = new JObject(); if (hc == null) return o;
            var rb = hc.GetComponent<Rigidbody2D>(); var col = hc.GetComponent<Collider2D>();
            if (rb != null) { o["kinematic"] = rb.isKinematic; o["body_type"] = rb.bodyType.ToString(); o["gravity_scale"] = R(rb.gravityScale); o["simulated"] = rb.simulated; o["constraints"] = rb.constraints.ToString(); }
            o["collider_enabled"] = col != null && col.enabled; o["phys_gravity_y"] = R(Physics2D.gravity.y); o["pins"] = pins.Count;
            return o;
        }
        JObject EnsureHeroPhysics()
        {   // restore normal hero physics: not kinematic, simulated, gravity on, collider on, no pins
            var hc = HeroController.instance; var fixes = new JArray(); if (hc == null) return new JObject { ["fixes"] = fixes };
            if (pins.Count > 0) { pins.Clear(); fixes.Add("pins"); }
            var rb = hc.GetComponent<Rigidbody2D>(); var col = hc.GetComponent<Collider2D>();
            if (rb != null)
            {
                if (rb.isKinematic || rb.bodyType != RigidbodyType2D.Dynamic) { rb.bodyType = RigidbodyType2D.Dynamic; rb.isKinematic = false; fixes.Add("kinematic"); }
                if (!rb.simulated) { rb.simulated = true; fixes.Add("simulated"); }
                if (rb.gravityScale < 0.1f) { float g = 0.79f; try { var f = typeof(HeroController).GetField("DEFAULT_GRAVITY"); if (f != null) g = Convert.ToSingle(f.GetValue(f.IsStatic ? null : hc)); } catch { } rb.gravityScale = g; fixes.Add("gravity_scale"); }
            }
            if (col != null && !col.enabled) { col.enabled = true; fixes.Add("collider"); }
            if (fixes.Count > 0) Log("HERO PHYSICS GUARD fixed: " + fixes.ToString(Newtonsoft.Json.Formatting.None) + " before " + physBefore?.ToString(Newtonsoft.Json.Formatting.None));
            var r = HeroPhys(); r["fixes"] = fixes; return r;
        }
        void ApplyPins()
        {
            if (pins.Count == 0) return; Vector3 p;
            if (pins.TryGetValue("knight", out p) && HeroController.instance != null) { var t = HeroController.instance.transform; t.position = new Vector3(p.x, p.y, t.position.z); if (heroRb != null) heroRb.velocity = Vector2.zero; }
            if (pins.TryGetValue("hornet", out p) && hornet != null) { var t = hornet.transform; t.position = new Vector3(p.x, p.y, t.position.z); if (hornetRb != null) hornetRb.velocity = Vector2.zero; }
            if (pins.TryGetValue("needle", out p) && pinNeedle != null) { pinNeedle.transform.position = new Vector3(p.x, p.y, 0f); }
        }
        void VisDebug(JObject req)
        {
            string op = (string)req["op"] ?? "layers"; var main = GameCameras.instance?.mainCamera; var res = new JObject { ["ok"] = true, ["op"] = op };
            if (req["mask"] != null) visMask = (int)req["mask"];
            if (op == "unpin") { pins.Clear(); var urb = HeroController.instance != null ? HeroController.instance.GetComponent<Rigidbody2D>() : null; if (urb != null && urb.isKinematic) urb.isKinematic = false; }
            if (op == "layers")
            {
                var per = new SortedDictionary<int, JObject>(); var rl = new JArray();
                foreach (var r in FindObjectsOfType<Renderer>())
                {
                    if (!r.enabled) continue; var b = r.bounds; float z = r.transform.position.z;
                    if (b.max.x < view[0] || b.min.x > view[1] || b.max.y < view[2] || b.min.y > view[3] || z < visZ0 || z > visZ1) continue;
                    int L = r.gameObject.layer;
                    if (!per.TryGetValue(L, out var e)) { e = per[L] = new JObject { ["layer"] = L, ["name"] = LayerMask.LayerToName(L), ["count"] = 0, ["in_main_mask"] = main != null && (main.cullingMask & (1 << L)) != 0, ["samples"] = new JArray() }; }
                    e["count"] = (int)e["count"] + 1; var sm = (JArray)e["samples"]; if (sm.Count < 12 && !sm.ToString().Contains("\"" + r.gameObject.name + "\"")) sm.Add(r.gameObject.name);
                    if (rl.Count < 400) rl.Add(RendInfo(r));
                }
                var la = new JArray(); foreach (var kv in per) la.Add(kv.Value); res["layers"] = la; res["renderers"] = rl;
                var tr = new JObject();
                var hc = HeroController.instance; if (hc != null) tr["knight"] = new JObject { ["go_layer"] = hc.gameObject.layer, ["renderer_layers"] = LayersOf(hc.gameObject) };
                if (hornet != null) tr["hornet"] = new JObject { ["go_layer"] = hornet.gameObject.layer, ["renderer_layers"] = LayersOf(hornet.gameObject) };
                var hz = new JObject(); var sc = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
                foreach (var d in Resources.FindObjectsOfTypeAll<DamageHero>())
                {
                    if (d.gameObject.scene != sc || (hornet != null && d.gameObject == hornet.gameObject)) continue;
                    string k = d.gameObject.name; if (hz[k] != null) continue;
                    hz[k] = new JObject { ["kind"] = HazardKind(k), ["go_layer"] = d.gameObject.layer, ["renderer_layers"] = LayersOf(d.gameObject), ["active"] = d.gameObject.activeInHierarchy };
                }
                tr["hazards"] = hz;
                var terr = new JObject();
                foreach (var c in FindObjectsOfType<Collider2D>())
                {
                    if (c.gameObject.layer != 8 || c.isTrigger) continue; var b = c.bounds;
                    if (b.max.x < view[0] || b.min.x > view[1] || b.max.y < view[2] || b.min.y > view[3]) continue;
                    terr[c.gameObject.name + "#" + c.GetInstanceID()] = new JObject { ["go_layer"] = c.gameObject.layer, ["renderer_layers"] = LayersOf(c.gameObject), ["x0"] = R(b.min.x), ["x1"] = R(b.max.x), ["y0"] = R(b.min.y), ["y1"] = R(b.max.y) };
                }
                tr["terrain_colliders"] = terr; res["tracked"] = tr;
                res["main_mask"] = main != null ? main.cullingMask : 0; res["vis_mask"] = visMask;
                // per-layer foreground renders of the arena view (86x86 gray), to see what each layer draws
                if ((bool?)req["per_layer"] ?? true)
                {
                    int keep = visMask; var pl = new JObject();
                    foreach (var kv in per) { visMask = 1 << kv.Key; var v = new JObject(); AddVisionGray(v); pl[kv.Key.ToString()] = v["gray"]; }
                    visMask = keep; res["per_layer_gray"] = pl;
                }
            }
            else if (op == "place")
            {
                if (req["knight"] is JArray kp && HeroController.instance != null)
                {
                    var hc = HeroController.instance; var rb = hc.GetComponent<Rigidbody2D>();
                    hc.transform.position = new Vector3((float)kp[0], (float)kp[1], hc.transform.position.z); pins["knight"] = new Vector3((float)kp[0], (float)kp[1], 0f);
                    if (rb != null) { rb.velocity = Vector2.zero; rb.isKinematic = (bool?)req["freeze"] ?? true; }
                }
                if (req["hornet"] is JArray hp && hornet != null)
                {
                    hornet.transform.position = new Vector3((float)hp[0], (float)hp[1], hornet.transform.position.z); // FSM + renderer stay live
                    if (hornetRb != null) hornetRb.velocity = Vector2.zero; pins["hornet"] = new Vector3((float)hp[0], (float)hp[1], 0f);
                }
                if (req["needle"] is JArray np)
                {
                    var ns = NeedleObjs(); var info = new JArray();
                    foreach (var g in ns) info.Add(g.name + (g.transform.parent != null ? " <" + g.transform.parent.name : ""));
                    res["needles_found"] = info;
                    GameObject n = null; foreach (var g in ns) if (g.name == "Needle") n = g; if (n == null && ns.Count > 0) n = ns[0];
                    if (n != null)
                    {
                        n.transform.SetParent(null, true); n.SetActive(true);
                        foreach (var f in n.GetComponents<PlayMakerFSM>()) f.enabled = false;
                        n.transform.position = new Vector3((float)np[0], (float)np[1], 0f); n.transform.rotation = Quaternion.identity;
                        var rb = n.GetComponent<Rigidbody2D>(); if (rb != null) { rb.velocity = Vector2.zero; rb.isKinematic = true; }
                        foreach (var r in n.GetComponentsInChildren<Renderer>(true)) r.enabled = true;
                        res["needle"] = n.name; res["needle_layers"] = LayersOf(n); pinNeedle = n; pins["needle"] = new Vector3((float)np[0], (float)np[1], 0f);
                    }
                }
            }
            res["vis_mask"] = visMask; if (main != null) res["auto_mask"] = AutoMask(main); if (main != null) res["fighter_mask"] = FighterMask(main); res["terrain_lines"] = new JArray(terr[0], terr[1], terr[2], float.IsInfinity(terr[3]) ? 999f : terr[3]);
            Send(res);
        }

        // Dedicated hidden cameras (never touch the main camera): foreground-only square arena view + Hornet pose crop.
        // Foreground = objects whose world z is in [vis_zmin, vis_zmax] (fighters/hazards/floor at z~0; parallax/background far behind,
        // foreground fog/crowd in front are clipped by the near/far planes) and in layer mask vis_mask (-1 = main camera mask).
        Camera visCam; RenderTexture visRt; Texture2D visTex; float visZ0 = -2f, visZ1 = 2f, cropHalf = 2.5f; int visMask = -1;
        RenderTexture cropRt; Texture2D cropTex; const int CropN = 32;
        void AddVisionGray(JObject vis)
        {
            var main = GameCameras.instance?.mainCamera; if (main == null) { vis["gray"] = Convert.ToBase64String(new byte[VisN * VisN]); vis["hornet_crop"] = Convert.ToBase64String(new byte[CropN * CropN]); return; }
            if (visRt == null) { visRt = new RenderTexture(VisN * 4, VisN * 4, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); visTex = null; }
            // render at 4x then box-filter down on the GPU -> antialiased 86x86 (thin sprites don't vanish)
            var small = RenderTexture.GetTemporary(VisN, VisN, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            if (visTex == null) visTex = new Texture2D(VisN, VisN, TextureFormat.RGB24, false);
            float hs = (view[1] - view[0]) * 0.5f;
            RenderGrayTo(main, (view[0] + view[1]) * 0.5f, (view[2] + view[3]) * 0.5f, hs, visRt);
            Graphics.Blit(visRt, small);
            float px = VisN / (view[1] - view[0]); // letterbox: everything outside the true arena rect -> black (aspect preserved, no stretch)
            vis["gray"] = ReadGray(small, visTex, VisN, Mathf.FloorToInt((arena[0] - view[0]) * px), Mathf.CeilToInt((arena[1] - view[0]) * px),
                                   Mathf.FloorToInt((view[3] - arena[3]) * px), Mathf.CeilToInt((view[3] - arena[2]) * px), visMask == -3 ? (Action<byte[], int>)DrawTerrainLines : null);
            vis["arena_px"] = new JArray(Mathf.FloorToInt((arena[0] - view[0]) * px), Mathf.CeilToInt((arena[1] - view[0]) * px), Mathf.FloorToInt((view[3] - arena[3]) * px), Mathf.CeilToInt((view[3] - arena[2]) * px));
            vis["color_space"] = QualitySettings.activeColorSpace.ToString();
            RenderTexture.ReleaseTemporary(small);
            // Hornet pose crop: 32x32 from a 128x128 foreground render centred on her
            if (cropRt == null) { cropRt = new RenderTexture(CropN * 4, CropN * 4, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); cropTex = new Texture2D(CropN, CropN, TextureFormat.RGB24, false); }
            Bounds? hb = hornet != null ? ColBounds(hornet.gameObject) : null;
            if (hb.HasValue)
            {
                var s2 = RenderTexture.GetTemporary(CropN, CropN, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                RenderGrayTo(main, hb.Value.center.x, hb.Value.center.y, cropHalf, cropRt); Graphics.Blit(cropRt, s2);
                vis["hornet_crop"] = ReadGray(s2, cropTex, CropN); RenderTexture.ReleaseTemporary(s2);
                vis["crop_center"] = new JArray(R(hb.Value.center.x), R(hb.Value.center.y)); vis["crop_half"] = cropHalf;
            }
            else vis["hornet_crop"] = Convert.ToBase64String(new byte[CropN * CropN]);
        }
        void RenderGrayTo(Camera main, float cx, float cy, float half, RenderTexture rtx)
        {
            if (visCam == null)
            {
                var go = new GameObject("HkGymVisionCam"); go.hideFlags = HideFlags.HideAndDontSave; UnityEngine.Object.DontDestroyOnLoad(go);
                visCam = go.AddComponent<Camera>(); visCam.enabled = false; visCam.orthographic = true;
            }
            visCam.cullingMask = visMask == -1 ? main.cullingMask : visMask == -2 ? AutoMask(main) : visMask == -3 ? FighterMask(main) : visMask; visCam.backgroundColor = Color.black; visCam.clearFlags = CameraClearFlags.SolidColor;
            visCam.allowHDR = false; visCam.allowMSAA = false;
            float camZ = main.transform.position.z;
            visCam.transform.position = new Vector3(cx, cy, camZ); visCam.transform.rotation = Quaternion.identity;
            visCam.nearClipPlane = Mathf.Max(0.01f, visZ0 - camZ); visCam.farClipPlane = Mathf.Max(visCam.nearClipPlane + 0.1f, visZ1 - camZ);
            visCam.orthographicSize = half; visCam.aspect = 1f;
            visCam.targetTexture = rtx; visCam.Render(); visCam.targetTexture = null;
        }
        static string ReadGray(RenderTexture src, Texture2D tx, int n, int lx0 = 0, int lx1 = int.MaxValue, int ly0 = 0, int ly1 = int.MaxValue, Action<byte[], int> post = null)
        {
            var prevA = RenderTexture.active; RenderTexture.active = src;
            tx.ReadPixels(new Rect(0, 0, n, n), 0, 0); RenderTexture.active = prevA; // no Apply: CPU copy is read directly (GPU upload was wasted)
            var px = tx.GetPixels32(); var g = new byte[n * n];
            for (int y = 0; y < n; y++) for (int x = 0; x < n; x++)
            { if (x < lx0 || x >= lx1 || y < ly0 || y >= ly1) continue; var c = px[(n - 1 - y) * n + x]; g[y * n + x] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8); }
            post?.Invoke(g, n); return Convert.ToBase64String(g);
        }

        // Screen capture = the final displayed backbuffer (post effects, correct colours) copied at end of frame;
        // the main camera is never re-rendered or retargeted, so nothing changes on the user's screen.
        RenderTexture capFull; bool capOn; long capFrame = -1;
        IEnumerator CapLoop()
        {
            while (true)
            {
                yield return new WaitForEndOfFrame();
                if (!connected || !(capOn || bbOn)) continue;
                if (!capOn && bbStride > 1 && frame % bbStride != 0) continue; // speed round: black box keeps only every Nth frame
                if (capFull == null || capFull.width != Screen.width || capFull.height != Screen.height)
                { if (capFull != null) capFull.Release(); capFull = new RenderTexture(Screen.width, Screen.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); }
                ScreenCapture.CaptureScreenshotIntoRenderTexture(capFull); capFrame = frame;
                if (bbOn) BbGrab();
            }
        }
        // Blit capFull -> dst (scaled), flipping vertically when the API stores it upside down; returns ReadPixels'd texture
        void GrabScaled(RenderTexture dst, Texture2D tx)
        {
            if (SystemInfo.graphicsUVStartsAtTop) Graphics.Blit(capFull, dst, new Vector2(1, -1), new Vector2(0, 1)); else Graphics.Blit(capFull, dst);
            var prevA = RenderTexture.active; RenderTexture.active = dst;
            tx.ReadPixels(new Rect(0, 0, dst.width, dst.height), 0, 0); RenderTexture.active = prevA;
        }

        // ---------------- blackbox ----------------
        // Choice: per-frame JPEG encoding is not possible off the main thread (ImageConversion needs it) and too slow on it at 720p,
        // so every frame is stored RAW (RGB24, downscaled to the requested height) in a ring buffer and JPEG-encoded only at dump time
        // (main thread, rare). Memory = capacity * w*h*3 bytes, with capacity = min(seconds*60, bbMaxMb / frameBytes).
        // Examples: 360p (640x360, 691 KB) x 1800 = 1.24 GB; 720p (1280x720, 2.76 MB) is capped by bbMaxMb (default 1536 -> 555 frames ~9 s).
        class BbFrame { public byte[] data; public long frame; public float t; }
        BbFrame[] bbRing; int bbHead, bbCount, bbW, bbH, bbQuality = 70, bbStride = 1; bool bbOn; long bbLastFrame = -1; RenderTexture bbRt; Texture2D bbTex;

        void BlackboxConfig(JObject req)
        {
            bool en = (bool?)req["enable"] ?? true;
            if (!en) { bbOn = false; Send(new JObject { ["ok"] = true, ["frames"] = bbCount }); return; }
            int secs = Mathf.Clamp((int?)req["seconds"] ?? 30, 1, 600), hh = Mathf.Clamp((int?)req["height"] ?? 720, 90, 1080);
            bbQuality = Mathf.Clamp((int?)req["quality"] ?? 70, 1, 100);
            bbStride = Mathf.Clamp((int?)req["stride"] ?? 1, 1, 60); // speed round: keep every Nth simulated frame (1 = all, the old behaviour)
            int ww = hh * 16 / 9; long frameBytes = (long)ww * hh * 3; long maxMb = (long?)req["max_mb"] ?? 1536;
            int cap = (int)Math.Max(1, Math.Min((long)secs * 60 / bbStride, maxMb * 1024 * 1024 / frameBytes));
            bbRing = new BbFrame[cap]; bbHead = bbCount = 0; bbW = ww; bbH = hh; bbLastFrame = -1;
            bbRt = new RenderTexture(ww, hh, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); bbTex = new Texture2D(ww, hh, TextureFormat.RGB24, false);
            bbOn = true;
            var bbr = new JObject { ["ok"] = true, ["capacity"] = cap, ["width"] = ww, ["height"] = hh, ["bytes"] = frameBytes * cap };
            if (bbStride > 1) bbr["stride"] = bbStride;
            Send(bbr);
        }

        void BbGrab()
        {
            if (bbRing == null || frame == bbLastFrame || capFull == null) return; // one capture per simulated frame
            if (bbStride > 1 && frame % bbStride != 0) return;
            bbLastFrame = frame;
            int idx = (bbHead + bbCount) % bbRing.Length;
            if (bbCount == bbRing.Length) { idx = bbHead; bbHead = (bbHead + 1) % bbRing.Length; } else bbCount++;
            var f = bbRing[idx] ?? (bbRing[idx] = new BbFrame());
            f.frame = frame; f.t = epTime;
            if (SystemInfo.supportsAsyncGPUReadback)
            {   // async: no GPU pipeline stall per frame (the old ReadPixels flushed the GPU every simulated frame)
                if (SystemInfo.graphicsUVStartsAtTop) Graphics.Blit(capFull, bbRt, new Vector2(1, -1), new Vector2(0, 1)); else Graphics.Blit(capFull, bbRt);
                long fr = frame;
                UnityEngine.Rendering.AsyncGPUReadback.Request(bbRt, 0, TextureFormat.RGB24, req =>
                {
                    if (req.hasError || f.frame != fr) return;
                    var d = req.GetData<byte>();
                    if (f.data == null || f.data.Length != d.Length) f.data = new byte[d.Length];
                    d.CopyTo(f.data);
                });
                return;
            }
            GrabScaled(bbRt, bbTex);
            var raw = bbTex.GetRawTextureData<byte>();
            if (f.data == null || f.data.Length != raw.Length) f.data = new byte[raw.Length];
            raw.CopyTo(f.data);
        }

        void BlackboxDump(string path)
        {
            if (string.IsNullOrEmpty(path)) { Send(Err("blackbox_dump: path required")); return; }
            if (bbRing == null) { Send(Err("blackbox_dump: blackbox not enabled")); return; }
            var dir = Path.GetDirectoryName(path); if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var idxArr = new JArray(); var t2 = new Texture2D(bbW, bbH, TextureFormat.RGB24, false);
            using (var fs = new FileStream(path, FileMode.Create, FileAccess.Write))
                for (int i = 0; i < bbCount; i++)
                {
                    var f = bbRing[(bbHead + i) % bbRing.Length]; if (f == null || f.data == null) continue; // async readback not landed yet
                    t2.LoadRawTextureData(f.data); t2.Apply(false);
                    var jpg = t2.EncodeToJPG(bbQuality); fs.Write(jpg, 0, jpg.Length);
                    idxArr.Add(new JObject { ["frame"] = f.frame, ["t"] = R(f.t) });
                }
            UnityEngine.Object.Destroy(t2);
            File.WriteAllText(path + ".json", new JObject { ["fps"] = 60 / bbStride, ["width"] = bbW, ["height"] = bbH, ["frames"] = idxArr }.ToString(Newtonsoft.Json.Formatting.None));
            Send(new JObject { ["ok"] = true, ["frames"] = bbCount });
        }

        bool imageColor; int imageH;
        void AddImage(JObject o)
        {   // camera render: grayscale s x s (default) or RGB w x h when image_color (h = image_h, default 9/16 w)
            capOn = true; if (capFull == null) return; // first request arms capture; image comes from the last displayed frame
            int w = Mathf.Clamp(imageSize, 16, 1920), h = imageColor ? Mathf.Clamp(imageH > 0 ? imageH : w * 9 / 16, 16, 1080) : w;
            if (rt == null || rt.width != w || rt.height != h) { rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); tex = new Texture2D(w, h, TextureFormat.RGB24, false); }
            GrabScaled(rt, tex); tex.Apply(false);
            var px = tex.GetPixels32(); int ch = imageColor ? 3 : 1; var g = new byte[w * h * ch];
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            {
                var c = px[(h - 1 - y) * w + x]; int i = (y * w + x) * ch;
                if (imageColor) { g[i] = c.r; g[i + 1] = c.g; g[i + 2] = c.b; }
                else g[i] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8);
            }
            o["image"] = Convert.ToBase64String(g); o["image_w"] = w; o["image_h"] = h; o["image_c"] = ch;
        }

        void OnDestroy() { try { listener?.Stop(); client?.Close(); } catch { } }
    }
}
