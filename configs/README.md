# Configs — the curriculum that was actually trained

Each stage warm-starts from the previous stage's `last.pt` (`--init-from`). A config may inherit from another with
`base:` (shallow merge per section). All fights are Hornet Protector (Hall of Gods, Attuned) with the same
charm build: Unbreakable Strength, Quick Slash, Mark of Pride, Longnail, Pure Nail.

| Stage | Config | Knight health | What changes |
|---|---|---|---|
| 1 | `stage1e_ratio.yaml` | 5 masks | Learn to fight at all. Reward = damage per second + damage per mask lost, bonus per mask left on a win. |
| 2 | `stage2a_dojo_v2.yaml` | 5 masks (dojo) | "Dojo": the mod keeps both fighters alive so the agent practises long, continuous fights. Reward = **chain reward** only: every hit pays 10, plus more when hits come quickly after each other. An exam (real fight, greedy policy, no learning) every 20th slot. |
| 3 | `stage3_3masks.yaml` / `stage3_3masks_vec2.yaml` | 3 masks | Real fights only. Chain reward + **kill-time bonus** on a win (faster kill = bigger bonus, nothing on a loss). `_vec2` = same stage with two game copies running side by side. |
| 4 | `stage4_2masks_vec2.yaml` | 2 masks | Same as stage 3 with less health, two game copies. Moved here once stage 3 won ~80% of fights. |

The final 5-mask test in the main README used the stage 4 weights with 5 masks.

`test_*.yaml` are self-contained configs for the fake backend in `tests/` (no game needed); they are not training stages.
Some comments inside the stage configs are lab notes from the run (e.g. why a learning rate was rescaled on resume).
