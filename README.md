# victory-linux-nvidia

**The VIctory Xbox Series runtime on Linux, tuned for NVIDIA RTX cards.**

This default branch, **`Kowalski`**, is the *unified-memory* build: the graphics card reads the title's memory
where the title wrote it, the way the console shares it, so nothing is copied back and forth every frame. It is
based on lobomfz's [VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) and CrumblePaste's NVIDIA route (a
Vulkan layer that gives NVIDIA's own driver the unified memory xmem gets from a patched AMD driver), with our
NVIDIA work on top. The earlier copying build is on the [`linux`](https://github.com/dfmbrollins/victory-linux-nvidia/tree/linux)
branch, with its prebuilt releases.

> **No game files are included or distributed.** You need your own legal dump of the game.
> Never download a prebuilt "GTA VI PC" package: build from source.

[![Support on Ko-fi](https://img.shields.io/badge/Support%20on-Ko--fi-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/danf490581)

Development runs on paid AI tokens and long test sessions. If you'd like to help cover those costs,
you can [support the work on Ko-fi](https://ko-fi.com/danf490581). Everything here is and stays free:
donations buy nothing but time spent on the next fix.

**Experimental.** It is where all current work goes; expect rough edges. Test reports are welcome: what to
collect is in **[TESTING-UM-NVIDIA.md](TESTING-UM-NVIDIA.md)**.

---

## Where it stands (2026-12-02)

Test machine: Arch Linux, KDE Plasma (Wayland), AMD Ryzen 5 7600X, NVIDIA GeForce RTX 5070 12 GB (driver
620.73, resizable BAR on), 32 GB RAM. Series X profile, 1080p output, the 70 % city save, ray tracing off.

| | |
|---|---|
| City, steady play | **~42–45 ms a frame (~23 fps)** |
| Start to the world | about a minute |
| System RAM | about 4.5 GB less than the copying build |
| VRAM | ~11.4 GB of 12 |
| What limits the frame | the card: the CPU path is ~20 ms, the card is busy ~42 ms |

**Working:** boot, menus, cutscenes, the world, no shader compiles during play once pipelines are warmed.

**Known issues:** a frame stall of 30 s or more trips the title's own frame watchdog, which ends the game (being
fixed: the `linux` branch already defuses it); VRAM runs close to full on 12 GB cards; the picture issues of the
copying build that are not memory-related apply here too.

---

## What this branch changes over VIctory-xmem

| Change | Effect |
|---|---|
| The NVIDIA layer names vkd3d-proton's embedded (static) samplers in a fixed order on every device (`VICTORY_UM_SAMPLER_LIST`, set by `run.sh`) | NVIDIA's driver numbers embedded samplers in the order pipelines first name them and keeps that number in the compiled code and its caches' keys; vkd3d makes pipelines on several threads, so ~800 pipelines were compiled again at every start and their draws skipped until ready. Now: **no compiles during play, the world in about a minute** (was ~5), 45.4 → 42.6 ms, NVIDIA's compiler 34 % → 11 % of the CPU |
| The shader translator's wide loads on by default (`VICTORY_SHADER_OPT=63` leaves them out) | **2–4 ms less card time a frame** (two measured sessions), 8 % less pipeline compile time; picture unchanged |
| Mesh shaders store their outputs where the values are made | ~10 % less card time for those passes |
| xmem's `hw rt` and two residency follow-ups left out | they cost ~8.5 ms a frame on NVIDIA here |
| The layer's paged pools (for xmem's residency) | in, unused on this branch while residency is off |

**What we are working on:** the card's time. Profiling (NVIDIA Nsight Graphics GPU Trace and a per-pipeline timer
of ours) shows the card busy ~42 ms a frame while using under 10 % of its shader throughput: ~13,600 small commands
and ~1,500 barriers a frame, and the console's 64-wide waves emulated on NVIDIA's 32-wide ones. Next, in order:
fewer in-shader synchronisations for the emulated waves, narrower barriers, merging runs of draws; then VRAM.

---

## Quick start

You need: an NVIDIA RTX card with driver 590 or later and resizable BAR on, Linux, Wine 11 (or Proton), the
build tools `setup.sh` names, and your own dump.

```sh
./setup.sh                                     # builds vkd3d-proton, the NVIDIA layer, a wineserver and the runtime
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders                               # translate the title's shaders (minutes)
./run.sh warm                                  # make every pipeline ahead (~40 min the first time)
./run.sh play
```

**After updating:** `./setup.sh`, `./run.sh shaders`, then `./run.sh warm` once: pipelines made by an older build
are not reused. Saves, caches and logs stay in `local/`.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_BVH_BUILDER=0` | No ray tracing (recommended on NVIDIA for now) |
| `VICTORY_SKIP_BINK=1` | Skip the movies that play once (logos, intro) |
| `MUTE=1` | No sound |

How the NVIDIA layer works and what it relies on: [nvidia/README.md](nvidia/README.md). xmem's own README
(AMD setup, patches): [docs/README-xmem.md](docs/README-xmem.md).

---

## Credits

- **[VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)** (lobomfz and contributors): the unified-memory
  build this branch is, and everything it carries.
- **CrumblePaste**: the NVIDIA route (the Vulkan layer in `nvidia/um-layer`).
- **[dakisback2/VIctory-Nvidia-Linux](https://github.com/dakisback2/VIctory-Nvidia-Linux)** (dakisback2): NVIDIA
  translator and barrier work being ported here (wide loads first).
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors, through avatarmanz, fxceless,
  DexNom, Belobug, FQY55kai, myokex, triippywhale, trustno1-coder, PastiiJay, Geckomacabre, cxy0072019-sketch and
  others (see [docs/README-xmem.md](docs/README-xmem.md)); and [cool_fox](https://github.com/DoubleGhosty/cool_fox),
  the base of the `linux` branch, whose credits are on that branch.
- The community testers whose reports and logs pointed at the problems.

## License

GPL-3.0-or-later ([LICENSE](LICENSE)); the Vulkan layer in `nvidia/um-layer` is MIT. This project contains no
game code or assets and is not affiliated with or endorsed by Rockstar Games, Take-Two Interactive or Microsoft.
