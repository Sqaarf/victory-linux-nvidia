# VIctory xmem — `Kowalski` branch of victory-linux-nvidia

> **This branch is the NVIDIA-first unified-memory build of
> [victory-linux-nvidia](https://github.com/dfmbrollins/victory-linux-nvidia)**, based on lobomfz's
> [VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) and CrumblePaste's NVIDIA route. It adds an NVIDIA
> layer fix that ends shader compiles during play (embedded samplers named in a fixed order), the translator's
> wide loads by default, and our mesh-shader output change; it leaves out xmem's `hw rt` and two residency
> follow-ups (slower on NVIDIA). Status, numbers and what to report: **[TESTING-UM-NVIDIA.md](TESTING-UM-NVIDIA.md)**.
> After updating: `./setup.sh`, `./run.sh shaders`, then `./run.sh warm` once. The text below is xmem's.


[VIctory](https://github.com/Marvisak/VIctory) on Linux with an AMD card.
A patched RADV maps the title's memory straight into the GPU, the way the
console shares it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

On NVIDIA (RTX 4070 tested, driver 590 or later, resizable BAR on), a Vulkan
layer gives the same unified memory on NVIDIA's own driver; `setup.sh` builds
it in place of Mesa. See [nvidia/README.md](nvidia/README.md).

## Status (2026-11-27)

About 44 fps at 1080p (Series X profile, ray tracing off) on the one machine
tested: Ryzen 9 5950X, 32 GB, RX 9070 XT, Arch, Wine 11.22.

## Run

```sh
./setup.sh
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./run.sh play
```

`setup.sh` fetches and builds Mesa, vkd3d-proton, a wineserver for your Wine,
the Windows SDK and VIctory itself. It names any tool it misses.
Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens:
several minutes and about 6 GiB of cache. If you interrupt it, run `play` again
and it resumes.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_FULLSCREEN_RES=2560x1440` | Its size, if not the screen's |
| `VICTORY_BVH_BUILDER=0` | No ray tracing |
| `VICTORY_FSR_4K=performance` | FSR 4 to 4K, after `./setup.sh fsr4` |
| `VICTORY_SKIP_BINK=1` | Skip the title's movies that play once (logos, intro); `all` skips the looping menu backgrounds too (they stay dark). Off by default |
| `MUTE=1` | No sound |

## Patches

`patches/` holds what changes in Mesa, vkd3d-proton and Wine. Edit under
`deps/<name>`, rebuild with `./setup.sh <name>`, save with
`tools/patch.sh <name>`.

## Credits

[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors,
through [avatarmanz](https://github.com/avatarmanz/VIctory-7900XTX),
[fxceless](https://github.com/fxceless/victory-fork),
[DexNom](https://github.com/DexNom/VIctory),
[Belobug](https://github.com/Belobug/VIctory-Belobug-AMD),
[FQY55kai](https://github.com/FQY55kai/ZJOU-VICTORY),
[myokex](https://github.com/myokex/victory-amd),
[triippywhale](https://github.com/triippywhale/VIctory-7900XTX),
[trustno1-coder](https://github.com/trustno1-coder/VIctory-NVIDIA),
[PastiiJay](https://github.com/PastiiJay/klbf-lab), Geckomacabre,
cxy0072019-sketch and [gassy](https://codeberg.org/erry/coasting/src/branch/sex) for being a larper

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
