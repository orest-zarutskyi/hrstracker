"""HRStracker: test videos for fine-tuning and capture (download to this PC).

    python download_test_videos.py [--treadmill N | --treadmill-all] [--no-walk]

What is downloaded (to <data_root>\\test_videos\\, data_root — from horse_v2\\paths.json):
1. DLC_Horse_walk — 169 short clips of a ridden walk, ~59 horses, strictly from the side, camera on a tripod,
   2208x1242, 15 fps, 1–8 s (11–128 frames), ~790 MB in total. Source: github.com/NarimanNiknejad/DLC_Horse
   (Niknejad et al., 2023, Journal of the ASABE). The repository has no license: for your own tests only,
   do not publish or post the frames.
2. Treadmill_FM — walk and trot on a treadmill, Franches-Montagnes horses (Gmel et al., Mendeley Data,
   doi:10.17632/bwfkyvy593.2), license CC BY 4.0. Sony HDR-CX760 camera, views from the left side, front, rear;
   ~280 MB per horse. By default 3 horses (--treadmill N — how many, --treadmill-all — all 24, ~6.8 GB).
Already downloaded files of the right size are skipped; an interrupted file is resumed (.part).
Log: horse_v2\\logs\\download_test_videos.log
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root, start_log  # noqa: E402

DLC_URL = "https://raw.githubusercontent.com/NarimanNiknejad/DLC_Horse/main/dataset/"
DLC_FILES = [
    ("20210201 Bob walk_28_1612213393134.avi", 2593774),
    ("20210201 Cantor walk_60_1612212262276.avi", 3209844),
    ("20210201 Charles walk_36_1612216820383.avi", 3049674),
    ("20210201 Cole walk_24_1612216612720.avi", 3151996),
    ("20210201 Ducati walk_36_1612208984830.avi", 2876158),
    ("20210201 Easton walk_48_1612212122578.avi", 2818278),
    ("20210201 Herbie walk_60_1612209239721.avi", 3323706),
    ("20210201 Izzo walk_60_1612214859030.avi", 4816494),
    ("20210201 JONES WALK_12_1612185743461.avi", 10292868),
    ("20210201 LEO WALK_0_1612185116253.avi", 6622482),
    ("20210201 Marlon walk_48_1612214732048.avi", 3136860),
    ("20210201 Matt walk_12_1612208656353.avi", 3299694),
    ("20210201 Neto walk_0_1612216220625.avi", 2883732),
    ("20210201 Tina walk_36_1612211976758.avi", 3433936),
    ("20210201 Vaughn walk_0_1612196929174.avi", 6594672),
    ("20210201 annie walk_0_1612203857330.avi", 3323360),
    ("20210201 belle walk_28_1612188156752.avi", 4151222),
    ("20210201 bogie walk_0_1612211529138.avi", 4124616),
    ("20210201 buddy walk_72_1612212950585.avi", 3266112),
    ("20210201 carlton walk_20_1612204391936.avi", 2819634),
    ("20210201 cartoon walk_0_1612210563068.avi", 2639710),
    ("20210201 cento walk_72_1612209370182.avi", 4127548),
    ("20210201 chip walk_12_1612204221199.avi", 3282372),
    ("20210201 chopper walk_16_1612213252425.avi", 3433666),
    ("20210201 cojac walk_44_1612197647308.avi", 5836914),
    ("20210201 goose walk_0_1612208480134.avi", 3222316),
    ("20210201 karl walk_12_1612214233292.avi", 2265024),
    ("20210201 lil leo walk_24_1612211844168.avi", 3621104),
    ("20210201 maverick walk round 2_12_1612190061028.avi", 4853720),
    ("20210201 max walk_24_1612214447395.avi", 2737894),
    ("20210201 peyton walk_12_1612216325563.avi", 3393056),
    ("20210201 pilot walk_24_1612190192508.avi", 4850744),
    ("20210201 player walk round 2_0_1612189891485.avi", 4389768),
    ("20210201 rex walk_48_1612209123007.avi", 2682064),
    ("20210201 rico walk_0_1612214095930.avi", 2967626),
    ("20210201 rocky walk_12_1612197170872.avi", 4602116),
    ("20210201 shoo walk_4_1612213112063.avi", 3475826),
    ("20210201 smarty walk_24_1612208820981.avi", 3625164),
    ("20210201 spook walk_32_1612197490880.avi", 4684938),
    ("20210201 starlite walk_24_1612197343732.avi", 5970364),
    ("20210201 swag walk _36_1612214566586.avi", 3244930),
    ("20210201 tula walk_48_1612216987541.avi", 3590676),
    ("20210201 victor walk_12_1612211697803.avi", 3407772),
    ("20210203 nonstop walk_9_1612384558561.avi", 3998066),
    ("20210203 viper walk_24_1612363248248.avi", 5227496),
    ("20210215 lego walk_24_1615815671482.avi", 3523474),
    ("20210215 viper walk_0_1615815484300.avi", 2808580),
    ("20210217 Lego walk back_24_1613572708853.avi", 4472668),
    ("20210217 Marlon walk fwd_0_1613590456095.avi", 2494520),
    ("20210217 Spook walk back _72_1613575252808.avi", 7084146),
    ("20210217 Starlite walk back_60_1613574911408.avi", 5589928),
    ("20210217 Tina walk back_36_1613574430804.avi", 5640976),
    ("20210217 Tula walk back_12_1613574071630.avi", 7062898),
    ("20210217 belle walk back_20_1613572288609.avi", 3406520),
    ("20210217 cento walk fwd_0_1613596021716.avi", 1670066),
    ("20210217 chad walk fwd _100_1613596981625.avi", 2793028),
    ("20210217 ducati walk fwd_24_1613590610322.avi", 4446284),
    ("20210217 herbie walk fwd_48_1613590766304.avi", 2823448),
    ("20210217 karl walk fwd_72_1613590903258.avi", 4753502),
    ("20210217 max walk fwd_24_1613593612836.avi", 1735630),
    ("20210217 nonstop walk fwd_32_1613596408248.avi", 769626),
    ("20210217 penny walk back_12_1613572226378.avi", 3943768),
    ("20210217 peyton walk fwd_96_1613591069131.avi", 2511030),
    ("20210217 rico walk fwd_52_1613596522693.avi", 1142790),
    ("20210217 swag walk fwd_72_1613594216445.avi", 1245984),
    ("20210222 cojac walk back_75_1614025572071.avi", 1426188),
    ("20210222 cole walk back_111_1614025801215.avi", 1532272),
    ("20210222 leo walk back_21_1614025247164.avi", 4539996),
    ("20210222 neto walk back_4_1614018970878.avi", 1544450),
    ("20210222 soxy walk back_39_1614025348450.avi", 2332430),
    ("20210222 sully walk back_4_1614021764633.avi", 950118),
    ("20210222 victor walk back_3_1614025139129.avi", 3507642),
    ("20210224 Rocky walk_0_1614178547902.avi", 8446582),
    ("20210224 Viper walk back_4_1614174868631.avi", 6052064),
    ("20210224 buddy walk back_4_1614197570755.avi", 4879862),
    ("20210224 carlton walk back_28_1614175008450.avi", 5586218),
    ("20210224 cartoon walk back_4_1614193461369.avi", 8759212),
    ("20210224 cela walk back_52_1614175142911.avi", 4564954),
    ("20210224 charles walk back_4_1614199489758.avi", 6626714),
    ("20210224 chip walk_24_1614178893003.avi", 8238854),
    ("20210224 izzo walk back_4_1614196410813.avi", 7968998),
    ("20210224 maverick walk back_52_1614179090859.avi", 7221646),
    ("20210224 pilot walk back_76_1614179273518.avi", 7315000),
    ("20210224 player walk back_4_1614172379430.avi", 5103382),
    ("20210225 Annie walk back_4_1614267991962.avi", 8151706),
    ("20210225 bob walk back_52_1614287047885.avi", 2633484),
    ("20210225 chopper walk back_100_1614287288616.avi", 3670374),
    ("20210225 goose walk back_28_1614286933091.avi", 4139124),
    ("20210225 hannah walk back_4_1614264718607.avi", 6305634),
    ("20210225 little leo walk back_4_1614283770606.avi", 4487132),
    ("20210225 matt walk back_4_1614286823907.avi", 3497650),
    ("20210225 shoo walk back_76_1614287166049.avi", 1972094),
    ("20210226 vaughn walk_0_1614363265681.avi", 3181948),
    ("20210303 Belle walk _0_1614782791978.avi", 4102668),
    ("20210303 Ducati walk_172_1614803768339.avi", 6378206),
    ("20210303 Herbie walk_144_1614801652806.avi", 7763702),
    ("20210303 Viper walk _24_1614783043171.avi", 3964462),
    ("20210303 bogie walk_24_1614802883448.avi", 11038184),
    ("20210303 cartoon walk_124_1614803328637.avi", 7558504),
    ("20210303 cento walk_148_1614803437391.avi", 8698084),
    ("20210303 chad walk_96_1614801427347.avi", 6826492),
    ("20210303 charles walk_0_1614802783906.avi", 8220516),
    ("20210303 chip walk_48_1614784560163.avi", 8730972),
    ("20210303 cojac walk_244_1614804284437.avi", 7015750),
    ("20210303 come walk_48_1614801208249.avi", 9210566),
    ("20210303 elvis walk_24_1614805574304.avi", 6061278),
    ("20210303 goose walk_24_1614800186379.avi", 10075380),
    ("20210303 hannah walk_72_1614803096415.avi", 6750396),
    ("20210303 izzo walk_120_1614801544545.avi", 6392806),
    ("20210303 marlon walk_72_1614801320007.avi", 8978436),
    ("20210303 max walk_100_1614803211065.avi", 9551402),
    ("20210303 peyton walk_0_1614800968139.avi", 6921210),
    ("20210303 rex walk_196_1614803866158.avi", 9098198),
    ("20210303 rico walk_24_1614801096048.avi", 8249340),
    ("20210303 soxy walk_0_1614800078763.avi", 7535928),
    ("20210303 starlight walk_24_1614784378341.avi", 6038714),
    ("20210303 tina walk_0_1614784107080.avi", 6454708),
    ("20210303 tula walk_72_1614784834454.avi", 8181028),
    ("20210303 victor walk_48_1614802987735.avi", 8118878),
    ("20210305 Vaughn walk_76_1614954286143.avi", 5822698),
    ("20210305 annie walk_48_1614954091149.avi", 8080984),
    ("20210305 carlton walk_24_1614953907379.avi", 7172208),
    ("20210305 cela walk_36_1614955566367.avi", 4768584),
    ("20210305 penny walk_0_1614955210877.avi", 5332690),
    ("20210305 spook walk_0_1614953740744.avi", 5145098),
    ("20210308 lego walk_48_1615210984333.avi", 3076964),
    ("20210308 leo walk_24_1615210710795.avi", 3730478),
    ("20210308 maverick walk_0_1615209901515.avi", 5160928),
    ("20210308 player walk_12_1615214630980.avi", 1852084),
    ("20210310 buddy walk_124_1615390737040.avi", 5574732),
    ("20210310 cantori walk_24_1615390257998.avi", 4421596),
    ("20210310 chopper walk_172_1615390970413.avi", 7238234),
    ("20210310 little leo walk_24_1615393183169.avi", 5929576),
    ("20210310 nonstop walk_0_1615390157521.avi", 3398690),
    ("20210310 shoo walk_148_1615390842222.avi", 5575524),
    ("20210310 sully walk_52_1615390406482.avi", 2969656),
    ("20210311 rocky wallk_0_1615473581003.avi", 2907238),
    ("20210315  annie walk_48_1615822725639.avi", 3125716),
    ("20210315  spook walk_24_1615822543876.avi", 3630370),
    ("20210315  starlite walk_72_1615822899507.avi", 3351120),
    ("20210315  vaughn walk_0_1615822373422.avi", 2982874),
    ("20210315 Izzo walk_48_1615836231328.avi", 3301850),
    ("20210315 bob walk_71_1615833744276.avi", 6741946),
    ("20210315 bogie walk_124_1615837433227.avi", 3115542),
    ("20210315 buddy walk_143_1615834014038.avi", 3057964),
    ("20210315 cantori walk_95_1615833843021.avi", 4812722),
    ("20210315 cartoon walk_191_1615834216267.avi", 4281490),
    ("20210315 cento walk_0_1615833450690.avi", 3472548),
    ("20210315 chad walk_119_1615833923708.avi", 3290332),
    ("20210315 chip walk back_20_1615829319947.avi", 5417876),
    ("20210315 chipper walk_23_1615833540282.avi", 3294860),
    ("20210315 cojac walk back_4_1615829136195.avi", 2933160),
    ("20210315 cole walk_76_1615837223643.avi", 5498880),
    ("20210315 come walk_0_1615821301055.avi", 2360628),
    ("20210315 goose walk_47_1615833642610.avi", 5412458),
    ("20210315 hannah walk_28_1615837032328.avi", 4911422),
    ("20210315 herbie walk_24_1615836108858.avi", 1766420),
    ("20210315 karl walk_0_1615835971407.avi", 3338368),
    ("20210315 matt walk_100_1615837341488.avi", 2687728),
    ("20210315 maverick walk_72_1615816034811.avi", 3195500),
    ("20210315 max walk_215_1615834330702.avi", 3294954),
    ("20210315 pilot walk back_4_1615811777840.avi", 3310544),
    ("20210315 player walk_0_1615814225397.avi", 2394522),
    ("20210315 shoo walk_167_1615834119596.avi", 4821740),
    ("20210315 soxy walk_52_1615837127733.avi", 5710502),
    ("20210315 sully walk back_4_1615838674604.avi", 2609130),
    ("20210315 swag walk_48_1615839030281.avi", 3288944),
    ("20210315 tula walk_40_1615829530225.avi", 9042480),
    ("Chad walk_0_1612381022408.avi", 2964262)
]
MENDELEY = "https://data.mendeley.com/public-files/datasets/bwfkyvy593/files/{}/file_downloaded"
# Test_1..3 of the set are not taken: by size they are copies of FM1030, FM2292, FM1891
TREADMILL = [
    ("FM0240.mp4", 261901490, "9b4147a0-34ea-4dd9-9963-6e101893d8da"),
    ("FM1030.mp4", 285709984, "4734888f-a1ea-4452-aefe-70a81814f1c5"),
    ("FM2292.mp4", 280211862, "8aac05b5-1dff-4209-8c82-d6220e993ebe"),
    ("FM0242.mp4", 284618224, "8341b494-930b-424d-8b93-0a8dcad85b0b"),
    ("FM0246.mp4", 286712966, "7cc86c8e-d16d-4e13-b99c-82e1149801df"),
    ("FM0630.mp4", 283051597, "60cb3d60-55c3-4d74-843d-7043c820b4ce"),
    ("FM1891.mp4", 281153874, "cab8e472-0245-4c6f-b6e3-14801fa306fa"),
    ("FM1892.mp4", 279517530, "cae6c583-f5cd-4aff-b8c1-7bc82fb91836"),
    ("FM1942.mp4", 283830960, "e6cdea57-51a6-48bb-a52d-e8889e034f9f"),
    ("FM2032.mp4", 286021445, "52db6482-e523-4fe9-890b-bf5cb2dc5169"),
    ("FM2034.mp4", 285510231, "555d5ba8-1567-4a17-a71e-005d05b7713f"),
    ("FM2035.mp4", 283053808, "224d95c6-bcb2-47cd-805c-b27d26f35586"),
    ("FM2036.mp4", 285858292, "c303f304-4ae7-42a1-b550-2e3e5e842fc4"),
    ("FM2150.mp4", 279740544, "901fa797-996a-4e20-9544-5fe613c4f395"),
    ("FM2235.mp4", 286520311, "811f2325-03aa-49f3-b448-487f7bf862c2"),
    ("FM2279.mp4", 283403465, "53c2a386-fcf0-4933-a6b4-96b8ee216e02"),
    ("FM2297.mp4", 279289226, "2aa8e662-2c44-44eb-b01c-b39578e1086c"),
    ("FM2298.mp4", 286791458, "be1b9436-a46a-4de6-b347-6f9d2494eb57"),
    ("FM2438.mp4", 285053863, "639da279-7948-4794-bfec-126e880d90ea"),
    ("FM2644.mp4", 281924245, "77bedefa-4102-4e87-816d-20f6e2cbff41"),
    ("FM2681.mp4", 284168342, "67bf6a97-05fc-4765-8e33-e5bf9b6ed3c8"),
    ("FM2694.mp4", 282398656, "cdb7b9a1-4486-416f-9691-2260c34a559b"),
    ("FM2768.mp4", 281447225, "9720ba11-9937-41d0-80b8-4cb5f9f27551"),
    ("FM2780.mp4", 284214572, "94fb2517-3937-478d-a510-8fda618760db"),
]
README = {
    "DLC_Horse_walk": "Clips: https://github.com/NarimanNiknejad/DLC_Horse (dataset/*.avi)\n"
                      "Niknejad N., Caro J.L., Bidese-Puhl R., Bao Y., Staiger E.A. (2023). Equine kinematic gait analysis\n"
                      "using stereo videography and deep learning: stride length and stance duration estimation. ASABE.\n"
                      "No license in the repository: personal testing only, do not publish or redistribute.\n",
    "Treadmill_FM": "Video clips of Franches-Montagnes stallions at walk and trot on a treadmill during an incremental\n"
                    "speed test. Gmel A.I., Maninchedda U., Cruz A., Weishaupt M.A. Mendeley Data, V2, 2023.\n"
                    "doi:10.17632/bwfkyvy593.2. License: CC BY 4.0 (credit the authors if you show it).\n",
}


def fetch(url: str, dst: Path, size: int, label: str) -> str:
    if dst.exists() and dst.stat().st_size == size:
        return "exists"
    part = dst.with_name(dst.name + ".part")
    for attempt in range(1, 4):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "HRStracker/0.6"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:                   # the server does not support resuming — start over
                    have = 0
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    got, t0, last = have, time.time(), 0.0
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 1.0:
                            last = time.time()
                            rate = (got - have) / max(time.time() - t0, 1e-3) / 1e6
                            print(f"\r  {label}: {got / 1e6:.0f} of {size / 1e6:.0f} MB, {rate:.1f} MB/s   ", end="", flush=True)
            if part.stat().st_size == size:
                part.replace(dst)
                return "downloaded"
            print(f"\n  {label}: size {part.stat().st_size} instead of {size}, attempt {attempt}", flush=True)
            if part.stat().st_size > size:
                part.unlink()
        except Exception as e:  # noqa: BLE001
            print(f"\n  {label}: {e}; attempt {attempt} of 3", flush=True)
            time.sleep(3 * attempt)
    return "ERROR"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--treadmill", type=int, default=3, help="how many treadmill horses (~280 MB each)")
    ap.add_argument("--treadmill-all", action="store_true", help="all 24 treadmill horses (~6.8 GB)")
    ap.add_argument("--no-walk", action="store_true", help="do not download the DLC_Horse clips (~790 MB)")
    args = ap.parse_args()
    log = start_log("download_test_videos.log")
    root = data_root() / "test_videos"
    n_tm = len(TREADMILL) if args.treadmill_all else max(0, min(args.treadmill, len(TREADMILL)))
    jobs = []
    if not args.no_walk:
        jobs += [("DLC_Horse_walk", n, s, DLC_URL + urllib.parse.quote(n)) for n, s in DLC_FILES]
    jobs += [("Treadmill_FM", n, s, MENDELEY.format(fid)) for n, s, fid in TREADMILL[:n_tm]]
    need = sum(s for d, n, s, _ in jobs if not ((root / d / n).exists() and (root / d / n).stat().st_size == s))
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  test videos -> {root} =====", flush=True)
    print(f"Files {len(jobs)}, left to download {need / 1e9:.2f} GB", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if need > free - 2e9:
        raise RuntimeError(f"not enough space: need {need / 1e9:.1f} GB, free {free / 1e9:.1f} GB")
    stat = {}
    for k, (d, n, s, url) in enumerate(jobs, 1):
        folder = root / d
        folder.mkdir(parents=True, exist_ok=True)
        if d in README and not (folder / "SOURCE.txt").exists():
            (folder / "SOURCE.txt").write_text(README[d], encoding="utf-8")
        res = fetch(url, folder / n, s, f"[{k}/{len(jobs)}] {d}/{n}")
        stat[res] = stat.get(res, 0) + 1
        if res != "exists":
            print(f"\r  [{k}/{len(jobs)}] {d}/{n}: {res} ({s / 1e6:.1f} MB)" + " " * 20, flush=True)
    print("\nTotal: " + ", ".join(f"{k} {v}" for k, v in stat.items()) + f". Folder: {root}. Log: {log}", flush=True)
    return 1 if stat.get("ERROR") else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("\nERROR. Tell me what failed, I will read the log myself.", flush=True)
        sys.exit(1)
