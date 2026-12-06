"""Usage: .venv/bin/python scripts/measure_svg_memory.py IMAGE [OUT.svg] [--no-swap]

Run moss_svg.vectorize on IMAGE and sample the phys_footprint (incl. Metal buffers) of the
llama-mtmd-cli process and of sd-server every ~0.3 s. Prints the peak of each and their peak sum,
which with the weight swap on should never exceed the larger of the two.
"""
import os, re, subprocess, sys, threading, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import moss_svg  # noqa: E402


def fp(pid):
    s = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes", "--noCategories"],
                       capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s*([\d,]+)\s*B", s)
    return int(m.group(1).replace(",", "")) if m else 0


def pids(name):
    out = subprocess.run(["pgrep", "-f", name], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    swap = "--no-swap" not in sys.argv
    image, out = args[0], (args[1] if len(args) > 1 else None)
    peak = {"svg": 0, "sd": 0, "sum": 0}
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            svg = sum(fp(p) for p in pids("bin/llama-mtmd-cli"))
            sd = sum(fp(p) for p in pids("bin/sd-server"))
            peak["svg"], peak["sd"] = max(peak["svg"], svg), max(peak["sd"], sd)
            peak["sum"] = max(peak["sum"], svg + sd)
            time.sleep(0.3)

    sd_before = sum(fp(p) for p in pids("bin/sd-server"))
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    path, secs, stats = moss_svg.vectorize(image, out, swap=swap)
    stop.set()
    th.join()
    gb = lambda b: f"{b / 1e9:.2f} GB"
    print(f"{path}: {secs:.1f}s {stats}")
    print(f"sd-server before: {gb(sd_before)} | peak SVG model: {gb(peak['svg'])} | "
          f"peak sd-server during run: {gb(peak['sd'])} | peak sum: {gb(peak['sum'])}")


if __name__ == "__main__":
    main()
