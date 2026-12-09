"""Compare host handoff markers with predecessor GPU completion in one rocprofv3 run."""
import argparse
import csv
from enum import Enum
import sys


def rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def passes(markers):
    """Collect one marker window per pass, including the untimed warm-up."""
    windows = {}
    current = None
    for row in sorted(markers, key=lambda r: int(r["Start_Timestamp"])):
        label = row["Function"]
        time = int(row["Start_Timestamp"])
        if label in ("warmup begin", "interop begin", "control begin"):
            phase = label.split()[0]
            if current is not None or phase in windows:
                raise ValueError(f"unexpected '{label}' marker")
            current = windows[phase] = {"begin": time}
        elif current is not None and label in {
            "prepare returned", "use-in begin", "use-in returned", "daxpy begin", "daxpy returned",
            "use-out begin", "use-out returned", "scale begin", "scale returned", "taskwait returned",
            "pass drained",
        }:
            if label in current:
                raise ValueError(f"duplicate '{label}' marker in {phase}")
            current[label] = time
            if label == "pass drained":
                current = None
    if current is not None or list(windows) not in (
        ["warmup", "interop", "control"], ["warmup", "control"]
    ):
        raise ValueError("expected complete warmup, optional interop, and control windows")
    return windows


def gpu_spans(kernels, times, daxpy_name):
    spans = {s: [] for s in ("prepare", "daxpy", "scale")}
    unknown = set()
    for r in kernels:
        start, end = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        if end < times["begin"] or start > times["pass drained"]:
            continue
        if not times["begin"] <= start < end <= times["pass drained"]:
            raise ValueError("kernel crosses a drained pass boundary; check trace clocks and CSV pair")
        name = r["Kernel_Name"].lower()
        if "prepare_inputs" in name:
            stage = "prepare"
        elif "scale_output" in name:
            stage = "scale"
        elif daxpy_name.lower() in name:
            stage = "daxpy"
        else:
            unknown.add(r["Kernel_Name"])
            continue
        spans[stage].append((start, end))
    if unknown:
        raise ValueError("unidentified kernel(s): " + ", ".join(sorted(unknown)) +
                         ". Inspect --list-kernels. Use --daxpy-name for a verified BLAS name.")
    for stage, intervals in spans.items():
        if not intervals:
            raise ValueError(f"missing GPU dispatch for {stage}; inspect --list-kernels")
    return {s: (min(a for a, _ in v), max(b for _, b in v)) for s, v in spans.items()}


class Timing(Enum):
    EARLY = "returned while predecessor outstanding"
    SPANNED = "predecessor finished within call brackets"
    FINISHED = "predecessor already finished at entry"
    TIED = "predecessor completion and host return have the same timestamp"


def handoff(times, bounds, call, producer):
    entered, returned = times[call + " begin"], times[call + " returned"]
    end = bounds[producer][1]
    if returned < end:
        observation = Timing.EARLY
    elif end <= entered:
        observation = Timing.FINISHED
    elif returned == end:
        observation = Timing.TIED
    else:
        observation = Timing.SPANNED
    print(f"{call:7} {producer:7} {(returned-entered)/1e6:10.3f}"
          f" {(end-returned)/1e6:+17.6f}  {observation.value}")
    return observation


def analyze(phase, times, kernels, daxpy_name):
    print(f"\n{phase.upper()}")
    labels = ["begin", "prepare returned", "use-in begin", "use-in returned", "daxpy begin",
              "daxpy returned", "use-out begin", "use-out returned", "scale begin", "scale returned",
              "taskwait returned", "pass drained"]
    if phase == "control":
        labels = [s for s in labels if not s.startswith(("use-in ", "use-out "))]
    timeline = [times[key] for key in labels]
    if timeline != sorted(timeline):
        raise ValueError(f"host markers out of order in {phase}")
    bounds = gpu_spans(kernels, times, daxpy_name)
    print("GPU timestamps in ms from pass start")
    for stage, (start, end) in bounds.items():
        print(f"  {stage:7} {(start-times['begin'])/1e6:10.3f} .."
              f" {(end-times['begin'])/1e6:10.3f}   duration {(end-start)/1e6:.3f}")
    edges = [("prepare", "daxpy"), ("daxpy", "scale")]
    violations = [f"{b} began before {a} ended" for a, b in edges if bounds[a][1] > bounds[b][0]]
    print("GPU order: " + ("; ".join(violations) if violations else "prepare -> daxpy -> scale"))
    if max(bounds["prepare"][1], bounds["scale"][1]) > times["taskwait returned"]:
        raise ValueError("OpenMP kernel appears after its taskwait; check runtime and trace clocks")

    print("call    predecessor   call ms  GPU end-return ms  observation")
    calls = [("daxpy", "prepare"), ("scale", "daxpy")]
    if phase == "interop":
        calls = [("use-in", "prepare"), calls[0], ("use-out", "daxpy"), calls[1]]
    observations = {call: handoff(times, bounds, call, producer) for call, producer in calls}
    return not violations, observations


def timing_exit(observations):
    # Once the first call spans completion, the second call necessarily starts
    # too late to test that producer. It must not erase the first observation.
    # A wait seen for either producer outranks an inconclusive result for the other.
    status = 0
    for producer, bridge, submission in (("prepare", "use-in", "daxpy"), ("daxpy", "use-out", "scale")):
        for call in (bridge, submission):
            result = observations[call]
            if result == Timing.EARLY:
                continue
            if result == Timing.SPANNED:
                print(f"{producer} finished during {call} (consistent with a host wait).")
                status = 3
            else:
                print(f"Inconclusive at {call}: {producer} "
                      + ("finished by call entry." if result == Timing.FINISHED
                         else "finished at the host return timestamp."))
                if status == 0:
                    status = 2
            break
        else:
            print(f"{bridge} and {submission} both returned before {producer} finished.")
    return status


def main():
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Paired run exit codes: 0 = GPU ordered and all four host returns early; "
        "1 = interop GPU order violation; 2 = inconclusive timing or trace; "
        "3 = predecessor completed within a call bracket (outranks 2). The control reports "
        "ordering attribution separately."))
    cli.add_argument("kernel_csv")
    cli.add_argument("marker_csv")
    cli.add_argument("--list-kernels", action="store_true", help="list exact names and exit")
    cli.add_argument("--daxpy-name", default="axpy", help="case-insensitive BLAS kernel substring")
    args = cli.parse_args()
    kernels = rows(args.kernel_csv)
    if args.list_kernels:
        print("\n".join(sorted({row["Kernel_Name"] for row in kernels})))
        return 0
    if not args.daxpy_name:
        raise ValueError("empty DAXPY kernel name")
    windows = passes(rows(args.marker_csv))
    interop = None
    if "interop" in windows:
        interop = analyze("interop", windows["interop"], kernels, args.daxpy_name)
    control_order, _ = analyze("control", windows["control"], kernels, args.daxpy_name)
    if control_order:
        print("\nControl was ordered with both handoffs omitted. Ordering attribution is inconclusive.")
    elif interop and interop[0]:
        print("\nOnly the interop pass was ordered in this pair.")
    else:
        print("\nControl exhibited out-of-order or overlapping GPU work.")
    if not control_order:
        print("The control omits both handoffs. Scale can also overlap prepare.")
    if interop is None:
        return 0  # A diagnostic control has no required ordering.
    ordered, observations = interop
    print("\nInterop host timing")
    status = timing_exit(observations)
    if not ordered:
        return 1
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as err:
        print(f"Inconclusive trace: {err}", file=sys.stderr)
        sys.exit(2)
