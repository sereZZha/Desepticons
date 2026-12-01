import json
import math
import sys


def name(line):
    return line.split(":", 1)[1].strip().strip('"')


def watched_pair(pair):
    robot = [part for part in pair if part.startswith("go1::")]
    if len(robot) != 1:
        return False
    other = next(part for part in pair if part != robot[0])
    foot = robot[0].split("::")[1].endswith("_foot")
    return not (foot and other.split("::")[0] in ("floor", "ground_plane"))


def main():
    stack, pair, force = [], ["", ""], []
    active, collisions, magnitudes = {}, [], {}
    second, nanoseconds = 0, 0
    steps, max_gap, previous = 0, 0., None
    for line in sys.stdin:
        entry = line.strip()
        if entry.endswith("{"):
            stack.append(entry[:-1].strip())
            if stack == ["contact"]:
                pair, force = ["", ""], []
            if stack == ["time"]:
                second, nanoseconds = 0, 0
            continue
        if entry.startswith("}"):
            if stack == ["contact"] and all(pair) and watched_pair(pair):
                key = tuple(sorted(pair))
                magnitudes[key] = magnitudes.get(key, 0.) + sum(math.hypot(*v) for v in force)
            if stack == ["time"]:
                stamp = second + nanoseconds / 1e9
                delta = stamp - previous if previous is not None else 0.
                if delta > 0.0025 or delta < 0:
                    active.clear()
                max_gap = max(max_gap, delta)
                previous = stamp
                steps += 1
                active = {p: begin for p, begin in active.items() if magnitudes.get(p, 0.) >= 5}
                for p, magnitude in magnitudes.items():
                    if magnitude < 5:
                        continue
                    begin = active.setdefault(p, stamp)
                    elapsed = stamp - begin
                    if elapsed >= .02 and not any(e["pair"] == p and e["start"] == begin for e in collisions):
                        collisions.append({"pair": p, "start": begin, "confirmed_at": stamp})
                magnitudes = {}
            if stack:
                stack.pop()
            continue
        if stack == ["contact"] and entry.startswith(("collision1:", "collision2:")):
            pair[int(entry[9]) - 1] = name(entry)
        if stack == ["time"]:
            if entry.startswith("sec:"):
                second = int(name(entry))
            if entry.startswith("nsec:"):
                nanoseconds = int(name(entry))
        side = 1 if pair[0].startswith("go1::") else 2
        if stack == ["contact", "wrench", f"body_{side}_wrench", "force"]:
            if entry.startswith("x:"):
                force.append([float(name(entry)), 0., 0.])
            elif entry.startswith("y:") and force:
                force[-1][1] = float(name(entry))
            elif entry.startswith("z:") and force:
                force[-1][2] = float(name(entry))
    print(json.dumps({"steps": steps, "max_step_gap_s": max_gap, "collisions": collisions}))


if __name__ == "__main__":
    main()
