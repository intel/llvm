#!/usr/bin/env python3
"""Generate llvm/include/llvm/TargetParser/IGCASPIRVExtensions.def.

The input is the IGCA (Intel Graphics Compute Architecture) grammar, which
describes the SPIR-V features that each IGCA target requires. Regenerate the
.def file with:

  llvm/utils/igca/generate-igca-def.py \\
      llvm/utils/igca/igca.grammar.json \\
      -o llvm/include/llvm/TargetParser/IGCASPIRVExtensions.def

igca.grammar.json, next to this script, is a copy of a grammar that has not
been published yet, without the objects it skips and without its "todo" notes.
It is NOT the authority on which extensions an IGCA target supports. Once the authoritative grammar is published, this
script should fetch it from its URL instead, which the input already accepts:

  llvm/utils/igca/generate-igca-def.py <url of igca.grammar.json> \\
      -o llvm/include/llvm/TargetParser/IGCASPIRVExtensions.def

and the local copy should be removed.

Only the "extensions" section of the grammar is used. Of every extension that
is not skipped, the entry of the newest IGCA grammar version describes the
targets requiring it, with these keys, combined in this order:

  target           - The target given, and every newer target, requires it.
  target_class     - {"class": C, "target": T}: T and every newer target
                     requires it, only for devices in class C ("r" or "c").
  specific_targets - Only the targets listed require it, with their
                     target-specific names, such as igca_20ca.
  removed          - The target given, and every newer target, no longer
                     requires it.
  except_targets   - The targets listed do not require it.

An entry describing none of these takes its support from the capabilities it
adds: the extension is required wherever any of them is. The script rejects
any support that the .def file cannot express.
"""

import argparse
import json
import re
import sys
import urllib.request


def error(message):
    sys.exit(f"error: {message}")


# The keys of a grammar entry or capability describing support.
SUPPORT_KEYS = (
    "target",
    "target_class",
    "specific_targets",
    "removed",
    "except_targets",
)


def check_targets(data):
    """Return the IGCA target numbers and the classes of each target."""
    targets = data.get("igca_targets")
    if not isinstance(targets, list) or not targets:
        error("igca_targets must be a non-empty list")
    numbers, classes = [], {}
    for t in targets:
        number = t.get("target") if isinstance(t, dict) else None
        if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
            error(f"igca_targets: {t!r} has no target number")
        numbers.append(number)
        classes[number] = set(t.get("classes", []))
        if not classes[number] <= {"r", "c"}:
            error(f'igca_targets: classes of {number} must be "r" or "c"')
    if numbers != sorted(set(numbers)):
        error("igca_targets must be in increasing order, without duplicates")
    return numbers, classes


def union(name, t, a, b):
    """Return the .def value of target t requiring a or b."""
    if a == b or b == "No":
        return a
    if a == "No":
        return b
    if "Yes" in (a, b) or {a, b} == {"R", "C"}:
        return "Yes"
    error(f"{name}: cannot express support {a} and {b} at target {t}")


def support(name, obj, targets, classes):
    """Return the .def value at each target of what obj describes."""

    def target_of(value, key):
        if value not in targets:
            error(f"{name}: {key} {value!r} is not in igca_targets")
        return value

    row = {t: "No" for t in targets}
    if "target" in obj:
        since = target_of(obj["target"], "target")
        for t in targets:
            if t >= since:
                row[t] = "Yes"
    if "target_class" in obj:
        tc = obj["target_class"]
        if not isinstance(tc, dict) or tc.get("class") not in ("r", "c"):
            error(f'{name}: target_class needs a class "r" or "c"')
        since = target_of(tc.get("target"), "target_class")
        for t in targets:
            if t >= since and tc["class"] in classes[t]:
                row[t] = union(name, t, row[t], tc["class"].upper())
    for t in obj.get("specific_targets", []):
        t = target_of(t, "specific_targets")
        row[t] = union(name, t, row[t], "A")
    if "removed" in obj:
        since = target_of(obj["removed"], "removed")
        for t in targets:
            if t >= since:
                row[t] = "No"
    for t in obj.get("except_targets", []):
        row[target_of(t, "except_targets")] = "No"
    return row


def extension_row(ext, targets, classes):
    """Return the .def value at each target of a grammar extension."""
    name = ext.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"SPV_[A-Za-z0-9_]+", name):
        error(f"{name!r} is not a SPIR-V extension name")
    entries = [e for e in ext.get("igca", []) if "skip" not in e]
    if not entries:
        error(f"{name}: has no igca entry")
    entry = max(entries, key=lambda e: e.get("version", 0))

    if any(k in entry for k in SUPPORT_KEYS):
        return name, support(name, entry, targets, classes)
    row = {t: "No" for t in targets}
    for cap in entry.get("capabilities", []):
        if "skip" in cap:
            continue
        for t, v in support(name, cap, targets, classes).items():
            row[t] = union(name, t, row[t], v)
    return name, row


HEADER = """\
//===--- IGCASPIRVExtensions.def - IGCA SPIR-V extensions ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generated by llvm/utils/igca/generate-igca-def.py from
// llvm/utils/igca/igca.grammar.json. Do not edit; regenerate instead.
// igca.grammar.json is a copy of an unpublished grammar and not the authority
// on IGCA targets; see generate-igca-def.py.
//
//   IGCA_TARGET(NUMBER)
//     The IGCA target number of each column of IGCA_SPIRV_EXT, in order.
//     Which names of a target are valid, e.g. igca_20ca but not igca_20r, is
//     not decided here but by llvm::IntelGPU::parseIGCATarget().
//
//   IGCA_SPIRV_EXT(NAME, {columns})
//     NAME - The SPIR-V extension name.
//     Tnn  - Whether the extension is allowed at IGCA target nn:
//            Yes - Allowed by every name of the target.
//            R   - Allowed only by the render names ("r", "ra").
//            C   - Allowed only by the compute names ("c", "ca").
//            A   - Allowed only by the target-specific names ("ca", "ra").
//            No  - Not allowed.
//     An IGCA target allows no extension that is not listed here.
//
//===----------------------------------------------------------------------===//

#ifndef IGCA_TARGET
#define IGCA_TARGET(NUMBER)
#endif

"""


def generate(data):
    if not isinstance(data, dict):
        error("the grammar must contain an object")
    targets, classes = check_targets(data)
    extensions = data.get("spirv", {}).get("extensions")
    if not isinstance(extensions, list) or not extensions:
        error("spirv.extensions must be a non-empty list")

    rows = {}
    for ext in extensions:
        if "skip" in ext:
            continue
        name, row = extension_row(ext, targets, classes)
        if name in rows:
            error(f"{name} is listed twice")
        rows[name] = [row[t] for t in targets]
    columns = ", ".join(f"T{t}" for t in targets)

    out = [HEADER.format(columns=columns)]
    for t in targets:
        out.append("IGCA_TARGET(%d)\n" % t)

    out.append("\n#ifndef IGCA_SPIRV_EXT\n")
    out.append(f"#define IGCA_SPIRV_EXT(NAME, {columns})\n")
    out.append("#endif\n\n")

    width = max(len(name) for name in rows) + 2
    out.append(
        "//             %-*s%s\n"
        % (width, "NAME", "  ".join("%-3d" % t for t in targets).rstrip())
    )
    for name in sorted(rows):
        out.append(
            "IGCA_SPIRV_EXT(%-*s%s)\n"
            % (width, name + ",", ", ".join("%-3s" % v for v in rows[name]).rstrip())
        )

    out.append("\n#undef IGCA_TARGET\n#undef IGCA_SPIRV_EXT\n")
    return "".join(out)


def read(path_or_url):
    """Return the contents of a local file or an http(s) URL."""
    if re.match(r"https?://", path_or_url):
        # The check above limits the URL to http and https.
        with urllib.request.urlopen(path_or_url) as f:  # nosec B310
            return f.read().decode("utf-8")
    with open(path_or_url) as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="path or URL of igca.grammar.json")
    parser.add_argument(
        "-o", "--output", required=True, help="path of the .def file to write"
    )
    args = parser.parse_args()

    data = json.loads(read(args.input))
    with open(args.output, "w") as f:
        f.write(generate(data))


if __name__ == "__main__":
    main()
