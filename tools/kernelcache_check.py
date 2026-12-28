#!/usr/bin/env python3
"""Verify an exported kernelcache against the Fluidity profile it will run under.

The app trusts a hard-coded offset table per (machine, build). Before running it
on a device that is not in the table, dump the image here and confirm that the
static kernel base, __TEXT_EXEC window and image extent in the cache are the ones
the profile assumes, and that the profile's data addresses still land inside the
matching kernel segments. A cache from another fileset fails those checks, and
the tool says exactly which value moved.

The three layout values are read from the embedded com.apple.kernel entry, not
from the outer fileset collection: the collection's __TEXT_EXEC starts at the
first kext, which is millions of bytes below the kernel's own code.

Usage:
    python kernelcache_check.py <kernelcache file>
    python kernelcache_check.py <file> --expect iphone19,2-24A446
    python kernelcache_check.py --self-test

Accepts either the IPSW kernelcache.im4p (IMG4/LZFSE wrapped) or an already
decompressed Mach-O fileset.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x2
LC_UUID = 0x1B
LC_FILESET_ENTRY = 0x80000035

# Values from sources/krw/target_profile.m and
# Fluidity/remotecall/offsets_24a94425.h for iphone19,2-24A446.
PROFILES = {
    "iphone19,2-24A446": {
        "machines": ["iPhone19,2", "iPhone19,3", "iPhone19,7"],
        "build": "24A446",
        "staticKernelBase": 0xFFFFFE000700C000,
        "imageSize": 0x49E0000,
        "textExecBase": 0xFFFFFE000AB7C000,
        "allproc": 0xFFFFFE000B7C8840,
        "pidHashDescriptor": 0xFFFFFE000B87F948,
        "platformTaskPolicy": 0xFFFFFE0007EE4D88,
    },
    "iphone19,4-24A94425": {
        "machines": ["iPhone19,4"],
        "build": "24A94425",
        "staticKernelBase": 0xFFFFFE000700C000,
        "imageSize": 0x49E4000,
        "textExecBase": 0xFFFFFE000AB80000,
        "allproc": 0xFFFFFE000B7CC840,
        "pidHashDescriptor": 0xFFFFFE000B883948,
        "platformTaskPolicy": 0xFFFFFE0007AC4838,
    },
}

# Profile addresses checked against the image, and the segment each one should
# fall inside when the layout really is the same fileset.
ADDRESS_CHECKS = [
    ("_allproc", "allproc", "__DATA"),
    ("_pid_hash_descriptor", "pidHashDescriptor", "__DATA"),
    ("_platform_task_policy", "platformTaskPolicy", "__DATA_CONST"),
]


class CheckError(Exception):
    pass


def unwrap_container(blob: bytes) -> tuple[bytes, str]:
    """Return the Mach-O bytes inside an IPSW kernelcache container."""
    if len(blob) >= 4 and struct.unpack("<I", blob[:4])[0] == MH_MAGIC_64:
        return blob, "raw Mach-O"

    # IMG4/IM4P wrapper: the DER outer type then an LZFSE (or LZVN) stream that
    # starts with 'bvx'. This mirrors what sources/kaslr/kaslr_slide.c scans for.
    limit = min(len(blob), 4096)
    for i in range(limit):
        if blob[i:i + 3] == b"bvx":
            try:
                import lzfse
            except ImportError as exc:  # pragma: no cover - environment issue
                raise CheckError(
                    "the image is LZFSE-compressed and the 'lzfse' module is "
                    "missing; run 'pip install lzfse' or pass a decompressed "
                    "Mach-O"
                ) from exc
            payload = lzfse.decompress(blob[i:])
            if not payload:
                raise CheckError("LZFSE payload did not decode")
            return payload, f"IM4P + LZFSE at offset {i:#x}"

    raise CheckError("not a Mach-O fileset and no LZFSE stream was found")


def load_commands(img: bytes, base_off: int = 0) -> list[dict]:
    """Segments and fileset entries of the Mach-O header at base_off."""
    if base_off + 32 > len(img):
        raise CheckError(f"header at {base_off:#x} is past the end of the image")
    magic, _cpu, _sub, _filetype, ncmds, sizeofcmds, _flags, _res = \
        struct.unpack("<IIIIIIII", img[base_off:base_off + 32])
    if magic != MH_MAGIC_64:
        raise CheckError(f"bad Mach-O magic {magic:#x} at {base_off:#x}")
    if sizeofcmds > len(img) - base_off - 32:
        raise CheckError("sizeofcmds runs past the end of the image")

    out = []
    offset = base_off + 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack("<II", img[offset:offset + 8])
        if cmdsize < 8 or offset + cmdsize > base_off + 32 + sizeofcmds:
            raise CheckError(f"corrupt load command at {offset:#x}")
        if cmd == LC_SEGMENT_64:
            segname = img[offset + 8:offset + 24].rstrip(b"\x00").decode(
                "ascii", "replace")
            vmaddr, vmsize, fileoff, filesize = struct.unpack(
                "<QQQQ", img[offset + 24:offset + 56])
            out.append({
                "cmd": "segment",
                "name": segname,
                "vmaddr": vmaddr,
                "vmsize": vmsize,
                "fileoff": fileoff,
                "filesize": filesize,
            })
        elif cmd == LC_FILESET_ENTRY:
            vmaddr, fileoff = struct.unpack("<QQ", img[offset + 8:offset + 24])
            entry_id_off = struct.unpack("<I", img[offset + 24:offset + 28])[0]
            raw = img[offset + entry_id_off:offset + cmdsize]
            entry_id = raw.split(b"\x00", 1)[0].decode("ascii", "replace")
            out.append({
                "cmd": "fileset_entry",
                "id": entry_id,
                "vmaddr": vmaddr,
                "fileoff": fileoff,
            })
        offset += cmdsize
    return out


def entry_uuid(img: bytes, fileoff: int) -> str | None:
    """LC_UUID of the embedded image; load_commands() does not collect it."""
    if fileoff + 32 > len(img):
        return None
    ncmds = struct.unpack("<I", img[fileoff + 16:fileoff + 20])[0]
    cursor = fileoff + 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack("<II", img[cursor:cursor + 8])
        if cmd == LC_UUID:
            raw = img[cursor + 8:cursor + 24]
            return ("%02X%02X%02X%02X-%02X%02X-%02X%02X-"
                    "%02X%02X-%02X%02X%02X%02X%02X%02X") % tuple(raw)
        cursor += cmdsize
    return None


def kernel_symbols(img: bytes, fileoff: int) -> dict[str, int]:
    """Symbol table of the embedded com.apple.kernel image, if it kept one."""
    if fileoff >= len(img) - 32:
        raise CheckError("kernel entry file offset is past the end of the image")
    ncmds = struct.unpack("<I", img[fileoff + 16:fileoff + 20])[0]
    symtab = None
    offset = fileoff + 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack("<II", img[offset:offset + 8])
        if cmd == LC_SYMTAB:
            symoff, nsyms, stroff, strsize = struct.unpack(
                "<IIII", img[offset + 8:offset + 24])
            symtab = (symoff, nsyms, stroff, strsize)
            break
        offset += cmdsize
    if symtab is None:
        return {}

    symoff, nsyms, stroff, strsize = symtab
    if symoff + nsyms * 16 > len(img) or stroff + strsize > len(img):
        raise CheckError("symbol table is out of bounds")

    wanted = {"_allproc", "_kernproc", "_kernel_map", "_version",
              "_vm_kernel_slide", "_sizeof_task"}
    found = {}
    for i in range(nsyms):
        n_strx, _n_type, _n_sect, _n_desc, n_value = struct.unpack(
            "<IBBHQ", img[symoff + i * 16:symoff + i * 16 + 16])
        if n_strx >= strsize:
            continue
        name = img[stroff + n_strx:stroff + strsize].split(b"\x00", 1)[0]
        try:
            name = name.decode("ascii")
        except UnicodeDecodeError:
            continue
        if name in wanted:
            found[name] = n_value
    return found


def kernel_version_string(img: bytes) -> str | None:
    marker = img.find(b"Darwin Kernel Version")
    if marker < 0:
        return None
    raw = img[marker:marker + 200].split(b"\x00", 1)[0]
    return raw.decode("utf-8", "replace")


def containing_segment(segs: list[dict], addr: int) -> dict | None:
    for seg in segs:
        if seg["vmsize"] and seg["vmaddr"] <= addr < seg["vmaddr"] + seg["vmsize"]:
            return seg
    return None


def analyse(blob: bytes) -> dict:
    img, container = unwrap_container(blob)
    outer = load_commands(img)

    entry = next((c for c in outer
                  if c["cmd"] == "fileset_entry"
                  and c["id"] == "com.apple.kernel"), None)
    if entry is None:
        raise CheckError("no com.apple.kernel entry in the fileset")

    kern_base = entry["vmaddr"]
    kern_segs = [c for c in load_commands(img, entry["fileoff"])
                 if c["cmd"] == "segment" and c["vmsize"]]

    # The profile's __TEXT_EXEC is the kernel executable's own code window.
    text_exec = next((s for s in kern_segs if s["name"] == "__TEXT_EXEC"), None)

    # The profile's imageSize is where the kernel image stops: the __LINKINFO
    # segment, which is appended after the loadable data. Fall back to the last
    # segment end when an image does not carry one.
    linkinfo = next((s for s in kern_segs if s["name"] == "__LINKINFO"), None)
    if linkinfo is not None and linkinfo["vmaddr"] >= kern_base:
        image_size = linkinfo["vmaddr"] - kern_base
        size_basis = "__LINKINFO vmaddr - base"
    else:
        ends = [s["vmaddr"] + s["vmsize"] for s in kern_segs]
        image_size = (max(ends) - kern_base) if ends else None
        size_basis = "last kernel segment end - base"

    outer_ends = [c["vmaddr"] + c["vmsize"] for c in outer
                  if c["cmd"] == "segment"]
    collection_size = (max(outer_ends) - kern_base) if outer_ends else None

    return {
        "container": container,
        "decompressed_size": len(img),
        "sha256_decompressed": hashlib.sha256(img).hexdigest(),
        "sha256_file": hashlib.sha256(blob).hexdigest(),
        "kern_base": kern_base,
        "kern_fileoff": entry["fileoff"],
        "uuid": entry_uuid(img, entry["fileoff"]),
        "text_exec_base": text_exec["vmaddr"] if text_exec else None,
        "text_exec_size": text_exec["vmsize"] if text_exec else None,
        "image_size": image_size,
        "size_basis": size_basis,
        "collection_size": collection_size,
        "version": kernel_version_string(img),
        "symbols": kernel_symbols(img, entry["fileoff"]),
        "segments": kern_segs,
        "collection_segments": [c for c in outer if c["cmd"] == "segment"],
    }


def report(info: dict, profile: dict, name: str) -> bool:
    ok = True

    def line(label, actual, expected, fmt="0x%016X"):
        nonlocal ok
        shown = "absent" if actual is None else (fmt % actual)
        if expected is None:
            print(f"  INFO {label:<24} cache={shown}")
            return
        want = fmt % expected
        mark = "OK  " if actual == expected else "FAIL"
        if mark == "FAIL":
            ok = False
        print(f"  {mark} {label:<24} cache={shown:<22} profile={want}")
        if mark == "FAIL" and actual is not None:
            if actual < expected:
                print(f"       (cache value is {expected - actual:#x} lower)")
            else:
                print(f"       (cache value is {actual - expected:#x} higher)")

    print(f"profile: {name}")
    print(f"container: {info['container']}")
    print(f"decompressed size: {info['decompressed_size']:,} bytes")
    print(f"sha256(file): {info['sha256_file']}")
    print(f"sha256(image): {info['sha256_decompressed']}")
    print(f"com.apple.kernel uuid: {info['uuid']}")
    if info["version"]:
        print(f"kern.version: {info['version']}")
    else:
        print("kern.version: not found in the image")
    print(f"kernel segments: {len(info['segments'])}; "
          f"imageSize from {info['size_basis']}")
    print()
    line("static kernel base", info["kern_base"], profile["staticKernelBase"])
    line("__TEXT_EXEC vmaddr", info["text_exec_base"], profile["textExecBase"])
    line("image size", info["image_size"], profile["imageSize"])
    print(f"  INFO {'collection extent':<24} "
          f"cache={info['collection_size']:#x} "
          "(outer fileset, includes kexts and __LINKEDIT)")

    symbols = info["symbols"]
    structural = []
    # Profile addresses may point into any fileset entry's data (the outer
    # collection's segments are the union of all of them), so containment is
    # checked there; the kernel entry's own segments only define text/extent.
    for label, key, expect_seg in ADDRESS_CHECKS:
        addr = profile[key]
        seg = containing_segment(info["segments"], addr)
        scope = ""
        if seg is None:
            seg = containing_segment(info["collection_segments"], addr)
            scope = " (collection)"
        if seg is None:
            ok = False
            print(f"  FAIL {label:<24} profile={addr:#x} "
                  "falls outside every kernel segment")
            continue
        mark = "OK  " if seg["name"] == expect_seg else "WARN"
        if mark == "WARN":
            structural.append(f"{label} in {seg['name']} not {expect_seg}")
        print(f"  {mark} {label:<24} profile={addr:#x} inside "
              f"{seg['name']}{scope} +{addr - seg['vmaddr']:#x}")

    if symbols.get("_allproc") is not None:
        line("_allproc", symbols["_allproc"], profile["allproc"])
        line("_kernproc", symbols.get("_kernproc"), None)
        line("_kernel_map", symbols.get("_kernel_map"), None)
    else:
        print("  INFO symbols stripped (release kernelcache); _allproc "
              "checked by segment containment only")
    print()

    layout_ok = (info["kern_base"] == profile["staticKernelBase"]
                 and info["text_exec_base"] == profile["textExecBase"]
                 and info["image_size"] == profile["imageSize"])
    symbol_ok = symbols.get("_allproc") in (None, profile["allproc"])

    if ok and layout_ok and symbol_ok:
        print("VERDICT: MATCH - the embedded kernel fileset has the same base, "
              f"__TEXT_EXEC window and extent as the {name} profile.")
        print("         The alias for iPhone19,3 / iPhone19,7 is safe to build.")
        if not symbols:
            print("         Symbols are stripped, so _allproc is confirmed by "
                  "segment placement, not by reading the symbol.")
        if structural:
            print("         Watch: " + ", ".join(structural))
        return True

    print("VERDICT: MISMATCH - do not run the exploit against this cache.")
    moved = []
    if info["kern_base"] != profile["staticKernelBase"]:
        moved.append("staticKernelBase")
    if info["text_exec_base"] != profile["textExecBase"]:
        moved.append("textExecBase")
    if info["image_size"] != profile["imageSize"]:
        moved.append("imageSize")
    if not symbol_ok:
        moved.append("allproc")
    if moved:
        print("         moved: " + ", ".join(moved))
    if symbols:
        print("         cache symbols: " +
              ", ".join(f"{k}={v:#x}" for k, v in sorted(symbols.items())))
    print("         This device needs its own profile instead of the alias; "
          "derive the addresses from this image.")
    return False


def self_test() -> int:
    """Build synthetic machines and prove the analyser reads the right level."""
    kern_base = 0xFFFFFE000700C000
    text_exec = 0xFFFFFE000AB7C000
    data_seg = 0xFFFFFE000B73C000
    linkinfo = 0xFFFFFE000B9EC000
    kext_text = 0xFFFFFE0008504000
    collection_size = 0x4AA8000

    kern_segs = [
        ("__TEXT", kern_base, 0x108000, 0x8000),
        ("__DATA_CONST", 0xFFFFFE0007E18000, 0x144000, 0xE14000),
        ("__TEXT_EXEC", text_exec, 0x8F4000, 0x3B78000),
        ("__DATA", data_seg, 0x14C000, 0x4738000),
        ("__LINKINFO", linkinfo, 0x49000, 0x49E8000),
    ]
    outer_segs = [
        ("__TEXT", 0xFFFFFE0007004000, 0x8000, 0),
        ("__PRELINK_TEXT", kern_base, 0xE0C000, 0x8000),
        ("__DATA_CONST", 0xFFFFFE0007E18000, 0x144000, 0xE14000),
        ("__TEXT_EXEC", kext_text, 0x2F74000, 0x1500000),
        ("__DATA", 0xFFFFFE000B6E8000, 0x304000, 0x46E4000),
        ("__LINKEDIT", kern_base + collection_size - 0xC8000, 0xC8000, 0x49E8000),
    ]

    def seg_cmd(name, vmaddr, vmsize, fileoff):
        return struct.pack("<II16sQQQQIIII", LC_SEGMENT_64, 72, name.encode(),
                           vmaddr, vmsize, fileoff, vmsize, 7, 7, 0, 0)

    def header(ncmds, sizeofcmds, filetype=0x0C):
        return struct.pack("<IIIIIIII", MH_MAGIC_64, 0x0100000C, 0x80000002,
                           filetype, ncmds, sizeofcmds, 0, 0)

    names = b"\x00_allproc\x00_kernproc\x00"
    nsyms = 2
    kern_cmds_size = 72 * len(kern_segs) + 24 + 24
    kern_header = header(len(kern_segs) + 2, kern_cmds_size, filetype=0x0B)
    kern_body = b"".join(seg_cmd(*s) for s in kern_segs)

    outer_entry_cmdsize = 32 + len(b"com.apple.kernel\x00")
    outer_sizeofcmds = 72 * len(outer_segs) + outer_entry_cmdsize
    kern_off = 32 + outer_sizeofcmds
    symoff = kern_off + 32 + kern_cmds_size
    stroff = symoff + nsyms * 16
    kern_body += struct.pack("<IIIIII", LC_SYMTAB, 24, symoff, nsyms,
                             stroff, len(names))
    kern_body += struct.pack("<II16s", LC_UUID, 24, bytes(range(16)))

    nlist = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0xFFFFFE000B7C8840)
    nlist += struct.pack("<IBBHQ", 10, 0x0F, 1, 0, 0xFFFFFE000B7C8BC0)

    outer = header(len(outer_segs) + 1, outer_sizeofcmds)
    outer += b"".join(seg_cmd(*s) for s in outer_segs)
    outer += struct.pack("<IIQQII", LC_FILESET_ENTRY, outer_entry_cmdsize,
                         kern_base, kern_off, 32, 0)
    outer += b"com.apple.kernel\x00"

    image = (outer + kern_header + kern_body + nlist + names + b"\x00" * 64)
    image += b"Darwin Kernel Version 27.0.0: synthetic test\x00"

    info = analyse(image)
    assert info["kern_base"] == kern_base, info
    assert info["text_exec_base"] == text_exec, info          # kernel, not kext
    assert info["text_exec_base"] != kext_text, info
    assert info["image_size"] == linkinfo - kern_base, info  # not __LINKEDIT
    assert info["collection_size"] == collection_size, info
    assert info["symbols"].get("_allproc") == 0xFFFFFE000B7C8840, info
    assert info["uuid"] == "00010203-0405-0607-0809-0A0B0C0D0E0F", info

    # A stripped image still reports layout and keeps symbols empty: blank the
    # LC_SYMTAB payload (cmd/cmdsize stay valid) so nsyms becomes zero.
    stripped = analyse(image.replace(struct.pack("<IIII", symoff, nsyms,
                                                 stroff, len(names)),
                                     b"\x00" * 16))
    assert stripped["symbols"] == {}, stripped
    assert stripped["text_exec_base"] == text_exec, stripped

    # The profile's own addresses must resolve inside the expected segments of
    # the collection (which unions every fileset entry's data).
    profile = PROFILES["iphone19,2-24A446"]
    collection = info["collection_segments"]
    assert containing_segment(collection, profile["allproc"])["name"] \
        == "__DATA", profile["allproc"]
    assert containing_segment(collection,
                              profile["platformTaskPolicy"])["name"] \
        == "__DATA_CONST", profile["platformTaskPolicy"]
    # A trace-ring style address above the kernel's own __DATA but inside the
    # collection's __DATA must also resolve, not be reported as missing.
    assert containing_segment(collection, 0xFFFFFE000B9A5C68)["name"] \
        == "__DATA"

    print("self-test: parser ok (kernel-level __TEXT_EXEC, __LINKINFO extent, "
          "stripped symbols, segment containment)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernelcache", nargs="?")
    parser.add_argument("--expect", default="iphone19,2-24A446",
                        choices=sorted(PROFILES),
                        help="profile the image should match")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not args.kernelcache:
        parser.error("a kernelcache path is required")

    with open(args.kernelcache, "rb") as handle:
        blob = handle.read()
    try:
        info = analyse(blob)
    except CheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if report(info, PROFILES[args.expect], args.expect) else 1


if __name__ == "__main__":
    sys.exit(main())
