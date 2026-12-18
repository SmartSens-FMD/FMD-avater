"""Read track clocks and restore timestamps across fMP4 fragments."""

import struct


def boxes(data):
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("Truncated MP4 box")
        size, kind = struct.unpack_from(">I4s", data, offset)
        if size == 1:
            size = struct.unpack_from(">Q", data, offset + 8)[0]
        elif size == 0:
            size = len(data) - offset
        if size < 8 or offset + size > len(data):
            raise ValueError("Invalid MP4 box")
        yield kind, data[offset : offset + size]
        offset += size


def track_timescales(init):
    scales = {}
    for kind, moov in boxes(init):
        if kind != b"moov":
            continue
        for kind, trak in boxes(moov[8:]):
            if kind != b"trak":
                continue
            track_id = scale = handler = None
            for kind, part in boxes(trak[8:]):
                if kind == b"tkhd":
                    track_id = struct.unpack_from(">I", part, 28 if part[8] == 1 else 20)[0]
                elif kind == b"mdia":
                    for kind, child in boxes(part[8:]):
                        if kind == b"mdhd":
                            scale = struct.unpack_from(">I", child, 28 if child[8] == 1 else 20)[0]
                        elif kind == b"hdlr":
                            handler = child[16:20]
            if track_id is not None and scale is not None and handler is not None:
                scales[handler] = (track_id, scale)
    return scales


def stamp_fragment(media, starts, sequence):
    """Restore each track's decode origin after FFmpeg rebases a closed segment."""
    output = []
    for kind, box in boxes(media):
        if kind != b"moof":
            output.append(box)
            continue
        sequence += 1
        children = []
        for child, value in boxes(box[8:]):
            if child == b"mfhd":
                value = bytearray(value)
                struct.pack_into(">I", value, 12, sequence)
                value = bytes(value)
            elif child == b"traf":
                leaves = list(boxes(value[8:]))
                track = next(
                    struct.unpack_from(">I", leaf, 12)[0] for kind, leaf in leaves if kind == b"tfhd"
                )
                if track not in starts:
                    raise ValueError("Unexpected media track")
                patched = []
                for kind, leaf in leaves:
                    if kind == b"tfdt":
                        leaf = bytearray(leaf)
                        fmt = ">Q" if leaf[8] == 1 else ">I"
                        offset = struct.unpack_from(fmt, leaf, 12)[0]
                        struct.pack_into(fmt, leaf, 12, starts[track] + offset)
                        leaf = bytes(leaf)
                    patched.append(leaf)
                value = value[:8] + b"".join(patched)
            children.append(value)
        output.append(box[:8] + b"".join(children))
    return b"".join(output), sequence
