"""Bounded SADL dataset metadata probe only. Does not establish that the
other LeWM release used the identical file, train split or normalization.
Run: python3 night/models/scaler_h5.py   (stdlib + numpy only)
"""
import struct, sys, zlib, urllib.request
import numpy as np

URL = ('https://huggingface.co/DavidSunok/SADL/resolve/d44b6a05eeebe8e6c3440f038cb549b058c8c156/'
       'datasets/tworoom.h5')
fetched = 0


def get(off, n):
    global fetched
    req = urllib.request.Request(URL, headers={'Range': f'bytes={off}-{off + n - 1}'})
    assert fetched+n <= 150*1024**2
    with urllib.request.urlopen(req, timeout=25) as response:
        assert response.status == 206
        data = response.read(n+1)
    assert len(data) == n, (off, n, len(data))
    fetched += n
    return data


def messages(buf, off):
    """Yield (type, body) of a v2 object header at buf[off:] (continuations not followed)."""
    assert buf[off:off + 4] == b'OHDR'
    flags = buf[off + 5]; p = off + 6
    if flags & 0x20: p += 16
    if flags & 0x10: p += 4
    w = 1 << (flags & 3); size = int.from_bytes(buf[p:p + w], 'little'); p += w; end = p + size
    while p + 4 <= end:
        t, n, f = buf[p], int.from_bytes(buf[p + 1:p + 3], 'little'), buf[p + 3]; p += 4
        if flags & 0x04: p += 2
        yield t, buf[p:p + n]; p += n


def describe(body_by_type):
    ds = body_by_type.get(1); dt = body_by_type.get(3); lay = body_by_type.get(8)
    if not (ds and dt and lay):
        return None
    rank = ds[1]; dims = struct.unpack(f'<{rank}Q', ds[4:4 + 8 * rank])
    cls = dt[0] & 0x0f; size = int.from_bytes(dt[4:8], 'little')
    return dims, cls, size, lay, body_by_type.get(11)


def main():
    head = get(0, 4 << 20)
    found = []
    i = head.find(b'OHDR')
    while i >= 0:
        try:
            msgs = {}
            for t, b in messages(head, i):
                msgs.setdefault(t, b)
            d = describe(msgs)
            if d: found.append((i, d))
        except Exception:
            pass
        i = head.find(b'OHDR', i + 4)
    for off, (dims, cls, size, lay, filt) in found:
        print(off, dims, 'class', cls, 'size', size, 'layout v%d class %d' % (lay[0], lay[1]), 'filters', bool(filt))
    return found


if __name__ == '__main__':
    main()
