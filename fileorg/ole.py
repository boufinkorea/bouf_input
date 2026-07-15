"""최소 기능의 OLE 복합 파일(CFB) 리더.

`.hwp`(구형 한글) 파일은 MS의 Compound File Binary 컨테이너다.
외부 패키지 없이도 스트림을 읽을 수 있도록 표준 라이브러리만으로 구현한다.
(olefile 이 설치돼 있으면 extract.py 가 그쪽을 우선 사용한다.)

지원: 헤더/DIFAT/FAT/미니FAT/디렉터리 파싱, 일반·미니 스트림 재조립.
"""

from __future__ import annotations

import struct

_SIG = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ENDOFCHAIN = 0xFFFFFFFE
_FREESECT = 0xFFFFFFFF


class CompoundFileError(Exception):
    pass


class CompoundFile:
    def __init__(self, data: bytes):
        if data[:8] != _SIG:
            raise CompoundFileError("OLE 복합 파일이 아님")
        self.data = data
        self.sector_size = 1 << struct.unpack_from("<H", data, 30)[0]
        self.mini_sector_size = 1 << struct.unpack_from("<H", data, 32)[0]
        self.first_dir_sector = struct.unpack_from("<I", data, 48)[0]
        self.mini_cutoff = struct.unpack_from("<I", data, 56)[0]
        self.first_minifat_sector = struct.unpack_from("<I", data, 60)[0]
        self.first_difat_sector = struct.unpack_from("<I", data, 68)[0]
        self.num_difat_sectors = struct.unpack_from("<I", data, 72)[0]

        self._build_fat()
        self._read_directory()
        self._build_minifat()
        self._load_mini_stream()

    # ── 섹터 I/O ─────────────────────────────────────────────
    def _read_sector(self, sec: int) -> bytes:
        off = (sec + 1) * self.sector_size
        return self.data[off:off + self.sector_size]

    def _chain(self, start: int, fat: list[int]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        sec = start
        while sec not in (_ENDOFCHAIN, _FREESECT) and sec < len(fat):
            if sec in seen:
                break
            seen.add(sec)
            out.append(sec)
            sec = fat[sec]
        return out

    def _read_chain(self, start: int) -> bytes:
        return b"".join(self._read_sector(s) for s in self._chain(start, self.fat))

    # ── FAT / DIFAT ──────────────────────────────────────────
    def _build_fat(self) -> None:
        per = self.sector_size // 4
        difat = list(struct.unpack_from("<109I", self.data, 76))
        sec = self.first_difat_sector
        guard = 0
        while sec not in (_ENDOFCHAIN, _FREESECT) and guard <= self.num_difat_sectors:
            vals = struct.unpack_from("<%dI" % per, self._read_sector(sec))
            difat.extend(vals[:-1])
            sec = vals[-1]
            guard += 1
        fat: list[int] = []
        for fs in difat:
            if fs in (_FREESECT, _ENDOFCHAIN):
                continue
            fat.extend(struct.unpack_from("<%dI" % per, self._read_sector(fs)))
        self.fat = fat

    def _build_minifat(self) -> None:
        if self.first_minifat_sector in (_ENDOFCHAIN, _FREESECT):
            self.minifat: list[int] = []
            return
        raw = self._read_chain(self.first_minifat_sector)
        self.minifat = list(struct.unpack_from("<%dI" % (len(raw) // 4), raw))

    # ── 디렉터리 ─────────────────────────────────────────────
    def _read_directory(self) -> None:
        dir_data = self._read_chain(self.first_dir_sector)
        self.entries: list[dict | None] = []
        for i in range(0, len(dir_data) - 127, 128):
            ent = dir_data[i:i + 128]
            obj_type = ent[66]
            if obj_type not in (1, 2, 5):  # 1=storage 2=stream 5=root
                self.entries.append(None)
                continue
            name_len = struct.unpack_from("<H", ent, 64)[0]
            name = ent[:max(0, name_len - 2)].decode("utf-16-le", "ignore")
            self.entries.append({
                "name": name,
                "type": obj_type,
                "start": struct.unpack_from("<I", ent, 116)[0],
                "size": struct.unpack_from("<Q", ent, 120)[0],
            })
        self.root = next((e for e in self.entries if e and e["type"] == 5), None)

    def _load_mini_stream(self) -> None:
        if self.root and self.root["size"] > 0:
            self.mini_stream = self._read_chain(self.root["start"])
        else:
            self.mini_stream = b""

    # ── 공개 API ─────────────────────────────────────────────
    def stream_names(self) -> list[str]:
        return [e["name"] for e in self.entries if e and e["type"] == 2]

    def open(self, name: str) -> bytes:
        ent = next(
            (e for e in self.entries if e and e["type"] == 2 and e["name"] == name),
            None,
        )
        if ent is None:
            raise KeyError(name)
        size = ent["size"]
        if size < self.mini_cutoff:
            data = b"".join(
                self.mini_stream[s * self.mini_sector_size:(s + 1) * self.mini_sector_size]
                for s in self._chain(ent["start"], self.minifat)
            )
        else:
            data = self._read_chain(ent["start"])
        return data[:size]
