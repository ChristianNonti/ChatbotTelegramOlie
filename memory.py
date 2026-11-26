"""Memori percakapan per chat: tahan restart (disimpan ke JSON), aman untuk pesan beruntun."""
import asyncio
import json
import logging
import os
from collections import deque

log = logging.getLogger("bot.memory")


class Memory:
    def __init__(self, path: str, maxlen: int):
        self.path = path
        self.maxlen = maxlen
        self._h: dict[int, deque] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self.dirty = False
        self._load()

    # --- akses ---
    def history(self, chat_id: int) -> deque:
        if chat_id not in self._h:
            self._h[chat_id] = deque(maxlen=self.maxlen)
        return self._h[chat_id]

    def lock(self, chat_id: int) -> asyncio.Lock:
        """Satu lock per chat: pesan beruntun dari chat yang sama diproses berurutan."""
        return self._locks.setdefault(chat_id, asyncio.Lock())

    def touch(self):
        self.dirty = True

    # --- simpan / muat ---
    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return
        except Exception:
            log.exception("File memori rusak, dicadangkan ke .bak dan mulai dari kosong")
            try:
                os.replace(self.path, self.path + ".bak")
            except OSError:
                pass
            return
        for cid, msgs in (raw or {}).items():
            try:
                clean = [
                    {"role": m["role"], "content": m["content"]}
                    for m in msgs
                    if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
                ]
                while clean and clean[-1]["role"] == "user":  # pesan yatim (belum sempat dijawab)
                    clean.pop()
                self._h[int(cid)] = deque(clean, maxlen=self.maxlen)
            except Exception:
                log.warning("Lewati memori chat %s yang tidak valid", cid)

    def _write(self, snapshot: dict):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    async def save(self):
        if not self.dirty:
            return
        self.dirty = False
        # snapshot dibuat di event loop (tanpa await) supaya tidak bentrok dengan penulisan history
        snapshot = {
            str(cid): [m for m in h if isinstance(m["content"], str)] for cid, h in self._h.items()
        }
        try:
            await asyncio.to_thread(self._write, snapshot)
        except Exception:
            self.dirty = True
            log.exception("Gagal menyimpan memori")

    async def autosave_loop(self, every: float = 15):
        while True:
            await asyncio.sleep(every)
            await self.save()
