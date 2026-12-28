"""Who Synth knows (D49): a store of face (and later voice) embeddings per person, matched by cosine similarity.

  ~/.synth/people/<name>.npz      face: (k, 128) float32 prototypes + face_n: how many embeddings each one averages;
                                  voice: (k, 256) + voice_n (phase B); meta: json {created, updated}
  synth people list | enrol NAME [--seconds 20] | forget NAME | rename OLD NEW

Nothing but embeddings is stored: no pictures, no audio. A person is a handful of *prototypes* rather than one mean
vector: the spike (RESULTS section 9) showed Brett's frontal frames scoring lowest against a mean built from his usual
profile view, while 5-8 prototypes covering the poses put the 5th percentile at +0.58 / +0.66 with other faces at
+0.19. `add` averages a new embedding into the nearest prototype when it is within `merge` of it and starts a new one
otherwise, merging the two closest when the cap is reached, so a one-pose introduction grows into a full set as frames
matched above `learn` are added during normal use. Thresholds (cosine similarity, unit vectors):

  face   match 0.40 (Brett's weakest 1 s best-of ≥ 0.41, others ≤ 0.23)   learn 0.55   merge 0.80   max 12
  voice  match 0.45 (Brett ≥ 0.62, others ≤ 0.30)                       learn 0.60   merge 0.85   max 8

The eyes (and later the ears) keep a `People` in memory and call `reload_if_changed()` once a second, so `synth people
forget` and an enrolment by the other process are picked up without a restart. numpy only; imported by the eyes, the
ears and the CLI, never by the bus.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

PEOPLE_DIR = Path.home() / ".synth" / "people"
THRESHOLDS = {
    "face": {"match": 0.40, "learn": 0.55, "merge": 0.80, "max": 12},
    "voice": {"match": 0.45, "learn": 0.60, "merge": 0.85, "max": 8},
}
UNKNOWN = "unknown"


def slug(name: str) -> str:
    """'Brett W.' -> 'brett-w'. Raises ValueError when nothing is left."""
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not s or s == UNKNOWN:
        raise ValueError(f"not a usable name: {name!r}")
    return s


def display(name: str) -> str:
    return " ".join(w.capitalize() for w in name.split("-"))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


class Person:
    def __init__(self, name: str):
        self.name = name
        self.protos: dict[str, np.ndarray] = {}      # kind -> (k, d)
        self.counts: dict[str, np.ndarray] = {}      # kind -> (k,) embeddings averaged into each prototype
        self.meta: dict = {"created": time.time(), "updated": time.time()}

    def count(self, kind: str) -> int:
        return 0 if kind not in self.protos else int(self.protos[kind].shape[0])

    def best(self, kind: str, emb: np.ndarray) -> float:
        if kind not in self.protos or not len(self.protos[kind]):
            return -1.0
        return float((self.protos[kind] @ emb).max())

    def add(self, kind: str, emb: np.ndarray, thr: dict) -> int:
        emb = unit(emb)
        if kind not in self.protos or not len(self.protos[kind]):
            self.protos[kind] = emb[None, :].copy()
            self.counts[kind] = np.array([1], dtype=np.int32)
        else:
            p, n = self.protos[kind], self.counts[kind]
            sims = p @ emb
            i = int(sims.argmax())
            if sims[i] >= thr["merge"]:
                p[i] = unit(p[i] * n[i] + emb)
                n[i] += 1
            else:
                self.protos[kind] = np.vstack([p, emb[None, :]])
                self.counts[kind] = np.append(n, 1).astype(np.int32)
                if self.count(kind) > thr["max"]:
                    self._merge_closest(kind)
        self.meta["updated"] = time.time()
        return self.count(kind)

    def _merge_closest(self, kind: str) -> None:
        p, n = self.protos[kind], self.counts[kind]
        sims = p @ p.T
        np.fill_diagonal(sims, -2.0)
        a, b = np.unravel_index(int(sims.argmax()), sims.shape)
        merged = unit(p[a] * n[a] + p[b] * n[b])
        keep = [i for i in range(len(p)) if i not in (a, b)]
        self.protos[kind] = np.vstack([p[keep], merged[None, :]]) if keep else merged[None, :]
        self.counts[kind] = np.append(n[keep], n[a] + n[b]).astype(np.int32)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {"meta": np.array(json.dumps(self.meta))}
        for kind, p in self.protos.items():
            arrays[kind] = p.astype(np.float32)
            arrays[f"{kind}_n"] = self.counts[kind].astype(np.int32)
        path = directory / f"{self.name}.npz"
        tmp = path.with_suffix(".tmp.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "Person":
        me = cls(path.stem)
        with np.load(path) as z:
            for key in z.files:
                if key == "meta":
                    try:
                        me.meta = json.loads(str(z[key]))
                    except ValueError:
                        pass
                elif not key.endswith("_n"):
                    me.protos[key] = z[key].astype(np.float32)
                    me.counts[key] = z[f"{key}_n"].astype(np.int32) if f"{key}_n" in z.files \
                        else np.ones(len(me.protos[key]), dtype=np.int32)
        return me


class People:
    """Every person in the directory; matching, adding (with save) and forgetting."""

    def __init__(self, directory: Path | str | None = None, thresholds: dict | None = None):
        self.dir = Path(directory) if directory else PEOPLE_DIR
        self.thr = {k: {**v, **(thresholds or {}).get(k, {})} for k, v in THRESHOLDS.items()}
        self.people: dict[str, Person] = {}
        self.stamp: tuple = ()
        self.reload()

    def _stamp(self) -> tuple:
        try:
            return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in self.dir.glob("*.npz")))
        except OSError:
            return ()

    def reload(self) -> None:
        self.people = {}
        for p in sorted(self.dir.glob("*.npz")) if self.dir.exists() else []:
            try:
                self.people[p.stem] = Person.load(p)
            except (OSError, ValueError, KeyError):
                continue
        self.stamp = self._stamp()

    def reload_if_changed(self) -> bool:
        if self._stamp() != self.stamp:
            self.reload()
            return True
        return False

    def names(self) -> list[str]:
        return sorted(self.people)

    def count(self, name: str, kind: str) -> int:
        return self.people[name].count(kind) if name in self.people else 0

    def has(self, kind: str) -> bool:
        return any(p.count(kind) for p in self.people.values())

    def match(self, kind: str, emb) -> tuple[str | None, float]:
        """(name, score) of the best prototype of that kind; name is None below the match threshold."""
        emb = unit(emb)
        best, who = -1.0, None
        for p in self.people.values():
            s = p.best(kind, emb)
            if s > best:
                best, who = s, p.name
        return (who if best >= self.thr[kind]["match"] else None), best

    def add(self, kind: str, name: str, emb, save: bool = True) -> int:
        name = slug(name)
        person = self.people.get(name) or Person(name)
        n = person.add(kind, emb, self.thr[kind])
        self.people[name] = person
        if save:
            person.save(self.dir)
            self.stamp = self._stamp()
        return n

    def save(self, name: str) -> None:
        if name in self.people:
            self.people[name].save(self.dir)
            self.stamp = self._stamp()

    def forget(self, name: str) -> bool:
        name = slug(name)
        path = self.dir / f"{name}.npz"
        existed = name in self.people or path.exists()
        self.people.pop(name, None)
        try:
            path.unlink()
        except OSError:
            pass
        self.stamp = self._stamp()
        return existed

    def rename(self, old: str, new: str) -> bool:
        """`synth people rename OLD NEW` / "No, it's Sara" after an introduction (D49 C): the file moves; when NEW is
        already a person, OLD's prototypes are added into them. False when OLD is not known."""
        self.reload_if_changed()
        old, new = slug(old), slug(new)
        src = self.dir / f"{old}.npz"
        if old not in self.people and not src.exists():
            return False
        if old == new:
            return True
        person = self.people.get(old) or Person.load(src)
        if new in self.people:
            target = self.people[new]
            for kind, p in person.protos.items():
                for emb in p:
                    target.add(kind, emb, self.thr[kind])
            target.save(self.dir)
        else:
            person.name = new
            person.save(self.dir)
            self.people[new] = person
        self.people.pop(old, None)
        try:
            src.unlink()
        except OSError:
            pass
        self.stamp = self._stamp()
        return True

    def summary(self) -> list[str]:
        return [f"{display(n)}: {p.count('face')} face, {p.count('voice')} voice prototypes"
                for n, p in sorted(self.people.items())]
