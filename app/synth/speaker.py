"""Who is speaking (D49, phase B): a speaker embedding per utterance, matched against the people store.

The ears hand every finished capture (16 kHz mono) to `SpeakerId.label()`, which returns the fields for the `heard`
event: `speaker` = a name, "unknown", or null, and `speaker_score`. The embedding comes from WeSpeaker ResNet34-LM
(VoxCeleb, 256-d, 26 MB ONNX) through sherpa-onnx on the CPU: 147 ms for a 4.6 s clip on one thread, 98 ms on two
(the default here), 58 ms on four; it runs in a thread beside Whisper, so a turn gets at most a few tens of ms longer.

Spike (RESULTS section 9): Brett's 11 recordings leave-one-out >= +0.62 against their mean; 24 Kokoro voices <= +0.23,
four real speakers <= +0.10, the song playing in the dance recording +0.30. 3 s chunks hold (>= +0.67); 2 s and under
fall apart (silence and breath), so an utterance under `speaker_min_s` of speech is not judged: it carries the last
label when that is under `speaker_carry_s` old ("yes", "stop" said right after a long sentence), else null. A match
at >= `voice_learn` on >= `speaker_learn_s` of speech adds a prototype (one per `speaker_learn_gap_s`). "unknown" is
only said once someone has a voice enrolled. Enrolment (`synth people enrol NAME --voice`, an `enrol` event with
kind "voice"): every utterance of >= 2 s for `seconds` goes into NAME's voice prototypes, then `enrolled` is
published. Nothing but embeddings is stored.

The introduction (phase C): an unrecognised utterance gets a `voice_id` on `heard`: the same stranger keeps one id while
their embeddings stay within `voice_same` of each other (ids and their embeddings are held `voice_id_s`); the call core
asks who it is and, given the name, posts `enrol` kind voice with that `voice_id`, and `enrol_voice_id()` turns the
held embeddings into NAME's prototypes at once (no 30 s of talking).

Config (in ~/.synth/ears.json): speaker (true), speaker_min_s (2.5), speaker_carry_s (60), speaker_learn_s (3),
speaker_learn_gap_s (60), enrol_voice_s (30), speaker_threads (2), voice_match (0.45), voice_learn (0.60),
voice_same (0.60), voice_id_s (600).
"""
from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("synth.speaker")
DEFAULTS = {"speaker": True, "speaker_min_s": 2.5, "speaker_carry_s": 60.0, "speaker_learn_s": 3.0,
            "speaker_learn_gap_s": 60.0, "enrol_voice_s": 30.0, "speaker_threads": 2,
            "voice_match": 0.45, "voice_learn": 0.60, "voice_same": 0.60, "voice_id_s": 600.0}
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
             "wespeaker_en_voxceleb_resnet34_LM.onnx")
MODEL = Path(__file__).resolve().parents[1] / "models" / "wespeaker" / "wespeaker_en_voxceleb_resnet34_LM.onnx"
SR = 16000
ENROL_MIN_S = 2.0


class WeSpeaker:
    """The embedder: 16 kHz float32 audio -> a 256-d unit vector. Needs sherpa-onnx (the ears venv)."""

    def __init__(self, threads: int = 2):
        import sherpa_onnx
        from .eyes import fetch_model
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(fetch_model(MODEL, MODEL_URL)), num_threads=int(threads),
                                                          debug=False, provider="cpu")
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.lock = threading.Lock()

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        with self.lock:
            s = self.ex.create_stream()
            s.accept_waveform(sample_rate=SR, waveform=np.ascontiguousarray(audio, dtype=np.float32))
            s.input_finished()
            e = np.array(self.ex.compute(s), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


class SpeakerId:
    """Pure logic over an embedder and a `People` store; time comes in, so tests run synthetically."""

    def __init__(self, people, embed: Callable[[np.ndarray], np.ndarray], cfg: dict | None = None):
        from .people import UNKNOWN
        self.people, self.embed, self.unknown = people, embed, UNKNOWN
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.last: str | None = None             # the last label given (a name or "unknown")
        self.last_at = -1e9
        self.last_learn = -1e9
        self.enrol: tuple[str, float, int] | None = None   # (name, until, prototypes so far)
        self.strangers: dict[str, dict] = {}     # voice_id -> {"embs", "last"}: unrecognised voices (phase C)
        self.last_vid: str | None = None         # the voice_id of the last "unknown" label

    def label(self, audio: np.ndarray, spoken_s: float, now: float) -> dict:
        """Fields for the `heard` event. {} when speaker identification has nothing to say."""
        if self.enrol is not None and now <= self.enrol[1]:
            name, until, n = self.enrol
            if spoken_s >= ENROL_MIN_S:
                n = self.people.add("voice", name, self.embed(audio), save=False)
                self.enrol = (name, until, n)
            return {"speaker": name}
        if not self.people.has("voice"):
            return {}
        if spoken_s < float(self.cfg["speaker_min_s"]):
            if self.last is not None and now - self.last_at <= float(self.cfg["speaker_carry_s"]):
                return {"speaker": self.last, "speaker_score": None, **self._vid()}
            return {"speaker": None, "speaker_score": None}
        emb = self.embed(audio)
        name, score = self.people.match("voice", emb)
        if name:
            if (score >= self.people.thr["voice"]["learn"] and spoken_s >= float(self.cfg["speaker_learn_s"])
                    and now - self.last_learn >= float(self.cfg["speaker_learn_gap_s"])):
                self.people.add("voice", name, emb)
                self.last_learn = now
            self.last, self.last_at, self.last_vid = name, now, None
        else:
            self.last_vid = self._stranger(emb, now)
            self.last, self.last_at = self.unknown, now
        return {"speaker": self.last, "speaker_score": round(float(score), 2), **self._vid()}

    def _vid(self) -> dict:
        return {"voice_id": self.last_vid} if self.last == self.unknown and self.last_vid else {}

    def _stranger(self, emb: np.ndarray, now: float) -> str:
        """The id of the unrecognised voice this embedding belongs to: the stranger it is within `voice_same` of,
        else a new one. Ids not heard for `voice_id_s` are dropped with their embeddings."""
        keep = float(self.cfg["voice_id_s"])
        for vid in [v for v, s in self.strangers.items() if now - s["last"] > keep]:
            del self.strangers[vid]
        best, who = -1.0, None
        for vid, s in self.strangers.items():
            sim = max(float(e @ emb) for e in s["embs"])
            if sim > best:
                best, who = sim, vid
        if who is None or best < float(self.cfg["voice_same"]):
            who = f"v{uuid.uuid4().hex[:6]}"
            self.strangers[who] = {"embs": [], "last": now}
        s = self.strangers[who]
        s["embs"] = (s["embs"] + [emb])[-8:]
        s["last"] = now
        return who

    def enrol_voice_id(self, name: str, voice_id: str, now: float) -> int:
        """The introduction (phase C): the embeddings held for that unrecognised voice become NAME's prototypes, saved.
        0 when the id is not held (expired, or never heard)."""
        from .people import slug
        s = self.strangers.pop(voice_id, None)
        if not s:
            return 0
        name, n = slug(name), 0
        for e in s["embs"]:
            n = self.people.add("voice", name, e, save=False)
        self.people.save(name)
        self.last, self.last_at, self.last_vid = name, now, None
        return n

    def enrolling(self, now: float) -> bool:
        """True while a voice enrolment is collecting utterances."""
        return self.enrol is not None and now <= self.enrol[1]

    def start_enrol(self, name: str, seconds: float, now: float) -> str:
        from .people import slug
        self.enrol = (slug(name), now + seconds, 0)
        return self.enrol[0]

    def finish_enrol(self, now: float) -> tuple[str, int] | None:
        if self.enrol is None or now <= self.enrol[1]:
            return None
        name, _, n = self.enrol
        self.enrol = None
        if n:
            self.people.save(name)
            self.last, self.last_at = name, now
        return name, n

    def refresh(self) -> None:
        if self.people.reload_if_changed() and self.last not in (None, self.unknown) and self.last not in self.people.names():
            self.last = None


def make_speaker_id(people, cfg: dict) -> SpeakerId | None:
    """The live one, or None when sherpa-onnx is not installed in this venv (logged once)."""
    try:
        embed = WeSpeaker(int(cfg.get("speaker_threads", DEFAULTS["speaker_threads"])))
    except ImportError:
        log.warning("speaker identification off: sherpa-onnx is not installed (cd app/ears && uv sync)")
        return None
    return SpeakerId(people, embed, cfg)
