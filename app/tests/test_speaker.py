"""D49 phase B: who is speaking — `SpeakerId` over a fake embedder and a people store in a temp dir."""
import numpy as np

from synth.events import make, validate
from synth.people import People, unit
from synth.speaker import SpeakerId

SR = 16000


def vec(seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).standard_normal(256))


def near(v: np.ndarray, sim: float, seed: int = 0) -> np.ndarray:
    r = unit(np.random.default_rng(100 + seed).standard_normal(len(v)))
    r = unit(r - (r @ v) * v)
    return unit(sim * v + np.sqrt(1 - sim * sim) * r)


class FakeEmbed:
    """The 'audio' arrays carry the embedding they should produce: a[0] is a seed, a[1] a similarity to it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, audio):
        self.calls += 1
        base = vec(int(audio[0]))
        return base if audio[1] >= 1.0 else near(base, float(audio[1]), int(audio[2]))


def clip(seed: int, sim: float = 1.0, variant: int = 0, seconds: float = 4.0) -> np.ndarray:
    a = np.zeros(int(seconds * SR), np.float32)
    a[0], a[1], a[2] = seed, sim, variant
    return a


CFG = {"speaker_min_s": 2.5, "speaker_carry_s": 60.0, "speaker_learn_s": 3.0, "speaker_learn_gap_s": 60.0}


def test_labels_brett_a_stranger_and_short_utterances(tmp_path):
    people = People(tmp_path)
    embed = FakeEmbed()
    sid = SpeakerId(people, embed, CFG)
    assert sid.label(clip(1), 4.0, 0.0) == {} and embed.calls == 0            # nobody has a voice: nothing to say
    people.add("voice", "brett", vec(1))
    f = sid.label(clip(1, 0.7, 1), 4.0, 10.0)                                  # 0.7: a match (0.45), learned (0.60, 4 s)
    assert f["speaker"] == "brett" and f["speaker_score"] == 0.7 and people.count("brett", "voice") == 2
    f = sid.label(clip(1, 0.65, 2), 4.0, 20.0)
    assert f["speaker"] == "brett" and people.count("brett", "voice") == 2    # inside the 60 s learn gap
    f = sid.label(clip(1), 1.0, 25.0)                                          # "yes": too short to judge, carried
    assert f == {"speaker": "brett", "speaker_score": None}
    f = sid.label(clip(9), 4.0, 30.0)                                          # someone else: a voice_id (D49 C)
    vid = f["voice_id"]
    assert f["speaker"] == "unknown" and f["speaker_score"] < 0.45 and vid.startswith("v")
    f = sid.label(clip(9), 1.5, 31.0)                                          # their short reply carries "unknown"
    assert f["speaker"] == "unknown" and f["speaker_score"] is None and f["voice_id"] == vid
    f = sid.label(clip(9), 1.5, 100.0)                                         # too long since the last label: null
    assert f == {"speaker": None, "speaker_score": None}
    ev = make("heard", "core", text="hi", utt_id="h1", ms=100, **sid.label(clip(1, 0.8, 3), 3.0, 200.0))
    assert validate(ev) is None and ev["speaker"] == "brett"
    assert validate(make("heard", "core", text="hi", utt_id="h2", ms=1, speaker=5)) is not None


def test_voice_enrolment_then_recognition_and_forget(tmp_path):
    people = People(tmp_path)
    sid = SpeakerId(people, FakeEmbed(), CFG)
    assert sid.start_enrol("Sarah", 30.0, 0.0) == "sarah"
    assert sid.label(clip(3, 0.9, 1), 1.0, 1.0) == {"speaker": "sarah"}        # under 2 s: not used, still hers
    assert sid.label(clip(3, 0.9, 1), 4.0, 5.0) == {"speaker": "sarah"}
    assert sid.label(clip(3, 0.9, 2), 3.0, 12.0) == {"speaker": "sarah"}
    assert sid.finish_enrol(20.0) is None and not (tmp_path / "sarah.npz").exists()
    name, count = sid.finish_enrol(31.0)
    assert name == "sarah" and 1 <= count <= 2 and (tmp_path / "sarah.npz").exists()
    assert validate(make("enrolled", "core", name=name, kind="voice", count=count)) is None
    assert validate(make("enrol", "cli", name="sarah", kind="voice", seconds=30.0)) is None
    assert validate(make("enrol", "cli", name="sarah", kind="gait")) is not None
    f = sid.label(clip(3, 0.8, 4), 4.0, 40.0)
    assert f["speaker"] == "sarah"
    People(tmp_path).forget("sarah")                                           # from another process
    sid.refresh()
    assert sid.last is None and sid.people.names() == []
    assert sid.label(clip(3), 4.0, 50.0) == {}                                 # nobody again


def test_unrecognised_voices_get_an_id_and_an_introduction_enrols_them(tmp_path):
    """D49 C: one stranger keeps one voice_id (embeddings within 0.60), another gets a new one; the held embeddings
    become prototypes when the introduction names them."""
    people = People(tmp_path)
    people.add("voice", "brett", vec(1))
    sid = SpeakerId(people, FakeEmbed(), CFG)
    a = sid.label(clip(5), 4.0, 0.0)
    b = sid.label(clip(5, 0.8, 1), 4.0, 10.0)
    assert a["speaker"] == b["speaker"] == "unknown" and a["voice_id"] == b["voice_id"]
    c = sid.label(clip(6), 4.0, 20.0)
    assert c["speaker"] == "unknown" and c["voice_id"] != a["voice_id"] and len(sid.strangers) == 2
    assert validate(make("heard", "core", text="hi", utt_id="h1", ms=1, speaker="unknown", voice_id=c["voice_id"])) is None
    assert validate(make("heard", "core", text="hi", utt_id="h1", ms=1, voice_id=7)) is not None
    assert validate(make("enrol", "core", name="sarah", kind="voice", voice_id=a["voice_id"])) is None
    assert sid.enrol_voice_id("Sarah", a["voice_id"], 30.0) == 2 and (tmp_path / "sarah.npz").exists()
    assert sid.label(clip(5, 0.7, 2), 4.0, 40.0)["speaker"] == "sarah"
    assert "voice_id" not in sid.label(clip(5, 0.7, 2), 1.0, 41.0)             # a short reply carries her name, no id
    assert sid.enrol_voice_id("Tom", "v000000", 42.0) == 0 and people.names() == ["brett", "sarah"]
    assert sid.label(clip(6), 4.0, 700.0)["voice_id"] != c["voice_id"]         # ids not heard for 600 s are dropped


def test_enrolment_with_no_speech_saves_nothing(tmp_path):
    people = People(tmp_path)
    sid = SpeakerId(people, FakeEmbed(), CFG)
    sid.start_enrol("nobody-here", 5.0, 0.0)
    assert sid.finish_enrol(6.0) == ("nobody-here", 0) and people.names() == []
