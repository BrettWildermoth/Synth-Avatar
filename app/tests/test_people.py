"""D49: the people store — prototypes per person, matching, saving, forgetting, reloading."""
import numpy as np
import pytest

from synth.people import People, Person, display, slug, unit

rng = np.random.default_rng(7)


def vec(seed: int, d: int = 128) -> np.ndarray:
    return unit(np.random.default_rng(seed).standard_normal(d))


def near(v: np.ndarray, sim: float) -> np.ndarray:
    """A unit vector at about `sim` cosine similarity to v."""
    r = unit(rng.standard_normal(len(v)))
    r = unit(r - (r @ v) * v)                                       # orthogonal to v
    return unit(sim * v + np.sqrt(1 - sim * sim) * r)


def test_slug_and_display():
    assert slug("Brett W.") == "brett-w" and display("brett-w") == "Brett W"
    assert slug("  Sarah ") == "sarah"
    for bad in ("", "---", "unknown"):
        with pytest.raises(ValueError):
            slug(bad)


def test_prototypes_merge_near_and_split_far(tmp_path):
    people = People(tmp_path)
    b = vec(1)
    assert people.add("face", "brett", b) == 1
    assert people.add("face", "brett", near(b, 0.9)) == 1              # within merge (0.80): averaged in
    assert people.people["brett"].counts["face"].tolist() == [2]
    assert people.add("face", "brett", near(b, 0.5)) == 2              # a new pose: a second prototype
    assert people.count("brett", "face") == 2
    assert (tmp_path / "brett.npz").exists()


def test_cap_merges_the_closest_pair(tmp_path):
    people = People(tmp_path, thresholds={"face": {"max": 3, "merge": 0.95}})
    base = vec(2)
    for i, sim in enumerate((1.0, 0.3, -0.2, 0.9)):                 # the 4th is closest to the 1st
        people.add("face", "x", near(base, sim) if sim < 1 else base, save=False)
    assert people.count("x", "face") == 3
    assert people.people["x"].counts["face"].sum() == 4              # nothing lost, two averaged


def test_match_threshold_and_best_person(tmp_path):
    people = People(tmp_path)
    b, s = vec(3), vec(4)
    people.add("face", "brett", b)
    people.add("face", "sarah", s)
    name, score = people.match("face", near(b, 0.7))
    assert name == "brett" and score > 0.6
    name, score = people.match("face", near(s, 0.5))
    assert name == "sarah"
    name, score = people.match("face", near(b, 0.2))                 # below 0.40: nobody
    assert name is None and score < 0.4
    assert people.match("voice", b) == (None, -1.0)                  # no voice prototypes yet


def test_save_load_forget_and_reload(tmp_path):
    people = People(tmp_path)
    b = vec(5)
    people.add("face", "brett", b)
    people.add("face", "brett", near(b, 0.5))
    again = People(tmp_path)                                         # a second process reads the same directory
    assert again.names() == ["brett"] and again.count("brett", "face") == 2
    assert again.people["brett"].counts["face"].tolist() == [1, 1]
    assert again.summary() == ["Brett: 2 face, 0 voice prototypes"]
    people.add("face", "sarah", vec(6))                              # written by the first process ...
    assert again.reload_if_changed() and again.names() == ["brett", "sarah"]   # ... seen by the second
    assert not again.reload_if_changed()
    assert people.forget("Sarah") and not (tmp_path / "sarah.npz").exists()
    assert not people.forget("nobody")
    assert again.reload_if_changed() and again.names() == ["brett"]


def test_rename_moves_the_file_or_merges_into_an_existing_person(tmp_path):
    """D49 C: `synth people rename` / "No, it's Sara"."""
    people = People(tmp_path)
    people.add("face", "sarah", vec(1))
    people.add("voice", "sarah", vec(2, 256))
    assert people.rename("sarah", "Sara") is True
    assert people.names() == ["sara"] and (tmp_path / "sara.npz").exists() and not (tmp_path / "sarah.npz").exists()
    assert people.count("sara", "face") == 1 and people.count("sara", "voice") == 1
    assert people.rename("nobody", "x") is False
    People(tmp_path).add("face", "brett", vec(3))                                # written by another process
    assert people.rename("sara", "brett") is True                                # into an existing person: merged
    assert people.names() == ["brett"] and people.count("brett", "face") == 2 and people.count("brett", "voice") == 1
    other = People(tmp_path)
    assert other.names() == ["brett"] and other.count("brett", "voice") == 1


def test_person_roundtrip_keeps_meta(tmp_path):
    p = Person("brett")
    p.add("face", vec(8), {"merge": 0.8, "max": 12})
    p.meta["note"] = "x"
    path = p.save(tmp_path)
    q = Person.load(path)
    assert q.name == "brett" and q.count("face") == 1 and q.meta["note"] == "x"
