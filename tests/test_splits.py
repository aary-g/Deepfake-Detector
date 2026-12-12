import pytest

from deepfake_detector.data.splits import read_splits, select_split, split_videos, write_splits


def make_rows(n_real=20, n_fake=40, crops=3):
    videos = [(f"real/{i}", 0) for i in range(n_real)] + [(f"fake/{i}", 1) for i in range(n_fake)]
    return [{"video_id": v, "label": y, "path": f"faces/{v}/{c}.jpg"} for v, y in videos for c in range(crops)]


def test_splits_share_no_videos_and_cover_everything():
    rows = make_rows()
    assignment = split_videos(rows)
    parts = [select_split(rows, assignment, s) for s in ("train", "val", "test")]
    ids = [{r["video_id"] for r in part} for part in parts]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, parts)) == len(rows)


def test_splits_are_stratified():
    rows = make_rows()
    assignment = split_videos(rows, 0.15, 0.15)
    for split in ("val", "test"):
        videos = [v for v, s in assignment.items() if s == split]
        assert sum(v.startswith("real/") for v in videos) == 3
        assert sum(v.startswith("fake/") for v in videos) == 6


def test_split_depends_only_on_seed():
    rows = make_rows()
    assert split_videos(rows, seed=1) == split_videos(rows[::-1], seed=1)
    assert split_videos(rows, seed=1) != split_videos(rows, seed=2)


def test_invalid_splits_raise():
    with pytest.raises(ValueError):
        split_videos(make_rows(), 0.5, 0.5)
    with pytest.raises(ValueError, match="only 2 video"):
        split_videos(make_rows(n_real=2))


def test_write_and_read_round_trip(tmp_path):
    rows = make_rows()
    assignment = split_videos(rows)
    write_splits(assignment, rows, tmp_path / "splits.csv")
    assert read_splits(tmp_path / "splits.csv") == assignment


def test_video_missing_from_splits_raises():
    rows = make_rows()
    assignment = split_videos(rows)
    del assignment["real/0"]
    with pytest.raises(ValueError, match="real/0"):
        select_split(rows, assignment, "train")
