from aerialtrack.visdrone import read_visdrone_gt, sequence_length


def make_sequence(root):
    (root / "gt").mkdir()
    (root / "img1").mkdir()
    (root / "gt" / "gt.txt").write_text(
        "1,0,10.50,20.00,30.00,40.00,1,4,0,1\n1,99,0.00,0.00,50.00,50.00,0,0,0,0\n2,0,12.00,20.00,30.00,40.00,1,4,0,0\n"
    )
    for i in (1, 2, 3):
        (root / "img1" / f"{i:06d}.jpg").touch()


def test_reads_ground_truth_from_a_sequence_directory(tmp_path):
    make_sequence(tmp_path)
    gt = read_visdrone_gt(tmp_path)
    assert len(gt) == 3
    assert gt.loc[0, ["frame", "id", "category", "occlusion"]].tolist() == [1, 0, 4, 1]
    assert gt.loc[0, "x"] == 10.5
    assert gt.loc[1, "score"] == 0


def test_sequence_length_prefers_seqinfo(tmp_path):
    make_sequence(tmp_path)
    assert sequence_length(tmp_path) == 3
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nname=x\nseqLength=233\n")
    assert sequence_length(tmp_path) == 233
